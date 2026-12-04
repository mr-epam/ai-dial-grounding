import asyncio
import json
from typing import Any, Optional

from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import SystemMessagePromptTemplate, ChatPromptTemplate
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from pydantic import SecretStr, BaseModel, Field
from task._constants import DIAL_URL, API_KEY
from task.user_client import UserClient

#TODO: Info about app:
# HOBBIES SEARCHING WIZARD
# Searches users by hobbies and provides their full info in JSON format:
#   Input: `I need people who love to go to mountains`
#   Output:
#     ```json
#       "rock climbing": [{full user info JSON},...],
#       "hiking": [{full user info JSON},...],
#       "camping": [{full user info JSON},...]
#     ```
# ---
# 1. Since we are searching hobbies that persist in `about_me` section - we need to embed only user `id` and `about_me`!
#    It will allow us to reduce context window significantly.
# 2. Pay attention that every 5 minutes in User Service will be added new users and some will be deleted. We will at the
#    'cold start' add all users for current moment to vectorstore and with each user request we will update vectorstore on
#    the retrieval step, we will remove deleted users and add new - it will also resolve the issue with consistency
#    within this 2 services and will reduce costs (we don't need on each user request load vectorstor from scratch and pay for it).
# 3. We ask LLM make NEE (Named Entity Extraction) https://cloud.google.com/discover/what-is-entity-extraction?hl=en
#    and provide response in format:
#    {
#       "{hobby}": [{user_id}, 2, 4, 100...]
#    }
#    It allows us to save significant money on generation, reduce time on generation and eliminate possible
#    hallucinations (corrupted personal info or removed some parts of PII (Personal Identifiable Information)). After
#    generation we also need to make output grounding (fetch full info about user and in the same time check that all
#    presented IDs are correct).
# 4. In response we expect JSON with grouped users by their hobbies.
# ---
# TASK:
# Implement such application as described on the `flow.png` with adaptive vector based grounding and 'lite' version of
# output grounding (verification that such user exist and fetch full user info)

SYSTEM_PROMPT = """You are a hobbies searching assistant.

## Structure of User message:
`Context` - Retrieved users relevant to the query. Every user has `id` and `about_me`.
`Question` - The user's actual question.

## Instructions:
- Find hobbies mentioned in the `about_me` of users from `Context` that are relevant to the `Question`.
- Group the user ids by hobby (a user can belong to several hobbies).
- Use ONLY ids that are present in `Context`. Never invent ids.
- Return ONLY ids, do not return any personal information.
- Hobby names must be short, lowercase and in singular activity form (e.g. "hiking", "rock climbing").
- If nothing in `Context` matches the `Question`, return an empty object.

## Response Format:
{format_instructions}
"""

USER_PROMPT = """Context:
{context}

Question:
{query}
"""


class GroupingResult(BaseModel):
    hobbies: dict[str, list[int]] = Field(
        default_factory=dict,
        description="Hobby name mapped to the list of ids of users who have this hobby",
    )


def format_user_document(user: dict[str, Any]) -> str:
    return f"User:\n  id: {user['id']}\n  about_me: {user.get('about_me') or ''}"


class InOutGroundingRAG:
    def __init__(self, embeddings: AzureOpenAIEmbeddings, llm_client: AzureChatOpenAI):
        self.embeddings = embeddings
        self.llm_client = llm_client
        self.user_client = UserClient()
        self.parser = PydanticOutputParser(pydantic_object=GroupingResult)
        self.vectorstore: Optional[Chroma] = None

    async def __aenter__(self):
        print("🔎 Loading all users...")
        self.vectorstore = Chroma(
            collection_name="users",
            embedding_function=self.embeddings,
            collection_configuration={"hnsw": {"space": "cosine"}},
        )
        users = await asyncio.to_thread(self.user_client.get_all_users)
        await self._add_users(users)
        print("✅ Vectorstore is ready.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def _add_users(self, users: list[dict[str, Any]], batch_size: int = 100):
        # Only `id` and `about_me` are embedded. Chroma ids are strings, so the user id is stringified.
        documents = [
            Document(id=str(user["id"]), page_content=format_user_document(user), metadata={"id": user["id"]})
            for user in users
        ]
        for i in range(0, len(documents), batch_size):
            await self.vectorstore.aadd_documents(documents[i:i + batch_size])

    async def _sync_vectorstore(self):
        """Add new and remove deleted users so the vectorstore is consistent with the User service."""
        users = await asyncio.to_thread(self.user_client.get_all_users)
        current = {user["id"]: user for user in users}
        stored_ids = {int(doc_id) for doc_id in self.vectorstore.get(include=[])["ids"]}

        new_ids = current.keys() - stored_ids
        deleted_ids = stored_ids - current.keys()

        if deleted_ids:
            self.vectorstore.delete(ids=[str(user_id) for user_id in deleted_ids])
        if new_ids:
            await self._add_users([current[user_id] for user_id in new_ids])
        print(f"🔄 Vectorstore synced: +{len(new_ids)} added, -{len(deleted_ids)} removed")

    async def retrieve_context(self, query: str, k: int = 50, score: float = 0.3) -> str:
        await self._sync_vectorstore()

        relevant_docs_with_scores = await asyncio.to_thread(
            self.vectorstore.similarity_search_with_relevance_scores, query, k=k, score_threshold=score
        )
        context_parts = []
        for doc, relevance_score in relevant_docs_with_scores:
            context_parts.append(doc.page_content)
            print(f"Relevance score: {relevance_score:.3f} | user id: {doc.metadata.get('id')}")
        return "\n\n".join(context_parts)

    def augment_prompt(self, query: str, context: str) -> str:
        return USER_PROMPT.format(context=context, query=query)

    def generate_grouping(self, augmented_prompt: str) -> GroupingResult:
        prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
            HumanMessage(content=augmented_prompt),
        ]).partial(format_instructions=self.parser.get_format_instructions())
        return (prompt | self.llm_client | self.parser).invoke({})

    async def output_grounding(self, grouping: GroupingResult) -> dict[str, list[dict[str, Any]]]:
        """Verify that every id returned by LLM exists and fetch full user info."""
        unique_ids = sorted({user_id for ids in grouping.hobbies.values() for user_id in ids})
        results = await asyncio.gather(
            *[self.user_client.get_user(user_id) for user_id in unique_ids], return_exceptions=True
        )

        users_by_id: dict[int, dict[str, Any]] = {}
        for user_id, result in zip(unique_ids, results):
            if isinstance(result, Exception):
                print(f"⚠️ User id {user_id} is invalid, skipped: {result}")
            else:
                users_by_id[user_id] = result

        grounded: dict[str, list[dict[str, Any]]] = {}
        for hobby, ids in grouping.hobbies.items():
            users = [users_by_id[user_id] for user_id in dict.fromkeys(ids) if user_id in users_by_id]
            if users:
                grounded[hobby] = users
        return grounded


async def main():
    embeddings = AzureOpenAIEmbeddings(
        azure_endpoint=DIAL_URL,
        azure_deployment="text-embedding-3-small-1",
        api_key=SecretStr(API_KEY),
        api_version="",
        dimensions=384,
    )
    llm_client = AzureChatOpenAI(
        azure_endpoint=DIAL_URL,
        azure_deployment="gpt-4o",
        api_key=SecretStr(API_KEY),
        api_version="",
        temperature=0,
    )

    async with InOutGroundingRAG(embeddings, llm_client) as rag:
        print("Query samples:")
        print(" - I need people who love to go to mountains")
        print(" - Find users who like painting or cooking")
        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ['quit', 'exit']:
                break
            if not user_question:
                continue
            print("\n--- Searching user database ---")
            context = await rag.retrieve_context(user_question)
            if not context:
                print("No relevant information found.")
                continue
            grouping = rag.generate_grouping(rag.augment_prompt(user_question, context))
            print(f"LLM grouping (ids only): {grouping.model_dump_json()}")
            result = await rag.output_grounding(grouping)
            if result:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            else:
                print("No relevant information found.")


if __name__ == "__main__":
    asyncio.run(main())

