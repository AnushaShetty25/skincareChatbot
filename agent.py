# skincare_agent_gemini.py

from google.adk.agents import LlmAgent
from google.adk.tools import FunctionTool
from google.generativeai import GenerativeModel

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

from langchain_experimental.sql import SQLDatabaseChain
from langchain_community.utilities import SQLDatabase
from langchain_google_genai import ChatGoogleGenerativeAI
import os

embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

qdrant_client = QdrantClient(
    url=os.get_env('Qdrant_url'),
    api_key=os.get_env('Qdrant_key')       
)

collection_name = "skincare_vectors"

def skincare_data_retriever(query: str) -> str:
    query_vector = embedding_model.encode(query).tolist()
    results = qdrant_client.search(
        collection_name=collection_name,
        query_vector=query_vector,
        limit=5
    )
    return "\n".join([hit.payload.get("chunk", "") for hit in results]) if results else "Sorry, I couldn't find relevant info in the document."

rag_tool = FunctionTool(func=skincare_data_retriever)


db = SQLDatabase.from_uri("postgresql+psycopg2://localhost/skincareDB")

langchain_llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.2)

sql_chain = SQLDatabaseChain.from_llm(langchain_llm, db, verbose=True)

def run_sql_query(question: str) -> str:
    try:
        return sql_chain.run(question)
    except Exception as e:
        return f"Error: {str(e)}"

sql_tool = FunctionTool(func=run_sql_query)

root_agent = LlmAgent(
    name="SkincareAssistantAgent",
    model="gemini-1.5-flash", 
    tools=[rag_tool, sql_tool],
    description="Smart skincare assistant with RAG and SQL capabilities",
    instruction="""
You are a professional skincare assistant.

Use `rag_tool` for general skincare guidance (like routines, ingredients, skin types).
Use `sql_tool` when users want filtered products (by price, type, skin type,ingredients,brand,label).

Examples:
- "What’s a good routine for dry skin?" -> use `rag_tool`
- "List moisturizers under ₹500 for oily skin" -> use `sql_tool`

Always answer clearly and only based on tool responses. If no result is found, then use your knowledge to generate responses."
"""
)
