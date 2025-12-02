from typing import List
from datetime import datetime

from langchain_chroma import Chroma 
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.tools import tool

import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-exp-03-07", 
    google_api_key=api_key)

vector_store = Chroma(
    collection_name = "embeddings",  
    embedding_function = embeddings,
    persist_directory = "./vector_db", 
    collection_metadata = {"hnsw:space": "cosine"} 
)

@tool
def search_vector_db(query: str) -> str:
    """
    Store a new preference or memory into the vector database for future personalization.
    Args:
        preference (str): A short description of what the user likes/dislikes.
    Returns:
        str: Confirmation message after storing memory.
    """

    print("Searching the vector database for: ", query)

    result = vector_store.similarity_search(query = query, k = 5)

    if not result:
        return "No memory found yet"
    result_str = "\n***********\n".join([doc.page_content for doc in result])
    
    return result_str

@tool
def store_vector_db(preference: str) -> str:
    """
    Retrieve stored memory relevant to the given query using vector similarity search.
    Used to personalize future recommendations by recalling user preferences.
    Args:
        query (str): descriptive user input to match memory context
    Returns:
        str: relevant memory entries if found, otherwise message indicating empty memory
    """
    content = f"[{datetime.now()}] {preference}"

    vector_store.add_texts(
        texts =[content],
        metadatas = [{"source" : "user_preference"}]
    )

    # vector_store._client.persist()
    return "Preference stored successfully"
