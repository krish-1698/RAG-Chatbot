from dotenv import load_dotenv
import os
from typing import List
import ollama

load_dotenv()

# client = OpenAI(api_key=os.getenv("OPEN_API_KEY"))
# EMBEDDING_MODEL = "text-embedding-3-small" #1536-dimension vectors

EMBEDDING_MODEL = "nomic-embed-text"

def embed_chunks(chunks: List[str]) -> List[List[float]]:
    """Embeds chunks using OpenAI's embedding model"""
    embeddings = []
    for chunk in chunks:
        response = ollama.embed(
            input=chunk, 
            model=EMBEDDING_MODEL
        )
        embeddings.append(response["embeddings"])
    return embeddings

def embed_user_query(query:str) -> List[float]:
    """Embeds a user query using ollama's embedding model"""
    response = ollama.embed(
        input=query,
        model=EMBEDDING_MODEL
    )
    return response['embeddings']