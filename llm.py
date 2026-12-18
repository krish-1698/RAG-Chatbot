import ollama
from dotenv import load_dotenv
import os

load_dotenv()

def query_llm_with_context(query: str, context: str):
    system_content = """
    You are a helpful assistant for answering user queries
    based on provided context.

    Use the context to provide accurate and relevant answers.
    Do not make assumptions beyond the context provided.

    If the context does not contain enough information
    to answer the query, let the user know that you cannot
    provide an answer based on the given context.
    """

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {
                "role": "system",
                "content": system_content
            },
            {
                "role": "user",
                "content": f"Query: {query}\n\nContext:\n{context}"
            }
        ],
        options={
            "temperature": 0.4 # Higher the temp higher assumptions and hallucinations
        }
    )

    return response["message"]["content"]
