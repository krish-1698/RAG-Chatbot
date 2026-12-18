from embedder import embed_user_query
from vectorstore import search_in_pinecone
from llm import query_llm_with_context

def process_user_query(query:str):

    query_vector = embed_user_query(query)
    matched_chunks = search_in_pinecone(query_vector)
    generated_response = query_llm_with_context(query, matched_chunks)
    print(generated_response)
if __name__ == "__main__":
    user_query = "What is the working time policy?"
    process_user_query(user_query)