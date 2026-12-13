from pdfReader import read_pdf
from chunker import chunk_pages
from embedder import embed_chunks
from vectorstore import store_in_pinecone

pdf_path = "./resources/HR_Policy_Handbook.pdf"

def run():
    pages = read_pdf(pdf_path)
    # print(f"Extracted {len(pages)} pages from the PDF")
    # print("First Page")
    # print(pages[0] if pages else "No content found")

    chunks = chunk_pages(pages,chunk_size =900, chunk_overlap=150)
    embedded_chunks = embed_chunks(chunks)

    store_in_pinecone(chunks, embedded_chunks, namespace="")
if __name__ == "__main__":
    run()