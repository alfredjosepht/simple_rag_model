from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

from src.config import (
    GOOGLE_API_KEY,
    EMBEDDING_MODEL,
    CHROMA_DB_DIR
)

from src.utils import (
    load_pdf,
    split_documents
)


def create_vector_db(pdf_path):

    print("Loading PDF...")

    documents = load_pdf(pdf_path)

    print(f"Loaded {len(documents)} pages")

    print("Chunking PDF...")

    chunks = split_documents(documents)

    print(f"Created {len(chunks)} chunks")

    print("Creating Gemini Embeddings...")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY
    )

    print("Creating Chroma Database...")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_DIR
    )

    print("\nVector Database Created Successfully")