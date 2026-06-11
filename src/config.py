import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

CHROMA_DB_DIR = "chroma_db"

EMBEDDING_MODEL = "models/gemini-embedding-001"

LLM_MODEL = "gemini-2.5-flash"