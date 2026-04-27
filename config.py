import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"  # free and fast

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = "customer_support"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 150
TOP_K = 6

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./uploaded_pdfs"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)