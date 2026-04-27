import uuid
import fitz  # PyMuPDF
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path
from config import (
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


# ── ChromaDB Client (singleton) ─────────────────────────────────────────────
_client = None  # chromadb.PersistentClient
_collection = None


def get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


# ── PDF Text Extraction ─────────────────────────────────────────────────────
def extract_pages(pdf_path: str) -> list[dict]:
    """
    Returns a list of {page_num, text} dicts for each page in the PDF.
    Skips pages with no extractable text.
    """
    doc = fitz.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append({"page_num": page_num, "text": text})
    doc.close()
    return pages


# ── Chunking ────────────────────────────────────────────────────────────────
def chunk_page(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Fixed-size character chunking with overlap, applied per page.
    Keeping chunking per-page preserves the page number in metadata.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start += chunk_size - overlap
    return chunks


# ── Ingestion ───────────────────────────────────────────────────────────────
def ingest_pdf(pdf_path: str, document_name: str) -> int:
    """
    Extracts text from a PDF, chunks it, and stores it in ChromaDB.
    Returns the total number of chunks ingested.
    """
    collection = get_collection()

    # Remove existing chunks for this document (re-ingestion support)
    existing = collection.get(where={"source": document_name})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    pages = extract_pages(pdf_path)
    if not pages:
        raise ValueError(f"No extractable text found in '{document_name}'.")

    all_chunks, all_ids, all_metadata = [], [], []

    for page_info in pages:
        page_num = page_info["page_num"]
        chunks = chunk_page(page_info["text"])
        for chunk_idx, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(str(uuid.uuid4()))
            all_metadata.append({
                "source": document_name,
                "page": page_num,
                "chunk_index": chunk_idx,
            })

    # Batch insert
    BATCH = 100
    for i in range(0, len(all_chunks), BATCH):
        collection.add(
            documents=all_chunks[i: i + BATCH],
            ids=all_ids[i: i + BATCH],
            metadatas=all_metadata[i: i + BATCH],
        )

    return len(all_chunks)


# ── Document Management ──────────────────────────────────────────────────────
def list_documents() -> list[dict]:
    """Returns all unique document names and their chunk counts."""
    collection = get_collection()
    result = collection.get(include=["metadatas"])

    counts: dict[str, int] = {}
    for meta in result["metadatas"]:
        src = meta.get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1

    return [{"name": name, "chunk_count": count} for name, count in counts.items()]


def delete_document(document_name: str) -> int:
    """Deletes all chunks belonging to a document. Returns number deleted."""
    collection = get_collection()
    existing = collection.get(where={"source": document_name})
    if not existing["ids"]:
        raise ValueError(f"Document '{document_name}' not found.")
    collection.delete(ids=existing["ids"])
    return len(existing["ids"])
