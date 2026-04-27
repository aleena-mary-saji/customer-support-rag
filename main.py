import shutil
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from config import UPLOAD_DIR
from ingestion import ingest_pdf, list_documents, delete_document
from retrieval import retrieve
from generation import generate_answer
from models import (
    ChatRequest,
    ChatResponse,
    ChatMessage,
    IngestResponse,
    DocumentListResponse,
    DocumentInfo,
    DeleteResponse,
)

# ── App Setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Customer Support RAG API",
    description=(
        "A Retrieval-Augmented Generation API for customer support. "
        "Upload PDF documents (manuals, FAQs, policies), then ask questions "
        "in natural language. Answers are grounded in your documentation."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health Check ─────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "Customer Support RAG API is running."}


# ── Ingest PDF ────────────────────────────────────────────────────────────────
@app.post("/ingest", response_model=IngestResponse, tags=["Documents"])
async def ingest(file: UploadFile = File(...)):
    """
    Upload a PDF file to be indexed into the knowledge base.

    - Extracts text page by page using PyMuPDF.
    - Chunks text with overlap for better retrieval.
    - Embeds chunks with SentenceTransformers and stores in ChromaDB.
    - Re-uploading the same filename replaces the previous version.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    save_path = UPLOAD_DIR / file.filename
    try:
        with open(save_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        chunk_count = ingest_pdf(str(save_path), document_name=file.filename)

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    return IngestResponse(
        message="Document successfully ingested.",
        document_name=file.filename,
        total_chunks=chunk_count,
    )


# ── Chat ──────────────────────────────────────────────────────────────────────
@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(request: ChatRequest):
    """
    Ask a customer support question.

    - Retrieves the most relevant chunks from the knowledge base.
    - Passes them as context to Claude along with conversation history.
    - Returns a grounded answer and the source chunks used.

    **Multi-turn support:** Pass `conversation_history` from the previous
    response back in your next request to maintain context across turns.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        chunks = retrieve(request.question, top_k=request.top_k)
        answer = generate_answer(request.question, chunks, request.conversation_history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    # Build updated conversation history for next turn
    updated_history = list(request.conversation_history) + [
        ChatMessage(role="user", content=request.question),
        ChatMessage(role="assistant", content=answer),
    ]

    return ChatResponse(
        answer=answer,
        sources=chunks,
        conversation_history=updated_history,
    )


# ── List Documents ─────────────────────────────────────────────────────────────
@app.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
def get_documents():
    """
    List all documents currently in the knowledge base,
    along with the number of chunks each document contributed.
    """
    try:
        docs = list_documents()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return DocumentListResponse(
        documents=[DocumentInfo(**d) for d in docs],
        total_documents=len(docs),
    )


# ── Delete Document ────────────────────────────────────────────────────────────
@app.delete("/documents/{document_name}", response_model=DeleteResponse, tags=["Documents"])
def remove_document(document_name: str):
    """
    Remove a document and all its chunks from the knowledge base by filename.
    Also deletes the uploaded PDF from disk.
    """
    try:
        deleted = delete_document(document_name)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Clean up uploaded file
    pdf_path = UPLOAD_DIR / document_name
    if pdf_path.exists():
        pdf_path.unlink()

    return DeleteResponse(
        message="Document deleted successfully.",
        document_name=document_name,
        chunks_deleted=deleted,
    )
