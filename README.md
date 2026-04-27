# Customer Support RAG API

A production-ready **Retrieval-Augmented Generation** API built with FastAPI, ChromaDB, and Claude. Upload your product manuals, FAQs, and policy documents as PDFs — then let customers ask questions in natural language and receive accurate, grounded answers.

---

## Project Structure

```
customer-support-rag/
├── main.py           # FastAPI app & all route definitions
├── ingestion.py      # PDF loading, chunking, ChromaDB storage
├── retrieval.py      # Semantic search against ChromaDB
├── generation.py     # Prompt construction + Claude API call
├── models.py         # Pydantic request/response schemas
├── config.py         # Settings (model, chunk size, paths, etc.)
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your Anthropic API key

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

### 3. Run the server

```bash
uvicorn main:app --reload --port 8000
```

The interactive docs will be available at: **http://localhost:8000/docs**

---

## API Endpoints

### `POST /ingest`
Upload a PDF to the knowledge base.

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@product_manual.pdf"
```

**Response:**
```json
{
  "message": "Document successfully ingested.",
  "document_name": "product_manual.pdf",
  "total_chunks": 87
}
```

---

### `POST /chat`
Ask a customer support question.

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How do I reset my password?",
    "conversation_history": []
  }'
```

**Response:**
```json
{
  "answer": "To reset your password, go to the login page and click 'Forgot Password'...",
  "sources": [
    {
      "source": "user_guide.pdf",
      "page": 12,
      "chunk_index": 2,
      "relevance_score": 0.91,
      "excerpt": "Password reset instructions..."
    }
  ],
  "conversation_history": [
    {"role": "user", "content": "How do I reset my password?"},
    {"role": "assistant", "content": "To reset your password..."}
  ]
}
```

**Multi-turn conversation:** Pass the `conversation_history` from the previous response back into the next request to maintain context.

---

### `GET /documents`
List all indexed documents.

```bash
curl http://localhost:8000/documents
```

**Response:**
```json
{
  "documents": [
    {"name": "product_manual.pdf", "chunk_count": 87},
    {"name": "faq.pdf", "chunk_count": 34}
  ],
  "total_documents": 2
}
```

---

### `DELETE /documents/{document_name}`
Remove a document from the knowledge base.

```bash
curl -X DELETE http://localhost:8000/documents/product_manual.pdf
```

---

## Configuration (`config.py`)

| Setting | Default | Description |
|---|---|---|
| `CLAUDE_MODEL` | `claude-sonnet-4-...` | Claude model for generation |
| `CHUNK_SIZE` | `600` | Characters per chunk |
| `CHUNK_OVERLAP` | `80` | Overlap between chunks |
| `TOP_K` | `6` | Chunks retrieved per query |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage path |

---

## How It Works

```
PDF Upload
   ↓
PyMuPDF extracts text (page by page)
   ↓
Text chunked with overlap (600 chars, 80 overlap)
   ↓
SentenceTransformer embeds each chunk → 384-dim vector
   ↓
Stored in ChromaDB (persisted to disk)

─────────────────────────────────────────

Customer Question
   ↓
Embedded with same SentenceTransformer model
   ↓
HNSW similarity search → Top 6 chunks
   ↓
Context + conversation history → Claude
   ↓
Grounded answer + source citations
```

---

## Tips for Best Results

- **Chunk size:** Increase to `800–1000` for dense technical manuals; decrease to `300–400` for short FAQ entries.
- **TOP_K:** Increase if answers feel incomplete; decrease if answers are unfocused.
- **Re-ingestion:** Re-uploading a PDF with the same filename automatically replaces it in the knowledge base.
- **Scanned PDFs:** PyMuPDF cannot extract text from image-only scans. Use an OCR tool like `pytesseract` or Adobe Acrobat to convert them first.
