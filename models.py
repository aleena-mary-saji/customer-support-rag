from pydantic import BaseModel
from typing import Optional


class ChatMessage(BaseModel):
    role: str        # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    conversation_history: Optional[list[ChatMessage]] = []
    top_k: Optional[int] = 6


class SourceChunk(BaseModel):
    source: str
    page: int
    chunk_index: int
    relevance_score: float
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    conversation_history: list[ChatMessage]


class IngestResponse(BaseModel):
    message: str
    document_name: str
    total_chunks: int


class DocumentInfo(BaseModel):
    name: str
    chunk_count: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    total_documents: int


class DeleteResponse(BaseModel):
    message: str
    document_name: str
    chunks_deleted: int
