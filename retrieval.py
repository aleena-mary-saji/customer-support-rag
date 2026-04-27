from ingestion import get_collection
from models import SourceChunk


def retrieve(query: str, top_k: int = 6) -> list[SourceChunk]:
    """
    Embeds the query and fetches the top-K most relevant chunks from ChromaDB.
    Returns a list of SourceChunk objects with text, metadata, and scores.
    """
    collection = get_collection()

    total = collection.count()
    if total == 0:
        return []

    # ChromaDB can't return more results than exist
    n = min(top_k, total)

    results = collection.query(
        query_texts=[query],
        n_results=n,
        include=["documents", "metadatas", "distances"],
    )

    chunks: list[SourceChunk] = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        score = round(1 - dist, 4)  # cosine distance → similarity score
        chunks.append(
            SourceChunk(
                source=meta.get("source", "unknown"),
                page=meta.get("page", 0),
                chunk_index=meta.get("chunk_index", 0),
                relevance_score=score,
                excerpt=doc[:300] + ("..." if len(doc) > 300 else ""),
            )
        )

    # Sort highest relevance first
    chunks.sort(key=lambda c: c.relevance_score, reverse=True)
    return chunks
