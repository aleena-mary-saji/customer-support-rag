from groq import Groq
from models import SourceChunk, ChatMessage
from config import GROQ_API_KEY, GROQ_MODEL

client = Groq(api_key=GROQ_API_KEY)

SYSTEM_PROMPT = """You are a helpful and professional customer support assistant.
Answer ONLY from the provided context. If the answer isn't in the context, say:
'I'm sorry, I don't have enough information about that in our documentation.
Please contact our support team directly for further assistance.'
Be concise, friendly, and professional."""


def build_context(chunks):
    if not chunks:
        return "No relevant documentation found."
    sections = []
    for i, chunk in enumerate(chunks, start=1):
        sections.append(
            f"[{i}] Source: {chunk.source} | Page: {chunk.page} | "
            f"Relevance: {chunk.relevance_score:.0%}\n{chunk.excerpt}"
        )
    return "\n\n---\n\n".join(sections)


def generate_answer(question, chunks, history):
    context = build_context(chunks)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for msg in history:
        messages.append({"role": msg.role, "content": msg.content})

    messages.append({
        "role": "user",
        "content": f"CONTEXT:\n{context}\n\nCUSTOMER QUESTION:\n{question}"
    })

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        max_tokens=1024,
    )
    return response.choices[0].message.content