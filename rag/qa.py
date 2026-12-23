"""RAG Q&A over indexed articles using a local Ollama model."""

import os

import requests
from dotenv import load_dotenv

from rag.embedder import embed_texts

load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

SYSTEM_PROMPT = (
    "You are a corporate reputation analyst at a strategic communications consulting firm.\n"
    "You analyse media coverage to provide evidence-based intelligence for clients facing "
    "M&A deals, CEO changes, and reputational risk.\n"
    "Answer questions using ONLY the provided news excerpts as evidence.\n"
    "Always cite the source domain and date for each claim you make.\n"
    "Be concise, specific, and actionable — your output is used directly in client briefings."
)


def ask_narrativeiq(question: str, collection, top_k: int = 8) -> str:
    """Answer an analyst question grounded in retrieved article evidence."""
    query_emb = embed_texts([question])[0]
    results = collection.query(
        query_embeddings=[query_emb], n_results=min(top_k, collection.count())
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    context = "\n".join(
        f"[{meta['source']} | {meta['date'][:10]} | {meta['sentiment'].upper()}] {doc}"
        for doc, meta in zip(documents, metadatas)
    )

    resp = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "stream": False,
            "options": {"num_predict": 600},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Media coverage context:\n{context}\n\n"
                        f"Analyst question: {question}"
                    ),
                },
            ],
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]
