"""Sentence-transformer embeddings shared by the RAG layer."""

from sentence_transformers import SentenceTransformer

EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts into dense vectors."""
    return EMBEDDER.encode(texts).tolist()
