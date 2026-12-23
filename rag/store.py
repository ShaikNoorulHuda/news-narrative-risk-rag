"""ChromaDB in-memory vector store for article retrieval."""

import chromadb
import pandas as pd

from rag.embedder import embed_texts


def build_vector_store(df: pd.DataFrame, collection_name: str = "narrativeiq"):
    """Index article titles into a fresh in-memory ChromaDB collection."""
    client = chromadb.Client()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass  # collection did not exist yet

    collection = client.create_collection(collection_name)
    texts = df["title"].tolist()
    embeddings = embed_texts(texts)
    ids = [str(i) for i in range(len(texts))]
    metadatas = df[["source", "date", "sentiment", "url"]].astype(str).to_dict("records")

    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas,
    )
    return collection
