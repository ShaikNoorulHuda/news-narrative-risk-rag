"""BERTopic topic modelling over article titles."""

import pandas as pd
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer


def run_topic_model(df: pd.DataFrame, min_topic_size: int = 5):
    """Fit BERTopic on article titles; return (df_with_topics, model, topic_labels)."""
    if len(df) < 10:
        raise ValueError("BERTopic requires at least 10 documents to fit topics.")

    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    topic_model = BERTopic(
        embedding_model=embedding_model,
        min_topic_size=min_topic_size,
        verbose=False,
    )
    topics, probs = topic_model.fit_transform(df["title"].tolist())

    out = df.copy()
    out["topic"] = topics
    out["topic_prob"] = probs

    topic_labels = topic_model.get_topic_info()
    return out, topic_model, topic_labels


def get_topics_over_time(df: pd.DataFrame, topic_model) -> pd.DataFrame:
    """Compute topic prevalence over time in 12 bins."""
    docs = df["title"].tolist()
    timestamps = df["date"].tolist()
    return topic_model.topics_over_time(docs, timestamps, nr_bins=12)
