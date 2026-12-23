"""FinBERT sentiment classification and Narrative Risk Score."""

import pandas as pd
from transformers import pipeline

MODEL_NAME = "ProsusAI/finbert"
_pipe = None


def get_pipeline():
    """Return the FinBERT text-classification pipeline (loaded once)."""
    global _pipe
    if _pipe is None:
        print("Loading FinBERT model (first run may take a minute)...")
        _pipe = pipeline(
            "text-classification",
            model=MODEL_NAME,
            truncation=True,
            max_length=512,
        )
    return _pipe


def classify_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Classify article titles with FinBERT and flag high-confidence risk items."""
    pipe = get_pipeline()
    titles = df["title"].tolist()

    results = []
    for i in range(0, len(titles), 16):
        results.extend(pipe(titles[i : i + 16]))

    out = df.copy()
    out["sentiment"] = [r["label"].lower() for r in results]
    out["sentiment_score"] = [float(r["score"]) for r in results]
    out["is_risk"] = (out["sentiment"] == "negative") & (out["sentiment_score"] > 0.75)
    return out


def compute_risk_score(df: pd.DataFrame) -> float:
    """Compute the 0-100 Narrative Risk Score over the last 30 days of coverage."""
    if df.empty:
        return 0.0
    ref = df["date"].max()
    recent = df[df["date"] >= ref - pd.Timedelta(days=30)]
    if recent.empty:
        return 0.0
    negative_rate = recent["is_risk"].sum() / len(recent)
    volume_weight = min(len(recent) / 50, 1.0)
    return round(negative_rate * volume_weight * 100, 1)
