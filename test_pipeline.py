"""Smoke test for the NarrativeIQ pipeline."""

from pipeline.ingest import load_or_fetch
from pipeline.sentiment import classify_sentiment
from pipeline.topics import run_topic_model


def main() -> None:
    """Run the pipeline end-to-end on a small sample."""
    df = load_or_fetch("Rolls-Royce", days_back=30)
    print(f"Articles fetched: {len(df)}")

    df = classify_sentiment(df)
    print("Sentiment distribution:")
    print(df["sentiment"].value_counts().to_string())

    df, topic_model, topic_labels = run_topic_model(df)
    print("Top 5 topics:")
    print(topic_labels.head(5)[["Topic", "Count", "Name"]].to_string(index=False))

    print("Pipeline smoke test PASSED")


if __name__ == "__main__":
    main()
