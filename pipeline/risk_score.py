"""Influencer source ranking weighted by volume, negativity, and authority."""

import pandas as pd

HIGH_AUTHORITY = {
    "reuters.com": 3,
    "bbc.co.uk": 3,
    "ft.com": 3,
    "bloomberg.com": 3,
    "wsj.com": 3,
    "economist.com": 3,
    "theguardian.com": 2,
    "telegraph.co.uk": 2,
    "thetimes.co.uk": 2,
    "cnbc.com": 2,
    "independent.co.uk": 2,
}


def rank_influencer_sources(df: pd.DataFrame) -> pd.DataFrame:
    """Rank publications by influence: volume x negative rate x source authority."""
    grouped = (
        df.groupby("source")
        .agg(article_count=("title", "count"), negative_count=("is_risk", "sum"))
        .reset_index()
    )
    grouped["negative_rate"] = (
        grouped["negative_count"] / grouped["article_count"]
    ).round(2)
    grouped["authority_weight"] = grouped["source"].map(
        lambda s: HIGH_AUTHORITY.get(s, 1)
    )
    grouped["influence_score"] = (
        grouped["article_count"]
        * grouped["negative_rate"]
        * grouped["authority_weight"]
    ).round(2)
    return (
        grouped.sort_values("influence_score", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )
