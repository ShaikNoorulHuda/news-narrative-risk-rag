"""NarrativeIQ Streamlit dashboard."""

import os
import sys

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Heavy ML modules (transformers, bertopic, chromadb) are imported lazily inside
# the analysis steps so the page appears immediately on startup.

load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

st.set_page_config(
    page_title="NarrativeIQ | Narrative Intelligence Platform",
    layout="wide",
    page_icon="📡",
)

st.markdown(
    """
    <style>
    .risk-high { color: #B5321A; font-size: 2.5rem; font-weight: 800; }
    .risk-med  { color: #C9A84C; font-size: 2.5rem; font-weight: 800; }
    .risk-low  { color: #1A6B3A; font-size: 2.5rem; font-weight: 800; }
    </style>
    """,
    unsafe_allow_html=True,
)


def ollama_available() -> bool:
    """Check whether the local Ollama server is reachable."""
    try:
        requests.get(f"{OLLAMA_HOST}/api/tags", timeout=3)
        return True
    except requests.RequestException:
        return False


with st.sidebar:
    st.title("NarrativeIQ")
    st.caption("Corporate Narrative Intelligence")
    company = st.text_input("Company name", value="Rolls-Royce")
    days_back = st.slider("Days of coverage", min_value=30, max_value=180, value=90)
    force_refresh = st.checkbox(
        "Force refresh from GDELT",
        help="Cached results are reused for 12 hours; tick this to fetch fresh news now.",
    )
    run_btn = st.button("Run Analysis", type="primary")
    st.divider()
    st.caption("Built by Noorulhuda Shaik | NLP + Data Science")

if run_btn:
    try:
        with st.spinner("Fetching news from GDELT..."):
            from pipeline.ingest import load_or_fetch

            df = load_or_fetch(company, days_back, force_refresh=force_refresh)
    except ValueError as exc:
        st.error(
            f"{exc}\n\nIf this keeps happening, the news service may be busy — "
            "wait a minute and press Run Analysis again."
        )
        st.stop()

    if df.attrs.get("stale"):
        st.warning(
            "GDELT could not be reached, so this analysis uses older cached coverage "
            f"({df['date'].min():%d %b %Y} – {df['date'].max():%d %b %Y})."
        )
    if len(df) < 10:
        st.error(
            f"Only {len(df)} articles found for {company} — at least 10 are needed "
            "to build topic clusters. Try a longer window or a broader company name."
        )
        st.stop()

    with st.spinner("Running sentiment analysis..."):
        from pipeline.sentiment import classify_sentiment, compute_risk_score

        df = classify_sentiment(df)
        risk_score = compute_risk_score(df)

    with st.spinner("Extracting entities and influencers..."):
        from pipeline.entities import extract_entities
        from pipeline.risk_score import rank_influencer_sources

        entities = extract_entities(df)
        influencers_df = rank_influencer_sources(df)

    with st.spinner("Running topic model..."):
        from pipeline.topics import run_topic_model

        df, topic_model, topic_labels = run_topic_model(df)

    with st.spinner("Indexing for RAG..."):
        from rag.store import build_vector_store

        collection = build_vector_store(df)

    st.session_state["results"] = {
        "df": df,
        "risk_score": risk_score,
        "entities": entities,
        "influencers_df": influencers_df,
        "topic_labels": topic_labels,
        "collection": collection,
        "company": company,
    }

if "results" in st.session_state:
    res = st.session_state["results"]
    df = res["df"]
    risk_score = res["risk_score"]
    entities = res["entities"]
    influencers_df = res["influencers_df"]
    topic_labels = res["topic_labels"]
    collection = res["collection"]
    company = res["company"]

    # SECTION 1 — KPI row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Articles analysed", len(df))
    col2.metric(
        "Negative coverage",
        f"{round(100 * (df.sentiment == 'negative').mean(), 1)}%",
    )
    col3.metric(
        "Topics found",
        topic_labels[topic_labels.Topic != -1].Topic.nunique(),
    )
    with col4:
        st.markdown("**Narrative Risk Score**")
        if risk_score > 60:
            css_class = "risk-high"
        elif risk_score > 30:
            css_class = "risk-med"
        else:
            css_class = "risk-low"
        st.markdown(
            f'<span class="{css_class}">{risk_score}</span> / 100',
            unsafe_allow_html=True,
        )

    # SECTION 2 — timeline + topics
    st.divider()
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Sentiment Timeline")
        timeline = (
            df.assign(day=pd.to_datetime(df["date"]).dt.date)
            .groupby(["day", "sentiment"])
            .size()
            .reset_index(name="count")
        )
        fig = px.area(
            timeline,
            x="day",
            y="count",
            color="sentiment",
            color_discrete_map={
                "positive": "#1A6B3A",
                "neutral": "#888888",
                "negative": "#B5321A",
            },
            title="Daily coverage volume by sentiment",
        )
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Narrative Clusters (BERTopic)")
        top_topics = (
            topic_labels[topic_labels.Topic != -1]
            .nlargest(8, "Count")
            .sort_values("Count")
        )
        fig = px.bar(
            top_topics,
            x="Count",
            y="Name",
            orientation="h",
            color="Count",
            color_continuous_scale="Blues",
            title="Topic clusters by article volume",
        )
        st.plotly_chart(fig, width="stretch")

    # SECTION 3 — influencers + entities
    st.divider()
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Narrative Influencers")
        st.caption("Ranked by: volume × negative rate × source authority")
        st.dataframe(
            influencers_df.rename(
                columns={
                    "source": "Publication",
                    "article_count": "Articles",
                    "negative_rate": "Neg. Rate",
                    "authority_weight": "Authority",
                    "influence_score": "Score",
                }
            )[["Publication", "Articles", "Neg. Rate", "Authority", "Score"]],
            width="stretch",
            hide_index=True,
        )

    with right:
        st.subheader("Key Entities Detected")
        st.caption("People mentioned")
        st.write(", ".join(name for name, _ in entities["top_persons"][:8]) or "None detected")
        st.caption("Organisations mentioned")
        st.write(", ".join(name for name, _ in entities["top_orgs"][:8]) or "None detected")

    # SECTION 4 — RAG Q&A
    st.divider()
    st.subheader("🤖 Analyst Intelligence Q&A")
    st.caption(
        "RAG-powered: answers are grounded in real article evidence with source citations"
    )
    if not ollama_available():
        st.warning(
            f"Ollama not reachable at {OLLAMA_HOST}. Start Ollama to enable RAG Q&A."
        )
    else:
        st.caption(f"Local model: {OLLAMA_MODEL}")
        default_q = (
            f"What are the top narrative risks facing {company} "
            "based on recent media coverage?"
        )
        question = st.text_input("Ask an intelligence question", value=default_q)
        if st.button("Get Intelligence Report", type="primary"):
            with st.spinner("Retrieving relevant articles and generating analysis..."):
                from rag.qa import ask_narrativeiq

                try:
                    answer = ask_narrativeiq(question, collection)
                except requests.RequestException as exc:
                    answer = None
                    st.error(
                        f"The local model could not answer ({exc}). Check that "
                        f"`{OLLAMA_MODEL}` is pulled: `ollama pull {OLLAMA_MODEL}`."
                    )
            if answer:
                st.markdown("**Intelligence Output:**")
                st.info(answer)

    # SECTION 5 — raw data
    st.divider()
    with st.expander("View raw article data"):
        st.dataframe(
            df[["date", "title", "source", "sentiment", "sentiment_score", "topic"]],
            width="stretch",
        )
