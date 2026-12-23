# NarrativeIQ — Corporate Narrative Intelligence Platform

NarrativeIQ monitors real-world media coverage of a company, quantifies narrative risk with an NLP pipeline, and lets analysts interrogate the coverage through a RAG-powered Q&A assistant running entirely on a local LLM. It turns 250+ raw news articles into a single risk score, topic clusters, influencer rankings, and evidence-cited intelligence briefings in under two minutes.

## Architecture

```
┌──────────────┐   ┌────────────────────┐   ┌──────────────────────┐   ┌───────────────┐   ┌────────────────┐
│    INGEST    │   │    NLP PIPELINE    │   │     INTELLIGENCE     │   │    RAG Q&A    │   │   DASHBOARD    │
│              │──▶│                    │──▶│      EXTRACTION      │──▶│               │──▶│                │
│ GDELT API v2 │   │ FinBERT sentiment  │   │ Narrative Risk Score │   │ ChromaDB      │   │ Streamlit      │
│ SQLite cache │   │ BERTopic clusters  │   │ Influencer ranking   │   │ MiniLM embeds │   │ Plotly charts  │
│              │   │ spaCy NER          │   │ Entity intelligence  │   │ Ollama (local)│   │ Live Q&A       │
└──────────────┘   └────────────────────┘   └──────────────────────┘   └───────────────┘   └────────────────┘
```

## Tech Stack

| Component | Technology | Justification |
|---|---|---|
| News ingestion | GDELT API v2 | Free, no auth, global English-language news coverage |
| Caching | SQLite | Zero-config local persistence, instant re-runs |
| Sentiment | FinBERT (ProsusAI) | Financial-domain fine-tuning beats vanilla BERT on business news |
| Topic modelling | BERTopic + MiniLM | Coherent, interpretable clusters without picking K upfront |
| NER | spaCy en_core_web_sm | Fast, reliable PERSON/ORG extraction on headlines |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Strong quality/speed trade-off for semantic retrieval |
| Vector store | ChromaDB (in-memory) | Simple metadata-rich retrieval, resets per demo run |
| LLM | Ollama (local, default `qwen2.5:7b`) | Fully local inference — no API keys, no data leaves the machine |
| UI | Streamlit + Plotly | Rapid interactive analytics with production-quality charts |

## Quick Start

```bash
git clone <repo-url> && cd narrativeiq
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Local LLM (for RAG Q&A)
ollama pull qwen2.5:7b

cp .env.example .env   # optional: change OLLAMA_MODEL / OLLAMA_HOST
python run.py
```

## How It Works

**Ingest** — `pipeline/ingest.py` pulls up to 250 recent English-language articles about the target company from the GDELT DOC 2.0 API and caches them in SQLite, so repeat analyses are instant and offline-friendly.

**NLP Pipeline** — `pipeline/sentiment.py` classifies every headline with FinBERT (positive/neutral/negative with confidence), flagging high-confidence negative items as risk signals. `pipeline/topics.py` embeds headlines with MiniLM and clusters them with BERTopic into named narrative themes. `pipeline/entities.py` runs spaCy NER to surface the people and organisations driving the story.

**Intelligence Extraction** — `pipeline/sentiment.py` computes the Narrative Risk Score (0–100): the high-confidence negative rate over the last 30 days, weighted by coverage volume. `pipeline/risk_score.py` ranks publications by influence — volume × negative rate × editorial authority (Reuters/FT/BBC weighted 3×) — identifying which outlets shape the narrative.

**RAG Q&A** — `rag/` indexes every headline (with source, date, and sentiment metadata) into ChromaDB. Analyst questions are embedded, the most relevant articles retrieved, and a local Ollama model answers strictly from that evidence with source-and-date citations — no hallucinated claims, no data sent to external APIs.

**Dashboard** — `dashboard/app.py` presents the full picture: KPI row with risk score, sentiment timeline, topic clusters, influencer rankings, key entities, live Q&A, and raw data drill-down.

## Example Use Cases

1. **M&A communications support** — during a live deal, track how negative framing of the transaction spreads across high-authority outlets, and query "which outlets are driving skepticism about the merger?" for a briefing-ready, cited answer.
2. **Leadership transition monitoring** — after a CEO change, the sentiment timeline and entity extraction show whether coverage centres the incoming or outgoing executive, and how the succession narrative is trending.
3. **Reputational crisis response** — the Narrative Risk Score gives an early-warning metric; the influencer ranking tells the response team exactly which publications to prioritise for engagement, backed by article-level evidence.

## Author

**Noorulhuda Shaik** | MSc Data Science, University of Aberdeen
shaik.noorulhuda09@gmail.com | [github.com/ShaikNoorulHuda](https://github.com/ShaikNoorulHuda)
