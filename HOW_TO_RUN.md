# NarrativeIQ — What It Is, Why It Matters, and How to Run It

NarrativeIQ is a news-analysis app. You give it a company name, it reads hundreds of real news articles about that company, and it shows you: how positive or negative the coverage is, what the main stories are, which newspapers matter most, and a risk score. It also has a built-in AI assistant you can ask questions — and everything runs on this computer, nothing is sent to the internet except fetching the news itself.

---

## What is this project about?

**The one-line pitch:**

> "NarrativeIQ is an end-to-end NLP pipeline that ingests real news data, runs sentiment analysis, topic modelling, and influencer detection, then surfaces narrative risk through an interactive dashboard and a RAG-powered Q&A layer — so communications teams can ask 'What is threatening our client's merger?' and get sourced, evidence-backed answers."

In plain terms: companies live and die by their public story. Before a merger, a CEO change, or during a crisis, communications teams need to know — fast — what the press is saying, who is saying it, and how dangerous it is. NarrativeIQ automates that. It reads 250 real news articles in minutes, scores each one as positive/neutral/negative using an AI model trained on financial news (FinBERT), automatically discovers the main story themes (BERTopic), identifies the people and organisations driving coverage, ranks which publications have the most influence, and boils it all into one Narrative Risk Score out of 100. Then a built-in AI analyst (running locally, no cloud, no data leaving the machine) answers questions about the coverage with cited sources and dates.

**Demo company: Rolls-Royce Holdings plc (FTSE 100).** Chosen because it has rich news coverage and a clear narrative arc — CEO Tufan Erginbilgic's turnaround, defence contracts, the SMR nuclear programme, civil aviation recovery. Exactly the kind of company a communications consultancy would track before a major corporate event.

## How is it useful for this job? (FTI interview mapping)

The FTI job description lists three real client challenges the team has solved. Each maps directly onto a piece of NarrativeIQ:

| FTI client challenge (from the JD) | NarrativeIQ component that does it |
|---|---|
| "Establishing key influencers and narrative risks posing a threat to a global merger" | Influencer ranking table (volume × negative rate × source authority) + Narrative Risk Score |
| "Conducting media and social media due diligence before a major deal and CEO change" | GDELT news ingestion pipeline + sentiment timeline chart |
| "Auditing and optimizing brand presence across consumer-facing AI systems" | RAG Q&A layer — shows hands-on control of how an LLM represents a brand from evidence |

FTI's MD for Data, Analytics & AI joined specifically to build "AI-enabled advisory services" across stakeholder engagement and crisis management. This project **is** that: real external data, domain-appropriate model choices, a business metric a director can act on, and a client-ready interface.

**What each component proves in the interview:**

| Component | What it proves |
|---|---|
| GDELT ingestion + SQLite cache | Can source and process real external data, not toy datasets |
| FinBERT (not vanilla BERT) | Knows which model fits the domain — financial news language |
| BERTopic | Unsupervised NLP — surfaces themes without pre-defined categories |
| Influencer ranking | Understands the business problem, not just the ML |
| RAG layer (ChromaDB + local LLM via Ollama) | Production LLM experience — grounded, cited answers, fully private |
| Narrative Risk Score | Translates model output into a business metric — consultant thinking |
| Streamlit dashboard | Delivers client-facing output, not just notebooks |

**How to explain the Narrative Risk Score if asked:**

It is not just "percent negative" — that would miss context. It weights three things: (1) the proportion of high-confidence negative articles in the most recent 30 days, because a crisis six months ago is less urgent than last week's coverage; (2) coverage volume normalised against expected volume, because 5 negative articles out of 10 is very different from 5 out of 500; and (3) in the influencer module, source authority — negative coverage in the Financial Times carries triple the reputational weight of a niche blog. The output is a 0–100 number a communications director can track over time: actionable, not just descriptive.

**The 90-second interview walkthrough:**

"I built NarrativeIQ to demonstrate exactly the kind of capability FTI's Digital & Insights practice builds for clients. It pulls real news from GDELT — a free global news database — for any company and date range. The NLP pipeline has three stages: FinBERT classifies sentiment (chosen because it's pre-trained on financial news, so it handles corporate language far better than general models); spaCy's named-entity recognition maps which journalists, executives, and organisations drive coverage; and BERTopic discovers the narrative clusters unsupervised — for Rolls-Royce you see defence contracts, nuclear, and aviation themes emerge on their own. On top sits a RAG layer: articles are indexed into a ChromaDB vector store, and a locally-hosted LLM answers analyst questions with citations — so a communications team can ask 'what's driving negative coverage this week?' and get an evidence-backed answer naming sources and dates. Everything surfaces in an interactive dashboard: sentiment timeline, topic landscape, influencer rankings, and a composite Narrative Risk Score. It maps one-to-one onto the three client challenges in the job description, and any component can be extended for a specific client brief."

---

## 1. How to start the app (2 steps)

1. Open the folder **E:\narrativeiq**
2. Double-click the file called **Start NarrativeIQ**

That's it. Two things will happen:

- A **black window** opens with some text scrolling. **Leave it open — it IS the app.** Minimise it if it's in the way, but don't close it.
- After about **20–30 seconds**, your web browser opens a new tab showing the NarrativeIQ dashboard (a page with "NarrativeIQ" in the top-left corner).

If the browser tab does not open by itself: open Chrome or Edge yourself and type this in the address bar:

```
localhost:8501
```

## 2. How to stop the app

Close the black window. Done. (Closing just the browser tab does NOT stop the app — the black window is the actual program.)

---

## 3. Using the dashboard

### The left sidebar

| Control | What it does |
|---|---|
| **Company name** box | Which company to analyse. It starts with "Rolls-Royce". You can type any well-known company, e.g. "Tesco" or "BP". |
| **Days of coverage** slider | How far back in time to look for news (30–180 days). 90 is a good default. |
| **Run Analysis** button | Starts everything. Press this first. |

### Press "Run Analysis" and wait

You will see progress messages appear one after another:
*Fetching news → Running sentiment analysis → Extracting entities → Running topic model → Indexing for RAG.*

**This takes about 2–4 minutes.** The AI models are reading 250 news headlines — that's normal. Don't press the button again while it's working.

### What appears when it finishes

- **Top row (4 numbers):** how many articles were analysed, what % were negative, how many story "themes" were found, and the **Narrative Risk Score** out of 100 (green = calm, gold = watch, red = trouble).
- **Sentiment Timeline (chart):** daily news volume, coloured green (positive), grey (neutral), red (negative).
- **Narrative Clusters (chart):** the main story themes the AI found, biggest first.
- **Narrative Influencers (table):** which publications are shaping the story, ranked by volume, negativity, and how authoritative the outlet is (Reuters, BBC, FT count triple).
- **Key Entities:** the people and organisations mentioned most often.

### Asking the AI a question

Scroll down to **"Analyst Intelligence Q&A"**:

1. There is already a suggested question in the box. Keep it, or type your own — for example: *"Which publications are covering Rolls-Royce most positively?"*
2. Click **Get Intelligence Report**.
3. Wait **30–90 seconds**. A blue box appears with the answer, including the news source and date for every claim.

The AI only answers from the real articles it just read — it is not making things up, and it names its sources.

### Seeing the raw articles

At the very bottom, click **"View raw article data"** to see the full table of every article: date, headline, source, and sentiment.

---

## 4. Things that are normal (not errors)

| What you see | Why |
|---|---|
| Black window full of scrolling text | That's the engine running. Ignore it. |
| First "Run Analysis" takes a few minutes | AI models reading 250 headlines on this computer. |
| "Loaded 250 cached articles" | The app saved articles from last time so it's faster. To force fresh news, see section 6. |
| AI answer takes up to 90 seconds | The AI runs locally on this machine, not in the cloud. |

## 5. If something goes wrong

| Problem | Fix |
|---|---|
| Browser shows "can't connect" / "refused" | Wait 30 seconds and refresh the page. If still broken, close the black window and double-click **Start NarrativeIQ** again. |
| Red error saying "No articles found" | The news service was momentarily busy, or the company name is too obscure. Wait a minute and press **Run Analysis** again, or try a bigger company name. |
| AI Q&A shows a warning "Ollama not reachable" | The AI engine isn't running. Open the Start menu, search for **Ollama**, open it, then refresh the browser page. |
| Everything is frozen | Close the black window, double-click **Start NarrativeIQ** again. Nothing is lost. |

## 6. Getting fresh news instead of saved news

The app saves articles it already fetched (so demos are fast). To force it to download today's news:

1. Close the app (close the black window).
2. Open the folder **E:\narrativeiq\data\cache** and delete the file **articles.db**.
3. Start the app again and press **Run Analysis**.

## 7. What's under the hood (one-paragraph version, for the curious)

The app downloads news from GDELT, a free global news database. A financial-news AI model (FinBERT) rates each headline positive/neutral/negative. A second model groups headlines into themes. A third finds people and organisations in the text. All headlines are indexed into a small search engine, and when you ask a question, the most relevant articles are handed to a local AI model (Ollama, running entirely on this computer) which writes the answer with citations.

---

*Built by Noorulhuda Shaik | NarrativeIQ — Corporate Narrative Intelligence Platform*
