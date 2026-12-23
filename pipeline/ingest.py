"""Article ingestion from the GDELT API v2 with SQLite caching."""

import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
HEADERS = {"User-Agent": "NarrativeIQ/1.0 (media monitoring research)"}
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "data", "cache")
DB_PATH = os.path.join(CACHE_DIR, "articles.db")
CACHE_TTL_HOURS = 12


def _utcnow() -> datetime:
    """Naive UTC now, matching the naive UTC timestamps GDELT returns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def fetch_articles(company: str, days_back: int = 90) -> pd.DataFrame:
    """Pull recent English-language news articles about a company from GDELT."""
    end = _utcnow()
    start = end - timedelta(days=days_back)
    params = {
        "query": f'"{company}" sourcelang:english',
        "mode": "artlist",
        "maxrecords": 250,
        "format": "json",
        "sort": "DateDesc",
        "startdatetime": start.strftime("%Y%m%d%H%M%S"),
        "enddatetime": end.strftime("%Y%m%d%H%M%S"),
    }
    payload = None
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            resp = requests.get(GDELT_URL, params=params, headers=HEADERS, timeout=30)
            if resp.status_code == 429:
                # GDELT rate limit — back off and retry
                time.sleep(5 * (attempt + 1))
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            time.sleep(5 * (attempt + 1))

    if payload is None:
        raise ValueError(
            f"Could not reach the GDELT news service for {company} "
            "(network error or rate limit)."
        ) from last_exc

    articles = payload.get("articles", [])
    if not articles:
        raise ValueError(
            f"No articles found for {company} in this date range. "
            "Try a different company name or increase days_back."
        )

    df = pd.DataFrame(
        {
            "title": [a.get("title") for a in articles],
            "url": [a.get("url") for a in articles],
            "source": [a.get("domain") for a in articles],
            "date": pd.to_datetime(
                [a.get("seendate") for a in articles],
                format="%Y%m%dT%H%M%SZ",
                errors="coerce",
            ),
            "language": [a.get("language") for a in articles],
        }
    )
    df = (
        df.dropna(subset=["title", "date"])
        .drop_duplicates(subset=["url"])
        .reset_index(drop=True)
    )
    return df


def _read_cached(conn: sqlite3.Connection, company: str, since: datetime) -> pd.DataFrame:
    return pd.read_sql(
        "SELECT title, url, source, date, language, company FROM articles "
        "WHERE company = ? AND date >= ? ORDER BY date DESC",
        conn,
        params=(company, since.strftime("%Y-%m-%d %H:%M:%S")),
        parse_dates=["date"],
    )


def load_or_fetch(
    company: str, days_back: int = 90, force_refresh: bool = False
) -> pd.DataFrame:
    """Return articles for a company, from cache when it is fresh and covers the window.

    The cache is reused only when it is younger than CACHE_TTL_HOURS and was
    fetched with a window at least as long as `days_back`; otherwise GDELT is
    queried again. If GDELT is unreachable, the last cached copy is returned
    with ``df.attrs["stale"] = True`` so the dashboard can say so.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS articles (title TEXT, url TEXT, source TEXT, "
            "date TIMESTAMP, language TEXT, company TEXT)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS fetches "
            "(company TEXT PRIMARY KEY, fetched_at TEXT, days_back INTEGER)"
        )
        row = conn.execute(
            "SELECT fetched_at, days_back FROM fetches WHERE company = ?", (company,)
        ).fetchone()

        if row and not force_refresh:
            fetched_at = datetime.fromisoformat(row[0])
            fresh = _utcnow() - fetched_at < timedelta(hours=CACHE_TTL_HOURS)
            if fresh and row[1] >= days_back:
                cached = _read_cached(conn, company, fetched_at - timedelta(days=days_back))
                if len(cached) > 0:
                    print(f"Loaded {len(cached)} cached articles for {company}")
                    return cached

        try:
            df = fetch_articles(company, days_back)
        except ValueError:
            stale = _read_cached(conn, company, datetime(1970, 1, 1))
            if stale.empty:
                raise
            print(f"GDELT unavailable; using {len(stale)} older cached articles for {company}")
            stale.attrs["stale"] = True
            return stale

        df["company"] = company
        conn.execute("DELETE FROM articles WHERE company = ?", (company,))
        df.to_sql("articles", conn, if_exists="append", index=False)
        conn.execute(
            "INSERT OR REPLACE INTO fetches (company, fetched_at, days_back) VALUES (?, ?, ?)",
            (company, _utcnow().isoformat(), days_back),
        )
        conn.commit()
        print(f"Fetched {len(df)} articles for {company} from GDELT")
        return df
    finally:
        conn.close()
