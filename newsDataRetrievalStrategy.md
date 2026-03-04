# News Data Retrieval Strategy (Option #2)

## Objectives
- Backfill and maintain a comprehensive news corpus for the current 50-ticker universe from 2010 to present.
- Capture raw article text + metadata once, then run/refresh sentiment analysis pipelines independently.
- Respect third-party API rate limits while ensuring complete historical coverage.

## Source Mix & Coverage Plan
| Provider | Coverage | API Endpoint(s) | Limits (per docs as of 2025) | Usage Plan |
| --- | --- | --- | --- | --- |
| **EventRegistry** | Global news since 2010 | `https://eventregistry.org/api/v1/article/getArticles` + `.../article/getArticle` | 10k article matches/day on Growth plan; 1k detail calls/hour | Primary backfill. Query by company aliases + ticker; fetch in quarterly slices. |
| **NewsAPI.org (Business Tier)** | Major publishers since 2014 | `https://newsapi.org/v2/everything` | 5k requests/day, 100 articles/request | Supplemental coverage + gap fill for 2014–present. |
| **Financial Modeling Prep News** | U.S. equities since 2010 | `https://financialmodelingprep.com/api/v3/stock_news` | 10k calls/day on Pro plan | Lightweight redundant feed to capture smaller outlets. |
| **RSS Monitoring (Existing)** | Latest headlines | CNBC, MarketWatch, Investing.com | No documented limits, near-real-time only | Continue hourly polling for intraday freshness; output to same raw store. |

## API Query Design
1. **Ticker/alias dictionaries**: Build a YAML/JSON map per ticker with company name, common aliases, product names, and stock symbols (e.g., `"Apple Inc"`, `"AAPL"`, `"iPhone"`).
2. **Time slicing**: For backfill, iterate each ticker through quarterly windows from 2010-01-01 → current quarter, respecting rate limits per provider. Example loop:
   - EventRegistry: 50 tickers × 4 quarters/year ≈ 200 queries/year. With 10k matches/day, one year completes in <1 day.
   - NewsAPI: use broad multi-company queries per window (e.g., 5 tickers/group) to stay within 5k req/day.
3. **Retry + dedupe**: For each response, store `article_id` + `source + url` hash; retry transient 5xx up to 3 times with exponential backoff.

## Raw Data Storage Schema
Store everything in Delta Lake / Parquet (or Postgres if preferred). Base table `raw_news_articles`:
| Column | Type | Notes |
| --- | --- | --- |
| `article_id` | STRING (PK) | Provider’s ID or SHA256(url+published_at). |
| `source` | STRING | e.g., `eventregistry`, `newsapi`, `rss_cnbc`. |
| `feed` | STRING | Specific publication/outlet when available. |
| `company` | STRING | Canonical ticker (e.g., `AAPL`); multi-hit articles get multiple rows via explode. |
| `published_at` | TIMESTAMP | UTC. |
| `ingested_at` | TIMESTAMP | When we fetched it. |
| `title` | STRING | Raw headline. |
| `summary` | STRING | Description/lede when provided. |
| `raw_text` | STRING | Full article body if API includes it; otherwise reconstructed via fallback scraping. |
| `language` | STRING | ISO code. |
| `url` | STRING | Canonical URL. |
| `providers` | ARRAY<STRING> | List of APIs that supplied same article for dedupe auditing. |
| `metadata` | JSON | Provider-specific fields (authors, categories, tickers). |

### Sentiment & Pipeline Tables
1. **`sentiment_runs`**: Tracks each scoring pass.
   | Column | Type | Notes |
   | --- | --- | --- |
   | `run_id` | UUID | Primary key. |
   | `model_name` | STRING | e.g., `vader`, `finbert`, `custom-lm`. |
   | `model_version` | STRING | Git SHA or semver. |
   | `pipeline_version` | STRING | Hash of preprocessing/tokenization code. |
   | `run_type` | STRING | `backfill`, `daily`, etc. |
   | `run_date` | TIMESTAMP | When scoring executed. |
   | `article_count` | INT | # of articles processed. |

2. **`sentiment_scores`**: One row per article per run.
   | Column | Type | Notes |
   | --- | --- | --- |
   | `article_id` | STRING | FK → `raw_news_articles.article_id`. |
   | `run_id` | UUID | FK → `sentiment_runs.run_id`. |
   | `sentiment_score` | FLOAT | Primary score (e.g., compound). |
   | `label` | STRING | Optional categorical sentiment. |
   | `confidence` | FLOAT | Model confidence/probability. |
   | `processed_at` | TIMESTAMP | Usually same as run_date. |

3. **`article_enrichment`** (optional): store embeddings, topic clusters, etc., keyed by article_id + version.

## Corpus Completeness Strategy
- **Initial Backfill**: Spin up an Airflow DAG `news_backfill` parameterized by ticker and quarter.
  1. Pull EventRegistry for that window, store results.
  2. Pull NewsAPI with same query for redundancy.
  3. Pull FMP news for the ticker (dates filtered). 
  4. Merge + deduplicate before writing to `raw_news_articles`.
- **Gap Detection**: Nightly job checks for missing quarters (no data) or unexpectedly low article counts vs. baseline; rerun backfill for affected slices.
- **Daily Ops**: Separate DAG polls RSS + APIs for the latest day, writes to store, then triggers sentiment scoring job referencing latest `run_id`.
- **Monitoring**: Track per-provider success rate, average latency, and ingestion counts in a dashboard. Alert if counts drop >30% vs. trailing average.

## Rate-Limit Handling & Timeline
- EventRegistry (10k matches/day) → With ~1,000 quarters total (50 tickers × 15 years × 4), and ~500 matches per quarter average, expect ~500k articles. At 10k/day you finish in ~50 days; parallelize by multi-account or upgraded quota to shorten to ~1 week.
- NewsAPI (5k req/day) → Use batched multi-company queries (5 tickers per request) to reduce calls to ~200/day; complete 2014–present in ~2 weeks. Paid Enterprise tier raises caps if needed.
- Financial Modeling Prep → 10k/day more than enough; run as supportive feed for recent years, not the main backfill.
- For completeness, schedule overlapping providers so any API outage doesn’t block progress; maintain local cache of last successful cursor to resume after rate-limit resets.

## Next Steps
1. Implement `raw_news_articles` storage + ingestion adapters for EventRegistry, NewsAPI, FMP (reuse existing RSS module as adapter #4).
2. Create Airflow DAG templates for `backfill_quarter` and `daily_ingest` with per-provider operators.
3. Build ETL unit tests to ensure schema conformity and dedupe logic.
4. Once raw store is populated, wire the sentiment scoring DAG to write into `sentiment_runs` + `sentiment_scores`, and update the modeling pipeline to read from there.

## Project Hierarchy & Code Placement
- **Python package layout:** add `src/news_ingestion/` containing provider adapters (`eventregistry.py`, `newsapi.py`, `fmp.py`, `rss_adapter.py`), a shared `storage.py` for DB/backup I/O, and `schemas.py` for the table definitions and validation.
- **Pipelines:** place orchestration entrypoints under `scripts/news_ingest_backfill.py` and `scripts/news_ingest_daily.py` (CLI-friendly, scheduler-friendly). Future DAG definitions can import these.
- **Database assets:** keep migrations/DDL under `db/migrations/news/` (SQL files) plus a `db/news_schema.sql` snapshot.
- **Backups:** write raw article snapshots to `data/news_backups/` (Parquet/Delta) alongside Postgres writes.

## Planned Decommissioning / Obsolete Code
- Once the new ingestion runs end-to-end, retire the in-memory-only RSS handling inside [src/stock_predictor/news.py](src/stock_predictor/news.py) and replace it with a thin reader that pulls from the `raw_news_articles` store instead of live RSS.
- Deprecate any ad-hoc news sentiment computed during model feature-building; the model will read precomputed sentiment from `sentiment_scores` joined to `raw_news_articles`.
