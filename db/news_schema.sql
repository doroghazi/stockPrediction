-- Schema for news ingestion storage
CREATE TABLE IF NOT EXISTS raw_news_articles (
    article_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    feed TEXT,
    company TEXT NOT NULL,
    published_at TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    title TEXT,
    summary TEXT,
    raw_text TEXT,
    language TEXT,
    url TEXT,
    providers TEXT[] DEFAULT '{}',
    metadata JSONB DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS sentiment_runs (
    run_id UUID PRIMARY KEY,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    pipeline_version TEXT NOT NULL,
    run_type TEXT NOT NULL,
    run_date TIMESTAMPTZ NOT NULL,
    article_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS sentiment_scores (
    article_id TEXT NOT NULL REFERENCES raw_news_articles(article_id) ON DELETE CASCADE,
    run_id UUID NOT NULL REFERENCES sentiment_runs(run_id) ON DELETE CASCADE,
    sentiment_score DOUBLE PRECISION NOT NULL,
    label TEXT,
    confidence DOUBLE PRECISION,
    processed_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (article_id, run_id)
);

CREATE INDEX IF NOT EXISTS idx_raw_news_company_date ON raw_news_articles (company, published_at);
CREATE INDEX IF NOT EXISTS idx_sentiment_scores_run ON sentiment_scores (run_id);
