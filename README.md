# Stock Predictor CLI

A Python CLI that fetches historical price data for high-impact technology stocks, fuses it with Reddit sentiment, and trains either a scikit-learn random forest baseline, GPU-accelerated PyTorch neural nets (MLP/LSTM), or a blended ensemble that stacks them together to forecast short-term returns.

## Features
- 50 curated tickers across megacap to emerging tech (see `stock_predictor/config.py`).
- Reddit sentiment ingestion via Pushshift across both fundamental and momentum subreddits.
- Headline- and macro-aware features: RSS feeds supply per-ticker news sentiment while yfinance-derived VIX/S&P/10Y data capture regime shifts.
- Basic feature engineering (returns, moving averages, volatility, sentiment trends).
- Chronological per-ticker train/test split to eliminate look-ahead leakage.
- Optional walk-forward backtesting to observe performance drift over time.
- Sklearn random forest baseline plus optional PyTorch neural nets (feed-forward MLP and sequential LSTM) for GPU-accelerated experiments, now with an ensemble option that averages whichever learners successfully train.
- Richer evaluation outputs including per-ticker metrics and optional prediction CSV exports.
- Prediction exports include per-ticker centered/z-score columns plus adaptive EMA variants (`y_pred_centered`, `y_pred_zscore`, `y_pred_centered_ema`, `y_pred_zscore_ema`) for downstream signal tuning.
- `scripts/run_model_suite.py` lets you run RF/MLP/LSTM/ensemble back-to-back on a shared dataset, apply signals uniformly, and capture a consolidated JSON summary.
- `scripts/backtest_strategies.py` replays three rule-based strategies (dip-buy, signal scalps, weekly rotation) on fresh market data for apples-to-apples comparisons, enforcing a single capital stack (default $1K via `--starting-capital`) and deducting execution costs (set with `--execution-bps`).

## Requirements
- Python 3.10+
- Dependencies managed via `pyproject.toml` (install with `pip install -e .`).
- Network access for yfinance and Pushshift APIs.
- Reddit OAuth: set `REDDIT_CLIENT_ID` and `REDDIT_CLIENT_SECRET` (script/app creds) so Reddit fetches use the official API first, falling back to Pushshift only if needed.
- CUDA 11.8-compatible GPU drivers (optional, required for the bundled PyTorch `mlp` and `lstm` models). Install the package via `pip install --extra-index-url https://download.pytorch.org/whl/cu118 torch==2.4.1+cu118` if `pip install -e .` cannot find the wheel automatically.

## Quickstart
```bash
# From the repo root
python -m venv .venv
source .venv/bin/activate
pip install -e .

# Run the CLI with defaults (all tickers, last 180 days)
stock-predictor --days 180

# Focus on a subset and custom horizon
stock-predictor --tickers AAPL,MSFT,NVDA --days 365 --lookahead 3

# Pull ~3 years of history (3 * 252 trading days) and dump the dataset
stock-predictor --years 3 --output data/three_year_window.csv

# Train the PyTorch MLP on the default basket
stock-predictor --model-type mlp --days 240

# Try the sequential LSTM with 45-day windows and a deeper hidden state
stock-predictor --model-type lstm --sequence-length 45 --lstm-hidden-size 128 --days 240

# Blend all base learners via the ensemble head
stock-predictor --model-type ensemble --years 2 --walk-forward --predictions-output reports/ensemble_preds.csv

# Persist the full prediction set from a walk-forward backtest
stock-predictor --years 2 --walk-forward --predictions-output reports/preds.csv

# Emit signals using ticker-aware thresholds (sample config provided)
stock-predictor --years 2 --walk-forward --predictions-output reports/preds_with_signals.csv \
	--signals-config config/sample_signal_thresholds.json

# Sweep Buy/Hold/Sell thresholds on normalized predictions
python scripts/threshold_sweep.py --input reports/preds.csv --prediction-column y_pred_zscore --per-ticker \
	--thresholds 0,0.25,0.5,0.75,1.0 --metric directional_acc

# Quiet the epoch logging and tweak training hyperparameters
stock-predictor --model-type mlp --mlp-epochs 30 --mlp-patience 3 --mlp-quiet

# Run a 4-fold walk-forward backtest over ~2 years of data
stock-predictor --years 2 --walk-forward --walk-forward-folds 4

# Train every architecture sequentially on the same dataset and summarize the run
python scripts/run_model_suite.py --years 2 --walk-forward --signals-config config/sample_signal_thresholds.json

# Compare the three rule-based strategies on the latest prediction file (w/ $1K bankroll, 10 bps cost)
python scripts/backtest_strategies.py --days 200 --predictions reports/full_universe_walk_signals.csv \
	--starting-capital 1000 --execution-bps 10

# Launch the Streamlit dashboard against the latest predictions
streamlit run dashboard/app.py --server.headless true
## News Ingestion (new)
- Strategy: see `newsDataRetrievalStrategy.md` for providers, rate limits, schemas, and deprecation notes.
- Code: provider adapters under `src/news_ingestion/providers.py`, storage helpers under `src/news_ingestion/storage.py`, schemas in `src/news_ingestion/schemas.py`.
- DB schema: apply `db/news_schema.sql` to Postgres (`psql "$NEWS_DB_DSN" -f db/news_schema.sql`).
- Runners: `scripts/news_ingest_backfill.py` (arbitrary date ranges) and `scripts/news_ingest_daily.py` (rolling lookback) upsert into Postgres and write Parquet backups to `data/news_backups/`.
- Environment: set `NEWS_DB_DSN`, `EVENTREGISTRY_API_KEY`, `NEWSAPI_KEY`, `FMP_KEY` before running.

## Wire Stored News Into The Model Pipeline
- Replace the RSS scraper in [src/stock_predictor/news.py](src/stock_predictor/news.py#L14-L75) by querying Postgres for scored articles and feeding the aggregated frame into the existing news merge in [src/stock_predictor/features.py](src/stock_predictor/features.py#L31-L120).
- Mapping: `raw_news_articles.company` → `ticker`, `DATE(raw_news_articles.published_at)` → `date`, `sentiment_scores.sentiment_score` → values to aggregate; group by `ticker,date` to produce `news_sentiment_mean` (AVG) and `news_article_count` (COUNT). Add a synthetic `MARKET` row per date with the cross-ticker average/count to populate the market-wide columns.
- Example loader (swap in your `run_id` from `sentiment_runs`): join `raw_news_articles a` to `sentiment_scores s` on `article_id`, filter `s.run_id = :run_id`, aggregate as above, and hand the resulting DataFrame to `build_feature_table(..., news_frame=news_df, ...)` instead of calling `collect_news_sentiment`.
- Env/config changes: set `NEWS_DB_DSN` for the Postgres read path; set `config.NEWS_FEEDS = []` (or skip the call site) so the CLI does not hit RSS; API keys for EventRegistry/NewsAPI/FMP are only needed for the ingestion jobs, not the model run once data is stored.
- Checklist: (1) apply `db/news_schema.sql` to Postgres and run the ingestion + sentiment scoring job to populate `raw_news_articles` and `sentiment_scores`; (2) pick the `run_id` you want from `sentiment_runs` (latest recommended); (3) run the aggregation query to produce the `ticker,date,news_sentiment_mean,news_article_count` frame plus a `MARKET` roll-up; (4) pass that frame as `news_frame` into the modeling pipeline and disable the RSS scraper call.

```

## Execution Realism Controls

`python scripts/backtest_strategies.py` now lets you model portfolio constraints:
- `--max-concurrent` caps simultaneous positions; pair with `--position-size-pct` to size each entry as a fraction of equity.
- `--capital-allocation-pct` enforces a portfolio-wide exposure ceiling (e.g., 0.6 keeps 40% cash).
- `--execution-bps` and `--slippage-bps` deduct fixed round-trip costs from every trade, so scalps feel friction.
- `--financing-bps-per-day` subtracts a daily borrow/financing drag from every open position so you can mimic margin or hard-to-borrow funding costs.
- All parameters can be mixed so you can simulate anything from a single-ticket swing trader to a multi-slot intraday basket.

## Live Sentiment Automation

Run `python scripts/run_sentiment_live.py` to refresh predictions and immediately replay the strategies in one shot. The helper script:
- Invokes the ensemble walk-forward pipeline (configurable `--years`, `--folds`, and `--signals-config`).
- Defaults to a 4-year training window (per the latest training-window experiment) so every unattended refresh benefits from the highest observed sentiment edge; override via `--years` if you are testing alternates.
- Writes predictions to the path you specify with `--predictions-output`.
- Optionally triggers `scripts/backtest_strategies.py` with your preferred execution realism knobs (capital caps, execution/slippage bps, financing drag).
- Defaults the backtest window to the current calendar year, but you can override it via `--backtest-start`/`--backtest-end` or skip the replay entirely with `--skip-backtest`.
- For unattended runs, call `scripts/run_sentiment_daily.sh`, which wraps the helper, inherits the 4-year default via the `YEARS` env var, and exposes every knob via environment variables so you can add a cron entry such as:
	- `0 7 * * 1-5 PREDICTIONS_OUTPUT=/home/eli/new/reports/sentiment_live_preds_daily.csv /home/eli/new/scripts/run_sentiment_daily.sh >> /home/eli/new/logs/sentiment_cron.log 2>&1`

## Training Window Experiments

`python scripts/run_training_window_experiment.py` lets you turn the "more data" question into a reproducible experiment. The runner:
- Accepts `--years-options` (e.g., `2 3 4`) and replays `scripts/run_sentiment_live.py` for each window using a consistent fold count, signal config, and execution-realism knobs.
- Drops artifacts under `reports/experiments/training_windows/years_<value>/`, keeping the prediction CSV and backtest JSON for each scenario isolated.
- Emits `summary.json` (override via `--summary-output`) that aggregates strategy metrics such as `final_capital`, `cumulative_return_pct`, `win_rate`, and executed trades so you can compare windows at a glance.
- Prints a table in the terminal after every run, making it easy to spot which window gave the best sentiment or dip performance before you adopt it as the new default.

Example:

```bash
python scripts/run_training_window_experiment.py \
	--years-options 2 3.5 5 \
	--folds 8 \
	--signals-config config/sample_signal_thresholds.json \
	--backtest-start 2025-01-02 \
	--execution-bps 10 --slippage-bps 5 --financing-bps-per-day 0.1
```

Each subdirectory now contains the predictions Streamlit can load plus the matching backtest JSON so you can double-click the strongest window.

## Model Suite Runner

Use `python scripts/run_model_suite.py` when you want a heavier training cycle that reuses the same engineered dataset across architectures. The script:
- Fetches price and Reddit data once, honoring the familiar CLI flags (`--tickers`, `--days`, `--lookahead`, etc.).
- Trains the requested model list (defaults to `rf,mlp,lstm,ensemble`) with either a single chronological split or walk-forward mode.
- Applies the same signal config to every prediction frame, writes per-model CSV files to `reports/model_suite/`, and emits a consolidated `summary.json` with metrics plus signal counts.
- Provides a convenient entry point for cron jobs or ad-hoc benchmark sweeps without repeatedly running the CLI by hand.

## CLI Options
| Flag | Description |
| --- | --- |
| `--tickers` | Comma-separated tickers; defaults to the full curated list. |
| `--subreddits` | Comma-separated subreddit list; defaults to the curated set in `config.SUBREDDITS`. |
| `--days` | How many trailing market days to analyze (default: 180). |
| `--years` | Approximate calendar years of market data to include (converts to trading days and overrides `--days`). |
| `--lookahead` | Days ahead to predict close-return (default: 1). |
| `--reddit-window` | Days of Reddit sentiment to pull (default: matches `--days`; no artificial cap). |
| `--max-posts` | Maximum Pushshift posts per subreddit batch (default: 200). |
| `--price-cache` | CSV path with cached price history; skips yfinance pulls when set. |
| `--reddit-cache` | CSV path with cached Reddit sentiment (per ticker/day). |
| `--model-type` | Choose `rf` (random forest), `mlp` (feed-forward PyTorch net), `lstm` (sequential PyTorch net), or `ensemble` (averages whichever learners produced predictions). |
| `--mlp-epochs` | Override the default 50 training epochs for neural models (MLP/LSTM). |
| `--mlp-patience` | Early-stopping patience (in epochs) for neural trainers; default 3. |
| `--mlp-quiet` | Suppress per-epoch neural loss logs (useful for scripted runs). |
| `--sequence-length` | Rolling window length (days) consumed by the LSTM (default: 30). |
| `--lstm-hidden-size` | Hidden dimension for the LSTM state (default: 64). |
| `--lstm-num-layers` | Number of stacked LSTM layers (default: 2). |
| `--lstm-dropout` | Dropout applied between stacked LSTM layers (default: 0.1). |
| `--lstm-embedding-dim` | Dimension of the learned ticker embeddings (default: 16). |
| `--lstm-batch-size` | Mini-batch size for LSTM training (default: 256). |
| `--walk-forward` | Enable walk-forward backtesting instead of a single holdout split. |
| `--walk-forward-folds` | Maximum number of walk-forward folds to evaluate (default: 5). |
| `--output` | Optional CSV path for engineered features and predictions. |
| `--predictions-output` | Optional CSV path for model predictions (adds fold numbers during walk-forward). |
| `--signals-config` | JSON file mapping tickers to a `column` plus buy/sell thresholds (see `config/sample_signal_thresholds.json`). |
| `--signal-column` | Prediction column to evaluate when generating signals (default: `y_pred_zscore`). |
| `--signal-buy-threshold` | Global buy trigger in the selected column (default: 0.5). |
| `--signal-sell-threshold` | Global sell trigger (default: negative buy threshold). |

## Data Caching for Faster Runs
Use [scripts/cache_data_snapshot.py](scripts/cache_data_snapshot.py) to pre-fetch yfinance prices and aggregated Reddit sentiment for the full training window. The script writes CSV caches (plus metadata) to [data/cache](data/cache) by default, which you can then feed to both the CLI and model suite via `--price-cache` and `--reddit-cache` to skip repeated network calls.

Example:

```bash
python scripts/cache_data_snapshot.py \
	--years 3 \
	--max-posts 800 \
	--label three_year_snapshot
```

After the cache completes, rerun training with:

```bash
python -m stock_predictor --years 3 --price-cache data/cache/prices_three_year_snapshot.csv \
	--reddit-cache data/cache/reddit_sentiment_three_year_snapshot.csv
```

## Signal Labeling & Dashboard Workflow
1. **Run the CLI with prediction + signal flags** to emit normalized scores and the `signal`/`signal_score` columns in one pass.
2. **Adjust thresholds per ticker** using `scripts/threshold_sweep.py` (supports both raw and normalized columns via `--prediction-column`).
3. **Capture reusable configs** by editing `config/sample_signal_thresholds.json` (or your own JSON file) and referencing it via `--signals-config` to keep future runs consistent.
4. **Explore the results visually** with `streamlit run dashboard/app.py`, which reads the CSV, highlights Buy/Hold/Sell cards, and renders normalized trajectories plus residual diagnostics.

## Data Ethics & Caveats
- Pushshift is community-supported and may deliver incomplete data. Validate sentiment outputs before trading.
- yfinance data can drift from official exchange feeds; cross-check for production systems.
- Models are for experimentation only—no investment advice implied.
- When running the PyTorch neural models, the CLI prints `[MLP]` or `[LSTM]` epoch logs to make training progress transparent. Use `--mlp-quiet` if you prefer silent runs; early stopping kicks in automatically when the loss plateaus for `--mlp-patience` epochs (default 3).
- If no CUDA GPU is available, requesting `--model-type mlp` or `--model-type lstm` automatically falls back to the random forest so training still succeeds (a warning is printed).
- Evaluation metrics are based on an ordered split: the most recent samples per ticker are held out for testing, so reported performance reflects a true forward-looking scenario. Enable `--walk-forward` to repeat that split multiple times and view both per-fold and aggregate metrics. The CLI also prints per-ticker summaries and can dump the full prediction CSV via `--predictions-output` for deeper offline analysis.
- Prediction exports include additional columns (`y_pred_centered`, `y_pred_zscore`, `y_pred_centered_ema`, `y_pred_zscore_ema`) that center/standardize forecasts per ticker—including an adaptive EMA variant—making it easier to design Buy/Sell thresholds or dashboards without retraining.
