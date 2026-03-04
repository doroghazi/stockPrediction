"""Streamlit dashboard for visualizing stock predictor signals."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Signal Command", page_icon="🛰️", layout="wide")

CUSTOM_CSS = """
<style>
body, .stApp {
    background: radial-gradient(circle at 20% 20%, #0b1221 0%, #050608 60%);
    color: #edf2ff;
    font-family: "Space Grotesk", "Segoe UI", sans-serif;
}
section[data-testid="stSidebar"] {
    background-color: #0c1524;
}
.metric-card {
    padding: 1rem 1.25rem;
    border-radius: 14px;
    background: rgba(18, 30, 53, 0.85);
    border: 1px solid rgba(72, 149, 239, 0.4);
    margin-bottom: 0.75rem;
}
.metric-card h3 {
    margin: 0;
    font-size: 0.9rem;
    opacity: 0.8;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.metric-card p {
    margin: 0.35rem 0 0;
    font-size: 1.8rem;
    font-weight: 600;
}
.signal-tag {
    padding: 0.15rem 0.75rem;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    color: #0c1524;
}
.signal-buy {
    background: #8ef6c8;
}
.signal-sell {
    background: #f98c8c;
}
.signal-hold {
    background: #ffe28a;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.title("Signal Command Center")
st.caption("Live view of Buy / Hold / Sell calls derived from the stock predictor CLI")

DEFAULT_PATH = Path("reports/sentiment_live_preds_monday.csv")
POSITIONS_PATH = Path("data/manual_positions.json")
sidebar = st.sidebar
sidebar.header("Data Feed")
path_input = sidebar.text_input("Predictions CSV path", value=str(DEFAULT_PATH))
uploaded_file = sidebar.file_uploader("...or upload a CSV", type=["csv"])

@st.cache_data(show_spinner=False)
def _load_predictions(source: str | Path | None, uploaded) -> pd.DataFrame:
    if uploaded is not None:
        frame = pd.read_csv(uploaded)
    elif source:
        candidate = Path(source)
        if not candidate.exists():
            raise FileNotFoundError(candidate)
        frame = pd.read_csv(candidate)
    else:
        raise FileNotFoundError("No prediction source provided")
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"])
    required = {"ticker", "signal", "signal_score", "signal_source", "y_true", "y_pred"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Predictions file is missing columns: {', '.join(missing)}")
    return frame


def _load_positions_from_disk(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError:
        st.warning(f"Trade journal file {path} is corrupted; starting fresh.")
        return []
    except OSError as exc:
        st.warning(f"Unable to read trade journal at {path}: {exc}")
        return []
    if not isinstance(data, list):
        st.warning(f"Unexpected trade journal format in {path}; ignoring contents.")
        return []
    mutated = False
    sanitized: list[dict] = []
    for record in data:
        if not isinstance(record, dict):
            continue
        if "ticker" not in record or "entry_date" not in record or "capital" not in record:
            continue
        if not record.get("id"):
            record["id"] = str(uuid4())
            mutated = True
        sanitized.append(record)
    if mutated:
        _persist_positions_to_disk(path, sanitized)
    return sanitized


def _persist_positions_to_disk(path: Path, positions: list[dict]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(positions, handle, indent=2)
    except OSError as exc:
        st.warning(f"Failed to persist trade journal to {path}: {exc}")


def _init_positions_state(storage_path: Path) -> None:
    if "manual_positions" not in st.session_state:
        st.session_state["manual_positions"] = _load_positions_from_disk(storage_path)


def _format_position_label(position: dict) -> str:
    exit_date = position.get("exit_date") or "open"
    return (
        f"{position['ticker']} · {position['entry_date']} → {exit_date} "
        f"(${position['capital']:,.0f})"
    )


@st.cache_data(show_spinner=False)
def _fetch_price_history(ticker: str, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
    if end_ts < start_ts:
        return pd.DataFrame()
    data = yf.download(
        ticker,
        start=start_ts.date().isoformat(),
        end=(end_ts + pd.Timedelta(days=1)).date().isoformat(),
        progress=False,
        auto_adjust=True,
    )
    if data.empty:
        return pd.DataFrame()
    frame = data.reset_index()[["Date", "Close"]].rename(columns={"Date": "date", "Close": "close"})
    frame["date"] = pd.to_datetime(frame["date"]).dt.tz_localize(None)
    return frame


def _compute_position_curve(
    position: dict,
    predictions_df: pd.DataFrame,
    use_price_basis: bool,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    entry_ts = pd.Timestamp(position["entry_date"]).normalize()
    exit_value = position.get("exit_date")
    exit_ts = pd.Timestamp(exit_value).normalize() if exit_value else as_of_date
    end_ts = min(exit_ts, as_of_date)
    if use_price_basis:
        price_history = _fetch_price_history(position["ticker"], entry_ts, end_ts)
        if price_history.empty:
            return pd.DataFrame()
        capital = float(position["capital"])
        price_history = price_history.sort_values("date")
        price_history = price_history[price_history["date"] >= entry_ts]
        if price_history.empty:
            return pd.DataFrame()
        price_history["cum_return"] = price_history["close"] / price_history["close"].iloc[0]
        price_history["equity_value"] = capital * price_history["cum_return"]
        price_history["pnl"] = price_history["equity_value"] - capital
        price_history["position_id"] = position["id"]
        price_history["ticker"] = position["ticker"]
        return price_history[["date", "ticker", "position_id", "equity_value", "pnl"]]

    ticker_history = predictions_df[predictions_df["ticker"] == position["ticker"]].copy()
    if ticker_history.empty:
        return pd.DataFrame()
    ticker_history = ticker_history[(ticker_history["date"] >= entry_ts) & (ticker_history["date"] <= end_ts)]
    ticker_history = ticker_history.sort_values("date").dropna(subset=["y_true"])
    if ticker_history.empty:
        return pd.DataFrame()
    capital = float(position["capital"])
    ticker_history["cum_return"] = (1 + ticker_history["y_true"]).cumprod()
    ticker_history["equity_value"] = capital * ticker_history["cum_return"]
    ticker_history["pnl"] = ticker_history["equity_value"] - capital
    ticker_history["position_id"] = position["id"]
    ticker_history["ticker"] = position["ticker"]
    return ticker_history[["date", "ticker", "position_id", "equity_value", "pnl"]]

try:
    predictions = _load_predictions(path_input, uploaded_file)
except FileNotFoundError as exc:
    st.error(f"Could not locate predictions file: {exc}")
    st.stop()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

predictions = predictions.sort_values("date")
if predictions.empty:
    st.warning("Predictions file is empty; run the CLI to generate signals first.")
    st.stop()

date_options = [pd.Timestamp(ts).normalize() for ts in sorted(predictions["date"].dropna().unique())]
if not date_options:
    st.warning("No valid dates detected in the predictions file.")
    st.stop()

as_of = sidebar.select_slider(
    "As-of date",
    options=date_options,
    value=date_options[-1],
    format_func=lambda ts: ts.strftime("%Y-%m-%d"),
)
as_of = pd.Timestamp(as_of).normalize()
as_of_df = predictions[predictions["date"] <= as_of].copy()
if as_of_df.empty:
    st.warning(f"No predictions available on or before {as_of.date()}.")
    st.stop()

sidebar.markdown(f"Viewing signals as of **{as_of.date()}**")
st.caption(f"All metrics below reflect the model state as of {as_of.date()}.")

latest = as_of_df.groupby("ticker", as_index=False).tail(1)
buy_candidates = latest[latest["signal"].str.lower() == "buy"].copy()
buy_candidates.sort_values("signal_score", ascending=False, inplace=True)

sidebar.subheader("Portfolio Manager")
portfolio_capital = sidebar.number_input("Managed capital ($)", value=400000.0, step=10000.0, min_value=10000.0)
position_size_pct = sidebar.slider("Position size fraction", min_value=0.05, max_value=0.5, value=0.3, step=0.05)
max_concurrent = sidebar.slider("Max concurrent positions", min_value=1, max_value=10, value=3)
capital_allocation_pct = sidebar.slider("Capital allocation fraction", min_value=0.1, max_value=1.0, value=0.9, step=0.05)
target_pct_input = sidebar.slider("Profit target (%)", min_value=0.5, max_value=5.0, value=1.5, step=0.25)
stop_pct_input = sidebar.slider("Stop loss (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)
target_pct = target_pct_input / 100.0
stop_pct = stop_pct_input / 100.0
pnl_basis_choice = sidebar.radio(
    "PnL basis",
    options=("Model returns", "Adj close prices"),
    index=0,
    help="Switch to price data to see realized performance sourced from yfinance.",
)
use_price_basis = pnl_basis_choice == "Adj close prices"

signal_counts = latest["signal"].value_counts().reindex(["buy", "hold", "sell"], fill_value=0)
col1, col2, col3 = st.columns(3)
for col, label in zip((col1, col2, col3), ("buy", "hold", "sell")):
    with col:
        st.markdown(
            f"<div class='metric-card'><h3>{label.upper()} signals</h3>"
            f"<p>{int(signal_counts.get(label, 0))}</p></div>",
            unsafe_allow_html=True,
        )

st.subheader("Recommendation explorer")
latest_display_cols = ["ticker", "date", "signal", "signal_score", "signal_source", "y_true"]
sentiment_cols = [
    col for col in ("sentiment_mean", "sentiment_trend_3d", "mention_count", "mention_trend_3d") if col in latest.columns
]
latest_display = latest[latest_display_cols + sentiment_cols].copy()
latest_display.sort_values("signal_score", key=lambda s: s.abs(), ascending=False, inplace=True)
label_map = {
    row["ticker"]: f"{row['ticker']} · {row['signal'].upper()} · {row['signal_score']:+.2f}"
    for _, row in latest_display.iterrows()
}
list_col, details_col = st.columns([1, 2])
with list_col:
    st.markdown("#### Tickers")
    selected_ticker = st.radio(
        "Select a ticker",
        options=list(latest_display["ticker"]),
        format_func=lambda ticker: label_map.get(ticker, ticker),
        label_visibility="collapsed",
    )
    st.dataframe(
        latest_display[["ticker", "date", "signal", "signal_score", "signal_source"]],
        width="stretch",
        height=380,
    )

with details_col:
    selection = latest_display[latest_display["ticker"] == selected_ticker].iloc[0]
    tag_class = {
        "buy": "signal-buy",
        "sell": "signal-sell",
        "hold": "signal-hold",
    }.get(selection["signal"], "signal-hold")
    st.markdown(
        f"<div class='metric-card'><h3>{selection['ticker']} · {selection['date'].date()}</h3>"
        f"<p><span class='signal-tag {tag_class}'>{selection['signal'].upper()}</span>"
        f" · score {selection['signal_score']:+.2f} ({selection['signal_source']})</p></div>",
        unsafe_allow_html=True,
    )
    metric_data = [
        ("Confidence", f"{selection['signal_score']:+.2f}"),
    ]
    last_return = selection.get("y_true")
    if pd.notna(last_return):
        metric_data.append(("Last return", f"{last_return:+.2%}"))
    sentiment_mean = selection.get("sentiment_mean")
    if pd.notna(sentiment_mean):
        metric_data.append(("Sentiment", f"{sentiment_mean:+.2f}"))
    sentiment_trend = selection.get("sentiment_trend_3d")
    if pd.notna(sentiment_trend):
        metric_data.append(("Trend 3d", f"{sentiment_trend:+.2f}"))
    mention_count = selection.get("mention_count")
    if pd.notna(mention_count):
        metric_data.append(("Mentions", f"{int(mention_count)}"))
    mention_trend = selection.get("mention_trend_3d")
    if pd.notna(mention_trend):
        metric_data.append(("Mention trend", f"{mention_trend:+.2f}"))
    metric_cols = st.columns(len(metric_data))
    for col, (label, value) in zip(metric_cols, metric_data):
        col.metric(label, value)

    ticker_history = as_of_df[as_of_df["ticker"] == selected_ticker].sort_values("date")
    fig_detail = px.line(
        ticker_history,
        x="date",
        y="signal_score",
        markers=True,
        title=f"{selected_ticker} signal confidence",
    )
    fig_detail.update_layout(template="plotly_dark", height=320)
    st.plotly_chart(fig_detail, use_container_width=True)
    st.dataframe(
        ticker_history.tail(15)[["date", "signal", "signal_score", "y_pred", "y_true"]],
        width="stretch",
    )

st.subheader("Signal trajectories")
tracking_col = st.selectbox(
    "Signal column",
    options=[col for col in predictions.columns if col.startswith("y_pred")],
    index=0,
)
selected_tickers = st.multiselect(
    "Select tickers",
    options=sorted(as_of_df["ticker"].unique()),
    default=sorted(as_of_df["ticker"].unique())[:3],
)
if selected_tickers:
    chart_df = as_of_df[as_of_df["ticker"].isin(selected_tickers)].copy()
    fig = px.line(
        chart_df,
        x="date",
        y=tracking_col,
        color="ticker",
        markers=True,
        title="Normalized prediction scores",
    )
    fig.update_layout(template="plotly_dark", height=360)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Select at least one ticker to plot trajectories.")

st.subheader("Residual distribution")
residuals = as_of_df.copy()
residuals["residual"] = residuals["y_pred"] - residuals["y_true"]
fig = px.box(
    residuals,
    x="ticker",
    y="residual",
    color="signal",
    title="Prediction errors by ticker",
)
fig.update_layout(template="plotly_dark", height=360)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Portfolio Manager")
investable_capital = portfolio_capital * capital_allocation_pct
per_trade_capital = investable_capital * position_size_pct
active_slots = min(max_concurrent, len(buy_candidates))
planned_deployment = per_trade_capital * active_slots
pm_col1, pm_col2, pm_col3 = st.columns(3)
pm_col1.metric("Investable capital", f"${investable_capital:,.0f}")
pm_col2.metric("Per-position allocation", f"${per_trade_capital:,.0f}")
pm_col3.metric("Planned deployment", f"${planned_deployment:,.0f}")

if not buy_candidates.empty:
    shortlist = buy_candidates.head(max_concurrent).copy()
    plan_df = shortlist[["ticker", "date", "signal_score", "signal_source"]].rename(
        columns={"signal_score": "score", "signal_source": "source"}
    )
    plan_df["allocation"] = per_trade_capital
    plan_df["target_pct"] = plan_df["ticker"].map(lambda _: f"{target_pct_input:.2f}%")
    plan_df["stop_pct"] = plan_df["ticker"].map(lambda _: f"{stop_pct_input:.2f}%")
    plan_df["as_of"] = plan_df["date"].dt.date
    plan_df = plan_df[["ticker", "as_of", "score", "source", "allocation", "target_pct", "stop_pct"]]
    st.dataframe(plan_df, width="stretch")
else:
    st.info("No buy signals at the selected as-of date. Adjust thresholds or revisit when sentiment flips positive.")

st.subheader("Trade journal & PnL simulator")
_init_positions_state(POSITIONS_PATH)
positions = st.session_state["manual_positions"]
available_tickers = sorted(as_of_df["ticker"].unique())
date_floor = date_options[0].date()
date_ceiling = date_options[-1].date()
default_capital = max(float(per_trade_capital), 1000.0)
st.caption(f"Entries persist to {POSITIONS_PATH}")

with st.expander("Add manual position", expanded=not positions):
    with st.form("position_entry_form", clear_on_submit=True):
        form_col1, form_col2 = st.columns(2)
        ticker_choice = form_col1.selectbox("Ticker", options=available_tickers)
        entry_date_input = form_col1.date_input(
            "Entry date",
            value=as_of.date(),
            min_value=date_floor,
            max_value=date_ceiling,
        )
        capital_input = form_col1.number_input(
            "Capital deployed ($)",
            min_value=1000.0,
            step=1000.0,
            value=default_capital,
        )
        notes_input = form_col1.text_input("Notes", value="")
        set_exit = form_col2.checkbox("Set exit date", value=False)
        exit_date_input = None
        if set_exit:
            exit_date_input = form_col2.date_input(
                "Exit date",
                value=as_of.date(),
                min_value=entry_date_input,
                max_value=date_ceiling,
            )
        submitted = st.form_submit_button("Add position")
        if submitted:
            entry_ts = pd.Timestamp(entry_date_input)
            exit_ts = pd.Timestamp(exit_date_input) if exit_date_input else None
            if exit_ts and exit_ts < entry_ts:
                st.warning("Exit date must be on or after the entry date.")
            else:
                new_position = {
                    "id": str(uuid4()),
                    "ticker": ticker_choice,
                    "entry_date": entry_ts.date().isoformat(),
                    "exit_date": exit_ts.date().isoformat() if exit_ts else None,
                    "capital": float(capital_input),
                    "notes": notes_input.strip(),
                }
                st.session_state["manual_positions"].append(new_position)
                _persist_positions_to_disk(POSITIONS_PATH, st.session_state["manual_positions"])
                st.success("Position added to the journal.")

if positions:
    label_lookup = {pos["id"]: _format_position_label(pos) for pos in positions}
    removal_ids = st.multiselect(
        "Select positions to remove",
        options=list(label_lookup.keys()),
        format_func=lambda pid: label_lookup.get(pid, pid),
    )
    remove_disabled = not removal_ids
    if st.button("Remove selected positions", disabled=remove_disabled):
        st.session_state["manual_positions"] = [
            pos for pos in st.session_state["manual_positions"] if pos["id"] not in removal_ids
        ]
        _persist_positions_to_disk(POSITIONS_PATH, st.session_state["manual_positions"])
        st.success(f"Removed {len(removal_ids)} position(s).")
        st.experimental_rerun()

position_curves: list[pd.DataFrame] = []
position_rows = []
missing_data = 0
for position in st.session_state["manual_positions"]:
    curve = _compute_position_curve(position, predictions, use_price_basis, as_of)
    if curve.empty:
        missing_data += 1
        continue
    position_curves.append(curve)
    final_value = float(curve["equity_value"].iloc[-1])
    final_pnl = float(curve["pnl"].iloc[-1])
    entry_ts = pd.Timestamp(position["entry_date"])
    last_ts = pd.Timestamp(curve["date"].iloc[-1])
    days_held = max((last_ts - entry_ts).days, 0)
    position_rows.append(
        {
            "ticker": position["ticker"],
            "entry": entry_ts.date().isoformat(),
            "exit": position.get("exit_date") or "open",
            "capital": float(position["capital"]),
            "current_value": final_value,
            "pnl": final_pnl,
            "return_pct": final_pnl / float(position["capital"]),
            "days": days_held,
            "notes": position.get("notes", ""),
        }
    )

if missing_data:
    source_label = "adjusted close prices" if use_price_basis else "realized returns"
    st.warning(
        f"{missing_data} position(s) are waiting on {source_label}; they will refresh once the data set updates."
    )

if position_rows:
    summary_df = pd.DataFrame(position_rows).sort_values("entry")
    total_capital = summary_df["capital"].sum()
    current_value = summary_df["current_value"].sum()
    total_pnl = current_value - total_capital
    agg_return_pct = total_pnl / total_capital if total_capital else 0.0
    hit_rate = (summary_df["pnl"] > 0).mean() if not summary_df.empty else 0.0
    met1, met2, met3 = st.columns(3)
    met1.metric("Current value", f"${current_value:,.0f}", f"{agg_return_pct * 100:+.2f}%")
    met2.metric("Total P&L", f"${total_pnl:,.0f}")
    met3.metric("Hit rate", f"{hit_rate * 100:.1f}%")
    display_df = summary_df.assign(
        capital=summary_df["capital"].map(lambda v: f"${v:,.0f}"),
        current_value=summary_df["current_value"].map(lambda v: f"${v:,.0f}"),
        pnl=summary_df["pnl"].map(lambda v: f"${v:,.0f}"),
        return_pct=summary_df["return_pct"].map(lambda v: f"{v * 100:+.2f}%"),
    )
    st.dataframe(display_df, hide_index=True, width="stretch")
    st.caption(f"PnL basis: {pnl_basis_choice}")

    if position_curves:
        equity_curve = (
            pd.concat(position_curves)
            .groupby("date", as_index=False)["equity_value"]
            .sum()
            .sort_values("date")
        )
        equity_curve["rolling_peak"] = equity_curve["equity_value"].cummax()
        equity_curve["drawdown"] = (equity_curve["equity_value"] / equity_curve["rolling_peak"]) - 1.0
        max_drawdown = equity_curve["drawdown"].min()
        st.metric("Max drawdown", f"{max_drawdown * 100:.2f}%")
        fig_equity = px.area(
            equity_curve,
            x="date",
            y="equity_value",
            title="Manual portfolio equity curve",
        )
        fig_equity.update_layout(template="plotly_dark", height=360)
        st.plotly_chart(fig_equity, use_container_width=True)
        st.dataframe(
            equity_curve.tail(15).assign(
                equity_value=lambda df: df["equity_value"].map(lambda v: f"${v:,.0f}"),
                drawdown=lambda df: df["drawdown"].map(lambda v: f"{v * 100:+.2f}%"),
            ),
            hide_index=True,
            width="stretch",
        )
elif positions:
    wait_label = "adjusted close prices" if use_price_basis else "realized returns"
    st.info(f"Positions are logged; PnL will populate once {wait_label} land in the feed.")
else:
    st.info("Log at least one position to unlock the PnL simulator.")

st.sidebar.markdown("---")
st.sidebar.markdown(
    "### Usage\n1. Run the CLI with `--predictions-output` and signal options.\n"
    "2. Point this dashboard at the generated CSV.\n"
    "3. Refresh to monitor evolving calls.")
