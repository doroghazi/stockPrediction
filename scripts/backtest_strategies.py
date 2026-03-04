#!/usr/bin/env python3
"""Backtest three simple trading strategies on the curated ticker universe."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stock_predictor.cli import _resolve_tickers
from src.stock_predictor.market_data import fetch_price_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare dip-buy, sentiment, and weekly strategies")
    parser.add_argument("--tickers", help="Comma-separated tickers to override the default basket")
    parser.add_argument(
        "--days",
        type=int,
        default=365,
        help="Calendar days of history to fetch when --start-date is not provided (default: 365)",
    )
    parser.add_argument(
        "--start-date",
        help="Explicit start date (YYYY-MM-DD). Overrides --days if provided",
    )
    parser.add_argument(
        "--end-date",
        help="Explicit end date (YYYY-MM-DD). Defaults to today",
    )
    parser.add_argument(
        "--predictions",
        default="reports/full_universe_walk_signals.csv",
        help="CSV with sentiment-driven buy signals",
    )
    parser.add_argument(
        "--drop-pct",
        type=float,
        default=0.05,
        help="Trigger percentage for the dip strategy (close below prior max by this fraction)",
    )
    parser.add_argument(
        "--drop-take-profit",
        type=float,
        default=0.04,
        help="Take-profit percentage for dip trades",
    )
    parser.add_argument(
        "--drop-stop",
        type=float,
        default=0.03,
        help="Stop-loss percentage for dip trades",
    )
    parser.add_argument(
        "--drop-lookback",
        type=int,
        default=5,
        help="Lookback window (in sessions) for the rolling high reference",
    )
    parser.add_argument(
        "--sentiment-target",
        type=float,
        default=0.015,
        help="Profit target for sentiment-triggered trades (fractional, default 1.5%)",
    )
    parser.add_argument(
        "--sentiment-stop",
        type=float,
        default=0.01,
        help="Stop-loss for sentiment-triggered trades (fractional, default 1%)",
    )
    parser.add_argument(
        "--sentiment-max-hold",
        type=int,
        default=5,
        help="Maximum holding period (trading days) for sentiment trades",
    )
    parser.add_argument(
        "--weekly-min-days",
        type=int,
        default=2,
        help="Minimum sessions in a week to evaluate the weekly strategy",
    )
    parser.add_argument(
        "--output",
        default="reports/strategy_backtests.json",
        help="Where to store the aggregated JSON results",
    )
    parser.add_argument(
        "--starting-capital",
        type=float,
        default=1000.0,
        help="Initial capital allocated to each strategy (applied sequentially, no replenishment)",
    )
    parser.add_argument(
        "--execution-bps",
        type=float,
        default=10.0,
        help="Round-trip execution cost (commission + slippage) in basis points deducted per trade",
    )
    parser.add_argument(
        "--slippage-bps",
        type=float,
        default=0.0,
        help="Additional per-trade slippage in basis points (stacked on top of execution cost)",
    )
    parser.add_argument(
        "--financing-bps-per-day",
        type=float,
        default=0.0,
        help="Daily financing/borrow drag in basis points applied to invested capital",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=1,
        help="Maximum number of positions that can be open simultaneously",
    )
    parser.add_argument(
        "--position-size-pct",
        type=float,
        default=1.0,
        help="Fraction of total equity committed per new position (0-1)",
    )
    parser.add_argument(
        "--capital-allocation-pct",
        type=float,
        default=1.0,
        help="Maximum fraction of equity that can be invested at once (0-1)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tickers = _resolve_tickers(args.tickers)
    end_date = _parse_date(args.end_date) or datetime.now(timezone.utc).date()
    start_date = _determine_start_date(args.start_date, args.days, end_date)

    print(f"Fetching price history for {len(tickers)} tickers ({start_date} to {end_date})...")
    prices = fetch_price_history(tickers, start_date=start_date, end_date=end_date)
    prices["date"] = pd.to_datetime(prices["date"])

    starting_capital = float(args.starting_capital)
    execution_cost_pct = max(float(args.execution_bps), 0.0) / 10000.0
    slippage_cost_pct = max(float(args.slippage_bps), 0.0) / 10000.0
    max_concurrent = max(int(args.max_concurrent), 1)
    position_size_pct = min(max(float(args.position_size_pct), 0.0), 1.0)
    capital_allocation_pct = min(max(float(args.capital_allocation_pct), 0.0), 1.0)
    if capital_allocation_pct <= 0:
        capital_allocation_pct = 1.0
    if position_size_pct <= 0:
        position_size_pct = min(1.0, capital_allocation_pct)
    if position_size_pct > capital_allocation_pct:
        position_size_pct = capital_allocation_pct
    total_cost_pct = execution_cost_pct + slippage_cost_pct
    financing_cost_pct = max(float(args.financing_bps_per_day), 0.0) / 10000.0

    print("Running dip-buy strategy backtest...")
    dip_trades, dip_metrics = backtest_dip_strategy(
        prices,
        drop_pct=args.drop_pct,
        take_profit_pct=args.drop_take_profit,
        stop_loss_pct=args.drop_stop,
        lookback=args.drop_lookback,
        starting_capital=starting_capital,
        execution_cost_pct=total_cost_pct,
        max_concurrent=max_concurrent,
        position_size_pct=position_size_pct,
        capital_allocation_pct=capital_allocation_pct,
        financing_cost_pct=financing_cost_pct,
    )

    print("Running sentiment-driven strategy backtest...")
    sentiment_trades, sentiment_metrics = backtest_sentiment_strategy(
        prices,
        predictions_path=Path(args.predictions),
        target_pct=args.sentiment_target,
        stop_pct=args.sentiment_stop,
        max_holding_days=args.sentiment_max_hold,
        starting_capital=starting_capital,
        execution_cost_pct=total_cost_pct,
        max_concurrent=max_concurrent,
        position_size_pct=position_size_pct,
        capital_allocation_pct=capital_allocation_pct,
        financing_cost_pct=financing_cost_pct,
    )

    print("Running weekly rotation strategy backtest...")
    weekly_trades, weekly_metrics = backtest_weekly_strategy(
        prices,
        min_sessions=args.weekly_min_days,
        starting_capital=starting_capital,
        execution_cost_pct=total_cost_pct,
        max_concurrent=max_concurrent,
        position_size_pct=position_size_pct,
        capital_allocation_pct=capital_allocation_pct,
        financing_cost_pct=financing_cost_pct,
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tickers": tickers,
        "start_date": str(start_date),
        "end_date": str(end_date),
        "starting_capital": starting_capital,
        "execution_cost_pct": total_cost_pct,
        "financing_cost_pct_per_day": financing_cost_pct,
        "max_concurrent": max_concurrent,
        "position_size_pct": position_size_pct,
        "capital_allocation_pct": capital_allocation_pct,
        "strategies": {
            "dip": {"metrics": dip_metrics, "trades": dip_trades},
            "sentiment": {"metrics": sentiment_metrics, "trades": sentiment_trades},
            "weekly": {"metrics": weekly_metrics, "trades": weekly_trades},
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Strategy comparison written to {output_path}")


def backtest_dip_strategy(
    prices: pd.DataFrame,
    drop_pct: float,
    take_profit_pct: float,
    stop_loss_pct: float,
    lookback: int,
    starting_capital: float,
    execution_cost_pct: float,
    max_concurrent: int,
    position_size_pct: float,
    capital_allocation_pct: float,
    financing_cost_pct: float,
) -> tuple[list[dict[str, object]], dict[str, float]]:
    trades: list[dict[str, object]] = []
    for ticker, group in prices.groupby("ticker"):
        group = group.sort_values("date").reset_index(drop=True)
        rolling_max = group["close"].rolling(window=lookback, min_periods=1).max().shift(1)
        pending_entry = False
        position = None

        for idx, row in group.iterrows():
            current_date = row["date"]
            if position:
                exit_price = None
                exit_reason = None
                if row["high"] >= position["entry_price"] * (1 + take_profit_pct):
                    exit_price = position["entry_price"] * (1 + take_profit_pct)
                    exit_reason = "take_profit"
                elif row["low"] <= position["entry_price"] * (1 - stop_loss_pct):
                    exit_price = position["entry_price"] * (1 - stop_loss_pct)
                    exit_reason = "stop_loss"
                elif idx == len(group) - 1:
                    exit_price = row["close"]
                    exit_reason = "final_close"

                if exit_price is not None:
                    trades.append(
                        _finalize_trade(
                            strategy="dip",
                            ticker=ticker,
                            entry_date=position["entry_date"],
                            exit_date=current_date,
                            entry_price=position["entry_price"],
                            exit_price=exit_price,
                            exit_reason=exit_reason,
                        )
                    )
                    position = None
                    continue

            if pending_entry and position is None:
                if pd.isna(row["open"]):
                    pending_entry = False
                    continue
                position = {"entry_date": current_date, "entry_price": row["open"]}
                pending_entry = False
                continue

            if position is None and not pending_entry:
                ref = rolling_max.iloc[idx]
                if pd.notna(ref) and ref > 0 and row["close"] <= ref * (1 - drop_pct):
                    pending_entry = True

    metrics = _compute_metrics(
        trades,
        starting_capital,
        execution_cost_pct,
        max_concurrent,
        position_size_pct,
        capital_allocation_pct,
        financing_cost_pct,
    )
    return trades, metrics


def backtest_sentiment_strategy(
    prices: pd.DataFrame,
    predictions_path: Path,
    target_pct: float,
    stop_pct: float,
    max_holding_days: int,
    starting_capital: float,
    execution_cost_pct: float,
    max_concurrent: int,
    position_size_pct: float,
    capital_allocation_pct: float,
    financing_cost_pct: float,
) -> tuple[list[dict[str, object]], dict[str, float]]:
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing predictions file for sentiment strategy: {predictions_path}")

    preds = pd.read_csv(predictions_path, parse_dates=["date"])
    if preds.empty:
        return [], _empty_metrics(
            starting_capital,
            execution_cost_pct=execution_cost_pct,
            financing_cost_pct_per_day=financing_cost_pct,
        )
    if "signal" not in preds.columns:
        raise ValueError("Predictions file must include a 'signal' column")

    preds["signal"] = preds["signal"].astype(str).str.lower()
    preds = preds[preds["signal"] == "buy"]
    trades: list[dict[str, object]] = []

    for ticker, group in prices.groupby("ticker"):
        ticker_preds = preds[preds["ticker"] == ticker].sort_values("date")
        if ticker_preds.empty:
            continue

        price_rows = group.sort_values("date").reset_index(drop=True)
        dates = price_rows["date"].to_numpy()
        last_exit_idx = -1

        for _, signal_row in ticker_preds.iterrows():
            entry_idx = _find_next_index(dates, signal_row["date"], start_from=last_exit_idx + 1)
            if entry_idx is None or entry_idx >= len(price_rows):
                continue

            position = {
                "entry_date": price_rows.loc[entry_idx, "date"],
                "entry_price": price_rows.loc[entry_idx, "open"],
            }
            if pd.isna(position["entry_price"]):
                continue

            exit_idx, exit_price, exit_reason = _walk_forward_exit(
                price_rows,
                entry_idx,
                target_pct,
                stop_pct,
                max_holding_days,
            )
            if exit_idx is None or exit_price is None:
                continue

            trades.append(
                _finalize_trade(
                    strategy="sentiment",
                    ticker=ticker,
                    entry_date=position["entry_date"],
                    exit_date=price_rows.loc[exit_idx, "date"],
                    entry_price=position["entry_price"],
                    exit_price=exit_price,
                    exit_reason=exit_reason,
                )
            )
            last_exit_idx = exit_idx

    metrics = _compute_metrics(
        trades,
        starting_capital,
        execution_cost_pct,
        max_concurrent,
        position_size_pct,
        capital_allocation_pct,
        financing_cost_pct,
    )
    return trades, metrics


def backtest_weekly_strategy(
    prices: pd.DataFrame,
    min_sessions: int,
    starting_capital: float,
    execution_cost_pct: float,
    max_concurrent: int,
    position_size_pct: float,
    capital_allocation_pct: float,
    financing_cost_pct: float,
) -> tuple[list[dict[str, object]], dict[str, float]]:
    trades: list[dict[str, object]] = []
    for ticker, group in prices.groupby("ticker"):
        group = group.sort_values("date").reset_index(drop=True)
        group["week_id"] = group["date"].dt.strftime("%G-%V")
        for _, week in group.groupby("week_id"):
            if len(week) < min_sessions:
                continue
            entry_row = week.iloc[0]
            exit_row = week.iloc[-1]
            if entry_row["date"] == exit_row["date"]:
                continue
            if pd.isna(entry_row["open"]) or pd.isna(exit_row["close"]):
                continue
            trades.append(
                _finalize_trade(
                    strategy="weekly",
                    ticker=ticker,
                    entry_date=entry_row["date"],
                    exit_date=exit_row["date"],
                    entry_price=entry_row["open"],
                    exit_price=exit_row["close"],
                    exit_reason="friday_close",
                )
            )
    metrics = _compute_metrics(
        trades,
        starting_capital,
        execution_cost_pct,
        max_concurrent,
        position_size_pct,
        capital_allocation_pct,
        financing_cost_pct,
    )
    return trades, metrics


def _determine_start_date(raw_start: str | None, days: int, end_date: date) -> date:
    if raw_start:
        return _parse_date(raw_start) or end_date - timedelta(days=days)
    return end_date - timedelta(days=max(days, 1))


def _parse_date(raw: str | None) -> date | None:
    if not raw:
        return None
    return datetime.strptime(raw, "%Y-%m-%d").date()


def _find_next_index(dates: np.ndarray, signal_date: pd.Timestamp, start_from: int) -> int | None:
    pos = start_from
    while pos < len(dates) and dates[pos] <= signal_date:
        pos += 1
    return pos if pos < len(dates) else None


def _walk_forward_exit(
    price_rows: pd.DataFrame,
    entry_idx: int,
    target_pct: float,
    stop_pct: float,
    max_holding_days: int,
) -> tuple[int | None, float | None, str | None]:
    entry_price = price_rows.loc[entry_idx, "open"]
    if pd.isna(entry_price):
        return None, None, None

    holding_limit = max(int(max_holding_days), 1)

    for offset in range(holding_limit):
        idx = entry_idx + offset
        if idx >= len(price_rows):
            break
        row = price_rows.loc[idx]
        target_price = entry_price * (1 + target_pct)
        stop_price = entry_price * (1 - stop_pct)
        if row["high"] >= target_price:
            return idx, target_price, "target_hit"
        if row["low"] <= stop_price:
            return idx, stop_price, "stop_hit"
    final_idx = min(entry_idx + holding_limit - 1, len(price_rows) - 1)
    return final_idx, price_rows.loc[final_idx, "close"], "time_exit"


def _finalize_trade(
    strategy: str,
    ticker: str,
    entry_date: pd.Timestamp,
    exit_date: pd.Timestamp,
    entry_price: float,
    exit_price: float,
    exit_reason: str,
) -> dict[str, object]:
    if entry_price <= 0 or exit_price <= 0:
        raise ValueError("Prices must be positive")
    holding_days = max((exit_date - entry_date).days, 0) + 1
    return {
        "strategy": strategy,
        "ticker": ticker,
        "entry_date": entry_date.date().isoformat(),
        "exit_date": exit_date.date().isoformat(),
        "holding_days": holding_days,
        "entry_price": float(entry_price),
        "exit_price": float(exit_price),
        "return_pct": float(exit_price / entry_price - 1),
        "exit_reason": exit_reason,
    }


def _compute_metrics(
    trades: Iterable[dict[str, object]],
    starting_capital: float,
    execution_cost_pct: float,
    max_concurrent: int,
    position_size_pct: float,
    capital_allocation_pct: float,
    financing_cost_pct_per_day: float,
) -> dict[str, float]:
    trades = list(trades)
    executed, considered, equity_curve, final_capital = _simulate_portfolio(
        trades,
        starting_capital,
        execution_cost_pct,
        max_concurrent,
        position_size_pct,
        capital_allocation_pct,
        financing_cost_pct_per_day,
    )
    if not executed:
        return _empty_metrics(starting_capital, considered, execution_cost_pct, financing_cost_pct_per_day)

    returns = np.array([trade["net_return_pct"] for trade in executed], dtype=float)
    equity = np.array(equity_curve, dtype=float)
    peaks = np.maximum.accumulate(equity)
    drawdowns = (equity - peaks) / np.maximum(peaks, 1e-9)
    cumulative_return = final_capital / starting_capital - 1

    return {
        "total_trades_considered": int(considered),
        "executed_trades": len(executed),
        "win_rate": float(np.mean(returns > 0)),
        "avg_return_pct": float(np.mean(returns)),
        "median_return_pct": float(np.median(returns)),
        "cumulative_return_pct": float(cumulative_return),
        "max_drawdown_pct": float(drawdowns.min() if drawdowns.size else 0.0),
        "final_capital": float(final_capital),
        "execution_cost_pct": float(execution_cost_pct),
        "financing_cost_pct_per_day": float(financing_cost_pct_per_day),
    }


def _empty_metrics(
    starting_capital: float,
    considered: int = 0,
    execution_cost_pct: float = 0.0,
    financing_cost_pct_per_day: float = 0.0,
) -> dict[str, float]:
    return {
        "total_trades_considered": int(considered),
        "executed_trades": 0,
        "win_rate": 0.0,
        "avg_return_pct": 0.0,
        "median_return_pct": 0.0,
        "cumulative_return_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "final_capital": float(starting_capital),
        "execution_cost_pct": float(execution_cost_pct),
        "financing_cost_pct_per_day": float(financing_cost_pct_per_day),
    }


def _simulate_portfolio(
    trades: list[dict[str, object]],
    starting_capital: float,
    execution_cost_pct: float,
    max_concurrent: int,
    position_size_pct: float,
    capital_allocation_pct: float,
    financing_cost_pct_per_day: float,
) -> tuple[list[dict[str, object]], int, list[float], float]:
    enriched = _prepare_trades(trades)
    considered = len(enriched)
    if not enriched:
        return [], considered, [starting_capital], starting_capital

    open_positions: list[dict[str, object]] = []
    available_cash = starting_capital
    executed_records: list[dict[str, object]] = []
    equity_values: list[float] = [float(starting_capital)]

    def _close_positions(upto: pd.Timestamp) -> None:
        nonlocal available_cash
        changed = False
        remaining: list[dict[str, object]] = []
        for pos in open_positions:
            if pos["exit_ts"] <= upto:
                holding_days = max(int(pos["trade"].get("holding_days", 1)), 1)
                financing_drag = holding_days * financing_cost_pct_per_day
                net_return = pos["return_pct"] - execution_cost_pct - financing_drag
                payout = pos["capital"] * (1 + net_return)
                available_cash += payout
                executed_records.append(
                    {
                        **pos["trade"],
                        "position_capital": pos["capital"],
                        "net_return_pct": net_return,
                    }
                )
                changed = True
            else:
                remaining.append(pos)
        open_positions[:] = remaining
        if changed:
            invested = sum(pos["capital"] for pos in open_positions)
            equity_values.append(float(available_cash + invested))

    for trade in enriched:
        _close_positions(trade["_entry_ts"])
        if len(open_positions) >= max_concurrent:
            continue
        invested_capital = sum(pos["capital"] for pos in open_positions)
        total_equity = available_cash + invested_capital
        max_investable = total_equity * capital_allocation_pct - invested_capital
        if max_investable <= 0:
            continue
        desired_capital = total_equity * position_size_pct
        position_capital = min(desired_capital, max_investable, available_cash)
        if position_capital <= 0:
            continue
        open_positions.append(
            {
                "exit_ts": trade["_exit_ts"],
                "capital": position_capital,
                "return_pct": trade["return_pct"],
                "trade": {k: v for k, v in trade.items() if not k.startswith("_")},
            }
        )
        available_cash -= position_capital
        equity_values.append(float(available_cash + sum(pos["capital"] for pos in open_positions)))

    _close_positions(pd.Timestamp.max)
    final_capital = float(available_cash)
    if not equity_values:
        equity_values = [final_capital]
    return executed_records, considered, equity_values, final_capital


def _prepare_trades(trades: list[dict[str, object]]) -> list[dict[str, object]]:
    enriched: list[dict[str, object]] = []
    for trade in trades:
        try:
            entry_ts = pd.to_datetime(trade["entry_date"])
            exit_ts = pd.to_datetime(trade["exit_date"])
        except Exception:
            continue
        if pd.isna(entry_ts) or pd.isna(exit_ts) or exit_ts <= entry_ts:
            continue
        enriched.append({**trade, "_entry_ts": entry_ts, "_exit_ts": exit_ts})
    enriched.sort(key=lambda t: (t["_entry_ts"], t["_exit_ts"], t["ticker"]))
    return enriched


if __name__ == "__main__":
    main()
