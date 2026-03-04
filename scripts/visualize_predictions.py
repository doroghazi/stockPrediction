"""Utility to visualize model prediction errors."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize stock predictor outputs")
    parser.add_argument("--input", required=True, help="CSV file produced by --predictions-output")
    parser.add_argument(
        "--output-dir",
        default="reports/plots",
        help="Directory to write visualizations (default: reports/plots)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing predictions file: {input_path}")
    df = pd.read_csv(input_path)
    required_cols = {"y_true", "y_pred"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Input must contain columns: {', '.join(sorted(required_cols))}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _scatter_true_vs_pred(df, output_dir / "true_vs_pred.png")
    if "ticker" in df.columns:
        _residual_boxplot(df, output_dir / "residuals_by_ticker.png")



def _scatter_true_vs_pred(df: pd.DataFrame, path: Path) -> None:
    plt.figure(figsize=(6, 6))
    plt.scatter(df["y_true"], df["y_pred"], alpha=0.3, edgecolor="none")
    lims = [float(df[["y_true", "y_pred"]].min().min()), float(df[["y_true", "y_pred"]].max().max())]
    plt.plot(lims, lims, "k--", linewidth=1)
    plt.xlabel("Actual return")
    plt.ylabel("Predicted return")
    plt.title("Predicted vs. actual returns")
    plt.grid(True, linestyle=":", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def _residual_boxplot(df: pd.DataFrame, path: Path) -> None:
    residuals = df["y_pred"] - df["y_true"]
    plot_df = pd.DataFrame({"ticker": df["ticker"], "residual": residuals})
    order = plot_df.groupby("ticker")["residual"].mean().sort_values().index.tolist()

    plt.figure(figsize=(8, 4))
    plot_df.boxplot(column="residual", by="ticker", positions=range(len(order)), labels=order)
    plt.axhline(0.0, color="k", linestyle="--", linewidth=1)
    plt.suptitle("")
    plt.title("Residuals by ticker")
    plt.xlabel("Ticker")
    plt.ylabel("Prediction error (y_pred - y_true)")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
