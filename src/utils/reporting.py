"""Formatting and plotting utilities for consistent notebook benchmark tables & figures."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


def to_markdown_table(
    rows: Sequence[dict[str, Any]] | pd.DataFrame,
    floatfmt: str = ".2f",
) -> str:
    """Render a list of dicts or DataFrame as a clean GitHub-flavored Markdown table."""
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if df.empty:
        return "_No records to display._"
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        return df.to_string(index=False)


def plot_latency_pareto(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    label_col: str,
    title: str,
    xlabel: str,
    ylabel: str,
    figsize: tuple[float, float] = (8.0, 4.8),
) -> plt.Figure:
    """Plot a labelled scatter chart (e.g. VRAM vs Throughput or TTFT vs TPOT)."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(df[x_col], df[y_col], s=90, alpha=0.85, edgecolors="black", linewidths=0.8)
    for _, row in df.iterrows():
        ax.annotate(
            str(row[label_col]),
            (row[x_col], row[y_col]),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=9,
        )
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_ablation_bars(
    df: pd.DataFrame,
    category_col: str,
    metric_cols: list[str],
    title: str,
    ylabel: str,
    figsize: tuple[float, float] = (9.0, 4.5),
) -> plt.Figure:
    """Grouped bar chart for ablation comparisons (e.g. Recall@5 & MRR across RAG pipelines)."""
    fig, ax = plt.subplots(figsize=figsize)
    plot_df = df.set_index(category_col)[metric_cols]
    plot_df.plot(kind="bar", ax=ax, edgecolor="black", linewidth=0.6)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    fig.tight_layout()
    return fig
