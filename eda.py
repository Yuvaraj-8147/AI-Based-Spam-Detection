"""Exploratory Data Analysis (EDA) computation and visualization utilities."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for CLI and Streamlit
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from preprocessing import get_eda_stopwords, tokenize_for_eda
from utils import FIGURES_DIR, REPORTS_DIR, ensure_directories, save_json

SNS_PALETTE = {"ham": "#2E86AB", "spam": "#D64550"}


def compute_eda_summary(
    raw_meta: dict[str, Any],
    clean_df: pd.DataFrame,
    clean_stats: dict[str, Any],
    top_n: int = 15,
) -> dict[str, Any]:
    """Compute all required EDA statistics dynamically from the loaded dataset."""
    df = clean_df.copy()
    df["char_len"] = df["message"].str.len()
    df["word_count"] = df["message"].str.split().str.len()

    total_messages = int(len(df))
    spam_df = df[df["label"] == "spam"]
    ham_df = df[df["label"] == "ham"]

    spam_count = int(len(spam_df))
    ham_count = int(len(ham_df))
    spam_to_ham_ratio = float(spam_count / ham_count) if ham_count > 0 else 0.0
    spam_pct = float((spam_count / total_messages) * 100) if total_messages > 0 else 0.0
    ham_pct = float((ham_count / total_messages) * 100) if total_messages > 0 else 0.0

    # Separate EDA tokenization (lowercase + stopword removal)
    stop_words = get_eda_stopwords()
    spam_tokens = [
        tok for msg in spam_df["message"] for tok in tokenize_for_eda(msg, stop_words)
    ]
    ham_tokens = [
        tok for msg in ham_df["message"] for tok in tokenize_for_eda(msg, stop_words)
    ]

    top_spam_words = [
        {"word": word, "count": int(count)}
        for word, count in Counter(spam_tokens).most_common(top_n)
    ]
    top_ham_words = [
        {"word": word, "count": int(count)}
        for word, count in Counter(ham_tokens).most_common(top_n)
    ]

    def _length_stats(sub: pd.DataFrame) -> dict[str, float]:
        if sub.empty:
            return {
                "avg_chars": 0.0,
                "median_chars": 0.0,
                "min_chars": 0.0,
                "max_chars": 0.0,
                "std_chars": 0.0,
                "avg_words": 0.0,
                "median_words": 0.0,
            }
        return {
            "avg_chars": round(float(sub["char_len"].mean()), 2),
            "median_chars": round(float(sub["char_len"].median()), 2),
            "min_chars": int(sub["char_len"].min()),
            "max_chars": int(sub["char_len"].max()),
            "std_chars": round(float(sub["char_len"].std(ddof=1)), 2),
            "avg_words": round(float(sub["word_count"].mean()), 2),
            "median_words": round(float(sub["word_count"].median()), 2),
        }

    overall_stats = _length_stats(df)
    spam_length_stats = _length_stats(spam_df)
    ham_length_stats = _length_stats(ham_df)

    observations = [
        (
            f"The raw dataset contains {raw_meta['raw_total_rows']:,} messages "
            f"({raw_meta['raw_ham_count']:,} Ham, {raw_meta['raw_spam_count']:,} Spam). "
            f"After removing {clean_stats['missing_or_invalid_removed']} missing/invalid rows "
            f"and {clean_stats['duplicates_removed']:,} duplicate messages, "
            f"{total_messages:,} unique messages remain."
        ),
        (
            f"The dataset is class-imbalanced: Spam accounts for {spam_pct:.2f}% "
            f"({spam_count:,} messages) and Ham accounts for {ham_pct:.2f}% "
            f"({ham_count:,} messages), giving a Spam-to-Ham ratio of "
            f"{spam_to_ham_ratio:.4f} (about 1:{round(ham_count / max(spam_count, 1), 1)})."
        ),
        (
            f"Spam messages are substantially longer on average ({spam_length_stats['avg_chars']:.1f} "
            f"characters / {spam_length_stats['avg_words']:.1f} words) than Ham messages "
            f"({ham_length_stats['avg_chars']:.1f} characters / {ham_length_stats['avg_words']:.1f} words), "
            f"reflecting promotional calls-to-action, URLs, and prize claims."
        ),
        (
            "Frequent Spam terms center on urgency, rewards, and contact instructions "
            f"({', '.join(item['word'] for item in top_spam_words[:5])}), whereas Ham messages "
            f"reflect everyday conversational phrases ({', '.join(item['word'] for item in top_ham_words[:5])})."
        ),
    ]

    summary = {
        "raw_dataset": raw_meta,
        "cleaning_stats": clean_stats,
        "cleaned_dataset": {
            "total_messages": total_messages,
            "spam_messages": spam_count,
            "ham_messages": ham_count,
            "spam_percentage": round(spam_pct, 2),
            "ham_percentage": round(ham_pct, 2),
            "spam_to_ham_ratio": round(spam_to_ham_ratio, 4),
        },
        "length_stats": {
            "overall": overall_stats,
            "spam": spam_length_stats,
            "ham": ham_length_stats,
        },
        "top_spam_words": top_spam_words,
        "top_ham_words": top_ham_words,
        "observations": observations,
    }
    return summary


def generate_eda_figures(
    clean_df: pd.DataFrame,
    eda_summary: dict[str, Any],
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, str]:
    """Create and save clean Matplotlib/Seaborn figures for EDA."""
    ensure_directories()
    sns.set_theme(style="whitegrid", context="notebook")

    df = clean_df.copy()
    df["char_len"] = df["message"].str.len()
    df["word_count"] = df["message"].str.split().str.len()

    paths: dict[str, str] = {}

    # 1. Class distribution plot
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df["label"].value_counts().reindex(["ham", "spam"])
    colors = [SNS_PALETTE["ham"], SNS_PALETTE["spam"]]
    bars = ax.bar(["Ham (Not Spam)", "Spam"], counts.values, color=colors, width=0.55)
    total = counts.sum()
    for bar, count in zip(bars, counts.values):
        pct = (count / total) * 100 if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{int(count):,} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("SMS Class Distribution (Cleaned Dataset)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Messages")
    ax.set_ylim(0, max(counts.values) * 1.15)
    fig.tight_layout()
    class_path = figures_dir / "class_distribution.png"
    fig.savefig(class_path, dpi=180)
    plt.close(fig)
    paths["class_distribution"] = str(class_path)

    # 2. Message length distribution (char length histogram + boxplot)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, name in [("ham", "Ham"), ("spam", "Spam")]:
        subset = df[df["label"] == label]["char_len"]
        axes[0].hist(
            subset,
            bins=40,
            alpha=0.65,
            label=f"{name} (mean={subset.mean():.1f})",
            color=SNS_PALETTE[label],
            density=True,
        )
    axes[0].set_title("Character Length Density (Ham vs. Spam)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Message Length (Characters)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    sns.boxplot(
        data=df,
        x="label",
        y="char_len",
        order=["ham", "spam"],
        hue="label",
        palette=SNS_PALETTE,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Character Length Spread by Class", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Characters")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Ham", "Spam"])
    fig.tight_layout()
    len_path = figures_dir / "message_length_distribution.png"
    fig.savefig(len_path, dpi=180)
    plt.close(fig)
    paths["message_length_distribution"] = str(len_path)

    # 3. Most frequent words comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    spam_words = pd.DataFrame(eda_summary["top_spam_words"])
    ham_words = pd.DataFrame(eda_summary["top_ham_words"])

    if not spam_words.empty:
        spam_plot = spam_words.iloc[::-1]
        axes[0].barh(spam_plot["word"], spam_plot["count"], color=SNS_PALETTE["spam"])
        axes[0].set_title("Top Frequent Words in Spam SMS", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Frequency")
    if not ham_words.empty:
        ham_plot = ham_words.iloc[::-1]
        axes[1].barh(ham_plot["word"], ham_plot["count"], color=SNS_PALETTE["ham"])
        axes[1].set_title("Top Frequent Words in Ham SMS", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Frequency")

    fig.tight_layout()
    words_path = figures_dir / "top_words_comparison.png"
    fig.savefig(words_path, dpi=180)
    plt.close(fig)
    paths["top_words_comparison"] = str(words_path)

    return paths


def run_eda(
    raw_meta: dict[str, Any],
    clean_df: pd.DataFrame,
    clean_stats: dict[str, Any],
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Execute full EDA computation, generate charts, and save JSON summary."""
    summary = compute_eda_summary(raw_meta, clean_df, clean_stats)
    figure_paths = generate_eda_figures(clean_df, summary, figures_dir=figures_dir)
    summary["figure_paths"] = figure_paths
    save_json(summary, reports_dir / "eda_summary.json")
    return summary
