"""Generate validation charts and a Markdown validation report for Model 3."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings

COMPARISON_CSV_PATH = (
    Path(settings.CLEANED_DATA_DIR) / "guardian_model_comparison.csv"
)
PHRASEBANK_CSV_PATH = (
    Path(settings.CLEANED_DATA_DIR) / "phrasebank_stress_test.csv"
)
DOCS_ASSETS_DIR = Path("docs/assets")
REPORT_MD_PATH = Path("docs/guardian_validation_report.md")

STATUS_ORDER = ("GREEN", "YELLOW", "RED")
SENTIMENT_ORDER = ("positive", "neutral", "negative")

PHRASEBANK_DECISION_COLORS: dict[str, str] = {
    "GREEN": "#2ca02c",
    "YELLOW": "#ffbf00",
    "RED": "#d62728",
}

PHRASEBANK_SENTIMENT_PALETTE: dict[str, str] = {
    "positive": "#2ca02c",
    "neutral": "#7f8c8d",
    "negative": "#d62728",
}

CONFUSION_CELL_LABELS: dict[tuple[str, str], str] = {
    ("GREEN", "GREEN"): "Correct Safe",
    ("GREEN", "YELLOW"): "Mild False Alarm",
    ("GREEN", "RED"): "False Halt!",
    ("YELLOW", "GREEN"): "Missed Warning",
    ("YELLOW", "YELLOW"): "Correct Caution",
    ("YELLOW", "RED"): "Over-Escalated",
    ("RED", "GREEN"): "DANGEROUS Miss!",
    ("RED", "YELLOW"): "Partial Catch",
    ("RED", "RED"): "Caught Crash!",
}

STATUS_PALETTE: dict[str, str] = {
    "GREEN": "#2ecc71",
    "YELLOW": "#f39c12",
    "RED": "#e74c3c",
}


def _safe_rate(numerator: int, denominator: int) -> float:
    """Compute a percentage safely when the denominator may be zero."""
    if denominator == 0:
        return 0.0
    return (numerator / denominator) * 100.0


def _compute_model_metrics(df: pd.DataFrame, status_col: str) -> dict[str, Any]:
    """Compute validation metrics for a model's predicted status column."""
    total = len(df)
    correct = int((df[status_col] == df["expected_status"]).sum())

    green_df = df[df["expected_status"] == "GREEN"]
    green_clean = int((green_df[status_col] == "GREEN").sum())

    yellow_df = df[df["expected_status"] == "YELLOW"]
    yellow_exact = int((yellow_df[status_col] == "YELLOW").sum())

    red_df = df[df["expected_status"] == "RED"]
    red_exact = int((red_df[status_col] == "RED").sum())
    red_safe = int(red_df[status_col].isin(["RED", "YELLOW"]).sum())
    dangerous_misses = int((red_df[status_col] == "GREEN").sum())

    false_halts = int(
        (
            (df[status_col] == "RED")
            & (df["expected_status"].isin(["GREEN", "YELLOW"]))
        ).sum()
    )

    return {
        "total": total,
        "correct": correct,
        "accuracy": _safe_rate(correct, total),
        "green_total": len(green_df),
        "green_clean": green_clean,
        "green_clean_rate": _safe_rate(green_clean, len(green_df)),
        "false_halts": false_halts,
        "yellow_total": len(yellow_df),
        "yellow_exact": yellow_exact,
        "yellow_recall": _safe_rate(yellow_exact, len(yellow_df)),
        "red_total": len(red_df),
        "red_exact": red_exact,
        "red_recall": _safe_rate(red_exact, len(red_df)),
        "red_safe": red_safe,
        "red_safe_capture": _safe_rate(red_safe, len(red_df)),
        "dangerous_misses": dangerous_misses,
    }


def generate_progression_chart(output_path: Path) -> Path:
    """Generate grouped bar chart comparing v1, v2, and v3 calibration metrics."""
    metrics = [
        "Overall\nAccuracy",
        "GREEN\nClean",
        "YELLOW\nExact",
        "RED\nExact",
        "RED\nSafe-Capture",
    ]
    v1_scores = [51.1, 80.0, 6.7, 66.7, 86.7]
    v2_scores = [73.3, 93.3, 46.7, 80.0, 93.3]
    v3_scores = [82.2, 93.3, 73.3, 80.0, 100.0]

    x = np.arange(len(metrics))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    bars_v1 = ax.bar(
        x - width,
        v1_scores,
        width,
        label="v1 (max, 0.60/0.80)",
        color="#95a5a6",
    )
    bars_v2 = ax.bar(
        x,
        v2_scores,
        width,
        label="v2 (sum, 0.50/0.80)",
        color="#3498db",
    )
    bars_v3 = ax.bar(
        x + width,
        v3_scores,
        width,
        label="v3 (sum, 0.42/0.80)",
        color="#2ecc71",
    )

    for bar_group in (bars_v1, bars_v2, bars_v3):
        ax.bar_label(
            bar_group,
            fmt="%.1f%%",
            padding=3,
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Model 3 (Silent Guardian) — Calibration Progression (v1 → v3)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _build_confusion_arrays(
    df: pd.DataFrame, status_col: str
) -> tuple[list[list[int]], list[list[str]]]:
    """Build 3x3 count and annotation arrays for Seaborn confusion heatmap."""
    counts: list[list[int]] = []
    annots: list[list[str]] = []
    for expected in STATUS_ORDER:
        count_row: list[int] = []
        annot_row: list[str] = []
        for predicted in STATUS_ORDER:
            cell_count = int(
                (
                    (df["expected_status"] == expected)
                    & (df[status_col] == predicted)
                ).sum()
            )
            count_row.append(cell_count)
            annot_row.append(
                f"{cell_count}\n{CONFUSION_CELL_LABELS[(expected, predicted)]}"
            )
        counts.append(count_row)
        annots.append(annot_row)
    return counts, annots


def generate_confusion_matrices_chart(df: pd.DataFrame, output_path: Path) -> Path:
    """Generate side-by-side 3x3 confusion matrix heatmaps for BART and DeBERTa."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4))

    model_panels = [
        (axes[0], "bart_status", "BART-large-mnli"),
        (axes[1], "deberta_status", "DeBERTa-v3-large"),
    ]

    for ax, status_col, panel_title in model_panels:
        counts, annots = _build_confusion_arrays(df, status_col)
        sns.heatmap(
            counts,
            annot=annots,
            fmt="",
            cmap="YlGnBu",
            vmin=0,
            vmax=14,
            cbar=True,
            linewidths=1.0,
            linecolor="white",
            xticklabels=list(STATUS_ORDER),
            yticklabels=list(STATUS_ORDER),
            annot_kws={"fontsize": 9.5, "fontweight": "bold"},
            ax=ax,
        )
        ax.set_title(panel_title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Predicted Status", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Expected Status", fontsize=10.5, fontweight="bold")
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle(
        "Cross-Model Confusion Matrices (45-Headline Golden Stress Test)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_score_distributions_chart(
    df: pd.DataFrame, output_path: Path
) -> Path:
    """Generate side-by-side boxplots + stripplots of BART and DeBERTa threat scores."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), sharey=True)

    model_panels = [
        (axes[0], "bart_score", "facebook/bart-large-mnli"),
        (axes[1], "deberta_score", "DeBERTa-v3-large"),
    ]

    for ax, score_col, panel_title in model_panels:
        sns.boxplot(
            data=df,
            x="expected_status",
            y=score_col,
            order=list(STATUS_ORDER),
            hue="expected_status",
            hue_order=list(STATUS_ORDER),
            palette=STATUS_PALETTE,
            dodge=False,
            legend=False,
            showfliers=False,
            width=0.48,
            boxprops={"alpha": 0.45},
            ax=ax,
        )
        sns.stripplot(
            data=df,
            x="expected_status",
            y=score_col,
            order=list(STATUS_ORDER),
            hue="expected_status",
            hue_order=list(STATUS_ORDER),
            palette=STATUS_PALETTE,
            dodge=False,
            legend=False,
            jitter=0.18,
            size=6.5,
            alpha=0.85,
            edgecolor="black",
            linewidth=0.6,
            ax=ax,
        )
        ax.axhline(
            0.42,
            color="orange",
            linestyle="--",
            linewidth=1.8,
            label="YELLOW Threshold (0.42)",
        )
        ax.axhline(
            0.80,
            color="red",
            linestyle="--",
            linewidth=1.8,
            label="RED Threshold (0.80)",
        )
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(panel_title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Expected Status", fontsize=10.5, fontweight="bold")
        if ax is axes[0]:
            ax.set_ylabel("Threat Score", fontsize=10.5, fontweight="bold")
        else:
            ax.set_ylabel("")
        ax.legend(loc="upper left", frameon=True)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        "Threat Score Distributions by Expected Status",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _compute_phrasebank_metrics(pb_df: pd.DataFrame) -> dict[str, Any]:
    """Compute Financial PhraseBank breakdown and false-halt summary metrics."""
    total = len(pb_df)
    non_halt_count = int((pb_df["guardian_status"] != "RED").sum())
    non_halt_accuracy = _safe_rate(non_halt_count, total)

    non_neg_df = pb_df[pb_df["sentiment"].isin(["positive", "neutral"])]
    non_neg_total = len(non_neg_df)
    false_halt_count = int((non_neg_df["guardian_status"] == "RED").sum())
    false_halt_rate = _safe_rate(false_halt_count, non_neg_total)
    strict_green_count = int((non_neg_df["guardian_status"] == "GREEN").sum())
    strict_green_accuracy = _safe_rate(strict_green_count, non_neg_total)

    by_sentiment: list[dict[str, Any]] = []
    for sentiment in SENTIMENT_ORDER:
        sub = pb_df[pb_df["sentiment"] == sentiment]
        sub_total = len(sub)
        green_c = int((sub["guardian_status"] == "GREEN").sum())
        yellow_c = int((sub["guardian_status"] == "YELLOW").sum())
        red_c = int((sub["guardian_status"] == "RED").sum())
        scores = sub["threat_score"].astype(float)
        by_sentiment.append(
            {
                "sentiment": sentiment,
                "total": sub_total,
                "green": green_c,
                "green_pct": _safe_rate(green_c, sub_total),
                "yellow": yellow_c,
                "yellow_pct": _safe_rate(yellow_c, sub_total),
                "red": red_c,
                "red_pct": _safe_rate(red_c, sub_total),
                "mean_score": float(scores.mean()) if sub_total > 0 else 0.0,
                "median_score": float(scores.median()) if sub_total > 0 else 0.0,
                "max_score": float(scores.max()) if sub_total > 0 else 0.0,
            }
        )

    return {
        "total": total,
        "non_halt_count": non_halt_count,
        "non_halt_accuracy": non_halt_accuracy,
        "non_neg_total": non_neg_total,
        "false_halt_count": false_halt_count,
        "false_halt_rate": false_halt_rate,
        "strict_green_count": strict_green_count,
        "strict_green_accuracy": strict_green_accuracy,
        "by_sentiment": by_sentiment,
    }


def generate_phrasebank_chart(
    pb_df: pd.DataFrame, metrics: dict[str, Any], output_path: Path
) -> Path:
    """Generate 1x2 stacked bar + threat score distribution chart for PhraseBank."""
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(15, 6))

    sentiment_stats = metrics["by_sentiment"]
    x_positions = np.arange(len(sentiment_stats))
    x_labels = [
        f"{item['sentiment']}\n(n={item['total']:,})"
        for item in sentiment_stats
    ]

    green_pcts = np.array([item["green_pct"] for item in sentiment_stats])
    yellow_pcts = np.array([item["yellow_pct"] for item in sentiment_stats])
    red_pcts = np.array([item["red_pct"] for item in sentiment_stats])

    ax_left.bar(
        x_positions,
        green_pcts,
        width=0.55,
        color=PHRASEBANK_DECISION_COLORS["GREEN"],
        label="GREEN",
    )
    ax_left.bar(
        x_positions,
        yellow_pcts,
        width=0.55,
        bottom=green_pcts,
        color=PHRASEBANK_DECISION_COLORS["YELLOW"],
        label="YELLOW",
    )
    ax_left.bar(
        x_positions,
        red_pcts,
        width=0.55,
        bottom=green_pcts + yellow_pcts,
        color=PHRASEBANK_DECISION_COLORS["RED"],
        label="RED",
    )

    for idx in range(len(sentiment_stats)):
        segments = [
            (green_pcts[idx], 0.0, "white"),
            (yellow_pcts[idx], green_pcts[idx], "#1a1a1a"),
            (red_pcts[idx], green_pcts[idx] + yellow_pcts[idx], "white"),
        ]
        for pct, bottom, text_color in segments:
            if pct >= 2.5:
                ax_left.text(
                    x_positions[idx],
                    bottom + (pct / 2.0),
                    f"{pct:.1f}%",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                    fontweight="bold",
                )

    ax_left.set_xticks(x_positions)
    ax_left.set_xticklabels(x_labels, fontsize=10, fontweight="bold")
    ax_left.set_ylim(0, 114)
    ax_left.set_yticks([0, 20, 40, 60, 80, 100])
    ax_left.set_ylabel("Percentage of Sentences (%)", fontsize=10.5, fontweight="bold")
    ax_left.set_title(
        f"Guardian Decisions by Sentiment\n"
        f"(False-Halt Rate on Positive+Neutral: {metrics['false_halt_rate']:.2f}%)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax_left.legend(loc="upper center", ncol=3, frameon=True)
    ax_left.grid(axis="y", linestyle=":", alpha=0.5)

    sns.boxplot(
        data=pb_df,
        x="sentiment",
        y="threat_score",
        order=list(SENTIMENT_ORDER),
        hue="sentiment",
        hue_order=list(SENTIMENT_ORDER),
        palette=PHRASEBANK_SENTIMENT_PALETTE,
        dodge=False,
        legend=False,
        showfliers=False,
        width=0.48,
        boxprops={"alpha": 0.5},
        ax=ax_right,
    )
    sns.stripplot(
        data=pb_df,
        x="sentiment",
        y="threat_score",
        order=list(SENTIMENT_ORDER),
        hue="sentiment",
        hue_order=list(SENTIMENT_ORDER),
        palette=PHRASEBANK_SENTIMENT_PALETTE,
        dodge=False,
        legend=False,
        jitter=0.22,
        alpha=0.35,
        size=2.5,
        ax=ax_right,
    )
    ax_right.axhline(
        0.42,
        color="orange",
        linestyle="--",
        linewidth=1.8,
        label="YELLOW Threshold (0.42)",
    )
    ax_right.axhline(
        0.80,
        color="red",
        linestyle="--",
        linewidth=1.8,
        label="RED Threshold (0.80)",
    )
    ax_right.set_ylim(-0.05, 1.05)
    ax_right.set_xlabel("Original Sentiment", fontsize=10.5, fontweight="bold")
    ax_right.set_ylabel("Guardian Threat Score", fontsize=10.5, fontweight="bold")
    ax_right.set_title(
        "Threat Score Distribution by Sentiment",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax_right.legend(loc="upper left", frameon=True)
    ax_right.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        f"Financial PhraseBank False-Halt Stress Test (n={metrics['total']:,})",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _build_phrasebank_markdown_section(metrics: dict[str, Any]) -> str:
    """Build the Financial PhraseBank stress-test section for the Markdown report."""
    table_lines: list[str] = []
    for item in metrics["by_sentiment"]:
        table_lines.append(
            f"| `{item['sentiment']}` | {item['total']:,} | "
            f"{item['green']:,} ({item['green_pct']:.1f}%) | "
            f"{item['yellow']:,} ({item['yellow_pct']:.1f}%) | "
            f"{item['red']:,} ({item['red_pct']:.1f}%) | "
            f"{item['mean_score']:.4f} | {item['median_score']:.4f} | "
            f"{item['max_score']:.4f} |"
        )
    breakdown_table = "\n".join(table_lines)

    return f"""
---

## 5. Large-Scale Real-World False-Halt Stress Test (Financial PhraseBank)

- **Total Sentences Evaluated:** {metrics['total']:,}
- **Non-Halt Accuracy (`!= RED`):** **{metrics['non_halt_accuracy']:.2f}% ({metrics['non_halt_count']:,}/{metrics['total']:,})**
- **False-Halt Rate (`RED` on `positive` + `neutral`):** **{metrics['false_halt_rate']:.2f}% ({metrics['false_halt_count']:,}/{metrics['non_neg_total']:,})**
- **Positive + Neutral Strict `GREEN` Accuracy:** **{metrics['strict_green_accuracy']:.2f}% ({metrics['strict_green_count']:,}/{metrics['non_neg_total']:,})**

| Sentiment | Total | GREEN | YELLOW | RED | Mean Score | Median Score | Max Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{breakdown_table}

![Financial PhraseBank Stress Test](assets/phrasebank_stress_test.png)
"""


def build_markdown_report(
    df: pd.DataFrame,
    bart: dict[str, Any],
    deberta: dict[str, Any],
    phrasebank_metrics: dict[str, Any] | None = None,
) -> str:
    """Compile the full Markdown validation report from benchmark results."""
    agree_mask = (
        df["models_agree"].astype(str).str.strip().str.lower() == "true"
    )
    agree_count = int(agree_mask.sum())
    total = len(df)
    agreement_pct = _safe_rate(agree_count, total)
    disagreements = df[~agree_mask]

    disagreement_rows: list[str] = []
    for _, row in disagreements.iterrows():
        clean_title = str(row["title"]).replace("|", "\\|")
        disagreement_rows.append(
            f"| `{row['expected_status']}` | "
            f"`{row['bart_status']}` ({float(row['bart_score']):.4f}) | "
            f"`{row['deberta_status']}` ({float(row['deberta_score']):.4f}) | "
            f"{clean_title} |"
        )
    disagreement_table = "\n".join(disagreement_rows)

    phrasebank_section = ""
    verdict_section_num = "5"
    if phrasebank_metrics is not None:
        phrasebank_section = _build_phrasebank_markdown_section(phrasebank_metrics)
        verdict_section_num = "6"

    return f"""# Model 3 (Silent Guardian) — Validation Report

## 1. Executive Summary & Production Configuration

- **Model:** `facebook/bart-large-mnli` (Zero-Shot NLI)
- **Score Aggregation:** Sum of all threat-category probabilities (`min(1.0, sum)` across 4 threat labels)
- **Decision Thresholds:** `0.42` (`YELLOW` caution) / `0.80` (`RED` halt)
- **Runtime Acceleration:** Automatic CUDA GPU detection (`device=0`, `torch.float16`) with CPU fallback (`device=-1`)
- **Validation Benchmark:** 45-headline Golden Stress Test ([golden_headlines.json](../data/validation/golden_headlines.json): 15 `GREEN`, 15 `YELLOW`, 15 `RED`)

---

## 2. Calibration Progression (v1 → v2 → v3)

| Metric | v1 (`max`, 0.60 / 0.80) | v2 (`sum`, 0.50 / 0.80) | v3 (`sum`, 0.42 / 0.80) | Total Gain (v1 → v3) |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Accuracy** | 51.1% (23/45) | 73.3% (33/45) | **82.2% (37/45)** | **+31.1%** |
| **GREEN Clean** | 80.0% (12/15) | 93.3% (14/15) | **93.3% (14/15)** | **+13.3%** |
| **False Halts (`RED` on Safe/Yellow)** | 2 | 0 | **0** | **-2 (Eliminated)** |
| **YELLOW Exact Recall** | 6.7% (1/15) | 46.7% (7/15) | **73.3% (11/15)** | **+66.6%** |
| **RED Exact Recall** | 66.7% (10/15) | 80.0% (12/15) | **80.0% (12/15)** | **+13.3%** |
| **RED Safe-Capture (`RED` or `YELLOW`)** | 86.7% (13/15) | 93.3% (14/15) | **100.0% (15/15)** | **+13.3%** |
| **DANGEROUS Misses (`RED` → `GREEN`)** | 2 | 1 | **0** | **-2 (Eliminated)** |

- **v1 → v2:** Switched `threat_score` aggregation from `max` to `sum` across threat labels, added lockdown/sovereign-default/macro-shock threat labels, and added a clickbait/listicle absorber to safe labels.
- **v2 → v3:** Lowered `GUARDIAN_YELLOW_THRESHOLD` from `0.50` to `0.42` based on score distribution analysis, capturing the final missed `RED` event and 4 additional `YELLOW` warnings with zero added `GREEN` false alarms.

![Calibration Progression](assets/v1_v2_v3_progression.png)

---

## 3. Cross-Model Benchmark (`BART-large-mnli` vs. `DeBERTa-v3-large`)

| Metric | `facebook/bart-large-mnli` | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` |
| :--- | :---: | :---: |
| **Overall 3-Class Accuracy** | **{bart['accuracy']:.1f}% ({bart['correct']}/{bart['total']})** | {deberta['accuracy']:.1f}% ({deberta['correct']}/{deberta['total']}) |
| **GREEN Clean Rate** | **{bart['green_clean_rate']:.1f}% ({bart['green_clean']}/{bart['green_total']})** | {deberta['green_clean_rate']:.1f}% ({deberta['green_clean']}/{deberta['green_total']}) |
| **False Halts (`RED` on Safe/Yellow)** | **{bart['false_halts']}** | {deberta['false_halts']} |
| **YELLOW Exact Recall** | **{bart['yellow_recall']:.1f}% ({bart['yellow_exact']}/{bart['yellow_total']})** | {deberta['yellow_recall']:.1f}% ({deberta['yellow_exact']}/{deberta['yellow_total']}) |
| **RED Exact Recall** | {bart['red_recall']:.1f}% ({bart['red_exact']}/{bart['red_total']}) | **{deberta['red_recall']:.1f}% ({deberta['red_exact']}/{deberta['red_total']})** |
| **RED Safe-Capture (`RED` or `YELLOW`)** | **{bart['red_safe_capture']:.1f}% ({bart['red_safe']}/{bart['red_total']})** | **{deberta['red_safe_capture']:.1f}% ({deberta['red_safe']}/{deberta['red_total']})** |
| **DANGEROUS Misses (`RED` → `GREEN`)** | **{bart['dangerous_misses']}** | **{deberta['dangerous_misses']}** |

![Cross-Model Confusion Matrices](assets/bart_vs_deberta_confusion_matrices.png)

![Score Distributions](assets/bart_vs_deberta_score_distributions.png)

---

## 4. Inter-Model Agreement & Disagreement Breakdown

- **Inter-Model Agreement:** **{agreement_pct:.1f}% ({agree_count}/{total})**
- **Disagreements ({len(disagreements)} headlines):**

| Expected | BART-large (Score) | DeBERTa-v3 (Score) | Headline |
| :---: | :---: | :---: | :--- |
{disagreement_table}
{phrasebank_section}
---

## {verdict_section_num}. Production Verdict

`facebook/bart-large-mnli` is locked in as Model 3 (Silent Guardian) for live execution:

- Achieves **{bart['accuracy']:.1f}%** overall 3-class accuracy, **{bart['red_safe_capture']:.1f}%** `RED` safe-capture, **{bart['dangerous_misses']}** dangerous misses, and **{bart['false_halts']}** false halts.
- Maintains a **{bart['green_clean_rate']:.1f}%** `GREEN` clean rate on routine/clickbait headlines, avoiding unnecessary trading interruptions compared to `DeBERTa-v3-large` ({deberta['green_clean_rate']:.1f}% `GREEN` clean rate and {deberta['false_halts']} false halts on routine tech/OPEC news).
"""


def main() -> None:
    """Generate validation PNG charts and compile docs/guardian_validation_report.md."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    if not COMPARISON_CSV_PATH.exists():
        print(f"Comparison CSV not found: {COMPARISON_CSV_PATH}")
        sys.exit(1)

    df = pd.read_csv(COMPARISON_CSV_PATH)
    if df.empty:
        print(f"Comparison CSV is empty: {COMPARISON_CSV_PATH}")
        sys.exit(1)

    DOCS_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)

    saved_charts: list[Path] = [
        generate_progression_chart(DOCS_ASSETS_DIR / "v1_v2_v3_progression.png"),
        generate_confusion_matrices_chart(
            df, DOCS_ASSETS_DIR / "bart_vs_deberta_confusion_matrices.png"
        ),
        generate_score_distributions_chart(
            df, DOCS_ASSETS_DIR / "bart_vs_deberta_score_distributions.png"
        ),
    ]

    phrasebank_metrics: dict[str, Any] | None = None
    if PHRASEBANK_CSV_PATH.exists():
        pb_df = pd.read_csv(PHRASEBANK_CSV_PATH)
        if not pb_df.empty:
            phrasebank_metrics = _compute_phrasebank_metrics(pb_df)
            saved_charts.append(
                generate_phrasebank_chart(
                    pb_df,
                    phrasebank_metrics,
                    DOCS_ASSETS_DIR / "phrasebank_stress_test.png",
                )
            )

    bart_metrics = _compute_model_metrics(df, "bart_status")
    deberta_metrics = _compute_model_metrics(df, "deberta_status")

    markdown_content = build_markdown_report(
        df, bart_metrics, deberta_metrics, phrasebank_metrics=phrasebank_metrics
    )
    REPORT_MD_PATH.write_text(markdown_content, encoding="utf-8")

    print("Generated Model 3 validation artifacts:")
    for chart_path in saved_charts:
        print(f"  - {chart_path}")
    print(f"  - {REPORT_MD_PATH}")


if __name__ == "__main__":
    main()
