"""Golden stress-test validation suite for Model 3 (Silent Guardian)."""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings
from src.models.guardian import SilentGuardian

GOLDEN_HEADLINES_PATH = Path("data/validation/golden_headlines.json")
VALIDATION_REPORT_PATH = (
    Path(settings.CLEANED_DATA_DIR) / "guardian_validation_report.csv"
)

STATUS_ORDER = ("GREEN", "YELLOW", "RED")

REPORT_CSV_FIELDNAMES = [
    "category",
    "title",
    "expected_status",
    "predicted_status",
    "threat_score",
    "top_label",
    "correct",
]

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


def load_golden_headlines(path: Path) -> list[dict[str, str]]:
    """Load curated validation headlines from a JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _safe_rate(numerator: int, denominator: int) -> float:
    """Compute a percentage ratio safely when the denominator may be zero."""
    if denominator == 0:
        return 0.0
    return (numerator / denominator) * 100.0


def save_validation_report(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write per-headline validation results to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def generate_confusion_matrix_chart(
    matrix: dict[tuple[str, str], int], output_path: Path
) -> Path:
    """Save a 3x3 Seaborn confusion matrix heatmap with plain-English cell labels."""
    counts_matrix = [
        [matrix[(expected, predicted)] for predicted in STATUS_ORDER]
        for expected in STATUS_ORDER
    ]
    annot_matrix = [
        [
            f"{matrix[(expected, predicted)]}\n{CONFUSION_CELL_LABELS[(expected, predicted)]}"
            for predicted in STATUS_ORDER
        ]
        for expected in STATUS_ORDER
    ]

    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    sns.heatmap(
        counts_matrix,
        annot=annot_matrix,
        fmt="",
        cmap="YlGnBu",
        cbar=True,
        linewidths=1.0,
        linecolor="white",
        xticklabels=list(STATUS_ORDER),
        yticklabels=list(STATUS_ORDER),
        annot_kws={"fontsize": 10, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Status", fontsize=11, fontweight="bold")
    ax.set_ylabel("Expected Status", fontsize=11, fontweight="bold")
    ax.set_title(
        "Silent Guardian — Golden Stress-Test Confusion Matrix",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_score_distribution_chart(
    rows: list[dict[str, Any]], output_path: Path
) -> Path:
    """Save a boxplot + stripplot of threat_score grouped by expected_status."""
    expected_values = [row["expected_status"] for row in rows]
    score_values = [float(row["threat_score"]) for row in rows]

    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    sns.boxplot(
        x=expected_values,
        y=score_values,
        order=list(STATUS_ORDER),
        hue=expected_values,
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
        x=expected_values,
        y=score_values,
        order=list(STATUS_ORDER),
        hue=expected_values,
        hue_order=list(STATUS_ORDER),
        palette=STATUS_PALETTE,
        dodge=False,
        legend=False,
        jitter=0.18,
        size=7,
        alpha=0.85,
        edgecolor="black",
        linewidth=0.6,
        ax=ax,
    )

    ax.axhline(
        settings.GUARDIAN_YELLOW_THRESHOLD,
        color="orange",
        linestyle="--",
        linewidth=1.8,
        label=f"YELLOW Threshold ({settings.GUARDIAN_YELLOW_THRESHOLD:.2f})",
    )
    ax.axhline(
        settings.GUARDIAN_RED_THRESHOLD,
        color="red",
        linestyle="--",
        linewidth=1.8,
        label=f"RED Threshold ({settings.GUARDIAN_RED_THRESHOLD:.2f})",
    )

    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Expected Status", fontsize=11, fontweight="bold")
    ax.set_ylabel("Guardian Threat Score", fontsize=11, fontweight="bold")
    ax.set_title(
        "Silent Guardian — Threat Score Distribution by Expected Status",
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


def _print_confusion_matrix(matrix: dict[tuple[str, str], int]) -> None:
    """Print an aligned 3x3 Expected vs Predicted confusion matrix."""
    print("\nConfusion Matrix (Rows = Expected, Cols = Predicted):")
    header = f"  {'Expected / Pred':<15} {'GREEN':>8} {'YELLOW':>8} {'RED':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for expected in STATUS_ORDER:
        counts = " ".join(
            f"{matrix[(expected, predicted)]:>8}" for predicted in STATUS_ORDER
        )
        print(f"  {expected:<15} {counts}")


def run_validation(
    golden_path: Path = GOLDEN_HEADLINES_PATH,
    report_path: Path = VALIDATION_REPORT_PATH,
    charts_dir: Path | None = None,
    guardian: SilentGuardian | None = None,
) -> dict[str, Any]:
    """Run SilentGuardian over golden_headlines.json, save CSV/charts, and print metrics."""
    if not golden_path.exists():
        print(f"Golden validation file not found: {golden_path}")
        sys.exit(1)

    dataset = load_golden_headlines(golden_path)
    if not dataset:
        print(f"Golden validation dataset is empty: {golden_path}")
        sys.exit(1)

    model = guardian if guardian is not None else SilentGuardian()
    print(
        f"Running Golden Stress-Test on {len(dataset)} headlines "
        f"with {settings.GUARDIAN_MODEL_NAME}..."
    )

    start_time = time.perf_counter()
    rows: list[dict[str, Any]] = []
    confusion: dict[tuple[str, str], int] = Counter()
    misclassified: list[dict[str, Any]] = []

    for entry in dataset:
        title = entry["title"]
        expected = entry["expected_status"]
        category = entry.get("category", "")
        scored = model.score_headline(title)
        predicted = scored["status"]
        is_correct = predicted == expected

        row = {
            "category": category,
            "title": title,
            "expected_status": expected,
            "predicted_status": predicted,
            "threat_score": scored["threat_score"],
            "top_label": scored["top_label"],
            "correct": is_correct,
        }
        rows.append(row)
        confusion[(expected, predicted)] += 1
        if not is_correct:
            misclassified.append(row)

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    save_validation_report(rows, report_path)

    resolved_charts_dir = (
        charts_dir if charts_dir is not None else Path(settings.GUARDIAN_CHARTS_DIR)
    )
    resolved_charts_dir.mkdir(parents=True, exist_ok=True)
    cm_chart_path = generate_confusion_matrix_chart(
        confusion, resolved_charts_dir / "guardian_confusion_matrix.png"
    )
    dist_chart_path = generate_score_distribution_chart(
        rows, resolved_charts_dir / "guardian_score_distribution.png"
    )

    total = len(rows)
    correct_count = sum(1 for row in rows if row["correct"])
    accuracy = _safe_rate(correct_count, total)

    expected_red = sum(confusion[("RED", pred)] for pred in STATUS_ORDER)
    red_recall = _safe_rate(confusion[("RED", "RED")], expected_red)
    red_safe_capture = _safe_rate(
        confusion[("RED", "RED")] + confusion[("RED", "YELLOW")],
        expected_red,
    )

    expected_green = sum(confusion[("GREEN", pred)] for pred in STATUS_ORDER)
    hard_neg_false_alarm = _safe_rate(
        confusion[("GREEN", "RED")] + confusion[("GREEN", "YELLOW")],
        expected_green,
    )

    print("\n=== Silent Guardian Golden Stress-Test Report ===")
    print(f"Total headlines          : {total}")
    print(f"Overall 3-class accuracy : {accuracy:.2f}% ({correct_count}/{total})")
    print(
        f"RED Recall               : {red_recall:.2f}% "
        f"({confusion[('RED', 'RED')]}/{expected_red})"
    )
    print(
        f"RED Safe-Capture Rate    : {red_safe_capture:.2f}% "
        f"({confusion[('RED', 'RED')] + confusion[('RED', 'YELLOW')]}/{expected_red})"
    )
    print(
        f"Hard-Negative False Alarm: {hard_neg_false_alarm:.2f}% "
        f"({confusion[('GREEN', 'RED')] + confusion[('GREEN', 'YELLOW')]}/{expected_green})"
    )
    print(f"Total runtime            : {elapsed_ms / 1000.0:.2f}s")
    print(f"Report saved to          : {report_path}")

    _print_confusion_matrix(confusion)

    print(f"\nMisclassified Headlines ({len(misclassified)}):")
    if not misclassified:
        print("  (none)")
    else:
        for idx, row in enumerate(misclassified, start=1):
            print(
                f"  {idx}. expected={row['expected_status']:<6} "
                f"predicted={row['predicted_status']:<6} "
                f"score={float(row['threat_score']):.4f} "
                f"({row['top_label']}) [{row['category']}] {row['title']}"
            )

    print("\nGenerated Validation Charts:")
    print(f"  - Confusion Matrix   : {cm_chart_path}")
    print(f"  - Score Distribution : {dist_chart_path}")

    return {
        "total": total,
        "accuracy": accuracy,
        "red_recall": red_recall,
        "red_safe_capture": red_safe_capture,
        "hard_negative_false_alarm": hard_neg_false_alarm,
        "confusion": confusion,
        "misclassified": misclassified,
        "charts": [str(cm_chart_path), str(dist_chart_path)],
    }


def main() -> None:
    """Entry point for running the Guardian Golden Stress-Test."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    run_validation()


if __name__ == "__main__":
    main()
