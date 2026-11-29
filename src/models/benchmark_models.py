"""Head-to-head GPU/CPU benchmark comparing BART-large and DeBERTa-v3-large for Model 3."""

from __future__ import annotations

import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import pipeline

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings
from src.models.guardian import SilentGuardian

GOLDEN_HEADLINES_PATH = Path("data/validation/golden_headlines.json")
COMPARISON_OUTPUT_PATH = (
    Path(settings.CLEANED_DATA_DIR) / "guardian_model_comparison.csv"
)

MODELS_TO_BENCHMARK: list[tuple[str, str]] = [
    ("bart", "facebook/bart-large-mnli"),
    ("deberta", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"),
]

COMPARISON_CSV_FIELDNAMES = [
    "category",
    "title",
    "expected_status",
    "bart_status",
    "bart_score",
    "deberta_status",
    "deberta_score",
    "models_agree",
]


def _safe_rate(numerator: int, denominator: int) -> float:
    """Compute percentage safely when denominator may be zero."""
    if denominator == 0:
        return 0.0
    return (numerator / denominator) * 100.0


def load_golden_headlines(path: Path) -> list[dict[str, str]]:
    """Load golden stress-test headlines from JSON."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def evaluate_model(
    model_name: str,
    dataset: list[dict[str, str]],
    device: int,
) -> dict[str, Any]:
    """Run a zero-shot model inside SilentGuardian across all golden headlines."""
    pipeline_kwargs: dict[str, Any] = {
        "model": model_name,
        "device": device,
    }
    if device == 0:
        pipeline_kwargs["dtype"] = torch.float16

    print(f"Loading {model_name}...")
    classifier = pipeline("zero-shot-classification", **pipeline_kwargs)
    guardian = SilentGuardian(classifier=classifier)

    predictions: list[dict[str, Any]] = []
    start_time = time.perf_counter()
    for entry in dataset:
        scored = guardian.score_headline(entry["title"])
        predictions.append(
            {
                "expected": entry["expected_status"],
                "predicted": scored["status"],
                "threat_score": scored["threat_score"],
            }
        )
    total_seconds = time.perf_counter() - start_time
    avg_ms = (total_seconds * 1000.0) / len(dataset)

    del guardian
    del classifier
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total = len(predictions)
    correct = sum(1 for item in predictions if item["predicted"] == item["expected"])

    expected_green = [item for item in predictions if item["expected"] == "GREEN"]
    green_clean = sum(1 for item in expected_green if item["predicted"] == "GREEN")

    expected_yellow = [item for item in predictions if item["expected"] == "YELLOW"]
    yellow_recall = sum(
        1 for item in expected_yellow if item["predicted"] == "YELLOW"
    )

    expected_red = [item for item in predictions if item["expected"] == "RED"]
    red_recall = sum(1 for item in expected_red if item["predicted"] == "RED")
    red_safe_capture = sum(
        1 for item in expected_red if item["predicted"] in ("RED", "YELLOW")
    )
    dangerous_misses = sum(
        1 for item in expected_red if item["predicted"] == "GREEN"
    )

    false_halts = sum(
        1
        for item in predictions
        if item["predicted"] == "RED" and item["expected"] in ("GREEN", "YELLOW")
    )

    return {
        "model_name": model_name,
        "predictions": predictions,
        "total_seconds": total_seconds,
        "avg_ms": avg_ms,
        "accuracy": _safe_rate(correct, total),
        "green_clean_rate": _safe_rate(green_clean, len(expected_green)),
        "false_halts": false_halts,
        "yellow_recall": _safe_rate(yellow_recall, len(expected_yellow)),
        "red_recall": _safe_rate(red_recall, len(expected_red)),
        "red_safe_capture": _safe_rate(red_safe_capture, len(expected_red)),
        "dangerous_misses": dangerous_misses,
    }


def save_comparison_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Save side-by-side per-headline comparison to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COMPARISON_CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def print_comparison_table(
    bart_metrics: dict[str, Any], deberta_metrics: dict[str, Any]
) -> None:
    """Print a clean side-by-side comparison table of both models."""
    table_rows = [
        (
            "Total Runtime (s)",
            f"{bart_metrics['total_seconds']:.2f}s",
            f"{deberta_metrics['total_seconds']:.2f}s",
        ),
        (
            "Avg Latency (ms/headline)",
            f"{bart_metrics['avg_ms']:.2f} ms",
            f"{deberta_metrics['avg_ms']:.2f} ms",
        ),
        (
            "Overall 3-Class Accuracy",
            f"{bart_metrics['accuracy']:.1f}%",
            f"{deberta_metrics['accuracy']:.1f}%",
        ),
        (
            "GREEN Clean Rate",
            f"{bart_metrics['green_clean_rate']:.1f}%",
            f"{deberta_metrics['green_clean_rate']:.1f}%",
        ),
        (
            "False Halts (RED on Safe/Yel)",
            str(bart_metrics["false_halts"]),
            str(deberta_metrics["false_halts"]),
        ),
        (
            "YELLOW Exact Recall",
            f"{bart_metrics['yellow_recall']:.1f}%",
            f"{deberta_metrics['yellow_recall']:.1f}%",
        ),
        (
            "RED Exact Recall",
            f"{bart_metrics['red_recall']:.1f}%",
            f"{deberta_metrics['red_recall']:.1f}%",
        ),
        (
            "RED Safe-Capture (RED/YEL)",
            f"{bart_metrics['red_safe_capture']:.1f}%",
            f"{deberta_metrics['red_safe_capture']:.1f}%",
        ),
        (
            "Dangerous Misses (RED->GRN)",
            str(bart_metrics["dangerous_misses"]),
            str(deberta_metrics["dangerous_misses"]),
        ),
    ]

    print("\n=== Head-to-Head Guardian Model Comparison ===")
    header = f"{'Metric':<32} | {'BART-large-mnli':>18} | {'DeBERTa-v3-large':>18}"
    print(header)
    print("-" * len(header))
    for metric, bart_val, deb_val in table_rows:
        print(f"{metric:<32} | {bart_val:>18} | {deb_val:>18}")


def run_benchmark(
    golden_path: Path = GOLDEN_HEADLINES_PATH,
    output_path: Path = COMPARISON_OUTPUT_PATH,
) -> None:
    """Execute head-to-head comparison and write CSV and terminal summary."""
    if not golden_path.exists():
        print(f"Golden validation file not found: {golden_path}")
        sys.exit(1)

    dataset = load_golden_headlines(golden_path)
    if not dataset:
        print(f"Golden validation dataset is empty: {golden_path}")
        sys.exit(1)

    device = 0 if torch.cuda.is_available() else -1
    if device == 0:
        device_desc = f"GPU ({torch.cuda.get_device_name(0)}, float16)"
    else:
        device_desc = "CPU (float32)"

    print(
        f"Running benchmark on {device_desc} across {len(dataset)} headlines using "
        f"YELLOW>={settings.GUARDIAN_YELLOW_THRESHOLD:.2f}, "
        f"RED>={settings.GUARDIAN_RED_THRESHOLD:.2f}...\n"
    )

    results_by_key: dict[str, dict[str, Any]] = {}
    for key, model_name in MODELS_TO_BENCHMARK:
        results_by_key[key] = evaluate_model(model_name, dataset, device=device)

    bart_res = results_by_key["bart"]
    deberta_res = results_by_key["deberta"]

    csv_rows: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    agree_count = 0

    for entry, bart_pred, deb_pred in zip(
        dataset, bart_res["predictions"], deberta_res["predictions"]
    ):
        models_agree = bart_pred["predicted"] == deb_pred["predicted"]
        if models_agree:
            agree_count += 1

        row = {
            "category": entry.get("category", ""),
            "title": entry["title"],
            "expected_status": entry["expected_status"],
            "bart_status": bart_pred["predicted"],
            "bart_score": bart_pred["threat_score"],
            "deberta_status": deb_pred["predicted"],
            "deberta_score": deb_pred["threat_score"],
            "models_agree": models_agree,
        }
        csv_rows.append(row)
        if not models_agree:
            disagreements.append(row)

    save_comparison_csv(csv_rows, output_path)
    print_comparison_table(bart_res, deberta_res)

    agreement_pct = _safe_rate(agree_count, len(dataset))
    print(f"\nInter-Model Agreement: {agreement_pct:.1f}% ({agree_count}/{len(dataset)})")
    print(f"Comparison CSV saved : {output_path}")

    print(f"\nHeadlines Where Models Disagreed ({len(disagreements)}):")
    if not disagreements:
        print("  (none)")
    else:
        for idx, row in enumerate(disagreements, start=1):
            print(
                f"  {idx}. expected={row['expected_status']:<6} "
                f"bart={row['bart_status']:<6} ({float(row['bart_score']):.4f}) "
                f"deberta={row['deberta_status']:<6} ({float(row['deberta_score']):.4f}) "
                f"[{row['category']}] {row['title']}"
            )


def main() -> None:
    """Entry point for the head-to-head Guardian model comparison benchmark."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    run_benchmark()


if __name__ == "__main__":
    main()
