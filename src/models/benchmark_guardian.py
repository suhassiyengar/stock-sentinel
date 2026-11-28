"""Standalone CPU benchmark comparing pretrained models for Model 3 (Silent Guardian)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import pipeline

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings

CLEANED_INPUT_FILENAME = "global_news_cleaned.jsonl"
BART_EVAL_OUTPUT_FILENAME = "bart_full_eval.csv"

RED_THRESHOLD = 0.80
YELLOW_THRESHOLD = 0.55

MODEL_SPECS: dict[str, tuple[str, str]] = {
    "deberta_small": (
        "zero-shot-classification",
        "MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c",
    ),
    "bart_large": (
        "zero-shot-classification",
        "facebook/bart-large-mnli",
    ),
    "finbert": (
        "text-classification",
        "ProsusAI/finbert",
    ),
}

BENCHMARK_CSV_FIELDNAMES = [
    "source",
    "title",
    "deberta_label",
    "deberta_threat_score",
    "bart_label",
    "bart_threat_score",
    "finbert_label",
    "finbert_score",
]

BART_EVAL_CSV_FIELDNAMES = [
    "source",
    "title",
    "bart_label",
    "bart_threat_score",
    "status",
]


def load_cleaned_items(input_path: Path, limit: int) -> list[dict[str, Any]]:
    """Load cleaned news records from JSONL, optionally capped by limit (> 0)."""
    items: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                items.append(json.loads(stripped))

    if limit > 0:
        return items[:limit]
    return items


def _build_cpu_pipeline(task: str, model_name: str):
    """Instantiate a Hugging Face CPU pipeline."""
    return pipeline(task, model=model_name, device=-1)


def _classify_status(threat_score: float) -> str:
    """Map threat score to RED (>0.80), YELLOW (0.55-0.80), or GREEN (<0.55)."""
    if threat_score > RED_THRESHOLD:
        return "RED"
    if threat_score >= YELLOW_THRESHOLD:
        return "YELLOW"
    return "GREEN"


def run_zero_shot_model(
    model_key: str,
    model_name: str,
    texts: list[str],
    candidate_labels: list[str],
) -> tuple[list[dict[str, Any]], float]:
    """Run a zero-shot classification pipeline on CPU and return predictions + avg ms."""
    threat_labels = set(candidate_labels[:3])
    print(f"Loading {model_key} ({model_name}) on CPU...")
    classifier = _build_cpu_pipeline("zero-shot-classification", model_name)

    results: list[dict[str, Any]] = []
    start_time = time.perf_counter()
    for text in texts:
        output = classifier(text, candidate_labels=candidate_labels, multi_label=False)
        if isinstance(output, list):
            output = output[0]

        labels = output["labels"]
        scores = [float(s) for s in output["scores"]]
        top_label = labels[0]
        top_score = scores[0]
        max_threat_score = max(
            (score for label, score in zip(labels, scores) if label in threat_labels),
            default=0.0,
        )
        results.append(
            {
                "top_label": top_label,
                "top_score": top_score,
                "threat_score": max_threat_score,
            }
        )

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    avg_ms = elapsed_ms / len(texts)

    del classifier
    gc.collect()
    return results, avg_ms


def run_finbert_model(
    model_name: str, texts: list[str]
) -> tuple[list[dict[str, Any]], float]:
    """Run ProsusAI/finbert sentiment classification on CPU and return predictions + avg ms."""
    print(f"Loading finbert ({model_name}) on CPU...")
    classifier = _build_cpu_pipeline("text-classification", model_name)

    results: list[dict[str, Any]] = []
    start_time = time.perf_counter()
    for text in texts:
        output = classifier(text, truncation=True, max_length=512)
        top = output[0] if isinstance(output, list) else output
        if isinstance(top, list):
            top = top[0]
        results.append(
            {
                "label": str(top["label"]).lower(),
                "score": float(top["score"]),
            }
        )

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    avg_ms = elapsed_ms / len(texts)

    del classifier
    gc.collect()
    return results, avg_ms


def save_csv(
    rows: list[dict[str, Any]], fieldnames: list[str], output_path: Path
) -> None:
    """Write evaluation rows to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _print_top_threats(
    rows: list[dict[str, Any]],
    model_label: str,
    label_key: str,
    score_key: str,
    top_n: int = 5,
) -> None:
    """Print the top N highest-threat headlines ranked by a given model's threat score."""
    ranked = sorted(rows, key=lambda r: float(r[score_key]), reverse=True)[:top_n]
    print(f"\nTop {len(ranked)} highest-threat headlines ({model_label}):")
    for idx, row in enumerate(ranked, start=1):
        print(
            f"  {idx}. [{float(row[score_key]):.4f}] ({row[label_key]}) "
            f"[{row['source']}] {row['title']}"
        )


def _run_bart_only_eval(items: list[dict[str, Any]], texts: list[str]) -> None:
    """Evaluate facebook/bart-large-mnli alone and print status summary by source."""
    bart_preds, bart_avg_ms = run_zero_shot_model(
        "bart_large",
        MODEL_SPECS["bart_large"][1],
        texts,
        settings.GUARDIAN_CANDIDATE_LABELS,
    )

    eval_rows: list[dict[str, Any]] = []
    counts_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    flagged_rows: list[dict[str, Any]] = []

    for item, bart in zip(items, bart_preds):
        source = item.get("source", "")
        threat_score = round(bart["threat_score"], 4)
        status = _classify_status(threat_score)
        row = {
            "source": source,
            "title": item.get("title", ""),
            "bart_label": bart["top_label"],
            "bart_threat_score": threat_score,
            "status": status,
        }
        eval_rows.append(row)
        counts_by_source[source][status] += 1
        if status in ("RED", "YELLOW"):
            flagged_rows.append(row)

    output_path = Path(settings.CLEANED_DATA_DIR) / BART_EVAL_OUTPUT_FILENAME
    save_csv(eval_rows, BART_EVAL_CSV_FIELDNAMES, output_path)

    print("\n=== BART-Large Full Evaluation Summary ===")
    print(f"Headlines evaluated: {len(items)}")
    print(f"Average inference latency: {bart_avg_ms:.2f} ms/headline")
    print(f"CSV saved to: {output_path}")

    print("\nStatus counts by source:")
    for source in sorted(counts_by_source):
        counts = counts_by_source[source]
        print(
            f"  - {source:<15} GREEN: {counts['GREEN']:<3} "
            f"YELLOW: {counts['YELLOW']:<3} RED: {counts['RED']:<3}"
        )

    flagged_sorted = sorted(
        flagged_rows,
        key=lambda r: float(r["bart_threat_score"]),
        reverse=True,
    )
    print(f"\nFlagged RED & YELLOW headlines ({len(flagged_sorted)}):")
    if not flagged_sorted:
        print("  (none)")
    else:
        for idx, row in enumerate(flagged_sorted, start=1):
            print(
                f"  {idx}. [{row['status']}] [{float(row['bart_threat_score']):.4f}] "
                f"({row['bart_label']}) [{row['source']}] {row['title']}"
            )


def _run_full_benchmark(items: list[dict[str, Any]], texts: list[str]) -> None:
    """Run the 3-model comparison benchmark and print side-by-side summary."""
    deberta_preds, deberta_avg_ms = run_zero_shot_model(
        "deberta_small",
        MODEL_SPECS["deberta_small"][1],
        texts,
        settings.GUARDIAN_CANDIDATE_LABELS,
    )
    bart_preds, bart_avg_ms = run_zero_shot_model(
        "bart_large",
        MODEL_SPECS["bart_large"][1],
        texts,
        settings.GUARDIAN_CANDIDATE_LABELS,
    )
    finbert_preds, finbert_avg_ms = run_finbert_model(
        MODEL_SPECS["finbert"][1],
        texts,
    )

    csv_rows: list[dict[str, Any]] = []
    for item, deb, bart, fin in zip(items, deberta_preds, bart_preds, finbert_preds):
        csv_rows.append(
            {
                "source": item.get("source", ""),
                "title": item.get("title", ""),
                "deberta_label": deb["top_label"],
                "deberta_threat_score": round(deb["threat_score"], 4),
                "bart_label": bart["top_label"],
                "bart_threat_score": round(bart["threat_score"], 4),
                "finbert_label": fin["label"],
                "finbert_score": round(fin["score"], 4),
            }
        )

    output_path = Path(settings.BENCHMARK_OUTPUT_PATH)
    save_csv(csv_rows, BENCHMARK_CSV_FIELDNAMES, output_path)

    print("\n=== Guardian Model Benchmark Summary ===")
    print(f"Headlines evaluated: {len(items)}")
    print(f"CSV saved to: {output_path}")
    print("\nAverage inference latency (ms/headline on CPU):")
    print(f"  - deberta_small : {deberta_avg_ms:.2f} ms/headline")
    print(f"  - bart_large    : {bart_avg_ms:.2f} ms/headline")
    print(f"  - finbert       : {finbert_avg_ms:.2f} ms/headline")

    _print_top_threats(
        csv_rows,
        model_label="deberta_small",
        label_key="deberta_label",
        score_key="deberta_threat_score",
    )
    _print_top_threats(
        csv_rows,
        model_label="bart_large",
        label_key="bart_label",
        score_key="bart_threat_score",
    )


def main() -> None:
    """Run Guardian model evaluation (3-model benchmark or --bart-only)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="Benchmark pretrained zero-shot and FinBERT models on cleaned headlines."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=15,
        help="Number of cleaned headlines to benchmark (default: 15; pass 0 for all).",
    )
    parser.add_argument(
        "--bart-only",
        action="store_true",
        help="Evaluate only facebook/bart-large-mnli and output data/cleaned/bart_full_eval.csv.",
    )
    args = parser.parse_args()

    input_path = Path(settings.CLEANED_DATA_DIR) / CLEANED_INPUT_FILENAME
    if not input_path.exists():
        print(f"Cleaned input file not found: {input_path}")
        sys.exit(1)

    items = load_cleaned_items(input_path, limit=args.limit)
    if not items:
        print(f"No cleaned items found in: {input_path}")
        sys.exit(1)

    texts = [item.get("text") or item.get("title") or "" for item in items]
    print(f"Evaluating {len(items)} cleaned headlines from {input_path}...\n")

    if args.bart_only:
        _run_bart_only_eval(items, texts)
    else:
        _run_full_benchmark(items, texts)


if __name__ == "__main__":
    main()
