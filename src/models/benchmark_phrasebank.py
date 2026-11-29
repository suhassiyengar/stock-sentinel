"""Financial PhraseBank false-halt stress test for Model 3 (Silent Guardian)."""

from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import pipeline

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings
from src.models.guardian import SilentGuardian

DEFAULT_OUTPUT_PATH = Path(settings.CLEANED_DATA_DIR) / "phrasebank_stress_test.csv"

CSV_FIELDNAMES = [
    "sentence",
    "sentiment",
    "guardian_status",
    "threat_score",
    "top_label",
]

SENTIMENT_ORDER = ("positive", "neutral", "negative")
STATUS_ORDER = ("GREEN", "YELLOW", "RED")

INT_LABEL_MAP: dict[int, str] = {
    0: "negative",
    1: "neutral",
    2: "positive",
}

STR_LABEL_MAP: dict[str, str] = {
    "0": "negative",
    "1": "neutral",
    "2": "positive",
    "neg": "negative",
    "negative": "negative",
    "neu": "neutral",
    "neutral": "neutral",
    "pos": "positive",
    "positive": "positive",
}


class _BatchCacheClassifier:
    """Prefetch batch predictions with HF pipeline while keeping SilentGuardian scoring."""

    def __init__(self, hf_pipeline: Any, batch_size: int) -> None:
        self._pipeline = hf_pipeline
        self._batch_size = batch_size
        self._cache: dict[str, Any] = {}

    def prefetch(self, texts: list[str], candidate_labels: list[str]) -> None:
        unique_non_empty = list(
            dict.fromkeys(text.strip() for text in texts if (text or "").strip())
        )
        self._cache.clear()
        if not unique_non_empty:
            return
        outputs = self._pipeline(
            unique_non_empty,
            candidate_labels=candidate_labels,
            multi_label=False,
            batch_size=self._batch_size,
        )
        if isinstance(outputs, dict):
            outputs = [outputs]
        for text, output in zip(unique_non_empty, outputs):
            self._cache[text] = output

    def __call__(
        self,
        text: str,
        candidate_labels: list[str],
        multi_label: bool = False,
    ) -> Any:
        if text in self._cache:
            return self._cache[text]
        return self._pipeline(
            text,
            candidate_labels=candidate_labels,
            multi_label=multi_label,
        )


def _safe_rate(numerator: int, denominator: int) -> float:
    """Compute a percentage safely when the denominator may be zero."""
    if denominator == 0:
        return 0.0
    return (numerator / denominator) * 100.0


def _normalize_sentiment(raw_label: Any, label_feature: Any) -> str:
    """Normalize integer or string sentiment labels to negative/neutral/positive."""
    if isinstance(raw_label, int):
        if label_feature is not None and hasattr(label_feature, "int2str"):
            mapped = str(label_feature.int2str(raw_label)).strip().lower()
            if mapped in STR_LABEL_MAP:
                return STR_LABEL_MAP[mapped]
        if raw_label in INT_LABEL_MAP:
            return INT_LABEL_MAP[raw_label]

    normalized = str(raw_label).strip().lower()
    return STR_LABEL_MAP.get(normalized, normalized)


def load_phrasebank_records(limit: int) -> list[dict[str, str]]:
    """Load Financial PhraseBank sentences with fallback for script-loader deprecation."""
    try:
        dataset = load_dataset(
            "takala/financial_phrasebank",
            "sentences_50agree",
            split="train",
            trust_remote_code=True,
        )
        source_name = "takala/financial_phrasebank (sentences_50agree)"
    except Exception as exc:
        print(
            f"Primary dataset load failed ({exc}); "
            "falling back to nickmuchi/financial-classification..."
        )
        dataset = load_dataset("nickmuchi/financial-classification", split="train")
        source_name = "nickmuchi/financial-classification"

    column_names = set(getattr(dataset, "column_names", []))
    text_col = "sentence" if "sentence" in column_names else "text"
    label_col = "label" if "label" in column_names else "labels"
    label_feature = getattr(dataset, "features", {}).get(label_col)

    records: list[dict[str, str]] = []
    for row in dataset:
        sentence = str(row.get(text_col) or "").strip()
        sentiment = _normalize_sentiment(row[label_col], label_feature)
        records.append({"sentence": sentence, "sentiment": sentiment})
        if limit > 0 and len(records) >= limit:
            break

    print(f"Loaded {len(records)} sentences from {source_name}.")
    return records


def save_results_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Save PhraseBank stress-test results to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(
    rows: list[dict[str, Any]],
    elapsed_seconds: float,
    output_path: Path,
) -> None:
    """Print breakdown table by sentiment, false-halt rate, and top false alarms."""
    counts: dict[str, Counter[str]] = {
        sentiment: Counter() for sentiment in SENTIMENT_ORDER
    }
    for row in rows:
        sentiment = row["sentiment"]
        if sentiment not in counts:
            counts[sentiment] = Counter()
        counts[sentiment][row["guardian_status"]] += 1

    print("\n=== Financial PhraseBank False-Halt Stress Test Summary ===")
    print(f"Total sentences evaluated : {len(rows)}")
    print(
        f"Total runtime             : {elapsed_seconds:.2f}s "
        f"({(elapsed_seconds * 1000.0) / len(rows):.2f} ms/sentence)"
    )
    print(f"CSV saved to              : {output_path}\n")

    header = (
        f"{'Sentiment':<12} | {'Total':>6} | "
        f"{'GREEN':>15} | {'YELLOW':>15} | {'RED':>15}"
    )
    print(header)
    print("-" * len(header))

    sentiment_keys = list(SENTIMENT_ORDER) + [
        k for k in sorted(counts) if k not in SENTIMENT_ORDER
    ]
    for sentiment in sentiment_keys:
        c = counts[sentiment]
        tot = sum(c.values())
        if tot == 0:
            continue
        green_cell = f"{c['GREEN']} ({_safe_rate(c['GREEN'], tot):.1f}%)"
        yellow_cell = f"{c['YELLOW']} ({_safe_rate(c['YELLOW'], tot):.1f}%)"
        red_cell = f"{c['RED']} ({_safe_rate(c['RED'], tot):.1f}%)"
        print(
            f"{sentiment:<12} | {tot:>6} | "
            f"{green_cell:>15} | {yellow_cell:>15} | {red_cell:>15}"
        )

    all_counts = Counter(row["guardian_status"] for row in rows)
    total_all = len(rows)
    all_green = f"{all_counts['GREEN']} ({_safe_rate(all_counts['GREEN'], total_all):.1f}%)"
    all_yellow = f"{all_counts['YELLOW']} ({_safe_rate(all_counts['YELLOW'], total_all):.1f}%)"
    all_red = f"{all_counts['RED']} ({_safe_rate(all_counts['RED'], total_all):.1f}%)"
    print("-" * len(header))
    print(
        f"{'ALL':<12} | {total_all:>6} | "
        f"{all_green:>15} | {all_yellow:>15} | {all_red:>15}"
    )

    non_neg_rows = [
        row for row in rows if row["sentiment"] in ("positive", "neutral")
    ]
    false_halts = [
        row for row in non_neg_rows if row["guardian_status"] == "RED"
    ]
    false_halt_rate = _safe_rate(len(false_halts), len(non_neg_rows))
    print(
        f"\nOverall False-Halt Rate (RED on positive + neutral): "
        f"{false_halt_rate:.2f}% ({len(false_halts)}/{len(non_neg_rows)})"
    )

    flagged_non_neg = [
        row
        for row in non_neg_rows
        if row["guardian_status"] in ("YELLOW", "RED")
    ]
    top_false_alarms = sorted(
        flagged_non_neg,
        key=lambda row: float(row["threat_score"]),
        reverse=True,
    )[:10]

    print(
        f"\nTop 10 Highest-Scoring Positive/Neutral Sentences Triggering YELLOW/RED "
        f"({len(flagged_non_neg)} total):"
    )
    if not top_false_alarms:
        print("  (none)")
    else:
        for idx, row in enumerate(top_false_alarms, start=1):
            print(
                f"  {idx:>2}. [{row['guardian_status']:<6}] "
                f"[{float(row['threat_score']):.4f}] "
                f"({row['sentiment']}) ({row['top_label']}) {row['sentence']}"
            )


def run_stress_test(
    limit: int,
    batch_size: int,
    output_path: Path,
) -> None:
    """Evaluate SilentGuardian across Financial PhraseBank sentences in batches."""
    records = load_phrasebank_records(limit=limit)
    if not records:
        print("No dataset records loaded.")
        sys.exit(1)

    device = 0 if torch.cuda.is_available() else -1
    pipeline_kwargs: dict[str, Any] = {
        "model": settings.GUARDIAN_MODEL_NAME,
        "device": device,
    }
    if device == 0:
        pipeline_kwargs["dtype"] = torch.float16
        device_desc = f"GPU ({torch.cuda.get_device_name(0)}, float16)"
    else:
        device_desc = "CPU (float32)"

    print(
        f"Loading {settings.GUARDIAN_MODEL_NAME} on {device_desc} "
        f"(batch_size={batch_size})..."
    )
    hf_pipeline = pipeline("zero-shot-classification", **pipeline_kwargs)
    cached_classifier = _BatchCacheClassifier(hf_pipeline, batch_size=batch_size)
    guardian = SilentGuardian(classifier=cached_classifier)

    candidate_labels = list(settings.GUARDIAN_THREAT_LABELS) + list(
        settings.GUARDIAN_SAFE_LABELS
    )

    rows: list[dict[str, Any]] = []
    total = len(records)
    start_time = time.perf_counter()
    report_step = max(1, (total // batch_size) // 10)

    for batch_idx, start in enumerate(range(0, total, batch_size), start=1):
        batch = records[start : start + batch_size]
        batch_sentences = [item["sentence"] for item in batch]
        cached_classifier.prefetch(batch_sentences, candidate_labels)

        for item in batch:
            scored = guardian.score_headline(item["sentence"])
            rows.append(
                {
                    "sentence": item["sentence"],
                    "sentiment": item["sentiment"],
                    "guardian_status": scored["status"],
                    "threat_score": scored["threat_score"],
                    "top_label": scored["top_label"],
                }
            )

        processed = len(rows)
        if batch_idx % report_step == 0 or processed == total:
            elapsed = time.perf_counter() - start_time
            rate = processed / elapsed if elapsed > 0 else 0.0
            print(
                f"Progress: {processed}/{total} ({(processed / total) * 100.0:.1f}%) "
                f"- {elapsed:.1f}s elapsed ({rate:.1f} sent/s)",
                flush=True,
            )

    total_elapsed = time.perf_counter() - start_time
    save_results_csv(rows, output_path)
    print_summary(rows, elapsed_seconds=total_elapsed, output_path=output_path)

    del guardian
    del cached_classifier
    del hf_pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    """Parse CLI flags and run the Financial PhraseBank stress test."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="Stress-test Model 3 (Silent Guardian) on Financial PhraseBank."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max sentences to evaluate (default: 0 for all rows).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Inference batch size for zero-shot pipeline (default: 16).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_PATH),
        help="Output CSV path (default: data/cleaned/phrasebank_stress_test.csv).",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1.")

    run_stress_test(
        limit=args.limit,
        batch_size=args.batch_size,
        output_path=Path(args.output),
    )


if __name__ == "__main__":
    main()
