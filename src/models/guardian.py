"""Model 3 (Silent Guardian): macro risk monitor evaluating global news threats."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import torch

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings

CLEANED_INPUT_FILENAME = "global_news_cleaned.jsonl"

EVAL_CSV_FIELDNAMES = [
    "source",
    "title",
    "top_label",
    "top_threat_label",
    "threat_score",
    "status",
]

_STATUS_PRIORITY: dict[str, int] = {
    "GREEN": 0,
    "YELLOW": 1,
    "RED": 2,
}


def _map_status(threat_score: float) -> str:
    """Map a threat score onto GREEN, YELLOW, or RED using configured thresholds."""
    if threat_score >= settings.GUARDIAN_RED_THRESHOLD:
        return "RED"
    if threat_score >= settings.GUARDIAN_YELLOW_THRESHOLD:
        return "YELLOW"
    return "GREEN"


class SilentGuardian:
    """Zero-shot macro threat detector for Model 3 (Silent Guardian)."""

    def __init__(self, classifier: Callable[..., Any] | None = None) -> None:
        self._classifier = classifier

    def _get_classifier(self) -> Callable[..., Any]:
        """Lazily load the Hugging Face zero-shot pipeline on GPU (FP16) or CPU."""
        if self._classifier is None:
            from transformers import pipeline

            device = 0 if torch.cuda.is_available() else -1
            pipeline_kwargs: dict[str, Any] = {
                "model": settings.GUARDIAN_MODEL_NAME,
                "device": device,
            }
            if device == 0:
                pipeline_kwargs["dtype"] = torch.float16

            self._classifier = pipeline("zero-shot-classification", **pipeline_kwargs)
        return self._classifier

    def score_headline(self, text: str) -> dict[str, Any]:
        """Classify a single headline/text and return threat score and risk status."""
        cleaned_input = (text or "").strip()
        if not cleaned_input:
            return {
                "status": "GREEN",
                "threat_score": 0.0,
                "top_threat_label": "",
                "top_label": "",
                "top_score": 0.0,
            }

        threat_labels = list(settings.GUARDIAN_THREAT_LABELS)
        safe_labels = list(settings.GUARDIAN_SAFE_LABELS)
        candidate_labels = threat_labels + safe_labels

        classifier = self._get_classifier()
        output = classifier(
            cleaned_input,
            candidate_labels=candidate_labels,
            multi_label=False,
        )
        if isinstance(output, list):
            output = output[0]

        labels = list(output["labels"])
        scores = [float(score) for score in output["scores"]]
        paired = list(zip(labels, scores))

        if not paired:
            return {
                "status": "GREEN",
                "threat_score": 0.0,
                "top_threat_label": "",
                "top_label": "",
                "top_score": 0.0,
            }

        top_label, raw_top_score = max(paired, key=lambda pair: pair[1])
        threat_label_set = set(threat_labels)
        threat_pairs = [
            (label, score) for label, score in paired if label in threat_label_set
        ]
        if threat_pairs:
            top_threat_label = max(threat_pairs, key=lambda pair: pair[1])[0]
            raw_threat_score = sum(score for _, score in threat_pairs)
        else:
            top_threat_label = ""
            raw_threat_score = 0.0

        threat_score = round(min(1.0, raw_threat_score), 4)
        top_score = round(raw_top_score, 4)
        status = _map_status(threat_score)

        return {
            "status": status,
            "threat_score": threat_score,
            "top_threat_label": top_threat_label,
            "top_label": top_label,
            "top_score": top_score,
        }

    def evaluate_batch(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        """Score a batch of news items and return overall escalated status and results."""
        if not items:
            return {
                "overall_status": "GREEN",
                "trigger_headline": None,
                "max_threat_score": 0.0,
                "results": [],
            }

        results: list[dict[str, Any]] = []
        overall_status = "GREEN"
        max_threat_score = -1.0
        trigger_headline: str | None = None

        for item in items:
            headline = (item.get("title") or item.get("text") or "").strip()
            scored = self.score_headline(headline)

            item_result = {
                "source": item.get("source") or "",
                "title": headline,
                **scored,
            }
            results.append(item_result)

            if _STATUS_PRIORITY[scored["status"]] > _STATUS_PRIORITY[overall_status]:
                overall_status = scored["status"]

            if scored["threat_score"] > max_threat_score:
                max_threat_score = scored["threat_score"]
                trigger_headline = headline

        return {
            "overall_status": overall_status,
            "trigger_headline": trigger_headline,
            "max_threat_score": max(0.0, max_threat_score),
            "results": results,
        }


def _load_cleaned_items(input_path: Path, limit: int) -> list[dict[str, Any]]:
    """Load cleaned news items from JSONL, optionally capped by limit (> 0)."""
    items: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                items.append(json.loads(stripped))

    if limit > 0:
        return items[:limit]
    return items


def _save_eval_csv(results: list[dict[str, Any]], output_path: Path) -> None:
    """Save per-item Guardian evaluation results to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=EVAL_CSV_FIELDNAMES,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(results)


def main() -> None:
    """Evaluate cleaned global news headlines with SilentGuardian and save CSV."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="Run Model 3 (Silent Guardian) evaluation on cleaned headlines."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Number of cleaned headlines to evaluate (default: 0 for all rows).",
    )
    args = parser.parse_args()

    input_path = Path(settings.CLEANED_DATA_DIR) / CLEANED_INPUT_FILENAME
    if not input_path.exists():
        print(f"Cleaned input file not found: {input_path}")
        sys.exit(1)

    items = _load_cleaned_items(input_path, limit=args.limit)
    if not items:
        print(f"No cleaned items found in: {input_path}")
        sys.exit(1)

    device_label = (
        f"GPU ({torch.cuda.get_device_name(0)})"
        if torch.cuda.is_available()
        else "CPU"
    )
    print(
        f"Evaluating {len(items)} headlines with {settings.GUARDIAN_MODEL_NAME} "
        f"on {device_label}..."
    )
    guardian = SilentGuardian()
    start_time = time.perf_counter()
    summary = guardian.evaluate_batch(items)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    avg_ms = elapsed_ms / len(items)

    output_path = Path(settings.GUARDIAN_EVAL_OUTPUT_PATH)
    _save_eval_csv(summary["results"], output_path)

    counts_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    flagged_items: list[dict[str, Any]] = []
    for row in summary["results"]:
        counts_by_source[row["source"]][row["status"]] += 1
        if row["status"] in ("RED", "YELLOW"):
            flagged_items.append(row)

    print("\n=== Silent Guardian Evaluation Summary ===")
    print(f"Overall status    : {summary['overall_status']}")
    print(f"Max threat score  : {summary['max_threat_score']:.4f}")
    print(f"Trigger headline  : {summary['trigger_headline']}")
    print(
        f"Avg latency ({device_label}) : {avg_ms:.2f} ms/headline "
        "(includes initial model load)"
    )
    print(f"CSV saved to      : {output_path}")

    print("\nStatus counts by source:")
    for source in sorted(counts_by_source):
        counts = counts_by_source[source]
        print(
            f"  - {source:<15} GREEN: {counts['GREEN']:<3} "
            f"YELLOW: {counts['YELLOW']:<3} RED: {counts['RED']:<3}"
        )

    flagged_sorted = sorted(
        flagged_items,
        key=lambda row: float(row["threat_score"]),
        reverse=True,
    )
    print(f"\nFlagged RED & YELLOW items ({len(flagged_sorted)}):")
    if not flagged_sorted:
        print("  (none)")
    else:
        for idx, row in enumerate(flagged_sorted, start=1):
            print(
                f"  {idx}. [{row['status']}] [{float(row['threat_score']):.4f}] "
                f"({row['top_threat_label']}) [{row['source']}] {row['title']}"
            )


if __name__ == "__main__":
    main()
