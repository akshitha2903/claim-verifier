r"""Run end-to-end FEVER verdict evaluation.

Usage:
  .\venv\Scripts\python scripts\eval_fever.py --subset-size 100
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if not (BACKEND_DIR / "app").exists():
    BACKEND_DIR = Path("/app")
sys.path.insert(0, str(BACKEND_DIR))

from app.agents.graph import verify_claim
from app.api_types.claim import VerdictLabel
from app.core.config import get_settings
from app.database import dispose_engine, init_db
from app.llm_gateway.deps import close_gateway
from app.rag.fever_data import load_claims_subset

LABEL_MAP = {
    "SUPPORTS": VerdictLabel.SUPPORTED.value,
    "REFUTES": VerdictLabel.REFUTED.value,
    "NOT ENOUGH INFO": VerdictLabel.NEI.value,
}


def _class_metrics(labels: list[str], predictions: list[str]) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for label in LABEL_MAP.values():
        tp = sum(1 for gold, pred in zip(labels, predictions, strict=True) if gold == label and pred == label)
        fp = sum(1 for gold, pred in zip(labels, predictions, strict=True) if gold != label and pred == label)
        fn = sum(1 for gold, pred in zip(labels, predictions, strict=True) if gold == label and pred != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics[label] = {"precision": precision, "recall": recall, "f1": f1}
    return metrics


def _ece(labels: list[str], predictions: list[str], confidences: list[float], bins: int) -> float:
    total = len(labels)
    if total == 0:
        return 0.0

    ece = 0.0
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        bucket = [
            item_index
            for item_index, confidence in enumerate(confidences)
            if (low <= confidence <= high if index == bins - 1 else low <= confidence < high)
        ]
        if not bucket:
            continue
        accuracy = sum(1 for item_index in bucket if labels[item_index] == predictions[item_index]) / len(bucket)
        avg_confidence = sum(confidences[item_index] for item_index in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(accuracy - avg_confidence)
    return ece


async def evaluate(subset_size: int, data_dir: Path, bins: int) -> None:
    await init_db()
    claims = load_claims_subset(subset_size, data_dir)

    labels: list[str] = []
    predictions: list[str] = []
    confidences: list[float] = []

    progress_file = Path("eval_progress.json")
    if progress_file.exists():
        try:
            with open(progress_file, "r", encoding="utf-8") as f:
                progress = json.load(f)
                labels = progress.get("labels", [])
                predictions = progress.get("predictions", [])
                confidences = progress.get("confidences", [])
                if labels:
                    print(f"Loaded {len(labels)} existing predictions. Resuming...")
        except Exception as e:
            print(f"Failed to load progress: {e}")

    try:
        valid_claims = [c for c in claims if LABEL_MAP.get(str(c.get("label", "")).upper()) is not None]
        for index, claim in enumerate(valid_claims, start=1):
            gold = LABEL_MAP.get(str(claim.get("label", "")).upper())
            
            if index <= len(labels):
                continue
                
            verdict = await verify_claim(claim["claim"])
            labels.append(gold)
            predictions.append(verdict.label.value)
            confidences.append(verdict.confidence)
            print(
                f"{index}/{len(valid_claims)} gold={gold} pred={verdict.label.value} "
                f"confidence={verdict.confidence:.2f}"
            )
            
            with open(progress_file, "w", encoding="utf-8") as f:
                json.dump({
                    "labels": labels,
                    "predictions": predictions,
                    "confidences": confidences
                }, f)
    finally:
        await close_gateway()
        await dispose_engine()

    if not labels:
        print("No labeled FEVER claims found.")
        return

    correct = sum(1 for gold, pred in zip(labels, predictions, strict=True) if gold == pred)
    metrics = _class_metrics(labels, predictions)
    macro_f1 = sum(item["f1"] for item in metrics.values()) / len(metrics)
    accuracy = correct / len(labels)

    print("\n=== FEVER end-to-end verdict metrics ===")
    print(f"Claims evaluated: {len(labels)}")
    print(f"Accuracy / micro-F1: {accuracy:.3f}")
    print(f"Macro-F1: {macro_f1:.3f}")
    ece_val = _ece(labels, predictions, confidences, bins)
    print(f"ECE ({bins} bins): {ece_val:.3f}")
    print(f"Prediction counts: {dict(Counter(predictions))}")
    for label, item in metrics.items():
        print(
            f"{label}: precision={item['precision']:.3f} "
            f"recall={item['recall']:.3f} f1={item['f1']:.3f}"
        )

    results = {
        "claims_evaluated": len(labels),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        f"ece_{bins}_bins": ece_val,
        "prediction_counts": dict(Counter(predictions)),
        "class_metrics": metrics
    }
    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to eval_results.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate end-to-end FEVER verdict metrics")
    parser.add_argument("--subset-size", type=int, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()

    settings = get_settings()
    subset_size = args.subset_size or settings.fever_subset_size
    data_dir = args.data_dir or (Path("/data/fever") if Path("/data").exists() else ROOT / "data" / "fever")
    asyncio.run(evaluate(subset_size, data_dir, args.bins))


if __name__ == "__main__":
    main()
