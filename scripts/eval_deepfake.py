"""Evaluate the pretrained deepfake classifier on the labelled real/AI evaluation set (CPU).

Reads data/datasets/deepfake_eval/manifest.csv (path,label) and reports accuracy, confusion matrix,
false positives and false negatives. Saves results to docs/benchmarks/deepfake_eval_cpu.json.

Usage: python scripts/eval_deepfake.py [--threshold 50] [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vault import config  # noqa: E402
from vault.deepfake import cpu_reference  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=config.get_float("DEEPFAKE_THRESHOLD", 50.0))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    eval_dir = config.DATA_DIR / "datasets" / "deepfake_eval"
    manifest = eval_dir / "manifest.csv"
    if not manifest.exists():
        print("Run: python scripts/fetch_datasets.py --what deepfake_eval")
        return 1

    rows = list(csv.DictReader(open(manifest, newline="", encoding="utf-8")))
    if args.limit:
        rows = rows[: args.limit]
    model = config.get("DEEPFAKE_MODEL")
    paths = [str(eval_dir / row["path"]) for row in rows]
    results = cpu_reference.classify_paths(paths, model)

    tp = tn = fp = fn = errors = 0
    details = []
    for row, result in zip(rows, results):
        truth = row["label"].strip().lower()  # real / fake
        score = result.get("score")
        status = result.get("status")
        if status != "analyzed" or score is None:
            errors += 1
            predicted = "error"
        else:
            predicted = "fake" if score >= args.threshold else "real"
            if truth == "fake" and predicted == "fake":
                tp += 1
            elif truth == "real" and predicted == "real":
                tn += 1
            elif truth == "real" and predicted == "fake":
                fp += 1
            else:
                fn += 1
        details.append({"path": row["path"], "truth": truth, "score": score, "predicted": predicted,
                        "status": status, "timings_ms": result.get("timings_ms", {})})
        print(f"{row['path']:<20} truth={truth:<5} score={score if score is None else round(score, 2)!s:<7} predicted={predicted:<5} {result.get('timings_ms', {})}")

    total = len(rows)
    accuracy = (tp + tn) / total * 100.0 if total else 0.0
    summary = {
        "model": model, "threshold": args.threshold, "device": "cpu", "images": total,
        "accuracy_pct": round(accuracy, 2), "confusion": {"tp_fake": tp, "tn_real": tn, "fp_real_as_fake": fp, "fn_fake_as_real": fn},
        "errors": errors,
        "note": "Small labelled evaluation set retrieved from HuggingFace (Hemg/AI-Generated-vs-Real-Images-Datasets).",
        "details": details,
    }
    out = config.ROOT / "docs" / "benchmarks" / "deepfake_eval_cpu.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nAccuracy {accuracy:.1f}% on {total} images · confusion {summary['confusion']} · errors {errors}")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
