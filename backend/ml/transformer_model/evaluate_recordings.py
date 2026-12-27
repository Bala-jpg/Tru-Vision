"""Offline evaluation & confusion matrix report generator for TruVision.

Supports:
1. Real exported webcam sequences from the live Debug Panel:
   `python evaluate_recordings.py --recordings path/to/truvision_recorded_sequences.json`
2. Baseline evaluation against `processed.npz` (held-out / full dataset):
   `python evaluate_recordings.py --npz backend/ml/data/processed.npz`
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.sign_service import SignService  # noqa: E402


def evaluate_samples(
    samples: list[tuple[str, np.ndarray]],
    service: SignService,
    transformer_only: bool,
) -> dict:
    top1_ok = 0
    top3_ok = 0
    source_counts: Counter[str] = Counter()
    latencies: list[float] = []
    confusions: dict[str, Counter[str]] = defaultdict(Counter)
    per_class_total: Counter[str] = Counter()
    per_class_correct: Counter[str] = Counter()

    for truth, seq in samples:
        res = service.predict_detailed(seq.tolist(), transformer_only=transformer_only)
        pred = res["label"]
        top3_labels = [t["label"] for t in res["top3"]]
        source_counts[res["source"]] += 1
        latencies.append(res["inference_ms"])
        per_class_total[truth] += 1
        confusions[truth][pred] += 1
        if pred == truth:
            top1_ok += 1
            per_class_correct[truth] += 1
        if truth in top3_labels:
            top3_ok += 1

    total = max(1, len(samples))
    worst_classes = []
    for cls, n in per_class_total.items():
        acc = per_class_correct[cls] / n
        if acc < 1.0:
            top_err = confusions[cls].most_common(2)
            worst_classes.append((acc, cls, per_class_correct[cls], n, top_err))
    worst_classes.sort()

    return {
        "total": len(samples),
        "top1_acc": top1_ok / total,
        "top3_acc": top3_ok / total,
        "source_counts": dict(source_counts),
        "mean_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "worst_classes": worst_classes[:20],
        "confusion_matrix": {k: dict(v) for k, v in sorted(confusions.items())},
    }


def render_markdown(title: str, hybrid: dict, tx_only: dict) -> str:
    lines = [
        f"# {title}",
        "",
        "## Summary Comparison (Hybrid vs Transformer-Only)",
        "",
        "| Metric | Hybrid (`SignService`) | Transformer-Only |",
        "|--------|------------------------|------------------|",
        f"| Samples | {hybrid['total']} | {tx_only['total']} |",
        f"| Top-1 Accuracy | {hybrid['top1_acc']*100:.2f}% | {tx_only['top1_acc']*100:.2f}% |",
        f"| Top-3 Accuracy | {hybrid['top3_acc']*100:.2f}% | {tx_only['top3_acc']*100:.2f}% |",
        f"| Mean Latency | {hybrid['mean_latency_ms']:.2f} ms | {tx_only['mean_latency_ms']:.2f} ms |",
        f"| p95 Latency | {hybrid['p95_latency_ms']:.2f} ms | {tx_only['p95_latency_ms']:.2f} ms |",
        f"| Prediction Sources | `{hybrid['source_counts']}` | `{tx_only['source_counts']}` |",
        "",
        "## Most Confused Classes (Transformer-Only)",
        "",
    ]
    if not tx_only["worst_classes"]:
        lines.append("No misclassifications observed on this sample set.")
    else:
        lines.append("| Ground Truth | Correct / Total | Accuracy | Top Predictions |")
        lines.append("|--------------|-----------------|----------|-----------------|")
        for acc, cls, ok, n, top_err in tx_only["worst_classes"]:
            err_str = ", ".join(f"`{k}` ({v})" for k, v in top_err)
            lines.append(f"| `{cls}` | {ok}/{n} | {acc*100:.1f}% | {err_str} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TruVision sign predictions.")
    parser.add_argument("--recordings", type=Path, default=None, help="Exported JSON from live Debug Panel.")
    parser.add_argument(
        "--npz",
        type=Path,
        default=BACKEND_DIR / "ml" / "data" / "processed.npz",
        help="Dataset NPZ path when --recordings is not supplied.",
    )
    parser.add_argument("--max-per-class", type=int, default=5)
    parser.add_argument(
        "--output-md",
        type=Path,
        default=BACKEND_DIR / "ml" / "evaluation_report.md",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=BACKEND_DIR / "ml" / "evaluation_report.json",
    )
    args = parser.parse_args()

    service = SignService()
    samples: list[tuple[str, np.ndarray]] = []
    if args.recordings is not None:
        raw = json.loads(args.recordings.read_text(encoding="utf-8"))
        for item in raw:
            samples.append((str(item["label"]).lower(), np.asarray(item["landmarks"], dtype=np.float32)))
        title = f"TruVision Webcam Evaluation Report ({args.recordings.name})"
    else:
        with np.load(args.npz, allow_pickle=False) as d:
            x = d["x"].astype(np.float32)
            y = d["y"].astype(np.int64)
            labels = [str(l).lower() for l in d["labels"]]
        active_words = [v for v in service.label_map.values() if v != "idle" and v in labels]
        for w in active_words:
            idxs = np.where(y == labels.index(w))[0][: args.max_per_class]
            for i in idxs:
                samples.append((w, x[int(i)]))
        title = f"TruVision Baseline Dataset Evaluation Report ({len(active_words)} classes)"

    hybrid = evaluate_samples(samples, service, transformer_only=False)
    tx_only = evaluate_samples(samples, service, transformer_only=True)

    md = render_markdown(title, hybrid, tx_only)
    args.output_md.write_text(md, encoding="utf-8")
    args.output_json.write_text(
        json.dumps({"hybrid": hybrid, "transformer_only": tx_only}, indent=2),
        encoding="utf-8",
    )
    print(md)


if __name__ == "__main__":
    main()
