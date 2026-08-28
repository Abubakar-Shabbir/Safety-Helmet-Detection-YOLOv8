#!/usr/bin/env python3
"""
evaluate.py — Model evaluation on val/test splits (Phase 8).

Extracts Precision, Recall, mAP@0.5, mAP@0.5:0.95, per-class AP, and saves
the confusion matrix. All numbers come directly from Ultralytics'
`model.val()` results object — nothing here is hand-computed or estimated,
in line with the "no fabricated metrics" rule.

Usage:
    python scripts/evaluate.py \
        --weights models/best.pt \
        --data dataset/data.yaml \
        --split val \
        --out outputs/training_results/eval_val

    python scripts/evaluate.py --weights models/best.pt --data dataset/data.yaml --split test \
        --out outputs/training_results/eval_test
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="path to best.pt")
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="outputs/training_results/eval")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, split=args.split, imgsz=args.imgsz,
                         project=str(Path(args.out).parent), name=Path(args.out).name,
                         plots=True)

    names = metrics.names  # {id: name}
    summary = {
        "split": args.split,
        "precision_mean": float(metrics.box.mp),
        "recall_mean": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "per_class": {},
    }
    # per-class AP arrays align with metrics.box.ap_class_index
    for i, cls_idx in enumerate(metrics.box.ap_class_index):
        cls_name = names[int(cls_idx)]
        summary["per_class"][cls_name] = {
            "precision": float(metrics.box.p[i]),
            "recall": float(metrics.box.r[i]),
            "mAP50": float(metrics.box.ap50[i]),
            "mAP50_95": float(metrics.box.ap[i]),
        }

    out_json = Path(args.out) / "metrics_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 60)
    print(f"EVALUATION SUMMARY ({args.split})")
    print(f"  Precision (mean)  : {summary['precision_mean']:.4f}")
    print(f"  Recall (mean)     : {summary['recall_mean']:.4f}")
    print(f"  mAP@0.5           : {summary['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95      : {summary['mAP50_95']:.4f}")
    print("  Per-class:")
    for cls_name, vals in summary["per_class"].items():
        print(f"    {cls_name:<12} P={vals['precision']:.3f} R={vals['recall']:.3f} "
              f"mAP50={vals['mAP50']:.3f} mAP50-95={vals['mAP50_95']:.3f}")
    print(f"\n  confusion matrix / curves saved under: {args.out}")
    print(f"  summary json saved to: {out_json}")
    print("=" * 60)


if __name__ == "__main__":
    main()
