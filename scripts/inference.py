#!/usr/bin/env python3
"""
inference.py — Run the trained model on unseen images (Phase 9) and save
annotated prediction images with visible bounding boxes, class labels, and
confidence scores. Also supports optional video inference.

Usage (images):
    python scripts/inference.py \
        --weights models/best.pt \
        --source dataset/images/test \
        --conf 0.35 \
        --out outputs/predictions \
        --name test_predictions

Usage (video, optional / recommended by the assignment):
    python scripts/inference.py \
        --weights models/best.pt \
        --source path/to/clip.mp4 \
        --conf 0.35 \
        --out outputs/demo_results \
        --name video_demo
"""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="image folder or video file")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", default="outputs/predictions")
    ap.add_argument("--name", default="predictions")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        save=True,
        save_txt=False,
        save_conf=True,          # ensures confidence scores are drawn/logged
        project=args.out,
        name=args.name,
        exist_ok=True,
        line_width=2,
        show_labels=True,
        show_conf=True,
    )

    save_dir = results[0].save_dir if results else None
    print(f"\nSaved {len(results)} annotated prediction(s) to: {save_dir}")
    print("Verify at least 15 images are present here for the assignment "
          "requirement, covering: easy detections, difficult detections, "
          "multiple objects, small objects, partial occlusion, and varied "
          "lighting.")

    # Quick per-image detection summary — useful raw material for the
    # error-analysis table (Phase 10). Does not judge correctness — that
    # requires a human comparing predictions to ground truth.
    print("\nPer-image detection counts:")
    for r in results:
        img_name = Path(r.path).name
        n_det = len(r.boxes) if r.boxes is not None else 0
        classes = [r.names[int(c)] for c in r.boxes.cls] if n_det else []
        print(f"  {img_name}: {n_det} detection(s) -> {classes}")


if __name__ == "__main__":
    main()
