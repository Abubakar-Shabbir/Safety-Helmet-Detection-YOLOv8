#!/usr/bin/env python3
"""
error_analysis.py — Automatically compare predictions against ground truth
to surface error candidates (Phase 10 support tool).

This does NOT replace a human read-through — categorizing *why* an error
happened still benefits from someone looking at the image — but it removes
the manual, error-prone part of the job: finding every false positive,
false negative, wrong-class, and poor-bounding-box case in the first place.
Everything here is a straightforward geometric comparison (IoU matching
between predicted and ground-truth boxes), which is exactly the kind of
task that should be scripted rather than done by eye.

Usage:
    python scripts/error_analysis.py --weights models/best.pt \
        --data dataset/data.yaml --split test --conf 0.35 \
        --out outputs/training_results/error_analysis_auto.csv

Output columns match report/error_analysis_template.csv so rows can be
copied straight in if useful:
    image, actual_object, model_prediction, error_type, confidence,
    possible_reason, what_could_improve_it
"""
import argparse
import csv
from pathlib import Path

IOU_MATCH_THRESHOLD = 0.5      # below this, a prediction doesn't "cover" a GT box at all
IOU_TIGHT_THRESHOLD = 0.7      # below this (but above match threshold) => poor_bbox
SMALL_OBJECT_AREA_FRACTION = 0.015  # GT box area / image area below this => small_object

REASON_AND_FIX = {
    "false_positive": (
        "model predicted an object where none of that class exists in the ground truth",
        "hard-negative mining: add more background/negative examples similar to this scene",
    ),
    "false_negative": (
        "a real object was not detected at all (no prediction overlaps it above IoU {iou_thresh})",
        "add more training examples similar to this object's scale/lighting/pose; consider more epochs",
    ),
    "wrong_class": (
        "model detected an object at roughly the right location but assigned the wrong class",
        "review annotation consistency for this class pair; consider more examples near the decision boundary",
    ),
    "poor_bbox": (
        "correct class, but the predicted box only loosely overlaps the ground truth "
        "(IoU below {tight_thresh}, at or above {iou_thresh})",
        "tighten training annotations for this class; consider bbox regression augmentation",
    ),
}


def yolo_to_xyxy(box, img_w, img_h):
    cls_id, xc, yc, bw, bh = box
    x1 = (xc - bw / 2) * img_w
    y1 = (yc - bh / 2) * img_h
    x2 = (xc + bw / 2) * img_w
    y2 = (yc + bh / 2) * img_h
    return cls_id, (x1, y1, x2, y2), bw * bh  # bw*bh is normalized area (fraction of image)


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_gt_boxes(label_path: Path):
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])
        boxes.append((cls_id, xc, yc, bw, bh))
    return boxes


def analyze_image(img_path, label_path, pred_boxes, class_names):
    """pred_boxes: list of (cls_id, conf, x1, y1, x2, y2) in pixel coords."""
    import cv2
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]

    gt = [yolo_to_xyxy(b, w, h) + (b[0],) for b in load_gt_boxes(label_path)]
    gt = [(cls_id, xyxy, area, cls_id) for cls_id, xyxy, area, _ in gt]

    matched_pred = set()
    rows = []

    for gt_cls, gt_xyxy, gt_area_frac, _ in gt:
        best_iou, best_idx = 0.0, None
        for i, (p_cls, p_conf, *p_xyxy) in enumerate(pred_boxes):
            if i in matched_pred:
                continue
            cur_iou = iou(gt_xyxy, tuple(p_xyxy))
            if cur_iou > best_iou:
                best_iou, best_idx = cur_iou, i

        gt_name = class_names[gt_cls] if gt_cls < len(class_names) else str(gt_cls)
        small = gt_area_frac < SMALL_OBJECT_AREA_FRACTION

        if best_idx is None or best_iou < IOU_MATCH_THRESHOLD:
            error_type = "small_object" if small else "false_negative"
            reason, fix = REASON_AND_FIX["false_negative"]
            rows.append((img_path.name, gt_name, "not detected", error_type, "",
                         reason.format(iou_thresh=IOU_MATCH_THRESHOLD), fix))
            continue

        matched_pred.add(best_idx)
        p_cls, p_conf = pred_boxes[best_idx][0], pred_boxes[best_idx][1]
        p_name = class_names[p_cls] if p_cls < len(class_names) else str(p_cls)

        if p_cls != gt_cls:
            reason, fix = REASON_AND_FIX["wrong_class"]
            rows.append((img_path.name, gt_name, p_name, "wrong_class", round(p_conf, 3), reason, fix))
        elif best_iou < IOU_TIGHT_THRESHOLD:
            reason, fix = REASON_AND_FIX["poor_bbox"]
            rows.append((img_path.name, gt_name, p_name, "poor_bbox", round(p_conf, 3),
                         reason.format(tight_thresh=IOU_TIGHT_THRESHOLD, iou_thresh=IOU_MATCH_THRESHOLD), fix))
        # else: correct detection, tight box -> not an error, no row

    for i, (p_cls, p_conf, *p_xyxy) in enumerate(pred_boxes):
        if i in matched_pred:
            continue
        p_name = class_names[p_cls] if p_cls < len(class_names) else str(p_cls)
        reason, fix = REASON_AND_FIX["false_positive"]
        rows.append((img_path.name, "background (no ground-truth object here)", p_name,
                     "false_positive", round(p_conf, 3), reason, fix))

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, help="path to data.yaml (used to resolve dataset root)")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", default="outputs/training_results/error_analysis_auto.csv")
    args = ap.parse_args()

    import yaml
    from ultralytics import YOLO

    data_cfg = yaml.safe_load(Path(args.data).read_text())
    dataset_root = Path(data_cfg["path"])
    class_names = [data_cfg["names"][i] for i in sorted(data_cfg["names"])]

    img_dir = dataset_root / data_cfg[args.split]
    lbl_dir = dataset_root / "labels" / args.split

    model = YOLO(args.weights)
    results = model.predict(source=str(img_dir), conf=args.conf, save=False, verbose=False)

    all_rows = []
    for r in results:
        img_path = Path(r.path)
        label_path = lbl_dir / (img_path.stem + ".txt")
        pred_boxes = []
        if r.boxes is not None:
            for b in r.boxes:
                cls_id = int(b.cls[0])
                conf = float(b.conf[0])
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
                pred_boxes.append((cls_id, conf, x1, y1, x2, y2))
        all_rows.extend(analyze_image(img_path, label_path, pred_boxes, class_names))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "actual_object", "model_prediction", "error_type",
                          "confidence", "possible_reason", "what_could_improve_it"])
        writer.writerows(all_rows)

    n_by_type = {}
    for row in all_rows:
        n_by_type[row[3]] = n_by_type.get(row[3], 0) + 1

    print(f"\n{len(all_rows)} error candidate(s) found across {len(results)} {args.split} images.")
    for k, v in sorted(n_by_type.items(), key=lambda x: -x[1]):
        print(f"  {k:<16} {v}")
    print(f"\nWritten to {out_path}")
    print("These are automatically-detected candidates (geometry-only, IoU-matched against "
          "ground truth) — a quick human read-through of the top rows is still worthwhile "
          "before quoting them in the report, but finding them no longer requires manually "
          "eyeballing every prediction image.")


if __name__ == "__main__":
    main()
