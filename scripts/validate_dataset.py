#!/usr/bin/env python3
"""
validate_dataset.py — Automated dataset quality checks (Section 11 of the
AIRI Team PITB Task 1 workflow).

Run BEFORE training. Fails loudly on structural problems so bad data never
silently reaches YOLOv8.

Usage:
    python scripts/validate_dataset.py --dataset dataset/ --classes person helmet no_helmet

Checks performed:
    - image / label counts per split
    - missing labels (image with no matching .txt)
    - orphan labels (.txt with no matching image)
    - duplicate image filenames (hash-based, across the whole dataset)
    - invalid YOLO coordinates (class_id out of range, values outside [0,1],
      wrong number of columns, non-numeric fields)
    - empty annotation files (0 objects — flagged, not necessarily an error
      for background images, but reported for manual review)
    - class distribution per split
    - image dimensions (min/max/mean, flags very small images)
    - train/val/test leakage (identical file content appearing in >1 split)

Exit code is non-zero if any BLOCKING issue is found (missing labels, orphan
labels, invalid coordinates, leakage). Warnings (class imbalance, empty
files, tiny images) do not block but are reported for the dataset-quality
section of the report.
"""
import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    Image = None

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ["train", "val", "test"]


def md5_of_file(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def find_images(folder: Path):
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def validate_label_file(label_path: Path, num_classes: int):
    """Returns (num_objects, list_of_error_strings)."""
    errors = []
    n_objects = 0
    if not label_path.exists():
        return 0, ["MISSING_LABEL"]
    text = label_path.read_text().strip()
    if text == "":
        return 0, []  # empty = background image, not a hard error
    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"line {line_no}: expected 5 columns, got {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            errors.append(f"line {line_no}: non-numeric value")
            continue
        if not (0 <= cls_id < num_classes):
            errors.append(f"line {line_no}: class_id {cls_id} out of range [0,{num_classes - 1}]")
        for name, v in (("x", x), ("y", y), ("w", w), ("h", h)):
            if not (0.0 <= v <= 1.0):
                errors.append(f"line {line_no}: {name}={v} not normalized to [0,1]")
        n_objects += 1
    return n_objects, errors


def main():
    ap = argparse.ArgumentParser(description="Validate a YOLO-format dataset.")
    ap.add_argument("--dataset", default="dataset", help="path to dataset/ root")
    ap.add_argument("--classes", nargs="+", required=True, help="class names in index order, e.g. person helmet no_helmet")
    ap.add_argument("--min-images", type=int, default=150, help="assignment minimum total images")
    args = ap.parse_args()

    root = Path(args.dataset)
    num_classes = len(args.classes)
    blocking_issues = 0
    warnings = 0

    print("=" * 70)
    print("DATASET VALIDATION REPORT")
    print(f"Dataset root : {root.resolve()}")
    print(f"Classes      : {dict(enumerate(args.classes))}")
    print("=" * 70)

    total_images = 0
    class_counts_overall = Counter()
    split_counts = {}
    hashes_by_split = defaultdict(dict)  # split -> {hash: [filenames]}
    dims = []

    for split in SPLITS:
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        images = find_images(img_dir)
        n_missing_label = 0
        n_orphan_considered = 0
        n_empty = 0
        n_invalid = 0
        class_counts = Counter()

        print(f"\n--- split: {split} ---")
        if not images:
            print(f"  WARNING: no images found in {img_dir} (expected if not yet populated)")
            warnings += 1

        seen_names_in_split = set()
        for img_path in images:
            seen_names_in_split.add(img_path.name)
            total_images += 1

            # duplicate detection (content hash)
            try:
                h = md5_of_file(img_path)
                hashes_by_split[split].setdefault(h, []).append(img_path.name)
            except OSError:
                pass

            # dimensions
            if Image is not None:
                try:
                    with Image.open(img_path) as im:
                        dims.append(im.size)
                except Exception:
                    pass

            label_path = lbl_dir / (img_path.stem + ".txt")
            n_objects, errors = validate_label_file(label_path, num_classes)
            if "MISSING_LABEL" in errors:
                n_missing_label += 1
                blocking_issues += 1
                continue
            if errors:
                n_invalid += 1
                blocking_issues += 1
                print(f"  INVALID LABEL: {label_path.name} -> {errors}")
            if n_objects == 0:
                n_empty += 1

            # tally classes actually present (re-parse quickly for counting)
            if label_path.exists():
                for line in label_path.read_text().strip().splitlines():
                    p = line.split()
                    if len(p) == 5 and p[0].isdigit() and int(p[0]) < num_classes:
                        class_counts[args.classes[int(p[0])]] += 1
                        class_counts_overall[args.classes[int(p[0])]] += 1

        # orphan labels: .txt with no matching image
        if lbl_dir.exists():
            for lbl in lbl_dir.glob("*.txt"):
                if lbl.stem not in {p.stem for p in images}:
                    n_orphan_considered += 1
                    blocking_issues += 1
                    print(f"  ORPHAN LABEL (no matching image): {lbl.name}")

        split_counts[split] = len(images)
        print(f"  images: {len(images)} | labels missing: {n_missing_label} | "
              f"invalid label files: {n_invalid} | empty (background) labels: {n_empty} | "
              f"orphan labels: {n_orphan_considered}")
        print(f"  class distribution: {dict(class_counts)}")

    # duplicate filenames within a split
    print("\n--- duplicate image content check ---")
    any_dupes = False
    for split, hmap in hashes_by_split.items():
        for h, names in hmap.items():
            if len(names) > 1:
                any_dupes = True
                warnings += 1
                print(f"  WARNING: duplicate images in {split}: {names}")
    if not any_dupes:
        print("  no duplicate image content found within any split")

    # cross-split leakage: same content hash appears in more than one split
    print("\n--- train/val/test leakage check ---")
    all_hash_to_splits = defaultdict(set)
    for split, hmap in hashes_by_split.items():
        for h in hmap:
            all_hash_to_splits[h].add(split)
    leaks = {h: s for h, s in all_hash_to_splits.items() if len(s) > 1}
    if leaks:
        blocking_issues += len(leaks)
        for h, s in leaks.items():
            print(f"  BLOCKING: identical image content found in multiple splits: {s}")
    else:
        print("  no cross-split leakage detected")

    # dimensions summary
    print("\n--- image dimension summary ---")
    if dims:
        widths = [d[0] for d in dims]
        heights = [d[1] for d in dims]
        print(f"  n={len(dims)} width[min/mean/max]={min(widths)}/{sum(widths)//len(widths)}/{max(widths)} "
              f"height[min/mean/max]={min(heights)}/{sum(heights)//len(heights)}/{max(heights)}")
        tiny = [d for d in dims if d[0] < 64 or d[1] < 64]
        if tiny:
            warnings += 1
            print(f"  WARNING: {len(tiny)} image(s) smaller than 64x64px")
    else:
        print("  no images found / Pillow unavailable — skipped")

    # overall summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print(f"  total images found      : {total_images}")
    print(f"  split counts             : {split_counts}")
    print(f"  overall class distribution: {dict(class_counts_overall)}")
    if total_images and total_images < args.min_images:
        warnings += 1
        print(f"  WARNING: total images ({total_images}) below assignment minimum ({args.min_images})")
    if class_counts_overall:
        counts = list(class_counts_overall.values())
        if max(counts) > 0 and min(counts) / max(counts) < 0.15:
            warnings += 1
            print("  WARNING: severe class imbalance detected (smallest class < 15% of largest)")
    print(f"  blocking issues: {blocking_issues}")
    print(f"  warnings       : {warnings}")
    print("=" * 70)

    if blocking_issues > 0:
        print("\nRESULT: FAILED — fix blocking issues above before training.")
        sys.exit(1)
    else:
        print("\nRESULT: PASSED structural validation (review warnings above).")
        sys.exit(0)


if __name__ == "__main__":
    main()
