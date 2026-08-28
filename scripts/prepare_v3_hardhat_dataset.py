#!/usr/bin/env python3
"""
prepare_v3_hardhat_dataset.py — Build our raw image+label pool from the
Roboflow "Hard Hat Workers v3" export.

Why this script exists (documented for the final report / audit trail):
  The v3 export applies ~3x augmentation to every training photo (5,269
  unique source photos -> 15,807 train images) and has no 'person' class
  (only 'head' and 'helmet'), and uses a 75/25 split with no validation
  folder. None of that fits the assignment's requirements directly, so
  this script:

    1. Deduplicates: for every source photo, keeps exactly ONE
       representative image (the augmented copies of the same photo are
       discarded, not trained on) — grouping by the numeric filename
       prefix Roboflow uses before "_jpg.rf.<hash>".
    2. Remaps classes: source 'head' -> our 'no_helmet', source 'helmet'
       -> our 'helmet' (2-class project: no 'person' class, since the
       source dataset doesn't have one in this version).
    3. Stratified-subsamples down to a target size, deliberately
       over-representing images that contain at least one 'no_helmet'
       object (they are the minority class: 1,307 of 7,035 unique photos)
       so the final dataset isn't as skewed as the raw source data.
    4. Writes a flat images/ + labels/ pool, ready for scripts/split_dataset.py.

Usage:
    python scripts/prepare_v3_hardhat_dataset.py \
        --src "../Hard Hat Workers.v3-v3.yolov8" \
        --dst /tmp/v3_pool \
        --target-total 270 --target-no-helmet-images 120 \
        --seed 42
"""
import argparse
import random
import re
import shutil
from pathlib import Path

SOURCE_CLASSES = ["head", "helmet"]  # v3 export's own order (from its data.yaml)
TARGET_CLASSES = ["helmet", "no_helmet"]  # our 2-class scheme: 0=helmet, 1=no_helmet
REMAP = {"head": "no_helmet", "helmet": "helmet"}
TARGET_ID = {name: i for i, name in enumerate(TARGET_CLASSES)}
SOURCE_TO_TARGET_ID = {i: TARGET_ID[REMAP[name]] for i, name in enumerate(SOURCE_CLASSES)}

BASE_RE = re.compile(r"(.+?)_jpg\.rf\.")


def base_id(filename: str) -> str:
    m = BASE_RE.match(filename)
    return m.group(1) if m else Path(filename).stem


def collect_unique_reps(src: Path):
    """One representative (image, label) per unique source photo, across train+test."""
    reps = {}
    for split in ["train", "test"]:
        img_dir = src / split / "images"
        lbl_dir = src / split / "labels"
        if not img_dir.exists():
            continue
        seen = set()
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            b = base_id(img.name)
            if b in seen:
                continue
            seen.add(b)
            lbl = lbl_dir / (img.stem + ".txt")
            reps[f"{split}:{b}"] = (img, lbl)
    return reps


def remap_label_lines(lbl_path: Path):
    if not lbl_path.exists():
        return [], set()
    out_lines = []
    classes_present = set()
    for line in lbl_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        old_id = int(parts[0])
        new_id = SOURCE_TO_TARGET_ID[old_id]
        out_lines.append(" ".join([str(new_id)] + parts[1:]))
        classes_present.add(TARGET_CLASSES[new_id])
    return out_lines, classes_present


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Hard Hat Workers v3 export root")
    ap.add_argument("--dst", required=True, help="output flat pool dir (images/ + labels/)")
    ap.add_argument("--target-total", type=int, default=270)
    ap.add_argument("--target-no-helmet-images", type=int, default=120,
                     help="how many of the target-total should contain >=1 no_helmet object")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)

    reps = collect_unique_reps(src)
    print(f"Unique source photos found: {len(reps)}")

    has_no_helmet, helmet_only = [], []
    remapped_cache = {}
    for key, (img, lbl) in reps.items():
        out_lines, classes_present = remap_label_lines(lbl)
        remapped_cache[key] = (img, out_lines)
        if "no_helmet" in classes_present:
            has_no_helmet.append(key)
        elif "helmet" in classes_present:
            helmet_only.append(key)
        # (images with zero objects are excluded from both — none existed in this source)

    print(f"  images with >=1 no_helmet object: {len(has_no_helmet)}")
    print(f"  helmet-only images: {len(helmet_only)}")

    rng = random.Random(args.seed)
    n_no_helmet = min(args.target_no_helmet_images, len(has_no_helmet))
    n_helmet_only = min(args.target_total - n_no_helmet, len(helmet_only))
    chosen = rng.sample(has_no_helmet, n_no_helmet) + rng.sample(helmet_only, n_helmet_only)
    rng.shuffle(chosen)

    print(f"\nSelected {len(chosen)} images "
          f"({n_no_helmet} with no_helmet objects, {n_helmet_only} helmet-only)")

    class_totals = {c: 0 for c in TARGET_CLASSES}
    for key in chosen:
        img, out_lines = remapped_cache[key]
        split_tag = key.split(":")[0]
        safe_name = f"{split_tag}_{img.name}"
        shutil.copy2(img, dst / "images" / safe_name)
        (dst / "labels" / (Path(safe_name).stem + ".txt")).write_text("\n".join(out_lines))
        for line in out_lines:
            class_totals[TARGET_CLASSES[int(line.split()[0])]] += 1

    print(f"\nFinal pool written to: {dst}")
    print(f"Instance totals: {class_totals}")
    print("\nNext:")
    print(f"  python scripts/split_dataset.py --src {dst} --dst dataset --seed {args.seed}")
    print("  python scripts/validate_dataset.py --dataset dataset --classes helmet no_helmet")


if __name__ == "__main__":
    main()
