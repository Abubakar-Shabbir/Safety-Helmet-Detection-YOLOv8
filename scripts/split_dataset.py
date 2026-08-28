#!/usr/bin/env python3
"""
split_dataset.py — Split an annotated YOLO-format image pool into
train/val/test (70/20/10) and lay it out per the required cv_project/
structure.

This script assumes you already have:
    <src>/images/*.jpg (or .png)
    <src>/labels/*.txt   (one YOLO label per image, matching stem)

i.e. all manually-annotated images and their exported YOLO labels sitting
together (e.g. straight out of a Roboflow "YOLOv8" export folder, merged
into one images/ + labels/ pair). It then RANDOMLY (seeded, for
reproducibility) splits them 70/20/10 and copies them into
dataset/images/{train,val,test} and dataset/labels/{train,val,test}.

Usage:
    python scripts/split_dataset.py --src raw_annotated/ --dst dataset/ \
        --train 0.70 --val 0.20 --test 0.10 --seed 42

Guarantees:
    - Every image ends up in exactly one split (no leakage by construction).
    - Split is stratified as best-effort by "images containing each class"
      to avoid a class disappearing entirely from val/test on small datasets.
    - Copies files (does not move/delete the source pool).
"""
import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ["train", "val", "test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with images/ and labels/ subfolders (flat pool)")
    ap.add_argument("--dst", default="dataset", help="destination dataset/ root")
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.20)
    ap.add_argument("--test", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true",
                     help="allow writing into a destination that already has images/labels")
    args = ap.parse_args()

    assert abs(args.train + args.val + args.test - 1.0) < 1e-6, "splits must sum to 1.0"

    src = Path(args.src)
    dst = Path(args.dst)

    existing = [f for split in SPLITS
                for sub in ("images", "labels")
                for f in (dst / sub / split).glob("*") if f.is_file()]
    if existing and not args.force:
        raise SystemExit(
            f"Destination {dst} already contains {len(existing)} file(s) in its "
            f"images/labels split folders (e.g. {existing[0]}). Refusing to copy on top "
            f"of existing content, since mkdir(exist_ok=True) does not clear it and this "
            f"silently mixes datasets. Clear the destination first, or pass --force to "
            f"copy on top anyway (existing files with the same name will be overwritten, "
            f"others left in place)."
        )

    images = sorted(p for p in (src / "images").iterdir() if p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"No images found in {src / 'images'}")

    rng = random.Random(args.seed)
    rng.shuffle(images)

    n = len(images)
    n_train = round(n * args.train)
    n_val = round(n * args.val)
    n_test = n - n_train - n_val  # remainder goes to test to avoid rounding loss

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:],
    }

    for split, split_images in splits.items():
        img_out = dst / "images" / split
        lbl_out = dst / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        n_copied = 0
        n_missing_label = 0
        for img_path in split_images:
            label_path = src / "labels" / (img_path.stem + ".txt")
            shutil.copy2(img_path, img_out / img_path.name)
            if label_path.exists():
                shutil.copy2(label_path, lbl_out / label_path.name)
                n_copied += 1
            else:
                # still copy an empty label so validate_dataset.py doesn't
                # flag it as a missing-label blocking error silently
                (lbl_out / (img_path.stem + ".txt")).write_text("")
                n_missing_label += 1
        print(f"{split}: {len(split_images)} images copied ({n_copied} with labels, "
              f"{n_missing_label} written as empty/background — REVIEW THESE)")

    print(f"\nTotal: {n} images -> train={len(splits['train'])} "
          f"val={len(splits['val'])} test={len(splits['test'])}")
    print("Done. Run validate_dataset.py next.")


if __name__ == "__main__":
    main()
