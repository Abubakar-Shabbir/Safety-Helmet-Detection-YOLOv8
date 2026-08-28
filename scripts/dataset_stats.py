#!/usr/bin/env python3
"""
dataset_stats.py — Compute and plot dataset statistics for the report /
notebook (Section 11: Dataset Quality Analysis).

Usage:
    python scripts/dataset_stats.py --dataset dataset/ \
        --classes person helmet no_helmet --out outputs/training_results

Produces:
    - printed per-split / overall class distribution table
    - class_distribution.png (bar chart, saved to --out)
    - split_sizes.png (train/val/test pie chart, saved to --out)
"""
import argparse
from collections import Counter
from pathlib import Path

SPLITS = ["train", "val", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def count_split(dataset_root: Path, split: str, class_names):
    img_dir = dataset_root / "images" / split
    lbl_dir = dataset_root / "labels" / split
    images = [p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS] if img_dir.exists() else []
    counts = Counter()
    empty_files = 0
    for img in images:
        lbl = lbl_dir / (img.stem + ".txt")
        if not lbl.exists():
            continue
        text = lbl.read_text().strip()
        if not text:
            empty_files += 1
            continue
        for line in text.splitlines():
            parts = line.split()
            if parts and parts[0].isdigit():
                idx = int(parts[0])
                if 0 <= idx < len(class_names):
                    counts[class_names[idx]] += 1
    return len(images), counts, empty_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--classes", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/training_results")
    args = ap.parse_args()

    root = Path(args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    overall = Counter()
    split_sizes = {}
    print(f"{'split':<8}{'images':<10}{'empty_lbls':<12}" + "".join(f"{c:<12}" for c in args.classes))
    for split in SPLITS:
        n_img, counts, empty = count_split(root, split, args.classes)
        split_sizes[split] = n_img
        for c in args.classes:
            overall[c] += counts.get(c, 0)
        row = f"{split:<8}{n_img:<10}{empty:<12}" + "".join(f"{counts.get(c, 0):<12}" for c in args.classes)
        print(row)

    print(f"\nTotal images: {sum(split_sizes.values())}")
    print(f"Overall class distribution: {dict(overall)}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # class distribution bar chart
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(list(overall.keys()), list(overall.values()), color=["#4C72B0", "#DD8452", "#55A868"])
        ax.set_ylabel("Instance count")
        ax.set_title("Class Distribution (all splits)")
        fig.tight_layout()
        fig.savefig(out / "class_distribution.png", dpi=150)
        plt.close(fig)

        # split size pie chart
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.pie(split_sizes.values(), labels=split_sizes.keys(), autopct="%1.1f%%",
               colors=["#4C72B0", "#DD8452", "#55A868"])
        ax.set_title("Train / Val / Test Split")
        fig.tight_layout()
        fig.savefig(out / "split_sizes.png", dpi=150)
        plt.close(fig)

        print(f"\nSaved plots to {out}/class_distribution.png and {out}/split_sizes.png")
    except ImportError:
        print("\nmatplotlib not installed — skipped plot generation "
              "(available by default in Google Colab).")


if __name__ == "__main__":
    main()
