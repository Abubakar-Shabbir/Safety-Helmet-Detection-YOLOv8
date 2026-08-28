#!/usr/bin/env python3
"""
import_roboflow_export.py — Import a Roboflow "YOLOv8" export (which already
ships train/valid/test folders, each with images/ + labels/, plus its own
data.yaml) into this project's dataset/ structure, remapping class IDs to
match our data.yaml (0=person, 1=helmet, 2=no_helmet).

Roboflow's own class order is whatever order the classes were created in
(e.g. it might be ['head', 'helmet', 'person'] alphabetically) — this
script reads the source data.yaml, builds an ID remap to our target order,
and rewrites every label file accordingly (never just copies blindly).

Usage:
    python scripts/import_roboflow_export.py \
        --src "../Hard Hat Workers.v10-raw-allclasses.yolov8" \
        --dst dataset \
        --class-map head=no_helmet person=person helmet=helmet

    (--class-map old_name=new_name for every class in the source dataset;
     new_name must be one of our target classes: person, helmet, no_helmet)

What it does:
    1. Reads <src>/data.yaml for the source class list.
    2. Validates every source class is covered by --class-map.
    3. For each of train/valid(-> our 'val')/test, copies images unchanged
       and rewrites labels/*.txt with remapped class_id, dropping any
       object lines whose class isn't in --class-map (with a warning).
    4. Reports final counts per split/class so you can sanity check before
       running scripts/validate_dataset.py.

This script does NOT invent, drop, or hand-annotate anything beyond the
class-ID remap described above — it is a straight, auditable relabeling
of an existing export.
"""
import argparse
import shutil
from pathlib import Path

import yaml

TARGET_CLASSES = ["person", "helmet", "no_helmet"]
TARGET_ID = {name: i for i, name in enumerate(TARGET_CLASSES)}

SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_class_map(pairs):
    mapping = {}
    for p in pairs:
        if "=" not in p:
            raise SystemExit(f"--class-map entries must be old=new, got: {p}")
        old, new = p.split("=", 1)
        if new not in TARGET_ID:
            raise SystemExit(f"--class-map target '{new}' must be one of {TARGET_CLASSES}")
        mapping[old] = new
    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Roboflow YOLOv8 export root (has data.yaml, train/, valid|test/)")
    ap.add_argument("--dst", default="dataset")
    ap.add_argument("--class-map", nargs="+", required=True, help="old_name=new_name for every source class")
    ap.add_argument("--drop-unmapped", action="store_true",
                     help="if set, silently drop object lines for classes not in --class-map "
                          "instead of erroring out")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    class_map = parse_class_map(args.class_map)

    src_yaml = yaml.safe_load((src / "data.yaml").read_text())
    src_names = src_yaml["names"]
    if isinstance(src_names, dict):
        src_names = [src_names[i] for i in range(len(src_names))]
    print(f"Source classes ({len(src_names)}): {src_names}")

    unmapped = [n for n in src_names if n not in class_map]
    if unmapped and not args.drop_unmapped:
        raise SystemExit(
            f"Source classes not covered by --class-map: {unmapped}\n"
            f"Add them to --class-map (old=person|helmet|no_helmet) or pass --drop-unmapped "
            f"to discard objects of these classes."
        )
    if unmapped:
        print(f"WARNING: dropping unmapped classes: {unmapped}")

    # old_id -> new_id (or None to drop)
    id_remap = {}
    for old_id, old_name in enumerate(src_names):
        new_name = class_map.get(old_name)
        id_remap[old_id] = TARGET_ID[new_name] if new_name else None

    totals = {c: 0 for c in TARGET_CLASSES}
    for src_split, dst_split in SPLIT_MAP.items():
        src_img_dir = src / src_split / "images"
        src_lbl_dir = src / src_split / "labels"
        if not src_img_dir.exists():
            continue

        dst_img_dir = dst / "images" / dst_split
        dst_lbl_dir = dst / "labels" / dst_split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        n_images = 0
        n_dropped_objects = 0
        for img_path in sorted(src_img_dir.iterdir()):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            n_images += 1
            shutil.copy2(img_path, dst_img_dir / img_path.name)

            src_lbl = src_lbl_dir / (img_path.stem + ".txt")
            out_lines = []
            if src_lbl.exists():
                for line in src_lbl.read_text().strip().splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    old_id = int(parts[0])
                    new_id = id_remap.get(old_id)
                    if new_id is None:
                        n_dropped_objects += 1
                        continue
                    out_lines.append(" ".join([str(new_id)] + parts[1:]))
                    totals[TARGET_CLASSES[new_id]] += 1
            (dst_lbl_dir / (img_path.stem + ".txt")).write_text("\n".join(out_lines))

        print(f"{src_split} -> {dst_split}: {n_images} images imported, "
              f"{n_dropped_objects} object(s) dropped (unmapped class)")

    print(f"\nFinal instance totals: {totals}")
    print("\nNext: python scripts/validate_dataset.py --dataset dataset --classes person helmet no_helmet")


if __name__ == "__main__":
    main()
