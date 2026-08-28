#!/usr/bin/env python3
"""
train.py — YOLOv8 training entry point (Phase 7).

Mirrors exactly what the assignment's Colab notebook cells do, packaged as a
standalone script for reproducibility outside the notebook (e.g. if you
prefer `python scripts/train.py` in a Colab cell over inline code).

Usage (in Colab, after mounting Drive and `pip install -U ultralytics`):
    python scripts/train.py \
        --data /content/drive/MyDrive/cv_project/dataset/data.yaml \
        --model yolov8n.pt \
        --epochs 30 \
        --imgsz 640 \
        --batch 8 \
        --project /content/drive/MyDrive/cv_project/outputs/training_results \
        --name yolov8n_baseline

Requires: `pip install ultralytics` and a CUDA GPU runtime for realistic
training time (CPU training will run but is far slower).
"""
import argparse
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="pretrained checkpoint (assignment minimum: yolov8n.pt)")
    ap.add_argument("--epochs", type=int, default=30, help="assignment minimum: 30")
    ap.add_argument("--imgsz", type=int, default=640, help="assignment requirement: 640")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--project", default="outputs/training_results")
    ap.add_argument("--name", default="yolov8n_baseline")
    ap.add_argument("--patience", type=int, default=20, help="early-stopping patience")
    args = ap.parse_args()

    from ultralytics import YOLO
    import torch

    gpu_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_available else "CPU (no GPU detected)"
    device = 0 if gpu_available else "cpu"
    print(f"Device: {gpu_name}")
    if not gpu_available:
        print("WARNING: no GPU detected. Training will be much slower and the "
              "assignment expects a Colab GPU runtime — switch Runtime > "
              "Change runtime type > GPU before training for real.")

    model = YOLO(args.model)

    start = time.time()
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        pretrained=True,
        project=args.project,
        name=args.name,
        patience=args.patience,
        device=device,
    )
    elapsed = time.time() - start

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print(f"  model      : {args.model}")
    print(f"  epochs     : {args.epochs}")
    print(f"  image size : {args.imgsz}")
    print(f"  batch size : {args.batch}")
    print(f"  device     : {gpu_name}")
    print(f"  time       : {elapsed / 60:.1f} minutes")
    print(f"  results dir: {results.save_dir}")
    print(f"  best.pt    : {results.save_dir}/weights/best.pt")
    print("=" * 60)
    print("\nRecord the values above (model/epochs/imgsz/batch/device/time) "
          "in the final report — do not estimate or fabricate them.")


if __name__ == "__main__":
    main()
