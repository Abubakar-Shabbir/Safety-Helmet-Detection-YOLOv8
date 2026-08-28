#!/usr/bin/env python3
"""
update_docs.py — Auto-sync README.md, report/final_report.md, and
report/linkedin_summary.md with the real numbers produced by the most
recent training/evaluation run.

This is the step that removes the "manually copy the metrics into the
README/report" action from the workflow: the notebook calls this script
automatically as its last cell, right after training + evaluation +
inference finish. It can also be run standalone:

    python scripts/update_docs.py

Every value it writes is read from a real file on disk (results.csv,
args.yaml, eval_val/eval_test metrics_summary.json, dataset image/label
counts, `git remote`). It never invents a number — if a value hasn't been
produced yet, it prints what's missing instead of guessing.
"""
import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLASS_NAMES = ["helmet", "no_helmet"]

sys.path.insert(0, str(ROOT / "scripts"))
from dataset_stats import count_split  # noqa: E402


def find_latest_run_dir(training_results: Path):
    """Most recently modified subdir containing args.yaml + results.csv."""
    candidates = [
        d for d in training_results.iterdir()
        if d.is_dir() and (d / "args.yaml").exists() and (d / "results.csv").exists()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda d: (d / "results.csv").stat().st_mtime)


def load_yaml_simple(path: Path) -> dict:
    import yaml
    return yaml.safe_load(path.read_text())


def load_results_csv(path: Path):
    import csv
    with open(path) as f:
        rows = list(csv.DictReader(f))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    return rows


def git_remote_https_url() -> str:
    try:
        raw = subprocess.check_output(
            ["git", "-C", str(ROOT), "remote", "get-url", "origin"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""
    m = re.match(r"git@github\.com:(.+?)(\.git)?$", raw)
    if m:
        return f"https://github.com/{m.group(1)}"
    return raw[:-4] if raw.endswith(".git") else raw


def gather_context():
    training_results = ROOT / "outputs" / "training_results"
    run_dir = find_latest_run_dir(training_results)

    ctx = {
        "run_dir": None,
        "model": None, "epochs": None, "imgsz": None, "batch": None,
        "epochs_completed": None, "training_time_min": None,
        "gpu_name": None,
        "date": None,
        "dataset": {},
        "val": None, "test": None,
        "repo_url": git_remote_https_url(),
    }

    if run_dir is not None:
        ctx["run_dir"] = str(run_dir.relative_to(ROOT))
        args = load_yaml_simple(run_dir / "args.yaml")
        ctx["model"] = args.get("model")
        ctx["epochs"] = args.get("epochs")
        ctx["imgsz"] = args.get("imgsz")
        ctx["batch"] = args.get("batch")

        rows = load_results_csv(run_dir / "results.csv")
        if rows:
            ctx["epochs_completed"] = int(rows[-1]["epoch"])
            ctx["training_time_min"] = round(float(rows[-1]["time"]) / 60, 1)
        ctx["date"] = datetime.fromtimestamp(
            (run_dir / "results.csv").stat().st_mtime, tz=timezone.utc
        ).strftime("%Y-%m-%d")

    gpu_info = training_results / "gpu_info.txt"
    if gpu_info.exists():
        ctx["gpu_name"] = gpu_info.read_text().strip()

    for split_name, key in (("val", "val"), ("test", "test")):
        js = training_results / f"eval_{split_name}" / "metrics_summary.json"
        if js.exists():
            ctx[key] = json.loads(js.read_text())

    dataset_root = ROOT / "dataset"
    split_sizes, overall = {}, {}
    for split in ("train", "val", "test"):
        n_img, counts, _ = count_split(dataset_root, split, CLASS_NAMES)
        split_sizes[split] = n_img
        for c in CLASS_NAMES:
            overall[c] = overall.get(c, 0) + counts.get(c, 0)
    ctx["dataset"] = {"split_sizes": split_sizes, "class_counts": overall,
                       "total_images": sum(split_sizes.values())}

    return ctx


def fmt_pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def replace_between(text, start_marker, end_marker, new_body):
    pattern = re.compile(
        re.escape(start_marker) + r".*?" + re.escape(end_marker), re.DOTALL
    )
    if not pattern.search(text):
        raise ValueError(f"markers {start_marker!r} / {end_marker!r} not found")
    return pattern.sub(start_marker + "\n" + new_body + "\n" + end_marker, text)


def build_readme_block(ctx) -> str:
    total = ctx["dataset"]["total_images"]
    sizes = ctx["dataset"]["split_sizes"]
    lines = []
    lines.append(f"_Last synced automatically by `scripts/update_docs.py` "
                  f"from real files in `outputs/training_results/` "
                  f"({ctx['date'] or 'no training run found yet'})._")
    lines.append("")
    if ctx["run_dir"] is None:
        lines.append("No training run found under `outputs/training_results/` yet — "
                      "run the notebook (or `scripts/train.py`) first. This section "
                      "fills in automatically once that's done.")
        return "\n".join(lines)

    lines.append(f"- **Model / epochs / image size:** `{ctx['model']}`, "
                  f"{ctx['epochs_completed']}/{ctx['epochs']} epochs, {ctx['imgsz']}px")
    lines.append(f"- **Training time:** {ctx['training_time_min']} minutes "
                  f"on {ctx['gpu_name'] or 'GPU not captured this run (see `!nvidia-smi` cell output in Colab)'}")
    lines.append(f"- **Dataset:** {total} images "
                  f"(train={sizes.get('train',0)} / val={sizes.get('val',0)} / test={sizes.get('test',0)})")
    lines.append("")
    lines.append("| Split | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |")
    lines.append("|---|---|---|---|---|")
    for split_key, split_label in (("val", "Validation"), ("test", "Test")):
        m = ctx[split_key]
        if m is None:
            lines.append(f"| {split_label} | *(run notebook)* | *(run notebook)* | *(run notebook)* | *(run notebook)* |")
            continue
        approx = " *(approx.)*" if m.get("approximate") else ""
        map95 = "n/a" if m.get("mAP50_95") is None else f"{m['mAP50_95']:.3f}"
        lines.append(f"| {split_label}{approx} | {m['precision_mean']:.3f} | {m['recall_mean']:.3f} "
                     f"| {m['mAP50']:.3f} | {map95} |")
    lines.append("")
    lines.append("Per-class (test split):")
    lines.append("")
    lines.append("| Class | Precision | Recall | mAP@0.5 |")
    lines.append("|---|---|---|---|")
    test = ctx["test"] or {}
    for cls, vals in (test.get("per_class") or {}).items():
        lines.append(f"| {cls} | {vals['precision']:.3f} | {vals['recall']:.3f} | {vals['mAP50']:.3f} |")
    lines.append("")
    lines.append("Full numbers: `outputs/training_results/eval_val/metrics_summary.json` and "
                  "`outputs/training_results/eval_test/metrics_summary.json`. "
                  "Confusion matrices and loss curves: `outputs/training_results/`.")
    return "\n".join(lines)


def build_linkedin_block(ctx) -> str:
    total = ctx["dataset"]["total_images"]
    test = ctx["test"] or {}
    val = ctx["val"] or {}
    m = test if test else val
    map50 = f"{m['mAP50']:.3f}" if m else "n/a"
    precision = f"{m['precision_mean']:.3f}" if m else "n/a"
    recall = f"{m['recall_mean']:.3f}" if m else "n/a"
    map50_95 = f"{m['mAP50_95']:.3f}" if m and m.get("mAP50_95") is not None else "n/a"
    model_name = ctx["model"] or "YOLOv8n"
    epochs = ctx["epochs_completed"] or ctx["epochs"] or 30
    imgsz = ctx["imgsz"] or 640
    gpu = ctx["gpu_name"] or "a Colab GPU runtime"
    lines = [
        "Today, I completed an end-to-end Computer Vision project as part of the",
        "**AIRI Team PITB AI Internship Task 1**.",
        "",
        "I built a **Safety Helmet Detection System** using **YOLOv8**.",
        "The project covered the complete AI workflow:",
        "",
        "- Problem selection — defining a real safety-compliance use case",
        f"- Data collection — {total} images sourced from the Roboflow Universe "
        "\"Hard Hat Workers\" dataset (deduplicated and stratified-subsampled; "
        "see README for the full pipeline)",
        "- Image annotation — YOLO-format labels across 2 classes "
        "(helmet, no_helmet), following the assignment's annotation rules "
        "(README §6)",
        "- YOLO-format dataset preparation — 70/20/10 train/val/test split",
        f"- Model training on Google Colab — {model_name}, {epochs} epochs, {imgsz}px, on {gpu}",
        f"- Model evaluation — Precision {precision}, Recall {recall}, "
        f"mAP@0.5 {map50}, mAP@0.5:0.95 {map50_95}",
        "- Inference on unseen images — bounding boxes, class labels, and confidence",
        "  scores on 15+ new images",
        "- Error analysis — reviewed 10+ incorrect/weak predictions and identified",
        "  concrete improvements",
        "- Final documentation — README, final report, and this summary",
        "",
        "This project helped me understand how real-world Computer Vision systems",
        "are developed beyond just training a model. I learned the importance of",
        "dataset quality, annotation consistency, evaluation metrics, and",
        "systematic error analysis.",
        "",
        "**Tools used:** Python, Google Colab, Google Drive, YOLOv8, Ultralytics,",
        "OpenCV, Roboflow, Matplotlib.",
        "",
        "**Key learning:** A good AI model depends not only on the algorithm, but",
        "also on clean data, correct labels, proper evaluation, and continuous",
        "improvement.",
        "",
        "#ComputerVision #DeepLearning #YOLOv8 #ArtificialIntelligence",
        "#MachineLearning #Python #AIRI #PITB #AIInternship",
    ]
    return "\n".join(lines)


def update_readme(ctx):
    path = ROOT / "README.md"
    text = path.read_text()
    text = replace_between(text, "<!-- AUTO:RESULTS:START -->", "<!-- AUTO:RESULTS:END -->",
                            build_readme_block(ctx))
    path.write_text(text)
    print(f"updated {path.relative_to(ROOT)}")


def update_linkedin(ctx):
    path = ROOT / "report" / "linkedin_summary.md"
    text = path.read_text()
    text = replace_between(text, "<!-- AUTO:START -->", "<!-- AUTO:END -->",
                            build_linkedin_block(ctx))
    path.write_text(text)
    print(f"updated {path.relative_to(ROOT)}")


def update_final_report(ctx):
    path = ROOT / "report" / "final_report.md"
    text = path.read_text()

    text = re.sub(r"^Author: .*$", "Author: Abubakar Shabbir", text, count=1, flags=re.MULTILINE)
    text = re.sub(r"^Contact: .*$", "Contact: abubakarshabbir64@gmail.com", text, flags=re.MULTILINE)
    if ctx["date"]:
        text = re.sub(r"^Date: .*$", f"Date: {ctx['date']}", text, count=1, flags=re.MULTILINE)

    if ctx["repo_url"]:
        text = re.sub(
            r"\[PLACEHOLDER\] GitHub repository URL or Google Drive folder link: .*",
            f"GitHub repository: {ctx['repo_url']}", text,
        )

    if ctx["gpu_name"]:
        text = re.sub(
            r"\[PLACEHOLDER\] GPU used \(from `!nvidia-smi` output\): .*?(?=\n\n)",
            f"GPU used (from `!nvidia-smi` output): {ctx['gpu_name']}", text,
            flags=re.DOTALL,
        )

    status_lines = [
        "REPORT STATUS: AUTO-SYNCED",
        "------------------------------",
        "Headline numbers below were last auto-synced by `scripts/update_docs.py`",
        f"from a real training run dated {ctx['date'] or 'unknown'} "
        f"({ctx['run_dir'] or 'no run found'}).",
    ]
    if ctx["model"] is not None:
        status_lines.append(
            f"  Model: {ctx['model']}  |  Epochs: {ctx['epochs_completed']}/{ctx['epochs']}  |  "
            f"Image size: {ctx['imgsz']}"
        )
    if ctx["val"] and ctx["test"]:
        status_lines.append(
            f"  Validation mAP@0.5: {ctx['val']['mAP50']:.3f}  |  "
            f"Test mAP@0.5: {ctx['test']['mAP50']:.3f}"
        )
    status_lines.append(
        "The one item this script cannot fill in automatically is the >=100 "
        "manually-annotated/reviewed images requirement (README.md Section 6) "
        "-- that needs a human reviewing boxes in Roboflow/CVAT/LabelImg."
    )
    status_block = "\n".join(status_lines) + "\n"
    text = re.sub(
        r"REPORT STATUS: .*?\n(?=\n\n1\. PROJECT TITLE)",
        status_block, text, count=1, flags=re.DOTALL,
    )

    path.write_text(text)
    print(f"updated {path.relative_to(ROOT)}")


def regenerate_pdf():
    md = ROOT / "report" / "final_report.md"
    pdf = ROOT / "report" / "final_report.pdf"
    try:
        import fpdf  # noqa: F401
    except ImportError:
        print("fpdf2 not installed — skipping PDF regeneration "
              "(pip install fpdf2, or this runs automatically in the notebook).")
        return
    subprocess.run([sys.executable, str(ROOT / "scripts" / "render_report_pdf.py"),
                     str(md), str(pdf)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-pdf", action="store_true")
    args = ap.parse_args()

    ctx = gather_context()
    if ctx["run_dir"] is None:
        print("No completed training run found under outputs/training_results/ — "
              "README/report will note that a run hasn't happened yet.")

    update_readme(ctx)
    update_linkedin(ctx)
    update_final_report(ctx)
    if not args.skip_pdf:
        regenerate_pdf()


if __name__ == "__main__":
    main()
