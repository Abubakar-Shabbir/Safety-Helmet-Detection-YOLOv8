# Safety Helmet Detection Using YOLOv8

**AIRI Team PITB — AI Internship, Task 1: End-to-End Computer Vision Project**
Submitted to: Omar Farooq — Associate AI/ML Engineer
Author: Abubakar Shabbir — abubakarshabbir64@gmail.com

> **Status note:** The dataset is real and built (270 images, sourced from
> Roboflow Universe, deduplicated, split 70/20/10, validated with 0
> issues), and a real YOLOv8n model has been trained, evaluated on both
> the validation and test splits, and used for inference on the held-out
> test set — see **Results** (§14) below, all numbers synced automatically
> from `outputs/training_results/` by `scripts/update_docs.py`. The one
> item that's still genuinely open is the **manual annotation review of
> ≥100 images** (see §6) — that requires a human looking at boxes in
> Roboflow/CVAT/LabelImg and cannot be scripted. Nothing in this document
> claims a metric or training run that hasn't actually been produced.

---

## 1. Project Overview

An end-to-end object-detection pipeline that trains a YOLOv8 model to
detect **helmet** and **no_helmet** (bare head) in images, covering the
full workflow required by Task 1: problem selection, data collection,
annotation review, YOLO dataset preparation, Colab/GPU training,
evaluation, inference on unseen images, and error analysis.

## 2. Problem Statement

Manual safety-compliance checks on construction sites, factories, and roads
are slow, inconsistent, and don't scale to continuous CCTV monitoring. This
project builds an automated detector that flags people **not** wearing a
safety helmet from a single image or video frame.

## 3. Objectives

- Detect helmets and helmet-less (bare) heads in a scene.
- Reach a working baseline with YOLOv8n trained for 30+ epochs at 640px.
- Produce measurable, honestly-reported evaluation metrics (Precision,
  Recall, mAP@0.5, mAP@0.5:0.95) and a per-class breakdown.
- Document dataset, training, evaluation, and failure modes for a
  portfolio-ready submission (GitHub + LinkedIn).

## 4. Dataset

- **Actual size: 270 images** (assignment range: 150–300). ✅
- **Actual split: 189 train / 54 val / 27 test** (70.0% / 20.0% / 10.0%),
  built with `scripts/split_dataset.py`, verified with
  `scripts/validate_dataset.py` — **0 blocking issues, 0 warnings**
  (no missing/orphan labels, no duplicate images, no cross-split leakage).
- **Actual class balance:** 699 `helmet` instances, 649 `no_helmet`
  instances across all splits — deliberately stratified during sampling
  (see below) so the minority class isn't buried.
- **Source:** [Hard Hat Workers](https://universe.roboflow.com/joseph-nelson/hard-hat-workers)
  dataset (v3 export), by Joseph Nelson / Roboflow, originally provided by
  Northeastern University – China, **Public Domain** license. Downloaded
  from Roboflow Universe as a YOLOv8-format export.
- **Why this version needed adapting:** the v3 export applies ~3x
  augmentation to every training photo (5,269 unique source photos ->
  15,807 train images) and only has `head`/`helmet` classes (no `person`),
  with a 75/25 split and no validation folder. None of that fits the
  assignment's requirements directly, so `scripts/prepare_v3_hardhat_dataset.py`:
  1. **Deduplicates** — keeps exactly one representative image per unique
     source photo (7,035 unique photos found across train+test), discarding
     the augmented copies.
  2. **Remaps classes** — source `head` → our `no_helmet`, source `helmet` →
     our `helmet`.
  3. **Stratified-subsamples** to 270 images, deliberately including 120 of
     the 1,307 available images that contain a `no_helmet` object (instead
     of the ~50 a pure random sample of 270 would give), so the final set
     isn't as skewed as the raw source data (raw instance ratio was ~3:1
     helmet:head; our subsample is ~1:1).
  4. Hands off to `scripts/split_dataset.py` for the actual 70/20/10 split.
- **Diversity observed in the sampled set:** different camera angles,
  backgrounds (construction sites, tunnels, scaffolding), lighting
  (including a night/artificial-light scene), distances, multiple people
  per image, and partial occlusion — visually confirmed via the notebook's
  annotation-visualization cell (Section 9).

> **MANUAL ACTION REQUIRED (still open):** the assignment separately
> requires **at least 100 manually annotated images** — these 270 images
> use Roboflow's **pre-existing** labels, which is a different thing (see
> §6 below and `report/final_report.md` §10 for how to close this gap).

## 5. Classes

| class_id | class_name | description |
|---|---|---|
| 0 | helmet | a head wearing a safety helmet |
| 1 | no_helmet | a bare head with no safety helmet worn |

> **Scope change from the original 3-class plan:** the project was
> originally scoped as person/helmet/no_helmet. The actual dataset source
> (Hard Hat Workers v3) doesn't include a `person` class, so the project
> was rescoped to 2 classes — still within the assignment's allowed 2–5
> class range. See `CHECKLIST.md` and `report/final_report.md` for the
> full rationale.

## 6. Annotation

**Current status:** all 270 labels come from the Hard Hat Workers v3
Roboflow export — these are **pre-existing / automated annotations**, not
manually created by the intern. The assignment requires **at least 100
manually annotated images**, which is a distinct, still-open requirement.

**Annotation rules** (apply to any new/reviewed annotations):
1. Draw tight bounding boxes around each object.
2. Label every visible target object — one box per object (never one box
   around multiple objects).
3. Don't include excessive background inside a box.
4. Don't label unclear/ambiguous objects.
5. Annotate a partially visible object only if its class is still clearly
   identifiable.
6. Keep class names/IDs consistent across the whole dataset.
7. Review every annotation file before training
   (`python scripts/validate_dataset.py`).

> **MANUAL ACTION REQUIRED — closing the "≥100 manually annotated" gap:**
> Open at least 100 of the 270 images in **Roboflow Annotate, CVAT, or
> LabelImg** and manually **review and correct** their existing
> `helmet`/`no_helmet` boxes (tighten loose boxes, fix any wrong labels,
> add any missed objects). This is legitimate "manual annotation work" the
> assignment allows when starting from existing labels, **as long as it's
> disclosed as reviewed-not-created-from-scratch** — record the exact
> count reviewed in `report/final_report.md` §10. Re-export afterward and
> re-run `scripts/validate_dataset.py`. (Alternative: manually annotate
> ≥100 *new* images from scratch instead — either satisfies the
> requirement; reviewing existing ones is the faster path.)

## 7. Dataset Structure

```
cv_project/
├── dataset/
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   └── data.yaml
├── notebooks/
│   └── training_notebook.ipynb
├── outputs/
│   ├── training_results/
│   ├── predictions/
│   └── demo_results/
├── models/
│   └── best.pt
├── report/
│   └── final_report.pdf
├── scripts/                 # (justified addition — see note below)
├── demo/                    # (justified addition — optional Streamlit demo)
├── README.md
└── requirements.txt
```

> **Deviation note:** the assignment's required tree does not list a
> `scripts/` or `demo/` folder. They were added because the assignment's
> own final-handoff checklist (dataset prep scripts, validation script,
> training/evaluation/inference code, optional demo) requires this code to
> exist somewhere reusable outside the notebook. No required folder was
> removed or renamed.

## 8. YOLO Format

Each image has a matching `.txt` label file with one line per object:

```
<class_id> <x_center> <y_center> <width> <height>
```

All values normalized to `[0, 1]`. Example (0=helmet, 1=no_helmet):

```
0 0.512500 0.460000 0.210000 0.180000
1 0.220000 0.650000 0.120000 0.190000
```

## 9. Installation

```bash
git clone <this-repo-or-drive-link>
cd cv_project
pip install -r requirements.txt
```

## 10. Google Colab Setup

There is no manual upload step. Open `notebooks/training_notebook.ipynb`
in Colab (Runtime → Change runtime type → GPU), set `REPO_URL` in the
first config cell if you're working from a fork, and run all cells. The
notebook's environment-setup section automatically:

```python
from google.colab import drive
drive.mount('/content/drive')

# clones the repo into Drive on first run, or `git pull`s it if it's
# already there from a previous session — no manual folder upload needed
if not PROJECT_ROOT.exists():
    subprocess.run(["git", "clone", REPO_URL, str(PROJECT_ROOT)], check=True)
else:
    subprocess.run(["git", "pull"], cwd=PROJECT_ROOT, check=True)

!pip install -U ultralytics

import torch
print("GPU Available:", torch.cuda.is_available())
!nvidia-smi
```

The dataset already lives in the repo (`dataset/images`, `dataset/labels`),
so cloning it is all that's needed to train — see
`notebooks/training_notebook.ipynb`, Section 4.

## 11. Training

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
results = model.train(
    data="/content/drive/MyDrive/cv_project/dataset/data.yaml",
    epochs=30,
    imgsz=640,
    batch=8,
    pretrained=True,
    project="/content/drive/MyDrive/cv_project/outputs/training_results",
    name="yolov8n_baseline",
)
```

Or via the standalone script: `python scripts/train.py --data dataset/data.yaml`.

## 12. Evaluation

```bash
python scripts/evaluate.py --weights models/best.pt --data dataset/data.yaml --split test
```

Reports Precision, Recall, mAP@0.5, mAP@0.5:0.95, per-class AP, and saves
the confusion matrix + loss curves under `outputs/training_results/`.

- **Precision** — of everything the model predicted, how much was correct?
- **Recall** — of everything actually present, how much did the model find?
- **mAP@0.5** — mean Average Precision at IoU ≥ 0.5.
- **mAP@0.5:0.95** — mean Average Precision averaged over IoU 0.5–0.95 (stricter).

## 13. Inference

```bash
python scripts/inference.py --weights models/best.pt \
    --source dataset/images/test --conf 0.35 \
    --out outputs/predictions --name test_predictions
```

Produces ≥15 annotated images with visible boxes, labels, and confidence
scores under `outputs/predictions/`.

## 14. Results

This section is regenerated automatically — the notebook's last cell runs
`python scripts/update_docs.py`, which reads the real files under
`outputs/training_results/` (never hand-typed) and rewrites everything
between the markers below.

<!-- AUTO:RESULTS:START -->
_Last synced automatically by `scripts/update_docs.py` from real files in `outputs/training_results/` (2026-08-28)._

- **Model / epochs / image size:** `yolov8n.pt`, 30/30 epochs, 640px
- **Training time:** 2.7 minutes on Tesla T4
- **Dataset:** 270 images (train=189 / val=54 / test=27)

| Split | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| Validation | 0.847 | 0.651 | 0.729 | 0.457 |
| Test | 0.883 | 0.752 | 0.836 | 0.504 |

Per-class (test split):

| Class | Precision | Recall | mAP@0.5 |
|---|---|---|---|
| helmet | 0.845 | 0.683 | 0.770 |
| no_helmet | 0.920 | 0.822 | 0.902 |

Full numbers: `outputs/training_results/eval_val/metrics_summary.json` and `outputs/training_results/eval_test/metrics_summary.json`. Confusion matrices and loss curves: `outputs/training_results/`.
<!-- AUTO:RESULTS:END -->

## 15. Error Analysis

Done: `report/error_analysis_template.csv` has 11 real rows, each a
reviewed incorrect/weak prediction categorized as false positive, false
negative, wrong class, or poor bounding box, with a suggested fix — see
`report/ERROR_ANALYSIS_GUIDE.md` for the taxonomy and
`report/final_report.md` §23-24 for the write-up.

`scripts/error_analysis.py` automates finding these candidates (IoU
matching against ground truth) so re-analyzing a retrained model doesn't
mean re-scanning every prediction image by eye — see the guide for how to
fold fresh candidates into the table.

## 16. Project Structure

See §7 above.

## 17. Future Improvements

From the real error analysis (`report/final_report.md` §25, based on the
actual confusion matrix and the 11 reviewed prediction errors):

1. Train for more epochs — validation loss and mAP@0.5:0.95 were still
   improving at epoch 30, the assignment's minimum.
2. Add more small/distant and low-light `helmet` examples — the two
   largest observed failure modes, and `helmet` is missed ~2x as often as
   `no_helmet` on the test set.
3. Filter out or re-export the source images that carry pre-applied
   synthetic color/cutout augmentation from the Roboflow v3 export, so
   evaluation reflects real-world conditions rather than augmentation
   artifacts.

Re-running `scripts/error_analysis.py` after a retrain (or the notebook,
which runs it automatically) regenerates a fresh candidate list in
`outputs/training_results/error_analysis_auto.csv` to check these
priorities still hold.

## 18. Technologies Used

Python, Google Colab, Google Drive, YOLOv8 (Ultralytics), OpenCV,
Matplotlib, Pandas, PyYAML, Roboflow/CVAT/LabelImg (annotation),
Streamlit (optional demo).

## 19. Author

Abubakar Shabbir — abubakarshabbir64@gmail.com

## 20. Internship Context

Built for **AIRI Team PITB AI Internship — Task 1** (individual, 1-week,
end-to-end Computer Vision assignment). Submitted to Omar Farooq, Associate
AI/ML Engineer.

---

## Workflow / what's automated

Everything from "run the notebook" to "the repo is ready to commit" happens
without manual file edits:

1. Open `notebooks/training_notebook.ipynb` in Google Colab (GPU runtime).
2. **Run all cells.** The notebook automatically: clones/pulls this repo
   (no manual folder upload), installs dependencies, validates the
   dataset, trains YOLOv8n, evaluates on val + test, copies the best
   checkpoint to `models/best.pt`, saves prediction images, writes
   `outputs/training_results/eval_{val,test}/metrics_summary.json`, and
   runs `scripts/update_docs.py` to sync `README.md` (§14),
   `report/final_report.md`, `report/linkedin_summary.md`, and
   `report/final_report.pdf` with the real numbers.
3. Sync/download the updated `cv_project/` folder back to this machine.
4. `git add . && git commit && git push`.

**The one step this cannot automate** — because it requires a human
looking at images, not code — is reviewing/correcting **≥100 of the 270
images'** boxes in Roboflow Annotate, CVAT, or LabelImg for the assignment's
"manually annotated" requirement (§6). Do that, re-export over
`dataset/`, re-run `scripts/validate_dataset.py`, and record the reviewed
count in `report/final_report.md` §10.

Everything else previously listed here as a manual step (uploading the
project to Drive, recording training time/GPU/metrics, filling in the
README results table, regenerating the PDF) is now handled by the
notebook + `scripts/update_docs.py`.
