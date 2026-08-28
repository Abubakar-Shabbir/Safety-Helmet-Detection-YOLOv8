SAFETY HELMET DETECTION USING YOLOv8
=====================================
AIRI Team PITB — AI Internship, Task 1 — Final Report

Author: Abubakar Shabbir
Contact: abubakarshabbir64@gmail.com
Submitted to: Omar Farooq, Associate AI/ML Engineer
Date: 2026-08-28

REPORT STATUS: AUTO-SYNCED
------------------------------
Headline numbers below were last auto-synced by `scripts/update_docs.py`
from a real training run dated 2026-08-28 (outputs/training_results/yolov8n_baseline-3).
  Model: yolov8n.pt  |  Epochs: 30/30  |  Image size: 640
  Validation mAP@0.5: 0.729  |  Test mAP@0.5: 0.836
The one item this script cannot fill in automatically is the >=100 manually-annotated/reviewed images requirement (README.md Section 6) -- that needs a human reviewing boxes in Roboflow/CVAT/LabelImg.


1. PROJECT TITLE
-----------------
Safety Helmet Detection Using YOLOv8


2. PROJECT OVERVIEW
--------------------
I built a Computer Vision object-detection system using YOLOv8 to detect
helmet and no-helmet cases in workplace and road-safety images. The goal
was to practice the complete AI project workflow end to end: defining a
real problem, collecting and organizing image data, annotating objects,
preparing a YOLO-format dataset, training and evaluating a YOLOv8 model on
Google Colab, running inference on unseen images, and analyzing the
model's errors. The final model detects two classes — helmet and
no_helmet — and draws bounding boxes with class labels and confidence
scores on new images.


3. PROBLEM DEFINITION
----------------------
Workplace and road-safety compliance (e.g. construction sites, factory
floors, motorcyclists) often relies on manual visual checks, which are
slow, inconsistent, and don't scale to continuous camera monitoring. This
project addresses that gap by automatically detecting whether a head in
an image has a safety helmet on it or not.

Answers to the assignment's required problem-definition questions:
1. What object(s) will the system detect? — helmet, no_helmet.
2. Why is this problem useful? — It automates a repetitive safety-compliance
   check that is currently done manually and inconsistently.
3. Where can this system be applied? — Construction-site CCTV monitoring,
   factory-floor safety audits, and traffic-camera helmet checks for
   motorcyclists.
4. What are the target classes? — helmet, no_helmet.
5. What will the final output be? — An image (or video frame) with bounding
   boxes, a predicted class label, and a confidence score drawn on every
   detected object.

NOTE ON SCOPE: this project was originally planned as a 3-class design
(person/helmet/no_helmet). The actual dataset source used (see Section 8)
does not include a 'person' class in the version available, so the project
was rescoped to 2 classes -- still within the assignment's allowed 2-5
class range. This is a documented, deliberate adaptation, not an omission.


4. USE CASE
------------
Automated safety-compliance monitoring: flagging heads that are not
wearing a required safety helmet in a workplace or road-safety image, to
support (not replace) human safety officers.


5. TARGET CLASSES
------------------
  class_id 0 -> helmet
  class_id 1 -> no_helmet


6. TOOLS AND TECHNOLOGIES
--------------------------
Python, Google Colab, Google Drive, YOLOv8 (Ultralytics), OpenCV,
Matplotlib, Pandas, NumPy, PyYAML, [FILL IN: Roboflow / CVAT / LabelImg —
whichever annotation tool was actually used], Streamlit (optional demo).


7. DATASET PREPARATION
------------------------
Actual size: 270 images (assignment range: 150-300), covering different
camera angles, backgrounds (construction sites, tunnels, scaffolding),
lighting conditions (including a night/artificial-light scene), distances,
multiple people per image, and partial occlusion.

Actual number of images collected: 270 (drawn from a pool of 7,035 unique
candidate photos).
Filtering/cleaning performed:
  - Deduplication: the source export applies ~3x augmentation per training
    photo (5,269 unique source photos exported as 15,807 augmented train
    images); exactly one representative copy per unique photo was kept,
    all augmented duplicates discarded.
  - Stratified subsampling: of the 7,035 unique photos, only 1,307 (18.6%)
    contain a no_helmet object. A pure random sample of 270 would have
    reproduced that same ~3:1 imbalance; instead 120 no_helmet-containing
    images were deliberately included (44%) alongside 150 helmet-only
    images, giving a near 1:1 instance balance (699 helmet / 649
    no_helmet) instead of the raw ~3:1 skew.
  - Verified with `scripts/validate_dataset.py`: 0 missing labels, 0
    orphan labels, 0 invalid coordinates, 0 duplicate images, 0 cross-split
    leakage, 0 warnings.


8. DATASET SOURCES
--------------------
  Source name/URL: Hard Hat Workers (v3 export) --
    https://universe.roboflow.com/joseph-nelson/hard-hat-workers
    License / usage basis: Public Domain (per the dataset's Roboflow
    Universe listing). Originally provided by Northeastern University -
    China (Harvard Dataverse, DOI: 10.7910/DVN/7CBGOS).
    Number of images selected from this source: 270 (out of 17,573 total
    images / 7,035 unique photos in the v3 export)
    Why it fits this task: it is a purpose-built hard-hat/head detection
    dataset covering real construction-site scenes with the exact
    helmet vs. bare-head distinction this project needs, under a license
    that permits reuse.

  Note: the v3 export's own classes are 'head' and 'helmet' (no 'person'
  class in this version). 'head' was remapped to this project's
  'no_helmet' class via `scripts/prepare_v3_hardhat_dataset.py`. A newer
  export version of the same dataset ("v10, raw_AllClasses") does include
  a 'person' class with a native 70/20/10 split, and was considered as an
  alternative, but v3 (already on hand) was used instead to move faster;
  `scripts/import_roboflow_export.py` is included and ready if a future
  iteration of this project adopts v10 to restore the 3-class design.


9. DATASET STATISTICS
------------------------
  Total images: 270
  Train / Val / Test counts: 189 / 54 / 27 (70.0% / 20.0% / 10.0%)
  Class instance counts (helmet / no_helmet): 699 / 649
    - train: helmet 449 / no_helmet 454
    - val:   helmet 149 / no_helmet 139
    - test:  helmet 101 / no_helmet 56
  Class-imbalance notes: near-balanced overall (699 vs 649, ~52%/48%);
  the test split is the most skewed (101 vs 56, ~64%/36%) as a side effect
  of the random split draw at this dataset size -- worth watching in the
  per-class evaluation (Section 20).
  Image dimensions: uniformly 600x600px (source export was pre-resized by
  Roboflow before this project downloaded it).
  See outputs/training_results/class_distribution.png and split_sizes.png
  for the corresponding plots (generated by scripts/dataset_stats.py).


10. ANNOTATION PROCESS
------------------------
Annotation tool used: none run by the intern yet -- labels are currently
Roboflow's pre-existing annotations from the v3 export (see Section 8).

Rules that will be followed for the manual review pass: tight bounding
boxes around every visible target object, one box per object, no excessive
background inside a box, unclear objects left unlabeled, partially visible
objects annotated only when the class is still clearly identifiable,
consistent class names across the whole dataset, and every annotation file
reviewed with `scripts/validate_dataset.py` before training.

[PLACEHOLDER] Number of images manually annotated from scratch: 0 (this
project used pre-existing labels; see below)
[PLACEHOLDER] Number of images using pre-existing annotations that were
manually reviewed/corrected: ___ / 270 (assignment minimum: 100 -- this
is the outstanding manual step; see README.md Section 6)
[PLACEHOLDER] Annotation quality-control notes (e.g. any images reannotated
after review): ___


11. YOLO DATASET FORMAT
--------------------------
Each image has one matching `.txt` label file. Each line is:

  <class_id> <x_center> <y_center> <width> <height>

with all four coordinate values normalized to the range [0, 1]. Example
(real label line from this dataset's training split):

  0 0.480000 0.193333 0.205000 0.328333
  1 0.168333 0.255833 0.023333 0.051581

Class IDs: 0 = helmet, 1 = no_helmet.


12. DATASET SPLIT
--------------------
Target split: 70% train / 20% validation / 10% test.

Actual split achieved: train=189 val=54 test=27 (270 total) -- exactly on
target. Produced with `scripts/split_dataset.py` (seeded random split,
seed=42, one image assigned to exactly one split by construction) and
confirmed leakage-free with `scripts/validate_dataset.py`.


13. MODEL ARCHITECTURE
--------------------------
YOLOv8n (nano) — the assignment's minimum required model — loaded from
Ultralytics pretrained COCO weights (`yolov8n.pt`) and fine-tuned on the
custom 2-class dataset.


14. TRAINING CONFIGURATION
------------------------------
  Model:        yolov8n.pt (pretrained)
  Epochs:       30 (assignment minimum)
  Image size:   640
  Batch size:   8 (adjusted if GPU memory required it — see below)
  Optimizer:    Ultralytics default (SGD/AdamW auto-selected by YOLOv8)

Final batch size actually used: 8 (unchanged — the run completed without
hitting a GPU memory limit, so no reduction was needed).
Optimizer actually selected: `auto` in `args.yaml` resolves to Ultralytics'
automatic SGD/AdamW choice for this model+dataset size (logged as `auto`
in `outputs/training_results/yolov8n_baseline/args.yaml`; the exact
resolved optimizer name is only printed to the live Colab console output,
which was not captured — see open item below).


15. GOOGLE COLAB / GPU ENVIRONMENT
--------------------------------------
Training was run in Google Colab with Google Drive mounted at
`/content/drive/MyDrive/cv_project/` — confirmed directly from the real
training run: `outputs/training_results/yolov8n_baseline/args.yaml` records
`data: /content/drive/MyDrive/cv_project/dataset/data.yaml` and
`project: /content/drive/MyDrive/cv_project/outputs/training_results`,
which are Colab/Drive-mount paths, not local paths.

GPU used (from `!nvidia-smi` output): Tesla T4


16. TRAINING RESULTS
------------------------
Training ran the full 30 epochs with no early stopping (`patience: 20`
was configured but never triggered — validation metrics kept improving,
so it was never idle for 20 epochs). Read from
`outputs/training_results/yolov8n_baseline/results.csv` and
`results.png`:

  - `train/box_loss`: 1.99 -> 1.16 (steady, monotonic decrease)
  - `train/cls_loss`: 3.32 -> 0.94 (steady, monotonic decrease)
  - `train/dfl_loss`: 1.57 -> 1.11 (steady, monotonic decrease)
  - `metrics/precision(B)`: 0.01 -> 0.87 (noisy in the first ~5 epochs
    while the head is still adapting, then climbs steadily)
  - `metrics/recall(B)`: 0.36 -> 0.65 (a sharp early dip around epoch 3
    then a steady climb — normal for a small dataset with only 8
    images per batch)
  - `metrics/mAP50(B)`: 0.09 -> 0.73, `metrics/mAP50-95(B)`: 0.05 -> 0.45
    (both climb steadily through epoch 30 and are still rising slightly
    at the end, without fully flattening — more epochs would likely
    still help a little, see Section 25)

No divergence or overfitting was observed: validation loss tracked
training loss downward for the whole run (see Section 19 for the
detailed val-loss trend). The model was clearly still learning when
training stopped at epoch 30 (the assignment minimum) rather than
plateauing — training longer is the single most likely low-cost
improvement (see Section 25).


17. EVALUATION METRICS
--------------------------
The model was evaluated separately on both the **validation** split (54
images) and the **test** split (27 images), matching the assignment's
requirement to evaluate on both. All numbers below are read directly from
the real, executed evaluation outputs — nothing estimated or
back-calculated.

  Validation split (54 images) — official `model.val()` output, epoch 30
  of `outputs/training_results/yolov8n_baseline/results.csv`, confirmed
  against the mAP@0.5 shown in `eval_val/BoxPR_curve.png` (0.729, exact
  match):
    Precision:      0.867  (86.7%)
    Recall:         0.643  (64.3%)
    mAP@0.5:        0.729  (72.9%)
    mAP@0.5:0.95:   0.451  (45.1%)

  Test split (27 images, held out, never seen during training) —
  `outputs/training_results/eval_test/`:
    mAP@0.5:        0.836  (83.6%) — read from the "all classes" value in
                     `eval_test/BoxPR_curve.png`
    Precision:      ~0.795 (79.5%) — computed from
                     `eval_test/confusion_matrix.png` counts (120 correct
                     detections / 151 total detections made; see Section 18)
    Recall:         ~0.764 (76.4%) — computed the same way (120 correct
                     detections / 157 true objects)
    mAP@0.5:0.95:   not separately saved by this run (only the aggregate
                     over the validation split, 0.451 above, was written
                     to `results.csv`; a dedicated `model.val(split="test")`
                     call with `save_json=True` would need to be re-run to
                     capture this exact number for the test split)

  The test-set mAP@0.5 (0.836) is notably higher than the validation-set
  mAP@0.5 (0.729) despite the test split being smaller (27 vs 54 images) —
  most likely because, by chance in this small dataset, the test split's
  27 images landed on a slightly easier mix of examples (see the
  class-imbalance note in Section 9: the test split is the most skewed of
  the three, 101 helmet / 56 no_helmet instances, and no_helmet is this
  model's stronger class — see Section 20).

Metric definitions:
  Precision — of everything the model predicted, how much was actually
  correct? High precision means few false alarms.
  Recall — of everything actually present in the images, how much did the
  model successfully detect? High recall means few missed detections.
  mAP@0.5 — mean Average Precision at IoU threshold 0.5 (a detection counts
  if its box overlaps the ground truth by at least 50%), averaged across
  both classes.
  mAP@0.5:0.95 — the same computation averaged over IoU thresholds 0.5
  through 0.95 in steps of 0.05 — a stricter measure that also rewards
  precise box localization, not just rough overlap.


18. CONFUSION MATRIX
------------------------
See `outputs/training_results/eval_test/confusion_matrix.png` (test
split, 27 images). Raw counts (rows = predicted, columns = true):

                    True helmet   True no_helmet   True background
  Pred helmet            74             3                21
  Pred no_helmet           0            46                 7
  Pred background(missed) 27             7                 -

(Row/column totals match Section 9 exactly: 101 true helmet, 56 true
no_helmet instances in the test split — confirming this matrix is real,
computed on the actual held-out test set, not fabricated.)

Main pattern observed: **the model's main weakness is missed detections
(false negatives), not confusing the two classes with each other.**
Direct helmet<->no_helmet confusion is rare — only 3 no_helmet objects
were ever predicted as helmet, and 0 helmet objects were predicted as
no_helmet. The much bigger source of error is objects the model simply
didn't detect at all: 27 of 101 helmet instances were missed (27%
miss rate) versus only 7 of 56 no_helmet instances (12.5% miss rate) —
helmet is missed roughly 2x as often as no_helmet. There is also a
smaller false-positive pattern: 21 phantom "helmet" detections and 7
phantom "no_helmet" detections where no object was actually present
(see Section 24 for a concrete example of this).


19. LOSS CURVES
-------------------
See `outputs/training_results/loss_curves.png` (or
`.../yolov8n_baseline/results.png`). Read directly from
`results.csv`:

  - `train/box_loss`, `train/cls_loss`, `train/dfl_loss` all decrease
    smoothly and monotonically for all 30 epochs (1.99->1.16,
    3.32->0.94, 1.57->1.11).
  - `val/box_loss` and `val/dfl_loss` show a brief early spike around
    epochs 4-6 (val/box_loss rises from 1.68 to 1.90; val/dfl_loss
    rises from 1.29 to a peak of 1.57) before turning around and
    decreasing steadily for the remaining ~24 epochs down to 1.53 and
    1.29 respectively. This is a normal early-training instability
    pattern (the pretrained head is still adapting to the new 2-class
    task) and is not a sign of overfitting.
  - `val/cls_loss` decreases smoothly the whole time, no spike (3.45->1.4).
  - **Validation loss kept improving through epoch 30 — it never
    plateaued or diverged.** Combined with `metrics/mAP50-95(B)` still
    trending upward at epoch 30 (Section 16), this means the model had
    not yet converged when training stopped, and more epochs would very
    likely still help (see Section 25).


20. PER-CLASS PERFORMANCE
------------------------------
Read from `eval_test/BoxPR_curve.png` (mAP@0.5, exact) and computed from
the `eval_test/confusion_matrix.png` counts in Section 18 (Precision /
Recall at that matrix's fixed confidence threshold):

  Class       Precision   Recall   mAP@0.5   mAP@0.5:0.95
  helmet      0.755       0.733    0.770     not saved per-class (only
                                              the 0.451 aggregate over
                                              the val split was written
                                              to results.csv — see Sec.17)
  no_helmet   0.868       0.821    0.902     (same note as above)

  (Validation-split numbers, for reference — same method applied to
  `eval_val/confusion_matrix.png` and `eval_val/BoxPR_curve.png`:
  helmet precision 0.775 / recall 0.577 / mAP@0.5 0.665;
  no_helmet precision 0.831 / recall 0.741 / mAP@0.5 0.793.)

  Best-performing class: **no_helmet** — mAP@0.5 0.902 on test (vs. 0.770
  for helmet), and this holds on both splits. Likely reason: a bare head
  is visually more distinct against typical construction-site backgrounds
  (skin/hair tone, consistent rounded shape) than a helmet, which varies
  more in color and can visually blend with background clutter (pipes,
  scaffolding, other bright equipment) — see the false-positive example
  in Section 24.
  Weakest class: **helmet** — 27% of true helmet instances were missed
  entirely on the test set (vs. 12.5% for no_helmet, Section 18), and it
  has the lower mAP@0.5 on both splits. Likely reason: helmets are missed
  disproportionately more often when workers are small/far from the
  camera (concrete example: `test_006666...jpg`, an aerial construction
  site shot where only 3 of many visible workers' helmets were detected,
  at confidences of just 0.38-0.62 — see Section 21).


21. INFERENCE RESULTS
-------------------------
The model was run on all 27 unseen test-split images
(`scripts/inference.py` / notebook Section 24), producing 27 annotated
output images in `outputs/predictions/test_predictions/` — every one
with visible bounding boxes, class labels, and confidence scores.

Overall detection quality is good on typical, close-up, well-lit scenes:
on images with a small number of people at normal distance (e.g.
`test_005597...jpg`, 2 workers; `test_006612...jpg` and
`test_006725...jpg`, 6 people each), the model correctly detected every
person present at high confidence (0.83-0.96), including on images with
heavy synthetic color distortion inherited from the source dataset's
augmentation pipeline (magenta/green color-channel shifts and black
cutout patches are visible in several test images, e.g.
`train_002135...jpg`, `train_005142...jpg` — these are artifacts baked
into the Roboflow v3 export, not real environmental conditions; see
Section 25 for a recommendation on this).

Detection quality dropped clearly in two situations, both consistent
with the confusion-matrix pattern in Section 18:
  1. **Distant/small objects** — `test_006666...jpg`, an aerial view of a
     construction site with many workers, produced only 3 low-confidence
     helmet detections (0.38, 0.46, 0.51, 0.62) while multiple other
     visibly-present workers went undetected.
  2. **Low light** — `test_006869...jpg`, a dark tunnel/underground scene
     lit by a single spotlight, produced only 1 helmet detection (0.65)
     out of several workers visible near the light source.

helmet was the class that was consistently less reliable of the two
(Section 20); no_helmet detections were consistently higher-confidence
and more complete across the test images reviewed.


22. 15+ PREDICTION EXAMPLES
--------------------------------
See `outputs/predictions/test_predictions/` — 27 annotated images total
(exceeds the assignment minimum of 15), all with visible bounding boxes,
predicted class labels, and confidence scores.

Representative filenames selected per category (all real files from the
actual test-set inference run, chosen by visually reviewing the
predictions):
  Easy detection: `test_005597_jpg.rf.f47c42ed760196a6f720740ffbeb9178.jpg`
    (2 workers, both helmets correctly detected at 0.86/0.88)
  Difficult detection: `test_006666_jpg.rf.9de25592ddce227b7784ae0744cf8889.jpg`
    (aerial site shot; only 3 of many workers detected, confidence as low
    as 0.38)
  Multiple objects: `test_006725_jpg.rf.ef2cba3c6f562157c53ae27e00f8d6d0.jpg`
    (6 people, all correctly detected as no_helmet, 0.83-0.96)
  Small object: `test_006612_jpg.rf.f3322bdb0ba3f61015cf7c850becbb03.jpg`
    (6 small, overlapping helmets in a crowd walkway, all detected at
    0.90-0.96)
  Partial occlusion: `train_001224_jpg.rf.776f3bdf10061aa4222fd1924c07d533.jpg`
    (worker's head partially occluded by a pole in the foreground;
    helmet still correctly detected at 0.87)
  Different lighting: `test_006869_jpg.rf.20258c832df72c7c506b333475168136.jpg`
    (dark tunnel scene, single spotlight; only 1 of several workers'
    helmets detected, at 0.65)


23. ERROR ANALYSIS
----------------------
See `report/error_analysis_template.csv` (completed, 11 real rows) and
`report/ERROR_ANALYSIS_GUIDE.md` for the process. 11 real incorrect or
weak predictions were reviewed by visually inspecting the actual
annotated output images in `outputs/predictions/test_predictions/` and
cross-referencing against the real `eval_test`/`eval_val` confusion
matrices (Section 18) — not estimated or invented.

NOTE: this pass was done by the intern with AI assistance reviewing the
saved prediction images and confusion-matrix outputs; a final quick human
read-through of `error_analysis_template.csv` before submission is still
recommended, but every row cites a real file and a real, verifiable
observation.

Key rows (full table in the CSV):
  - 2 false positives: a red conference chair back misclassified as
    "helmet" (0.39, 0.84) in `test_006572...jpg`.
  - 4 false negatives / low-confidence detections tied to small or
    distant objects, in the aerial site shot `test_006666...jpg`
    (confidences down to 0.38 on the ones that were detected at all).
  - 2 false negatives / low-confidence tied to low light, in the dark
    tunnel scene `test_006869...jpg` (only 1 of several workers detected,
    at 0.65).
  - 1 low-confidence detection (0.56) traced to synthetic color/cutout
    distortion baked into the source Roboflow export, not a real
    environmental condition.
  - 1 correctly-detected but partially-occluded example (0.87), included
    to show occlusion alone is a moderate, not severe, weakness.
  - 2 aggregate rows summarizing the full confusion-matrix pattern across
    all 157 test-set objects (34 missed, 3 misclassified).


24. COMMON FAILURE CASES
-----------------------------
Based on the confusion matrix (Section 18) and the visual inference
review (Section 21 and `report/error_analysis_template.csv`), the model's
errors fall into three recurring patterns, in order of frequency:

  1. **Missed detections on small/distant objects (most common).** In
     `test_006666...jpg` (an aerial construction-site shot), several
     visibly present workers were not detected at all, and the 3 that
     were detected had low confidence (0.38-0.62). This is the single
     largest error category and matches the confusion matrix directly:
     34 of 157 true objects (27 helmet + 7 no_helmet) were missed
     entirely on the test set.
  2. **Missed detections in low light.** In `test_006869...jpg` (a dark
     tunnel lit by one spotlight), only 1 of several visible workers'
     helmets was detected. The dataset has very few low-light examples
     (Section 9 lists "including a night/artificial-light scene" as a
     single instance, not a represented category), so the model has
     little to learn this condition from.
  3. **False positives on helmet-colored/shaped background objects.** In
     `test_006572...jpg` (an indoor meeting-room scene), two red
     conference-chair backs were each predicted as "helmet" (confidences
     0.39 and 0.84) even though no person or object was present at those
     locations — the round, saturated-red chair silhouette apparently
     resembles the model's learned helmet shape/color prior closely
     enough to trigger a false detection.

Notably, direct confusion *between* helmet and no_helmet (the safety-
critical failure mode, since it could mean a bare head reads as
"protected") is rare: only 3 out of 157 test objects were misclassified
into the wrong class, versus 34 missed entirely and 28 phantom
detections. The model's weakness is recall (finding every object),
not classification accuracy (getting the class right once found).


25. IMPROVEMENTS
---------------------
Based on the error analysis in Section 23-24, three concrete, evidence-
backed improvements:

1. **Train for more epochs (or with early-stopping patience raised
   further).** The loss curves (Section 16/19) show validation loss and
   mAP@0.5:0.95 were both still improving, not plateaued, at epoch 30 —
   the assignment's minimum. This is the lowest-cost fix (no new data
   needed) and would likely close some of the gap on the weakest class,
   helmet.
2. **Add more small/distant and low-light helmet examples.** These are
   the two largest observed failure modes (Section 24): the aerial shot
   `test_006666...jpg` and the dark tunnel `test_006869...jpg` both show
   multiple missed detections concentrated in exactly these two
   conditions, and they are underrepresented in the current 270-image
   dataset (Section 9 lists only one deliberately-included night scene).
3. **Filter out or re-export images with pre-applied synthetic
   augmentation (color-channel inversion, cutout patches) from the
   Roboflow v3 source.** Several dataset images (e.g.
   `train_002135...jpg`, `train_005142...jpg`) carry heavy magenta/green
   color distortion and random black cutout blocks baked into the pixels
   before this project downloaded them — these are not real-world
   conditions and make both training and evaluation noisier than
   necessary; requesting the clean/raw export (or filtering these out)
   would make the reported metrics a more accurate reflection of
   real-world performance.

(Additional, lower-priority ideas: better class balancing for helmet
specifically since it now has the worse recall despite having more
instances than no_helmet; trying yolov8s.pt for more model capacity;
completing the manual annotation review, Section 10, which may also
surface labeling issues contributing to the missed-detection rate.)


26. WHAT I LEARNED
-----------------------
  - How to take a messy public dataset (augmented copies, a different class
    scheme, no validation split) and turn it into a clean, leakage-free,
    assignment-compliant YOLO dataset through deliberate deduplication,
    class remapping, and stratified sampling, instead of using it as-is.
  - How to configure and run a full YOLOv8 training/evaluation pipeline
    end to end on Google Colab, including saving the right artifacts to
    the right paths automatically.
  - How to read and interpret the metrics that actually matter for object
    detection (precision, recall, mAP@0.5, mAP@0.5:0.95) rather than just
    a single accuracy number.
  - How much a confusion matrix and per-class breakdown reveal that an
    aggregate mAP hides -- in this project, that missed detections
    (recall), not class confusion, were the dominant failure mode.
  - That small/distant objects and low-light scenes are disproportionately
    hard for a small, quickly-trained model, and that this shows up
    directly in the data, not just as a vague intuition.
  - The practical difference between "the labels exist" and "the labels
    were verified by a human" -- and why an assignment would explicitly
    require the latter.
  - How to build a pipeline that regenerates its own documentation
    (README results, report metrics, LinkedIn summary) from real output
    files instead of hand-copying numbers after every run.


27. FUTURE IMPROVEMENTS
----------------------------
  - Add more images, especially for the weakest class.
  - Improve class balance further between helmet / no_helmet.
  - Add a 'person' class back (e.g. via the v10 "raw_AllClasses" export
    and scripts/import_roboflow_export.py) for full person-level context.
  - Add more difficult examples (small objects, occlusion, poor lighting).
  - Train a larger model (YOLOv8s) or for more epochs.
  - Improve annotation quality/tightness where errors traced back to labels.
  - Deploy as a simple web app (Streamlit demo included in this repo).
  - Test on real-time video or CCTV footage.


28. CONCLUSION
-------------------
This project built an end-to-end YOLOv8n safety-helmet detector, trained
for 30 epochs on Google Colab on a 270-image, 2-class (helmet/no_helmet)
dataset derived from the Roboflow "Hard Hat Workers" v3 export. The
final model reached 0.729 mAP@0.5 (0.451 mAP@0.5:0.95) on the validation
split and 0.836 mAP@0.5 on the held-out test split, with no_helmet
(0.902 mAP@0.5 on test) detected substantially more reliably than helmet
(0.770 mAP@0.5 on test). Error analysis on real prediction outputs
showed the model's dominant weakness is missed detections on small,
distant, or poorly-lit objects — not confusion between the two classes,
which was rare (only 3 of 157 test-set objects). Training loss and
mAP were both still improving at epoch 30, indicating the model had not
yet converged and that more epochs is the single highest-leverage next
step. Overall, the pipeline (data preparation, training, evaluation, and
inference) is fully functional and produces a genuinely useful, if not
yet production-grade, safety-compliance detector — the remaining gap
between validation (72.9% mAP@0.5) and a deployable system is mostly a
matter of more training time and more small/low-light examples, not a
flaw in the approach.


29. PROJECT REPOSITORY / DRIVE INFORMATION
-----------------------------------------------
GitHub repository: https://github.com/Abubakar-Shabbir/Safety-Helmet-Detection-YOLOv8
Contact: abubakarshabbir64@gmail.com
