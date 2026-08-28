# Error Analysis Guide (Phase 10)

This guide explains how `error_analysis_template.csv` gets its rows, and
how to add more after retraining.

`error_analysis_template.csv` currently has **11 real rows**, filled in by
reviewing the actual test-set predictions and confusion matrices from the
run documented in `report/final_report.md` §17-24 — that work is already
done for this model.

## What's automated

`scripts/error_analysis.py` (run automatically by the notebook after every
training run) compares predictions against ground truth by IoU matching and
writes `outputs/training_results/error_analysis_auto.csv` with every
false positive, false negative, wrong-class, and poor-bounding-box case it
finds, auto-labeled with the taxonomy below — no manual searching required:

```bash
python scripts/error_analysis.py --weights models/best.pt \
    --data dataset/data.yaml --split test --conf 0.35
```

## What still benefits from a human

Two things geometry alone can't determine, so they're not auto-classified:
`poor_lighting` (needs someone to actually look at the image) and
`annotation_mistake` (needs someone to judge whether the *ground truth*,
not the model, is wrong). If you retrain and want to update the report's
narrative with a fresh set of examples, the fastest path is:

1. Open `outputs/training_results/error_analysis_auto.csv` (already
   categorized by `false_positive` / `false_negative` / `wrong_class` /
   `poor_bbox` / `small_object`) and skim the flagged images.
2. Re-tag a handful as `poor_lighting` or `annotation_mistake` where that's
   the more accurate label, and copy the rows you want to discuss into
   `error_analysis_template.csv`.
3. For each, confirm or refine the `possible_reason` /
   `what_could_improve_it` columns (auto-filled with generic,
   error-type-level reasoning) with anything specific to that image.

## CSV columns

| Column | Meaning |
|---|---|
| `image` | filename of the prediction image |
| `actual_object` | what is really there (from ground-truth label) |
| `model_prediction` | what the model output (class, or "not detected") |
| `error_type` | one of the categories below |
| `confidence` | the confidence score shown on the box (or "-" for a miss) |
| `possible_reason` | best technical explanation |
| `what_could_improve_it` | one concrete fix |

## Error type taxonomy (use these exact labels)

- `false_positive` — model drew a box where nothing of that class exists
- `false_negative` — model missed a real object entirely
- `wrong_class` — model detected an object but labeled the wrong class
  (e.g. predicted `helmet` when it was actually `no_helmet`)
- `poor_bbox` — correct class, but the box is loose/misaligned/cuts off the object
- `small_object` — miss or low confidence specifically because the object is tiny in the frame
- `poor_lighting` — miss/wrong class attributable to underexposed/overexposed/backlit conditions
- `annotation_mistake` — on closer inspection the *ground-truth label itself* is wrong (mislabeled, missed, or misplaced box), not a model error

## For each error, write 1–2 sentences answering

1. **What happened?**
2. **Why did it likely happen?**
3. **What could improve it?**

## Then propose at least 3 concrete improvements

Base these on patterns you actually observed across the 10+ rows (do not
copy generic suggestions that don't match your data), e.g.:

- More training images for the class that showed the most errors
- Re-review/tighten annotations for the error type `annotation_mistake`
- Add more low-light / night examples if `poor_lighting` recurred
- Train more epochs or try `yolov8s.pt` if errors are broadly distributed
  rather than concentrated in one failure mode
- Remove near-duplicate frames if `false_positive`/`false_negative` cluster
  around visually repetitive video-extracted images
