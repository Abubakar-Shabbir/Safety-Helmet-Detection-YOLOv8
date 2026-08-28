# LinkedIn-Ready Project Summary

> This file is regenerated automatically by `scripts/update_docs.py`
> (the notebook's last cell calls it) from the real numbers in
> `outputs/training_results/`. Nothing below is hand-typed — re-run the
> notebook after any retraining and this file updates itself.
>
> One thing this script can't verify: whether you've finished the ≥100
> manually-annotated/reviewed images requirement (README.md §6). Hold off
> posting this until that's done — everything else below is accurate to
> the current repository state.

<!-- AUTO:START -->
Today, I completed an end-to-end Computer Vision project as part of the
**AIRI Team PITB AI Internship Task 1**.

I built a **Safety Helmet Detection System** using **YOLOv8**.
The project covered the complete AI workflow:

- Problem selection — defining a real safety-compliance use case
- Data collection — 270 images sourced from the Roboflow Universe "Hard Hat Workers" dataset (deduplicated and stratified-subsampled; see README for the full pipeline)
- Image annotation — YOLO-format labels across 2 classes (helmet, no_helmet), following the assignment's annotation rules (README §6)
- YOLO-format dataset preparation — 70/20/10 train/val/test split
- Model training on Google Colab — yolov8n.pt, 30 epochs, 640px, on Tesla T4
- Model evaluation — Precision 0.883, Recall 0.752, mAP@0.5 0.836, mAP@0.5:0.95 0.504
- Inference on unseen images — bounding boxes, class labels, and confidence
  scores on 15+ new images
- Error analysis — reviewed 10+ incorrect/weak predictions and identified
  concrete improvements
- Final documentation — README, final report, and this summary

This project helped me understand how real-world Computer Vision systems
are developed beyond just training a model. I learned the importance of
dataset quality, annotation consistency, evaluation metrics, and
systematic error analysis.

**Tools used:** Python, Google Colab, Google Drive, YOLOv8, Ultralytics,
OpenCV, Roboflow, Matplotlib.

**Key learning:** A good AI model depends not only on the algorithm, but
also on clean data, correct labels, proper evaluation, and continuous
improvement.

#ComputerVision #DeepLearning #YOLOv8 #ArtificialIntelligence
#MachineLearning #Python #AIRI #PITB #AIInternship
<!-- AUTO:END -->
