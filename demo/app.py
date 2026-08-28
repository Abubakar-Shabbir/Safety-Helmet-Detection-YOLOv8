#!/usr/bin/env python3
"""
app.py — Optional Streamlit demo (Phase 11, Option A).

Simple portfolio-ready UI: upload an image, run the trained YOLOv8 model,
view bounding boxes, class names, and confidence scores.

Run:
    streamlit run demo/app.py -- --weights ../models/best.pt

(or edit DEFAULT_WEIGHTS below and just run `streamlit run demo/app.py`)
"""
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

DEFAULT_WEIGHTS = "models/best.pt"

st.set_page_config(page_title="Safety Helmet Detection — YOLOv8 Demo", layout="centered")
st.title("Safety Helmet Detection Demo")
st.caption("YOLOv8 model trained for the AIRI Team PITB AI Internship — Task 1")


@st.cache_resource
def load_model(weights_path: str):
    from ultralytics import YOLO
    return YOLO(weights_path)


weights_path = st.sidebar.text_input("Model weights (best.pt)", value=DEFAULT_WEIGHTS)
conf_threshold = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)

if not Path(weights_path).exists():
    st.warning(
        f"Model weights not found at `{weights_path}`.\n\n"
        "Run `notebooks/training_notebook.ipynb` in Colab — it trains the "
        "model and automatically copies the checkpoint to "
        "`models/best.pt`, so this will resolve itself once that's done "
        "and synced back to this machine (or point the sidebar field at "
        "wherever your `best.pt` currently lives)."
    )
    st.stop()

model = load_model(weights_path)

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    with st.spinner("Running inference..."):
        results = model.predict(source=image, conf=conf_threshold, save=False)

    r = results[0]
    annotated = r.plot()  # numpy array, BGR->handled internally by ultralytics
    st.image(annotated, caption="Detections", channels="BGR", use_container_width=True)

    if r.boxes is not None and len(r.boxes) > 0:
        st.subheader("Detections")
        for box in r.boxes:
            cls_name = r.names[int(box.cls)]
            conf = float(box.conf)
            st.write(f"- **{cls_name}** — confidence: {conf:.2f}")
    else:
        st.info("No objects detected above the confidence threshold.")
else:
    st.info("Upload an image to run detection.")
