import os

import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Fire and Smoke Detection", page_icon="🔥", layout="wide")


@st.cache_resource
def load_model():
    # Loaded once and reused across reruns/users
    return YOLO("best.pt")


model = load_model()

st.title("🔥 YOLOv10: Real-Time Fire and Smoke Detection")
st.markdown(
    "This project uses a YOLOv10 model to detect **fire** and **smoke**. "
    "Adjust the confidence and IoU thresholds for the best results, then upload an image. "
    "[GitHub](https://github.com/X-Men01/YOLOv10-Fire-and-Smoke-Detection)"
)

# --- Settings in the sidebar ---
st.sidebar.header("Settings")
conf_threshold = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.25, 0.01)
iou_threshold = st.sidebar.slider("IoU threshold", 0.0, 1.0, 0.45, 0.01)
image_size = st.sidebar.slider("Image size", 320, 1280, 640, step=32)

# --- Image input: upload or pick an example ---
uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])

example_dir = "examples"
examples = []
if os.path.isdir(example_dir):
    examples = sorted(
        f for f in os.listdir(example_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    )

img = None
if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
elif examples:
    choice = st.selectbox("...or try an example image", ["(none)"] + examples)
    if choice != "(none)":
        img = Image.open(os.path.join(example_dir, choice)).convert("RGB")

if img is None:
    st.info("Upload an image or choose an example to get started.")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    st.subheader("Input")
    st.image(img, use_container_width=True)

if st.button("Run Inference", type="primary"):
    with st.spinner("Detecting..."):
        results = model.predict(
            source=img,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=image_size,
        )
        r = results[0]
        result_img = Image.fromarray(r.plot()[..., ::-1])  # BGR -> RGB

    with col2:
        st.subheader("Result")
        st.image(result_img, use_container_width=True)

    # Show a simple table of detections
    if len(r.boxes) > 0:
        rows = [
            {"Class": r.names[int(c)], "Confidence": round(float(s), 3)}
            for c, s in zip(r.boxes.cls, r.boxes.conf)
        ]
        st.subheader(f"Detections ({len(rows)})")
        st.table(rows)
    else:
        st.warning("No fire or smoke detected. Try lowering the confidence threshold.")
