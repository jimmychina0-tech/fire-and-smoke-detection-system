import glob
import os

import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Fire and Smoke Detection", page_icon="🔥", layout="wide")

APP_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def find_model_path():
    """Use best.pt if present, otherwise the M model, otherwise any .pt file next to app.py."""
    for name in ("best.pt", "YOLOv10-FireSmoke-M.pt"):
        path = os.path.join(APP_DIR, name)
        if os.path.exists(path):
            return path
    pt_files = sorted(glob.glob(os.path.join(APP_DIR, "*.pt")), key=os.path.getsize)
    return pt_files[0] if pt_files else None  # smallest one = fastest


@st.cache_resource
def load_model(path):
    # Loaded once and reused for every visitor
    return YOLO(path)


model_path = find_model_path()
if model_path is None:
    st.error(
        "No model file found. Put `best.pt` (or `YOLOv10-FireSmoke-M.pt`) "
        "in the same folder as app.py in your GitHub repo."
    )
    st.stop()

model = load_model(model_path)

st.title("🔥 YOLOv10: Real-Time Fire and Smoke Detection")
st.markdown(
    "This project uses a YOLOv10 model to detect **fire** and **smoke**. "
    "Upload an image, adjust the thresholds in the sidebar, and click **Run Inference**. "
    "[GitHub](https://github.com/X-Men01/YOLOv10-Fire-and-Smoke-Detection)"
)

# --- Settings in the sidebar ---
st.sidebar.header("Settings")
conf_threshold = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.25, 0.01)
iou_threshold = st.sidebar.slider("IoU threshold", 0.0, 1.0, 0.45, 0.01)
image_size = st.sidebar.slider("Image size", 320, 1280, 640, step=32)
st.sidebar.caption(f"Model: {os.path.basename(model_path)}")

# --- Image input: upload or pick an example ---
uploaded = st.file_uploader("Upload an image", type=[t.lstrip(".") for t in IMAGE_TYPES])

example_dir = os.path.join(APP_DIR, "examples")
examples = []
if os.path.isdir(example_dir):
    examples = sorted(f for f in os.listdir(example_dir) if f.lower().endswith(IMAGE_TYPES))

img = None
if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
elif examples:
    choice = st.selectbox("...or try an example image", ["(none)"] + examples)
    if choice != "(none)":
        img = Image.open(os.path.join(example_dir, choice)).convert("RGB")

if img is None:
    st.info("Upload an image to get started.")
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
            verbose=False,
        )
        r = results[0]
        result_img = Image.fromarray(r.plot()[..., ::-1])  # BGR -> RGB

    with col2:
        st.subheader("Result")
        st.image(result_img, use_container_width=True)

    if len(r.boxes) > 0:
        rows = [
            {"Class": r.names[int(c)], "Confidence": round(float(s), 3)}
            for c, s in zip(r.boxes.cls, r.boxes.conf)
        ]
        st.subheader(f"Detections ({len(rows)})")
        st.table(rows)
    else:
        st.warning("No fire or smoke detected. Try lowering the confidence threshold.")
