# Fire and Smoke Detection System Using Deep Learning and Computer Vision

Undergraduate thesis project by **BYIMBOBYABAHIZI Jean** (2214010240), Wuhan Institute of Technology.

**Sentinel Research Platform** detects **fire** and **smoke** in images and prerecorded MP4 videos.
It runs four deep-learning detectors and shows each box with its class, confidence and pixel coordinates.
For videos, it also shows the frame number, the timestamp and a confirmed temporal track.

## Models

| File | Model | Size |
|---|---|---|
| `weights/yolov8n_fire_smoke.pt` | YOLOv8n | 6 MB |
| `weights/yolov8s_fire_smoke.pt` | YOLOv8s | 21 MB |
| `weights/yolo11n_fire_smoke.pt` | YOLO11n | 5 MB |
| `weights/rtdetr_l_fire_smoke.pt` | RT-DETR-L | 63 MB |

Every model predicts two classes: `fire` and `smoke`.

## Results on the source test folders (Thesis Table 9)

Settings: image size 640, confidence 0.25, IoU 0.50.

| Source | Model | Scored images | Micro-F1 | Macro-F1 | mAP50 | mAP50–95 |
|---|---|---|---|---|---|---|
| D-Fire | YOLOv8n | 4,244 | 0.7246 | 0.7304 | 0.7525 | 0.4093 |
| | YOLOv8s | 4,244 | 0.7484 | 0.7544 | 0.7812 | 0.4284 |
| | YOLO11n | 4,244 | 0.7237 | 0.7296 | 0.7578 | 0.4166 |
| FireAndSmoke | YOLOv8n | 1,577 | 0.5973 | 0.5956 | 0.5847 | 0.2615 |
| | YOLOv8s | 1,577 | 0.5916 | 0.5906 | 0.5778 | 0.2608 |
| | YOLO11n | 1,577 | 0.6074 | 0.6054 | 0.5923 | 0.2692 |
| Home Fire | YOLOv8n | 1,285 | 0.4104 | 0.4057 | 0.3468 | 0.1557 |
| | YOLOv8s | 1,285 | 0.4652 | 0.4591 | 0.3912 | 0.1826 |
| | YOLO11n | 1,285 | 0.4269 | 0.4224 | 0.3649 | 0.1673 |
| Both external sources | YOLOv8n | 2,862 | 0.5487 | 0.5458 | 0.5077 | 0.2265 |
| | YOLOv8s | 2,862 | 0.5582 | 0.5558 | 0.5178 | 0.2349 |
| | YOLO11n | 2,862 | 0.5592 | 0.5565 | 0.5195 | 0.2362 |

Macro-F1 is the unweighted mean of the fire and smoke F1 values.
RT-DETR-L was used only as an integration check and is not part of the measured comparison.

## Run on your computer

The system was developed with Python 3.10–3.12 on Windows.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

## How to use

1. Open **Image & Video Analysis**.
2. Upload a JPG, PNG or MP4 file.
3. Choose a model and press **Start analysis**.
4. View the results in **Detection events**, **Alerts**, **Analytics** and **Model performance**.

## Datasets used for evaluation

- **D-Fire**: fire and smoke images, the source domain.
- **FireAndSmoke**: an external test source.
- **Home Fire**: an external test source of indoor fires.

The datasets are not included in this repository because of their size.
