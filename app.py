"""
Sentinel Research Platform - Fire and Smoke Detection System (Streamlit)
=========================================================================
B.Sc. thesis: "Fire and Smoke Detection System Using Deep Learning and Computer Vision"
BYIMBOBYABAHIZI Jean (2214010240), Wuhan Institute of Technology, 2026.

Run (VS Code terminal, in this folder):
    pip install -r requirements.txt
    streamlit run app.py

Pages (same layout as the thesis interface, Figures 7-12 and 20-22):
    Overview | Image & Video Analysis | Detection events | Alerts | Analytics | Model performance | Settings

Models: every *.pt file found in ./weights, ./models or the folders listed in Settings
(YOLOv8n, YOLOv8s, YOLO11n, RT-DETR-L, YOLOv10m/x, ...). A checkpoint is *approved* only
when its class names contain fire and smoke; predictions are converted to the project
classes BY NAME (0 = fire, 1 = smoke), as in thesis Section 4.5.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

import cv2
import numpy as np

try:  # the UI needs Streamlit; the processing functions below do not
    import streamlit as st
except ImportError:  # pragma: no cover
    st = None

# ============================================================================ paths
ROOT = Path(__file__).resolve().parent
STORAGE = ROOT / "storage"
ORIGINALS = STORAGE / "originals"
OUTPUTS = STORAGE / "outputs"
FRAMES = STORAGE / "frames"
EVAL_DIR = STORAGE / "evaluation"
WEIGHTS_DIR = ROOT / "weights"
DB_PATH = STORAGE / "sentinel.db"
SETTINGS_PATH = STORAGE / "settings.json"
for _d in (STORAGE, ORIGINALS, OUTPUTS, FRAMES, EVAL_DIR, WEIGHTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

APP_VERSION = "v1.0.0 - RESEARCH BUILD"
PROJECT_CLASSES = ("fire", "smoke")
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
VIDEO_EXT = {".mp4"}

DEFAULT_SETTINGS: dict[str, Any] = {
    "model_folders": ["weights", "models"],
    "conf": 0.25,          # fixed operating point (Section 4.9)
    "nms_iou": 0.45,
    "imgsz": 640,
    "max_det": 300,
    "stride": 1,
    "device": "auto",      # auto -> CUDA GPU if available, else CPU
    "max_upload_mb": 50,   # Section 4.2
    "max_video_seconds": 3600,
    "preview_interval": 30,
    "frame_count_tolerance": 0,   # 0 = strict check of Section 4.4
    "alerts_from_tracks": False,  # Appendix A: predictions do not create alarms
    "confirm_hits": 3, "confirm_window": 5, "track_iou": 0.30, "track_max_gap": 2,
}

# ---------------------------------------------------------------- thesis results
# Values reported in the thesis (Tables 9, 10 and 11). Replaced by your own
# measurements as soon as you run an evaluation on the "Model performance" page.
THESIS_TABLE9 = [
    # source, model, images, micro_f1, macro_f1, map50, map50_95, precision, recall
    ("D-Fire", "yolov8n", 4244, 0.7246, 0.7304, 0.7525, 0.4093, None, None),
    ("D-Fire", "yolov8s", 4244, 0.7484, 0.7544, 0.7812, 0.4284, None, None),
    ("D-Fire", "yolo11n", 4244, 0.7237, 0.7296, 0.7578, 0.4166, None, None),
    ("FireAndSmoke", "yolov8n", 1577, 0.5973, 0.5956, 0.5847, 0.2615, None, None),
    ("FireAndSmoke", "yolov8s", 1577, 0.5916, 0.5906, 0.5778, 0.2608, None, None),
    ("FireAndSmoke", "yolo11n", 1577, 0.6074, 0.6054, 0.5923, 0.2692, None, None),
    ("Home Fire", "yolov8n", 1285, 0.4104, 0.4057, 0.3468, 0.1557, None, None),
    ("Home Fire", "yolov8s", 1285, 0.4652, 0.4591, 0.3912, 0.1826, None, None),
    ("Home Fire", "yolo11n", 1285, 0.4269, 0.4224, 0.3649, 0.1673, None, None),
    ("Both external sources", "yolov8n", 2862, 0.5487, 0.5458, 0.5077, 0.2265, 0.6192, 0.4926),
    ("Both external sources", "yolov8s", 2862, 0.5582, 0.5558, 0.5178, 0.2349, 0.6078, 0.5162),
    ("Both external sources", "yolo11n", 2862, 0.5592, 0.5565, 0.5195, 0.2362, 0.6481, 0.4918),
]
THESIS_TABLE10 = [  # model, class, gt, precision, recall, f1, ap50
    ("yolov8n", "fire", 2705, 0.6164, 0.5305, 0.5702, 0.5467), ("yolov8n", "smoke", 2305, 0.6230, 0.4482, 0.5213, 0.4688),
    ("yolov8s", "fire", 2705, 0.5924, 0.5567, 0.5740, 0.5517), ("yolov8s", "smoke", 2305, 0.6305, 0.4685, 0.5376, 0.4838),
    ("yolo11n", "fire", 2705, 0.6431, 0.5283, 0.5801, 0.5580), ("yolo11n", "smoke", 2305, 0.6551, 0.4490, 0.5328, 0.4811),
]
THESIS_TABLE11 = [  # model, D-Fire ms, FireAndSmoke ms, Home Fire ms, MB, params
    ("yolov8n", 100.77, 138.15, 97.70, 6.23, 3011238),
    ("yolov8s", 190.92, 290.74, 190.69, 22.50, 11136374),
    ("yolo11n", 91.11, 120.57, 83.71, 5.45, 2590230),
]


# ============================================================================ settings
def load_settings() -> dict[str, Any]:
    s = dict(DEFAULT_SETTINGS)
    if SETTINGS_PATH.is_file():
        try:
            s.update(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass
    return s


def save_settings(s: dict[str, Any]) -> None:
    SETTINGS_PATH.write_text(json.dumps(s, indent=2), encoding="utf-8")


# ============================================================================ database
SCHEMA = """
CREATE TABLE IF NOT EXISTS media (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('image','video')),
    original_name TEXT NOT NULL,
    stored_name TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL,
    width INTEGER, height INTEGER, fps REAL, frame_count INTEGER, decoded_frames INTEGER,
    duration_s REAL, codec TEXT,
    status TEXT NOT NULL CHECK (status IN ('ready','failed')),
    error TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS media_frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL, timestamp_s REAL NOT NULL, stored_name TEXT NOT NULL,
    UNIQUE (media_id, frame_index)
);
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    model_key TEXT NOT NULL, model_name TEXT NOT NULL, model_file TEXT NOT NULL, model_version TEXT NOT NULL,
    conf_threshold REAL NOT NULL CHECK (conf_threshold BETWEEN 0 AND 1),
    iou_threshold REAL NOT NULL CHECK (iou_threshold BETWEEN 0 AND 1),
    stride INTEGER NOT NULL CHECK (stride > 0),
    device TEXT,
    status TEXT NOT NULL CHECK (status IN ('running','completed','failed')),
    error TEXT, output_name TEXT, browser_playable INTEGER DEFAULT 1,
    frames_processed INTEGER DEFAULT 0, detection_count INTEGER DEFAULT 0,
    model_ms_total REAL DEFAULT 0, model_ms_mean REAL, wall_seconds REAL,
    created_at TEXT NOT NULL, finished_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_analyses_media ON analyses(media_id, created_at);
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    model_key TEXT NOT NULL, model_version TEXT NOT NULL,
    class_name TEXT NOT NULL CHECK (class_name IN ('fire','smoke')),
    confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    image_width INTEGER NOT NULL, image_height INTEGER NOT NULL,
    frame_index INTEGER, timestamp_s REAL,
    created_at TEXT NOT NULL,
    CHECK (x2 > x1 AND y2 > y1)
);
CREATE INDEX IF NOT EXISTS ix_det_analysis ON detections(analysis_id, frame_index);
CREATE TABLE IF NOT EXISTS tracks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    track_id INTEGER, class_name TEXT, first_frame INTEGER, first_ts REAL, last_frame INTEGER, last_ts REAL,
    confirm_frame INTEGER, confirm_ts REAL, hits INTEGER, max_conf REAL, mean_conf REAL, confirmed INTEGER
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER REFERENCES analyses(id) ON DELETE CASCADE,
    class_name TEXT, message TEXT, frame_index INTEGER, timestamp_s REAL,
    status TEXT DEFAULT 'active', created_at TEXT NOT NULL
);
"""


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db() -> None:
    with db() as con:
        con.executescript(SCHEMA)
        # analyses interrupted by closing the app (Section 4.3)
        con.execute("UPDATE analyses SET status='failed', error='Interrupted (the app was closed or reloaded)' "
                    "WHERE status='running'")


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def rows(sql: str, params: Iterable = ()) -> list[dict]:
    with db() as con:
        return [dict(r) for r in con.execute(sql, tuple(params)).fetchall()]


def one(sql: str, params: Iterable = ()) -> dict | None:
    r = rows(sql, params)
    return r[0] if r else None


# ============================================================================ image / video I/O
def imread(path: Path | str) -> np.ndarray | None:
    """Unicode-safe image read (cv2.imread fails on Chinese paths in Windows)."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(path: Path | str, img: np.ndarray, quality: int = 92) -> bool:
    ext = Path(path).suffix.lower() or ".jpg"
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else [])
    if ok:
        buf.tofile(str(path))
    return bool(ok)


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int
    codec: str
    duration_s: float


def probe_video(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("The video could not be opened")
        fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fcc >> 8 * i) & 0xFF) for i in range(4)).strip()
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    return VideoInfo(w, h, fps, n, codec if codec.isprintable() else "", n / fps if fps > 0 else 0.0)


def iter_frames(path: Path, fps_hint: float | None = None) -> Iterator[tuple[int, float, np.ndarray]]:
    """(zero-based source frame index, timestamp in seconds, BGR frame) - Section 4.4."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("The video could not be opened")
    fps = fps_hint or float(cap.get(cv2.CAP_PROP_FPS) or 0)
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0)
            ts = (idx / fps if fps > 0 else 0.0) if (idx > 0 and ms <= 0) else ms / 1000.0
            yield idx, ts, frame
            idx += 1
    finally:
        cap.release()


def read_frame_at(path: Path, index: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        if index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index:
                cap.release()
                cap = cv2.VideoCapture(str(path))
                for _ in range(index):
                    if not cap.grab():
                        return None
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class AnnotatedVideoWriter:
    """Writes the annotated MP4; transcodes to browser-playable H.264 when ffmpeg is available."""

    def __init__(self, out_path: Path, fps: float, width: int, height: int):
        self.out_path = out_path
        self.tmp = out_path.with_name(out_path.stem + "_raw.mp4")
        self.size = (int(width), int(height))
        self.fps = fps if fps and fps > 0 else 25.0
        self.writer = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
        if not self.writer.isOpened():
            raise RuntimeError("OpenCV could not create the output video")
        self.browser_playable = False

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self.writer.write(frame)

    def close(self) -> Path:
        self.writer.release()
        ff = find_ffmpeg()
        if ff:
            try:
                subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(self.tmp), "-c:v", "libx264",
                                "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
                                str(self.out_path)], check=True, timeout=3600,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.tmp.unlink(missing_ok=True)
                self.browser_playable = True
                return self.out_path
            except Exception:
                self.out_path.unlink(missing_ok=True)
        self.tmp.replace(self.out_path)
        return self.out_path

    def abort(self) -> None:
        self.writer.release()
        self.tmp.unlink(missing_ok=True)
        self.out_path.unlink(missing_ok=True)


# ============================================================================ detections / drawing
@dataclass
class Det:
    class_id: int        # project id: 0 fire, 1 smoke
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


COLOURS_BGR = {"fire": (40, 40, 230), "smoke": (230, 150, 40)}  # red fire, blue smoke (thesis figures)


def draw(image: np.ndarray, dets: Iterable[Det]) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    t = max(2, round(min(h, w) / 300))
    fs = max(0.5, min(h, w) / 1000)
    for d in dets:
        c = COLOURS_BGR.get(d.class_name, (0, 255, 0))
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(out, p1, p2, c, t, cv2.LINE_AA)
        label = f"{d.class_name} {d.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, t - 1))
        y = p1[1] - 5 if p1[1] - th - 8 > 0 else p1[1] + th + 6
        cv2.putText(out, label, (p1[0] + 2, y), cv2.FONT_HERSHEY_SIMPLEX, fs, c, max(1, t - 1), cv2.LINE_AA)
    return out


def to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ============================================================================ model registry
@dataclass
class ModelInfo:
    key: str
    name: str
    path: Path
    size_bytes: int
    approved: bool = False
    status: str = "not checked"
    names: dict = field(default_factory=dict)
    class_map: dict = field(default_factory=dict)
    runtime: str = ""
    params: int | None = None
    sha256: str = ""

    @property
    def version(self) -> str:
        return f"{self.key}@{self.sha256[:12]}" if self.sha256 else self.key


def pretty_model_name(stem: str) -> str:
    s = stem.lower().replace("_", "-")
    if "detr" in s:
        m = re.search(r"detr[-]?(?:r?(\d+)|([lx]))", s)
        if m and m.group(1):
            return f"RT-DETR-R{m.group(1)}"
        return f"RT-DETR-{(m.group(2) if m and m.group(2) else 'l').upper()}"
    m = re.search(r"yolo[-\s]?v?(\d+)[-]?([nsmlx])(?![a-z])", s)
    if m:
        ver, size = m.group(1), m.group(2)
    else:
        m2 = re.search(r"yolo[-\s]?v?(\d+)", s)
        size_m = re.search(r"[-]([nsmlx])$", s)
        if not m2:
            return stem
        ver, size = m2.group(1), size_m.group(1) if size_m else ""
    return f"YOLO{ver}{size}" if int(ver) >= 11 else f"YOLOv{ver}{size}"


def model_key(stem: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_class_map(names: dict | list) -> tuple[dict[int, int], str]:
    """Map checkpoint class ids to project ids BY NAME. Returns (map, note).
    Raises ValueError when fire or smoke is missing."""
    items = list(enumerate(names)) if isinstance(names, (list, tuple)) else [(int(k), v) for k, v in dict(names).items()]
    cmap: dict[int, int] = {}
    extra = []
    for idx, n in items:
        nn = str(n).strip().lower()
        if nn in ("fire", "flame", "flames") or nn.startswith("fire"):
            cmap[idx] = 0
        elif nn.startswith("smoke"):
            cmap[idx] = 1
        else:
            extra.append(n)
    if 0 not in cmap.values() or 1 not in cmap.values():
        raise ValueError(f"checkpoint classes are {dict(items)} - they must include fire and smoke")
    return cmap, (f"extra classes ignored: {extra}" if extra else "")


def discover_model_files(settings: dict) -> list[Path]:
    seen, out = set(), []
    # ROOT too: on GitHub/Streamlit Cloud the .pt files may sit next to app.py
    folders = [WEIGHTS_DIR, ROOT] + [Path(f) if Path(f).is_absolute() else ROOT / f for f in settings.get("model_folders", [])]
    for folder in folders:
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*.pt")):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(p)
    return out


def resolve_device(setting: str) -> str:
    if setting and setting != "auto":
        return setting
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_ultralytics(path: Path):
    """Load YOLO (v5u/v8/v10/11/26) or RT-DETR checkpoints with the right Ultralytics class."""
    from ultralytics import RTDETR, YOLO
    if "detr" in path.stem.lower():  # RT-DETR checkpoints: load directly with the RT-DETR class
        return RTDETR(str(path)), "ultralytics RT-DETR"
    model = YOLO(str(path))
    if "RTDETR" in type(model.model).__name__:  # an RT-DETR file with a YOLO-like name
        return RTDETR(str(path)), "ultralytics RT-DETR"
    return model, "ultralytics YOLO"


def inspect_model(path: Path) -> ModelInfo:
    info = ModelInfo(model_key(path.stem), pretty_model_name(path.stem), path, path.stat().st_size)
    try:
        info.sha256 = file_sha256(path)
        model, info.runtime = load_ultralytics(path)
        info.names = dict(model.names)
        info.class_map, note = build_class_map(info.names)
        try:
            info.params = int(sum(p.numel() for p in model.model.parameters()))
        except Exception:
            info.params = None
        info.approved = True
        info.status = "ready" + (f" ({note})" if note else "")
    except ImportError:
        info.status = "Ultralytics is not installed (pip install -r requirements.txt)"
    except Exception as exc:
        info.status = f"rejected: {type(exc).__name__}: {exc}"
    return info


def predict(model, class_map: dict[int, int], image: np.ndarray, conf: float, iou: float, imgsz: int,
            max_det: int, device: str) -> tuple[list[Det], float]:
    """One model call. The timer brackets only the call (Section 4.10)."""
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Inference input must be a non-empty 3-channel image")
    h, w = image.shape[:2]
    t0 = time.perf_counter()
    res = model.predict(source=image, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, device=device, verbose=False)
    ms = (time.perf_counter() - t0) * 1000
    dets: list[Det] = []
    if res and res[0].boxes is not None and len(res[0].boxes):
        b = res[0].boxes
        xyxy = b.xyxy.cpu().numpy() if hasattr(b.xyxy, "cpu") else np.asarray(b.xyxy)
        cf = b.conf.cpu().numpy() if hasattr(b.conf, "cpu") else np.asarray(b.conf)
        cl = b.cls.cpu().numpy() if hasattr(b.cls, "cpu") else np.asarray(b.cls)
        for (x1, y1, x2, y2), c, k in zip(xyxy.reshape(-1, 4), cf.reshape(-1), cl.reshape(-1)):
            k = int(k)
            if k not in class_map or c < conf or not np.isfinite([x1, y1, x2, y2, c]).all():
                continue
            x1, x2 = float(np.clip(x1, 0, w)), float(np.clip(x2, 0, w))
            y1, y2 = float(np.clip(y1, 0, h)), float(np.clip(y2, 0, h))
            if x2 <= x1 or y2 <= y1:
                continue
            pid = class_map[k]
            dets.append(Det(pid, PROJECT_CLASSES[pid], float(c), x1, y1, x2, y2))
    dets.sort(key=lambda d: d.confidence, reverse=True)
    return dets, ms


# ============================================================================ temporal confirmation (4.11)
def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


@dataclass
class Track:
    track_id: int
    class_name: str
    box: tuple
    first_frame: int
    first_ts: float
    last_step: int
    last_frame: int
    last_ts: float
    hit_steps: list = field(default_factory=list)
    confs: list = field(default_factory=list)
    confirmed: bool = False
    confirm_frame: int | None = None
    confirm_ts: float | None = None
    closed: bool = False


class TemporalConfirmer:
    """Confirm a track after `hits` observations within `window` processed frames;
    association by greedy descending IoU >= assoc_iou per class; closed after > max_gap missed steps."""

    def __init__(self, hits=3, window=5, assoc_iou=0.30, max_gap=2):
        self.hits, self.window, self.assoc_iou, self.max_gap = hits, window, assoc_iou, max_gap
        self.step = -1
        self.tracks: list[Track] = []

    def update(self, frame_index: int, ts: float, dets: list[Det]) -> list[Track]:
        self.step += 1
        s = self.step
        new: list[Track] = []
        for t in self.tracks:
            if not t.closed and s - t.last_step - 1 > self.max_gap:
                t.closed = True
        for cls in sorted({d.class_name for d in dets}):
            cd = [d for d in dets if d.class_name == cls]
            ct = [t for t in self.tracks if not t.closed and t.class_name == cls]
            pairs = sorted(((box_iou(t.box, d.xyxy), ti, di) for ti, t in enumerate(ct) for di, d in enumerate(cd)),
                           reverse=True)
            ut, ud = set(), set()
            for v, ti, di in pairs:
                if v < self.assoc_iou or ti in ut or di in ud:
                    continue
                ut.add(ti)
                ud.add(di)
                t, d = ct[ti], cd[di]
                t.box, t.last_step, t.last_frame, t.last_ts = d.xyxy, s, frame_index, ts
                t.hit_steps.append(s)
                t.confs.append(d.confidence)
                if self._confirm(t, s, frame_index, ts):
                    new.append(t)
            for di, d in enumerate(cd):
                if di not in ud:
                    t = Track(len(self.tracks) + 1, cls, d.xyxy, frame_index, ts, s, frame_index, ts, [s], [d.confidence])
                    self.tracks.append(t)
                    if self._confirm(t, s, frame_index, ts):
                        new.append(t)
        return new

    def _confirm(self, t: Track, s: int, f: int, ts: float) -> bool:
        if not t.confirmed and sum(1 for x in t.hit_steps if x > s - self.window) >= self.hits:
            t.confirmed, t.confirm_frame, t.confirm_ts = True, f, ts
            return True
        return False


# ============================================================================ uploads (4.2)
class UploadError(ValueError):
    pass


def clean_display_name(raw: str) -> str:
    name = (raw or "upload").replace("\\", "/").split("/")[-1]
    name = "".join(ch for ch in name if ch.isprintable())
    return name.strip()[:255] or "upload"


def store_upload(name: str, data: bytes, settings: dict, progress=None) -> int:
    """Validate and store an uploaded image/MP4. Returns the media id."""
    name = clean_display_name(name)
    ext = Path(name).suffix.lower()
    if ext not in IMAGE_EXT | VIDEO_EXT:
        raise UploadError(f"Unsupported file type '{ext}'. Use JPG, JPEG, PNG or MP4.")
    if not data:
        raise UploadError("The file is empty.")
    limit = int(settings["max_upload_mb"]) * 1024 * 1024
    if len(data) > limit:
        raise UploadError(f"The file is larger than the {settings['max_upload_mb']} MB limit.")
    stored = f"{uuid.uuid4().hex}{ext}"
    dest = ORIGINALS / stored
    with open(dest, "xb") as f:  # exclusive creation
        f.write(data)
    try:
        if ext in IMAGE_EXT:
            from PIL import Image, ImageOps
            try:
                with Image.open(dest) as im:
                    im.verify()
                with Image.open(dest) as im:
                    fmt = (im.format or "").upper()
                    w, h = ImageOps.exif_transpose(im).size
            except Exception as exc:
                raise UploadError(f"The file is not a readable image ({exc}).")
            if fmt not in ("JPEG", "PNG"):
                raise UploadError(f"The image content is {fmt}, not JPEG/PNG.")
            with db() as con:
                cur = con.execute("INSERT INTO media (kind, original_name, stored_name, size_bytes, width, height, "
                                  "status, created_at) VALUES ('image',?,?,?,?,?, 'ready', ?)",
                                  (name, stored, len(data), w, h, now_iso()))
                return int(cur.lastrowid)
        # ---- video
        if data[4:8] != b"ftyp":
            raise UploadError("The file has no MP4 'ftyp' marker.")
        info = probe_video(dest)
        if min(info.width, info.height, info.frame_count) <= 0 or info.fps <= 0:
            raise UploadError("The video reports invalid width, height, frame count or frame rate.")
        if info.duration_s > float(settings["max_video_seconds"]):
            raise UploadError(f"The video is {info.duration_s:.0f} s long; the limit is {settings['max_video_seconds']} s.")
        with db() as con:
            cur = con.execute("INSERT INTO media (kind, original_name, stored_name, size_bytes, width, height, fps, "
                              "frame_count, duration_s, codec, status, created_at) "
                              "VALUES ('video',?,?,?,?,?,?,?,?,?, 'ready', ?)",
                              (name, stored, len(data), info.width, info.height, info.fps, info.frame_count,
                               info.duration_s, info.codec, now_iso()))
            mid = int(cur.lastrowid)
        extract_preview_frames(mid, dest, info, settings, progress)
        return mid
    except Exception:
        dest.unlink(missing_ok=True)
        raise


def extract_preview_frames(media_id: int, src: Path, info: VideoInfo, settings: dict, progress=None) -> None:
    """Metadata pass: decode every frame, save a JPEG every N frames, verify the frame count."""
    out_dir = FRAMES / f"media_{media_id}"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    interval = max(1, int(settings["preview_interval"]))
    decoded = 0
    saved = []
    for idx, ts, frame in iter_frames(src, info.fps):
        decoded = idx + 1
        if idx % interval == 0:
            fn = f"frame_{idx:07d}.jpg"
            imwrite(out_dir / fn, frame, 85)
            saved.append((media_id, idx, ts, f"media_{media_id}/{fn}"))
        if progress and idx % 15 == 0:
            progress(min(0.99, decoded / max(1, info.frame_count)), f"Reading video metadata - frame {decoded}")
    error = None
    if decoded == 0:
        error = "No frame could be decoded."
    elif abs(decoded - info.frame_count) > int(settings["frame_count_tolerance"]):
        error = (f"Decoded {decoded} frames but the file declares {info.frame_count}. Re-encode the video or raise "
                 f"'Frame-count tolerance' in Settings.")
    with db() as con:
        if error:
            con.execute("UPDATE media SET status='failed', error=?, decoded_frames=? WHERE id=?", (error, decoded, media_id))
        else:
            con.executemany("INSERT INTO media_frames (media_id, frame_index, timestamp_s, stored_name) VALUES (?,?,?,?)",
                            saved)
            con.execute("UPDATE media SET decoded_frames=? WHERE id=?", (decoded, media_id))
    if error:
        shutil.rmtree(out_dir, ignore_errors=True)


def delete_media(media_id: int) -> None:
    m = one("SELECT * FROM media WHERE id=?", (media_id,))
    if not m:
        return
    outs = [r["output_name"] for r in rows("SELECT output_name FROM analyses WHERE media_id=?", (media_id,))
            if r["output_name"]]
    with db() as con:
        con.execute("DELETE FROM media WHERE id=?", (media_id,))
    (ORIGINALS / m["stored_name"]).unlink(missing_ok=True)
    shutil.rmtree(FRAMES / f"media_{media_id}", ignore_errors=True)
    for o in outs:
        (OUTPUTS / o).unlink(missing_ok=True)


# ============================================================================ analysis worker
def run_analysis(media_id: int, info: ModelInfo, model, settings: dict, conf: float, stride: int,
                 progress=None) -> int:
    """Run one model on one media item, persist detections + output. Returns the analysis id."""
    media = one("SELECT * FROM media WHERE id=?", (media_id,))
    if not media or media["status"] != "ready":
        raise ValueError("The media item is not ready for analysis")
    device = resolve_device(settings["device"])
    iou, imgsz, max_det = float(settings["nms_iou"]), int(settings["imgsz"]), int(settings["max_det"])
    stride = 1 if media["kind"] == "image" else max(1, int(stride))
    with db() as con:
        cur = con.execute("INSERT INTO analyses (media_id, model_key, model_name, model_file, model_version, "
                          "conf_threshold, iou_threshold, stride, device, status, created_at) "
                          "VALUES (?,?,?,?,?,?,?,?,?, 'running', ?)",
                          (media_id, info.key, info.name, info.path.name, info.version, conf, iou, stride,
                           "cuda:0" if device == "0" else device, now_iso()))
        aid = int(cur.lastrowid)
    src = ORIGINALS / media["stored_name"]
    t_start = time.perf_counter()
    out_path, writer = None, None
    try:
        det_rows = []

        def to_rows(dets, w, h, fi, ts):
            return [(aid, media_id, info.key, info.version, d.class_name, min(1.0, d.confidence), d.x1, d.y1, d.x2,
                     d.y2, w, h, fi, ts, now_iso()) for d in dets]

        if media["kind"] == "image":
            img = imread(src)
            if img is None:
                raise RuntimeError("The stored image could not be decoded")
            dets, ms = predict(model, info.class_map, img, conf, iou, imgsz, max_det, device)
            det_rows = to_rows(dets, img.shape[1], img.shape[0], None, None)
            out_path = OUTPUTS / f"analysis_{aid}.jpg"
            imwrite(out_path, draw(img, dets))
            processed, ms_total, playable, tracks = 1, ms, 1, []
        else:
            out_path = OUTPUTS / f"analysis_{aid}.mp4"
            writer = AnnotatedVideoWriter(out_path, media["fps"], media["width"], media["height"])
            conf_tr = TemporalConfirmer(settings["confirm_hits"], settings["confirm_window"],
                                        settings["track_iou"], settings["track_max_gap"])
            total = media["decoded_frames"] or media["frame_count"] or 1
            processed, ms_total = 0, 0.0
            for idx, ts, frame in iter_frames(src, media["fps"]):
                if idx % stride == 0:  # skipped frames are written without boxes
                    dets, ms = predict(model, info.class_map, frame, conf, iou, imgsz, max_det, device)
                    processed += 1
                    ms_total += ms
                    det_rows += to_rows(dets, frame.shape[1], frame.shape[0], idx, ts)
                    conf_tr.update(idx, ts, dets)
                    frame = draw(frame, dets)
                writer.write(frame)
                if progress and idx % 5 == 0:
                    progress(min(0.99, (idx + 1) / total), f"{info.name}: frame {idx + 1}/{total}")
            out_path = writer.close()
            playable = 1 if writer.browser_playable else 0
            writer = None
            tracks = conf_tr.tracks
        if not out_path.is_file():
            raise RuntimeError("The annotated output was not created")
        with db() as con:
            con.executemany("INSERT INTO detections (analysis_id, media_id, model_key, model_version, class_name, "
                            "confidence, x1, y1, x2, y2, image_width, image_height, frame_index, timestamp_s, "
                            "created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", det_rows)
            for t in tracks:
                cur = con.execute("INSERT INTO tracks (analysis_id, track_id, class_name, first_frame, first_ts, "
                                  "last_frame, last_ts, confirm_frame, confirm_ts, hits, max_conf, mean_conf, confirmed) "
                                  "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                  (aid, t.track_id, t.class_name, t.first_frame, t.first_ts, t.last_frame, t.last_ts,
                                   t.confirm_frame, t.confirm_ts, len(t.hit_steps), max(t.confs),
                                   sum(t.confs) / len(t.confs), int(t.confirmed)))
                if t.confirmed and settings.get("alerts_from_tracks"):
                    con.execute("INSERT INTO alerts (analysis_id, class_name, message, frame_index, timestamp_s, "
                                "created_at) VALUES (?,?,?,?,?,?)",
                                (aid, t.class_name, f"{t.class_name} track #{t.track_id} confirmed at frame "
                                 f"{t.confirm_frame} ({t.confirm_ts:.2f} s) by {info.name}", t.confirm_frame,
                                 t.confirm_ts, now_iso()))
            con.execute("UPDATE analyses SET status='completed', output_name=?, browser_playable=?, frames_processed=?, "
                        "detection_count=?, model_ms_total=?, model_ms_mean=?, wall_seconds=?, finished_at=? WHERE id=?",
                        (out_path.name, playable, processed, len(det_rows), ms_total,
                         ms_total / processed if processed else None, time.perf_counter() - t_start, now_iso(), aid))
    except Exception as exc:
        if writer is not None:
            writer.abort()
        if out_path is not None:
            out_path.unlink(missing_ok=True)
        with db() as con:
            con.execute("UPDATE analyses SET status='failed', error=?, wall_seconds=?, finished_at=? WHERE id=?",
                        (str(exc), time.perf_counter() - t_start, now_iso(), aid))
    return aid


def analysis_dets(aid: int, frame_index: int | None = None) -> list[dict]:
    if frame_index is None:
        return rows("SELECT * FROM detections WHERE analysis_id=? ORDER BY frame_index, confidence DESC", (aid,))
    return rows("SELECT * FROM detections WHERE analysis_id=? AND frame_index=? ORDER BY confidence DESC",
                (aid, frame_index))


def as_dets(drows: list[dict]) -> list[Det]:
    return [Det(0 if r["class_name"] == "fire" else 1, r["class_name"], r["confidence"], r["x1"], r["y1"], r["x2"],
                r["y2"]) for r in drows]


# ============================================================================ evaluation (4.8, 4.9, 4.12)
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ua = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None] + ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None] - inter
    return np.where(ua > 0, inter / np.where(ua > 0, ua, 1), 0.0)


def _greedy(pb, pc, gb, thr) -> tuple[np.ndarray, int]:
    tp = np.zeros(len(pb), bool)
    if not len(pb) or not len(gb):
        return tp, 0
    ious = iou_matrix(pb, gb)
    taken = np.zeros(len(gb), bool)
    for i in np.argsort(-np.asarray(pc), kind="stable"):
        row = np.where(taken, -1.0, ious[i])
        j = int(np.argmax(row))
        if row[j] >= thr:
            taken[j] = tp[i] = True
    return tp, int(taken.sum())


def score_records(recs: list[dict], conf=0.25, iou=0.50) -> dict:
    """recs: [{'gt': [[cls,x1,y1,x2,y2],...], 'pred': [[cls,conf,x1,y1,x2,y2],...]}]"""
    counts = {c: {"gt": 0, "tp": 0, "fp": 0, "fn": 0} for c in PROJECT_CLASSES}
    thresholds = [0.5 + 0.05 * i for i in range(10)]
    ap_data = {k: {"conf": [], "flags": [], "ngt": 0} for k in (0, 1)}
    conf_m = np.zeros((3, 3), int)
    for r in recs:
        gt = np.asarray(r["gt"], float).reshape(-1, 5)
        pr = np.asarray(r["pred"], float).reshape(-1, 6)
        keep = pr[:, 1] >= conf
        for k, name in enumerate(PROJECT_CLASSES):
            gb = gt[gt[:, 0] == k, 1:]
            pk = pr[keep & (pr[:, 0] == k)]
            tp, matched = _greedy(pk[:, 2:], pk[:, 1], gb, iou)
            counts[name]["gt"] += len(gb)
            counts[name]["tp"] += int(tp.sum())
            counts[name]["fp"] += int((~tp).sum())
            counts[name]["fn"] += len(gb) - matched
            # AP: all predictions >= 0.001, every IoU threshold
            pa = pr[pr[:, 0] == k]
            pa = pa[np.argsort(-pa[:, 1], kind="stable")]
            flags = np.zeros((len(pa), len(thresholds)), bool)
            if len(pa) and len(gb):
                ious = iou_matrix(pa[:, 2:], gb)
                for ti, thr in enumerate(thresholds):
                    taken = np.zeros(len(gb), bool)
                    for i in range(len(pa)):
                        row = np.where(taken, -1.0, ious[i])
                        j = int(np.argmax(row))
                        if row[j] >= thr:
                            taken[j] = flags[i, ti] = True
            ap_data[k]["conf"].append(pa[:, 1])
            ap_data[k]["flags"].append(flags)
            ap_data[k]["ngt"] += len(gb)
        # class-agnostic confusion matrix (rows predicted fire/smoke/bg, cols annotated)
        pk = pr[keep]
        taken = np.zeros(len(gt), bool)
        ious = iou_matrix(pk[:, 2:], gt[:, 1:])
        for i in np.argsort(-pk[:, 1], kind="stable"):
            if len(gt):
                row = np.where(taken, -1.0, ious[i])
                j = int(np.argmax(row))
                if row[j] >= iou:
                    taken[j] = True
                    conf_m[int(pk[i, 0]), int(gt[j, 0])] += 1
                    continue
            conf_m[int(pk[i, 0]), 2] += 1
        for j in np.where(~taken)[0]:
            conf_m[2, int(gt[j, 0])] += 1

    def prf(tp, fp, fn):
        return (tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0,
                2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)

    out = {"images": len(recs), "per_class": {}}
    aps50, aps = [], []
    for k, name in enumerate(PROJECT_CLASSES):
        c = counts[name]
        p, rc, f1 = prf(c["tp"], c["fp"], c["fn"])
        confs = np.concatenate(ap_data[k]["conf"]) if ap_data[k]["conf"] else np.zeros(0)
        flags = np.vstack(ap_data[k]["flags"]) if ap_data[k]["flags"] else np.zeros((0, 10), bool)
        ngt = ap_data[k]["ngt"]
        per_thr = []
        for t in range(10):
            if ngt == 0:
                per_thr.append(float("nan"))
                continue
            if not len(confs):
                per_thr.append(0.0)
                continue
            fl = flags[np.argsort(-confs, kind="stable"), t]
            ctp, cfp = np.cumsum(fl), np.cumsum(~fl)
            rec_, prec = ctp / ngt, ctp / np.maximum(ctp + cfp, 1e-12)
            env = np.maximum.accumulate(prec[::-1])[::-1]
            idx = np.searchsorted(rec_, np.linspace(0, 1, 101), side="left")
            per_thr.append(float(np.where(idx < len(env), env[np.minimum(idx, len(env) - 1)], 0.0).mean()))
        out["per_class"][name] = {**c, "precision": p, "recall": rc, "f1": f1, "ap50": per_thr[0],
                                  "ap50_95": float(np.mean(per_thr)) if ngt else float("nan")}
        if ngt:
            aps50.append(per_thr[0])
            aps.append(float(np.mean(per_thr)))
    tp = sum(counts[c]["tp"] for c in PROJECT_CLASSES)
    fp = sum(counts[c]["fp"] for c in PROJECT_CLASSES)
    fn = sum(counts[c]["fn"] for c in PROJECT_CLASSES)
    p, rc, f1 = prf(tp, fp, fn)
    out.update(tp=tp, fp=fp, fn=fn, gt=tp + fn, precision=p, recall=rc, micro_f1=f1,
               macro_f1=float(np.mean([out["per_class"][c]["f1"] for c in PROJECT_CLASSES])),
               map50=float(np.mean(aps50)) if aps50 else float("nan"),
               map50_95=float(np.mean(aps)) if aps else float("nan"), confusion=conf_m.tolist())
    return out


def audit_dataset(images_dir: Path, labels_dir: Path, class_names: list[str], keep_empty: bool,
                  tol: float = 1e-3) -> tuple[list[tuple[Path, list]], dict]:
    """Pair images and labels by stem, validate rows, apply the empty-label policy."""
    s2p = {i: (0 if n.strip().lower() == "fire" else 1 if n.strip().lower() == "smoke" else None)
           for i, n in enumerate(class_names)}
    imgs = [p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    labs = {p.stem: p for p in labels_dir.glob("*.txt")}
    by_stem: dict[str, list[Path]] = {}
    for p in imgs:
        by_stem.setdefault(p.stem, []).append(p)
    a = {"source_images": len(imgs), "label_files": len(labs), "duplicate_stems": 0, "images_without_label": 0,
         "labels_without_image": sum(1 for s in labs if s not in by_stem), "invalid_images": 0,
         "empty_excluded": 0, "empty_kept": 0, "ignored_rows": 0, "eligible": 0}
    out = []
    for stem in sorted(by_stem):
        if len(by_stem[stem]) > 1:
            a["duplicate_stems"] += len(by_stem[stem])
            continue
        if stem not in labs:
            a["images_without_label"] += 1
            continue
        lines = [ln.split() for ln in labs[stem].read_text(encoding="utf-8-sig", errors="replace").splitlines()
                 if ln.strip()]
        if not lines:
            if keep_empty:
                a["empty_kept"] += 1
                out.append((by_stem[stem][0], []))
            else:
                a["empty_excluded"] += 1
            continue
        rows_, bad = [], False
        for parts in lines:
            try:
                if len(parts) != 5:
                    raise ValueError
                c = float(parts[0])
                cx, cy, w, h = map(float, parts[1:])
                if not c.is_integer() or int(c) not in s2p or not all(math.isfinite(v) and 0 <= v <= 1
                                                                       for v in (cx, cy, w, h)):
                    raise ValueError
                if w <= 0 or h <= 0 or cx - w / 2 < -tol or cx + w / 2 > 1 + tol or cy - h / 2 < -tol or cy + h / 2 > 1 + tol:
                    raise ValueError
            except ValueError:
                bad = True
                break
            if s2p[int(c)] is None:
                a["ignored_rows"] += 1
            else:
                rows_.append((s2p[int(c)], cx, cy, w, h))
        if bad:
            a["invalid_images"] += 1
            continue
        out.append((by_stem[stem][0], rows_))
    a["eligible"] = len(out)
    return out, a


# ============================================================================ ===================== UI
FILE_ICON_IMG = "data:image/svg+xml;base64,PHN2ZyB4bWxucz0naHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmcnIHZpZXdCb3g9JzAgMCAyNCAyNCcgZmlsbD0nbm9uZScgc3Ryb2tlPScjZTZlZGYzJyBzdHJva2Utd2lkdGg9JzEuNicgc3Ryb2tlLWxpbmVjYXA9J3JvdW5kJyBzdHJva2UtbGluZWpvaW49J3JvdW5kJz48cGF0aCBkPSdNMTQgMkg2YTIgMiAwIDAgMC0yIDJ2MTZhMiAyIDAgMCAwIDIgMmgxMmEyIDIgMCAwIDAgMi0yVjh6Jy8+PHBhdGggZD0nTTE0IDJ2Nmg2Jy8+PGNpcmNsZSBjeD0nMTAnIGN5PScxMicgcj0nMicvPjxwYXRoIGQ9J20yMCAxNy0zLjEtMy4xYTIgMiAwIDAgMC0yLjggMEw4IDIwJy8+PC9zdmc+"
FILE_ICON_VID = "data:image/svg+xml;base64,PHN2ZyB4bWxucz0naHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmcnIHZpZXdCb3g9JzAgMCAyNCAyNCcgZmlsbD0nbm9uZScgc3Ryb2tlPScjZTZlZGYzJyBzdHJva2Utd2lkdGg9JzEuNicgc3Ryb2tlLWxpbmVjYXA9J3JvdW5kJyBzdHJva2UtbGluZWpvaW49J3JvdW5kJz48cGF0aCBkPSdNMTQgMkg2YTIgMiAwIDAgMC0yIDJ2MTZhMiAyIDAgMCAwIDIgMmgxMmEyIDIgMCAwIDAgMi0yVjh6Jy8+PHBhdGggZD0nTTE0IDJ2Nmg2Jy8+PHBhdGggZD0nbTEwIDExIDUgMy01IDN6Jy8+PC9zdmc+"


def html_escape(text: str) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


CSS = """
<style>
:root { --bg:#0b1016; --panel:#111821; --panel2:#0d141c; --line:#1d2733; --ink:#e6edf3; --muted:#8a97a8;
        --teal:#4fb8c4; --coral:#f26b5b; --brand:#ef5a3c; --ok:#3ecf8e; }
html, body, .stApp, [class*="css"] { font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif; }
.stApp { background: var(--bg); color: var(--ink); }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"],
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] { display:none !important; }
/* keep Streamlit's header (it holds the "open sidebar" button) but make it invisible and click-through */
header[data-testid="stHeader"] { background: transparent !important; pointer-events: none; }
header[data-testid="stHeader"] button, header[data-testid="stHeader"] a { pointer-events: auto; }
/* the "open sidebar" button, whatever its name in this Streamlit version, is always visible */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {
        display:flex !important; visibility:visible !important; opacity:1 !important; z-index: 1000; }
[data-testid="stExpandSidebarButton"] button, [data-testid="stSidebarCollapsedControl"] button, [data-testid="collapsedControl"] button,
button[data-testid="stExpandSidebarButton"] { background:#141c26 !important; border:1px solid #2f3b4a !important; color:#e6edf3 !important;
        border-radius:8px; }
/* the sidebar cannot be collapsed by accident */
[data-testid="stSidebarCollapseButton"] { display:none !important; }
.block-container { padding-top: 1.1rem; padding-left: 2.2rem; padding-right: 2.2rem; max-width: 1500px; }

/* ---------------- sidebar */
section[data-testid="stSidebar"] { background:#0d131a; border-right:1px solid var(--line); }
section[data-testid="stSidebar"][aria-expanded="true"] { min-width:270px !important; max-width:270px !important; }
section[data-testid="stSidebar"] > div { padding-top: 10px; }
.brand { display:flex; gap:12px; align-items:center; margin: 8px 4px 34px; }
.brand .logo { width:46px; height:46px; border-radius:12px; background:linear-gradient(135deg,#ff7b52,#e5432d);
        display:flex; align-items:center; justify-content:center; font-size:23px; box-shadow:0 6px 18px rgba(239,90,60,.35);}
.brand b { font-size:17px; color:#fff; display:block; letter-spacing:.01em; }
.brand span { font-size:10.5px; letter-spacing:.16em; color:var(--muted); font-weight:700;}
.nav-title { font-size:10.5px; letter-spacing:.16em; color:var(--muted); font-weight:700; margin:0 0 10px 8px; }
.st-key-navlist .stButton { margin-bottom: -6px; }
.st-key-navlist button { width:100%; background:transparent !important; border:1px solid transparent !important;
        color:#c3cdd9 !important; padding:.55rem .85rem !important; border-radius:10px !important; min-height: 44px; box-shadow:none !important; }
.st-key-navlist button > div, .st-key-navlist button p { justify-content:flex-start !important; text-align:left !important; width:100%; font-size:14.5px; font-weight:400; }
.st-key-navlist button:hover { background:#141f2b !important; color:#fff !important; }
.st-key-navlist button[kind="primary"], .st-key-navlist button[data-testid="stBaseButton-primary"] {
        background:#13222d !important; border:1px solid #1d3542 !important; border-left:3px solid var(--teal) !important; color:#fff !important; }
.sys { margin-top: 26px; border:1px solid var(--line); background:var(--panel); border-radius:12px; padding:12px 14px; }
.sys b { color:#fff; font-size:13px; } .sys span { color:var(--muted); font-size:12px; display:block; margin-left:18px; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; background:var(--ok); margin-right:10px; box-shadow:0 0 6px var(--ok); }
.dot.off { background: var(--coral); box-shadow:0 0 6px var(--coral); }
.foot { margin-top: 18px; color:var(--muted); font-size:10.5px; letter-spacing:.12em; line-height:1.9; margin-left: 6px; }
.foot b { font-weight:700; }

/* ---------------- top bar + headings */
.topbar { display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--line);
        padding: 6px 0 16px; margin: 0 -2.2rem 30px; padding-left:2.2rem; padding-right:2.2rem; }
.crumb { color:var(--muted); font-size:13.5px; } .crumb b { color:#fff; font-weight:600; }
.topright { display:flex; gap:18px; align-items:center; font-size:11.5px; color:var(--muted); }
.pill { border:1px solid #1e5a45; background:#0e2a21; color:#7be3b5; border-radius:20px; padding:6px 12px; font-size:11.5px; }
.pill.off { border-color:#5a2a25; background:#2a1412; color:#ff9b8c; }
.bell { font-size:16px; padding-right:14px; border-right:1px solid var(--line); }
.avatar { display:inline-flex; width:30px; height:30px; border-radius:50%; background:#1e2b3a; color:#fff;
        align-items:center; justify-content:center; font-weight:700; margin-right:8px; font-size:12px; }
.who { color:#d6dee8; font-size:13px; }
.eyebrow { font-size:10.5px; letter-spacing:.16em; color:var(--muted); font-weight:700; text-transform:uppercase; }
h1.title { font-size:32px; margin:8px 0 8px; color:#fff; font-weight:800; letter-spacing:-.01em; padding:0; }
.subtitle { color:var(--muted); font-size:13.5px; margin-bottom:22px; }
.banner { border:1px solid #1f3a40; background:#0f1d22; border-radius:12px; padding:13px 18px; margin: 0 0 18px; display:flex; gap:14px; align-items:flex-start; }
.banner .ic { font-size:17px; color:#9fdfe3; margin-top:1px; }
.banner b { color:#9fe7ea; font-size:13px; } .banner span { color:#a5b3c2; font-size:12.5px; display:block; margin-top:3px; }
.banner.warn { border-color:#4b3a1c; background:#1d1810; } .banner.warn b { color:#f3c26b; }

/* ---------------- cards */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) { border-radius:14px; }
div[data-testid="stVerticalBlockBorderWrapper"] { background: var(--panel); border-color: var(--line) !important; border-radius: 14px; }
.card-title { font-size:17px; color:#fff; margin: 2px 0 10px; font-weight:500; }
.hint { text-align:center; color:var(--muted); font-size:11.5px; margin-top:-8px; }

/* upload card exactly like the thesis figure */
.st-key-upload_card [data-testid="stFileUploader"] > label { display:none; }
.st-key-upload_card [data-testid="stFileUploaderDropzone"] { position:relative; background: transparent; border: 1.5px dashed #3a4656;
        border-radius: 12px; min-height: 225px; padding: 24px; display:flex; flex-direction:column; justify-content:center;
        align-items:center; gap:0; cursor:pointer; }
.st-key-upload_card [data-testid="stFileUploaderDropzone"]:hover { border-color:#5b6b7e; background: rgba(255,255,255,.015); }
.st-key-upload_card [data-testid="stFileUploaderDropzone"]::before { content:""; display:block; width:40px; height:40px; margin-bottom:14px;
        background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23c9d1d9' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'><path d='M7 18a5 5 0 0 1-.6-9.96A6 6 0 0 1 18 9h.5a4.5 4.5 0 0 1 .5 8.97'/><path d='M12 21v-8'/><path d='m8.5 16 3.5-3.5 3.5 3.5'/></svg>") center/contain no-repeat; }
.st-key-upload_card [data-testid="stFileUploaderDropzoneInstructions"] { display:block; margin:0; }
.st-key-upload_card [data-testid="stFileUploaderDropzoneInstructions"] > * { display:none !important; }
.st-key-upload_card [data-testid="stFileUploaderDropzoneInstructions"]::before {
        content:"Drop a file here or browse"; display:block; text-align:center; color:#e6edf3; font-weight:700; font-size:15px; }
.st-key-upload_card [data-testid="stFileUploaderDropzoneInstructions"]::after {
        content:"JPG · JPEG · PNG · MP4 · Maximum 50 MB"; display:block; text-align:center; color:#8b98a8; font-size:11.5px; margin-top:16px; }
/* the native "Browse files" button becomes an invisible layer over the whole dropzone, so a click anywhere opens the picker */
.st-key-upload_card [data-testid="stFileUploaderDropzone"] button, .st-key-upload_card [data-testid="stFileUploaderDropzone"] > span {
        position:absolute !important; inset:0 !important; width:100% !important; height:100% !important; opacity:0 !important; margin:0 !important; cursor:pointer; }
.st-key-upload_card [data-testid="stFileUploaderFile"], .st-key-upload_card [data-testid="stFileUploaderDeleteBtn"],
.st-key-upload_card [data-testid="stFileUploaderPagination"] { display:none !important; }
.st-key-upload_card [data-testid="stImage"] img, .st-key-upload_card video { border-radius:12px; }
.chip { display:flex; align-items:center; gap:14px; color:#e6edf3; font-size:15px; margin: 4px 0; white-space:nowrap; }
.chip img { width:30px; height:30px; }
.st-key-remove_file button { background:#141c26 !important; border:1px solid #2f3b4a !important; color:#9fb3c8 !important;
        border-radius:8px; min-height:40px; padding: 0 22px; }
.st-key-remove_file button:hover { border-color:#4a5a6d !important; color:#cfe0f0 !important; }
.st-key-upload_btn button, .st-key-start_btn button { background:#b5574a !important; border-color:#b5574a !important; color:#fff !important;
        justify-content:flex-start; border-radius:10px; min-height:50px; padding-left:22px; }
.st-key-upload_btn button > div { justify-content:flex-start; }
.st-key-upload_btn button p { font-size:15px; }
.st-key-start_btn button { justify-content:center; padding-left:0; }
.st-key-upload_btn button:hover, .st-key-start_btn button:hover { background:#c9604f !important; }
.st-key-clear_media button { background:transparent !important; border:1px solid #5a2e2a !important; color:#e08b7e !important; }
.media-row { display:grid; grid-template-columns: 1.4fr 1fr .6fr; align-items:center; border:1px solid var(--line); background:var(--panel2);
        border-radius:8px; padding:10px 12px; margin-bottom:8px; font-size:12px; }
.media-row b { color:#fff; font-weight:700; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.media-row .k { color:var(--muted); text-align:center; } .media-row .s { color:#a7b5c4; text-align:right; }
.media-row.active { border-color: var(--teal); }
.status-line { font-size:17px; margin-top:4px; color:#e6edf3; } .status-line b { color:#fff; font-weight:800; }

/* results */
.res-title { font-size:21px; color:#e6edf3; line-height:1.45; } .res-title b { color:#fff; font-weight:800; }
.res-sub { font-size:19px; color:#dfe6ee; line-height:1.5; margin-bottom:10px; }
.pred { border:1px solid var(--line); background:var(--panel2); border-radius:10px; padding:12px 16px; margin: 8px 0;
        font-size:15px; color:#d6dee8; }
.pred .c, .prow .c { color:#ffa04a; font-weight:800; }
.pred .mono, .prow .mono { color:#cdd6e0; }
div[class*="st-key-prow_"] { border:1px solid var(--line); background:var(--panel2); border-radius:10px; padding:4px 14px; margin: 6px 0; }
div[class*="st-key-prow_"].sel, div[class*="st-key-prow_sel"] { border-color: var(--teal); }
.prow { font-size:15px; color:#d6dee8; padding-top:8px; }
.st-key-navlist_hist button { justify-content:flex-start !important; background:#0d141c !important; border:1px solid #1d2733 !important;
        color:#d6dee8 !important; border-radius:8px !important; min-height:42px; margin-bottom:-4px; }
.st-key-navlist_hist button > div, .st-key-navlist_hist button p { justify-content:flex-start !important; text-align:left !important; width:100%; font-size:13px; }
.st-key-navlist_hist button[kind="primary"], .st-key-navlist_hist button[data-testid="stBaseButton-primary"] { border-color:var(--teal) !important; background:#12212b !important; }
div[class*="st-key-prow_"] button, div[class*="st-key-open_"] button { background:#111b25 !important; border:1px solid #2a3a4a !important;
        color:#9fdfe3 !important; font-size:12.5px; min-height:34px; padding: 2px 12px; }
.frame-cap { background:var(--panel2); border:1px solid var(--line); border-top:none; border-radius:0 0 10px 10px; padding:8px 12px;
        color:#c3cdd9; font-size:12px; margin-top:-8px; margin-bottom:6px; }
.st-key-media_detail [data-testid="stImage"] img { border-radius:10px 10px 0 0; }

/* tables */
.tbl { width:100%; border-collapse:collapse; font-size:12.5px; }
.tbl th { text-align:left; color:var(--muted); font-size:10.5px; letter-spacing:.12em; font-weight:700; text-transform:uppercase;
        padding:12px 8px; border-bottom:1px solid var(--line); }
.tbl td { padding:12px 8px; border-bottom:1px solid #18212c; color:#cfd8e2; }
.thead { display:grid; color:var(--muted); font-size:10.5px; letter-spacing:.12em; font-weight:700; text-transform:uppercase;
        padding:10px 4px; border-bottom:1px solid var(--line); margin-bottom:2px; }
div[class*="st-key-ev_"] { border-bottom:1px solid #18212c; padding: 2px 0; }
div[class*="st-key-ev_"] p { font-size:12.5px; color:#cfd8e2; margin:0; padding-top:6px; }
.badge { display:inline-block; padding:4px 10px; border-radius:6px; font-size:11.5px; font-weight:600; }
.badge.fire { background:#3a1717; color:#ff8b7e; border:1px solid #5a2421; }
.badge.smoke { background:#3a2812; color:#f2b35c; border:1px solid #5a3f1c; }
.count { color:var(--muted); font-size:11.5px; text-align:right; padding-top:10px; }
.empty { text-align:center; padding:36px 0 30px; color:var(--muted); font-size:11.5px; }
.empty .ring { width:46px; height:46px; border-radius:12px; border:1px solid #2a3a4a; background:#121c26; display:inline-flex;
        align-items:center; justify-content:center; color:#9fdfe3; font-size:20px; margin-bottom:12px; }
.empty b { color:#fff; display:block; margin-bottom:6px; font-size:13.5px; }
.stat { border:1px solid var(--line); background:var(--panel); border-radius:14px; padding:16px 18px; }
.stat .v { font-size:28px; font-weight:800; color:#fff; } .stat .l { color:var(--muted); font-size:11px; letter-spacing:.08em; }
.legend { color:var(--muted); font-size:12px; } .legend i { display:inline-block; width:10px; height:10px; border-radius:2px; margin:0 6px 0 14px; }
[data-testid="stSelectbox"] label p, [data-testid="stSlider"] label p, [data-testid="stNumberInput"] label p { color:#c3cdd9; font-size:13.5px; }
</style>
"""

NAV = [("overview", "Overview", ":material/grid_view:"), ("analysis", "Image & Video Analysis", ":material/videocam:"),
       ("events", "Detection events", ":material/monitor_heart:"), ("alerts", "Alerts", ":material/notifications:"),
       ("analytics", "Analytics", ":material/insights:"), ("performance", "Model performance", ":material/tune:"),
       ("settings", "Settings", ":material/settings:")]
PAGE_TITLES = {"overview": "Overview", "analysis": "Image & Video Analysis", "events": "Detection events",
               "alerts": "Alert management", "analytics": "Analytics", "performance": "Model performance",
               "settings": "Settings"}


def short_name(name: str) -> str:
    """Display key used in the thesis interface: yolov8n, yolov8s, yolo11n, rtdetr-l ..."""
    return name.lower().replace("rt-detr", "rtdetr").replace(" ", "")


def badge(cls: str) -> str:
    return f'<span class="badge {cls}">● {cls.capitalize()}</span>'


def html_table(headers: list[str], body: list[list]) -> str:
    th = "".join(f"<th>{h}</th>" for h in headers)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
    return f'<table class="tbl"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def fmt_mb(n: int | None) -> str:
    return f"{(n or 0) / 1048576:.2f} MB"


def fmt_ts(iso: str | None) -> str:
    if not iso:
        return "-"
    try:
        return datetime.fromisoformat(iso).strftime("%d/%m/%Y, %H:%M:%S")
    except ValueError:
        return iso


def header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(f'<div class="eyebrow">{eyebrow}</div><h1 class="title">{title}</h1>'
                f'<div class="subtitle">{subtitle}</div>', unsafe_allow_html=True)


def banner(title: str, text: str, warn: bool = False, icon: str = "ⓘ") -> None:
    st.markdown(f'<div class="banner {"warn" if warn else ""}"><div class="ic">{icon}</div>'
                f'<div><b>{title}</b><span>{text}</span></div></div>', unsafe_allow_html=True)


def go(page: str, **state) -> None:
    st.session_state.page = page
    for k, v in state.items():
        st.session_state[k] = v
    st.session_state.nav_counter = st.session_state.get("nav_counter", 0) + 1
    st.rerun()


# ---------------------------------------------------------------- cached model registry
def get_registry(settings: dict, force: bool = False) -> list[ModelInfo]:
    files = discover_model_files(settings)
    sig = tuple((str(p.resolve()), p.stat().st_mtime, p.stat().st_size) for p in files)
    if force or st.session_state.get("registry_sig") != sig:
        infos = []
        if files:
            with st.spinner(f"Checking {len(files)} model checkpoint(s)..."):
                import dataclasses
                for p in files:
                    infos.append(dataclasses.replace(_inspect_cached(str(p.resolve()), p.stat().st_mtime)))
        # unique keys
        seen: dict[str, int] = {}
        for i in infos:
            if i.key in seen:
                seen[i.key] += 1
                i.key = f"{i.key}_{seen[i.key]}"
            else:
                seen[i.key] = 1
        names = [i.name for i in infos]
        for i in infos:
            if names.count(i.name) > 1:
                i.name = f"{i.name} ({i.path.parent.name}/{i.path.stem})"
        st.session_state.registry = infos
        st.session_state.registry_sig = sig
    return st.session_state.registry


def _inspect_cached(path: str, mtime: float) -> ModelInfo:
    return _inspect_cached_impl(path, mtime)


def _make_cached():
    if st is None:
        return lambda path, mtime: inspect_model(Path(path))

    @st.cache_resource(show_spinner=False)
    def _impl(path: str, mtime: float) -> ModelInfo:
        return inspect_model(Path(path))
    return _impl


def _make_model_loader():
    if st is None:
        return lambda path, mtime: load_ultralytics(Path(path))[0]

    @st.cache_resource(show_spinner=False, max_entries=4)
    def _load(path: str, mtime: float):
        return load_ultralytics(Path(path))[0]
    return _load


_inspect_cached_impl = _make_cached()
load_model_cached = _make_model_loader()


def get_model(info: ModelInfo):
    return load_model_cached(str(info.path.resolve()), info.path.stat().st_mtime)


# ---------------------------------------------------------------- sidebar + top bar
def sidebar(settings: dict, registry: list[ModelInfo]) -> None:
    sb = st.sidebar
    sb.markdown('<div class="brand"><div class="logo">🔥</div><div><b>Sentinel</b><span>RESEARCH PLATFORM</span>'
                '</div></div><div class="nav-title">ANALYSIS WORKSPACE</div>', unsafe_allow_html=True)
    alerts_n = (one("SELECT COUNT(*) n FROM alerts WHERE status='active'") or {"n": 0})["n"]
    with sb.container(key="navlist"):
        for key, label, icon in NAV:
            text = label + (f"  ({alerts_n})" if key == "alerts" and alerts_n else "")
            if st.button(text, key=f"nav_{key}", icon=icon,
                         type="primary" if st.session_state.page == key else "secondary", width="stretch"):
                go(key)
    ready = sum(1 for m in registry if m.approved)
    ok = ready > 0
    sb.markdown(f'<div class="sys"><b><span class="dot {"" if ok else "off"}"></span>System status</b>'
                f'<span>{"Backend reachable" if ok else "No approved model"} · {ready}/{len(registry)} models</span></div>'
                f'<div class="foot"><b>FIRE &amp; SMOKE DETECTION</b><br>{APP_VERSION}</div>', unsafe_allow_html=True)


def topbar(registry: list[ModelInfo]) -> None:
    ok = any(m.approved for m in registry)
    st.markdown(f'<div class="topbar"><div class="crumb">Workspace &nbsp; / &nbsp;<b>{PAGE_TITLES[st.session_state.page]}'
                f'</b></div><div class="topright"><span>{datetime.now().strftime("%d %b %Y, %H:%M")}</span>'
                f'<span class="pill {"" if ok else "off"}">● {"API connected" if ok else "No model loaded"}</span>'
                f'<span class="bell">🔔</span><span class="who"><span class="avatar">R</span>Researcher &nbsp;⌄</span>'
                f'</div></div>', unsafe_allow_html=True)


def page_overview(settings: dict, registry: list[ModelInfo]) -> None:
    header("Research workspace", "Overview", "Uploaded media, saved model predictions and checkpoint status at a glance.")
    stats = one("SELECT (SELECT COUNT(*) FROM media) media, (SELECT COUNT(*) FROM analyses WHERE status='completed') a,"
                " (SELECT COUNT(*) FROM detections WHERE class_name='fire') f,"
                " (SELECT COUNT(*) FROM detections WHERE class_name='smoke') s, (SELECT COUNT(*) FROM alerts) al")
    c = st.columns(5)
    for col, (v, l) in zip(c, [(stats["media"], "UPLOADED MEDIA"), (stats["a"], "COMPLETED ANALYSES"),
                               (stats["f"], "FIRE PREDICTIONS"), (stats["s"], "SMOKE PREDICTIONS"),
                               (f"{sum(m.approved for m in registry)}/{len(registry)}", "APPROVED MODELS")]):
        col.markdown(f'<div class="stat"><div class="v">{v}</div><div class="l">{l}</div></div>', unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([3, 2])
    with left.container(border=True):
        st.markdown('<div class="card-title">Recent analyses</div>', unsafe_allow_html=True)
        recent = rows("SELECT a.id, m.original_name, a.model_name, a.status, a.detection_count, a.model_ms_mean, "
                      "a.created_at FROM analyses a JOIN media m ON m.id=a.media_id ORDER BY a.id DESC LIMIT 12")
        if not recent:
            st.markdown('<div class="empty"><b>No analyses yet</b>Upload a photo or MP4 in Image &amp; Video Analysis.'
                        '</div>', unsafe_allow_html=True)
        else:
            import pandas as pd
            df = pd.DataFrame([{"Analysis": f"#{r['id']}", "File": r["original_name"], "Model": r["model_name"],
                                "Status": r["status"], "Detections": r["detection_count"],
                                "Mean model call (ms)": round(r["model_ms_mean"] or 0, 1),
                                "Created": fmt_ts(r["created_at"])} for r in recent])
            st.dataframe(df, hide_index=True, width="stretch")
        if st.button("Open Image & Video Analysis →", type="primary"):
            go("analysis")
    with right.container(border=True):
        st.markdown('<div class="card-title">Model checkpoints</div>', unsafe_allow_html=True)
        if not registry:
            st.markdown('<div class="empty"><b>No .pt files found</b>Add them in Settings.</div>', unsafe_allow_html=True)
        for m in registry:
            st.markdown(f'<div class="media-row"><b>{m.name}</b><span class="k">{m.path.name}</span>'
                        f'<span class="s">{"ready" if m.approved else "not approved"}</span></div>',
                        unsafe_allow_html=True)


def page_analysis(settings: dict, registry: list[ModelInfo]) -> None:
    header("Uploaded media workspace", "Image &amp; Video Analysis",
           "Upload images or prerecorded MP4 files, choose an approved model, and inspect persisted analysis results.")
    banner("Only actual model outputs appear here.",
           "Unavailable models remain disabled; no detections or progress are simulated.", icon="🎞")
    approved = [m for m in registry if m.approved]
    if not approved:
        banner("No approved model", "Put your .pt files in the models or weights folder, or add their folder in Settings.",
               warn=True, icon="⚠")

    # ---------------- upload + media history
    up_col, hist_col = st.columns(2, gap="medium")
    with up_col.container(border=True, key="upload_card"):
        st.markdown('<div class="card-title">Upload media</div>', unsafe_allow_html=True)
        f = st.file_uploader("Upload media", type=["jpg", "jpeg", "png", "mp4"], label_visibility="collapsed",
                             key=f"uploader_{st.session_state.get('up_n', 0)}")
        if f is not None:
            is_img = Path(f.name).suffix.lower() in IMAGE_EXT
            chip = (f'<div class="chip"><img src="{FILE_ICON_IMG if is_img else FILE_ICON_VID}" alt="">'
                    f'{html_escape(f.name)} · {f.size / 1048576:.2f} MB</div>')
            try:  # Streamlit >= 1.48: chip and Remove button side by side, like the thesis figure
                row = st.container(horizontal=True, vertical_alignment="center", gap="medium")
                row.markdown(chip, unsafe_allow_html=True, width="content")
                remove = row.button("Remove", key="remove_file", width="content")
            except TypeError:  # older Streamlit
                c1, c2 = st.columns([5, 1.3], vertical_alignment="center")
                c1.markdown(chip, unsafe_allow_html=True)
                remove = c2.button("Remove", key="remove_file")
            if remove:
                st.session_state.up_n = st.session_state.get("up_n", 0) + 1
                st.rerun()
            if is_img:
                st.image(f, width="stretch")
            else:
                st.video(f)
            if st.button("Upload media", key="upload_btn", width="stretch"):
                bar = st.progress(0.0, "Uploading")
                done = False
                try:
                    mid = store_upload(f.name, f.getvalue(), settings, progress=lambda p, t: bar.progress(p, t))
                    m = one("SELECT * FROM media WHERE id=?", (mid,))
                    if m["status"] == "failed":
                        st.error(m["error"])
                    else:
                        st.session_state.media_id = mid
                        st.session_state.analysis_id = None
                        st.session_state.show_compare = False
                        st.session_state.up_n = st.session_state.get("up_n", 0) + 1
                        st.toast(f"Uploaded {m['original_name']}")
                        done = True
                except UploadError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")
                if done:
                    st.rerun()
    media = rows("SELECT * FROM media ORDER BY id DESC")
    with hist_col.container(border=True, key="history_card"):
        h1, h2, h3 = st.columns([3, 1.1, 1.1], vertical_alignment="center")
        h1.markdown('<div class="card-title">Media history</div>', unsafe_allow_html=True)
        if h2.button("Refresh", icon=":material/refresh:", key="refresh_media", width="stretch"):
            st.rerun()
        if h3.button("Clear", icon=":material/delete:", key="clear_media", width="stretch", disabled=not media):
            st.session_state.confirm_clear = True
        if st.session_state.get("confirm_clear") and media:
            st.warning(f"Delete all {len(media)} uploaded file(s) together with their analyses, detections, "
                       "alerts and output images/videos? This cannot be undone.")
            y, n, _ = st.columns([1.3, 1, 2])
            if y.button("Yes, clear history", type="primary", key="confirm_clear_yes", width="stretch"):
                for m in media:
                    delete_media(m["id"])
                st.session_state.media_id = st.session_state.analysis_id = None
                st.session_state.show_compare = False
                st.session_state.confirm_clear = False
                st.toast("Media history cleared")
                st.rerun()
            if n.button("Cancel", key="confirm_clear_no", width="stretch"):
                st.session_state.confirm_clear = False
                st.rerun()
        if not media:
            st.markdown('<div class="empty"><b>No media uploaded</b>Your uploads will be listed here.</div>',
                        unsafe_allow_html=True)
        html = "".join(
            f'<div class="media-row {"active" if m["id"] == st.session_state.get("media_id") else ""}">'
            f'<b>{m["original_name"]}</b><span class="k">{m["kind"].upper()} · {fmt_mb(m["size_bytes"])}</span>'
            f'<span class="s">{"uploaded" if m["status"] == "ready" else "failed"}</span></div>' for m in media[:60])
        st.markdown(f'<div style="max-height:420px;overflow-y:auto">{html}</div>', unsafe_allow_html=True)

    # ---------------- run model analysis
    with st.container(border=True, key="run_card"):
        st.markdown('<div class="card-title" style="font-size:19px">Run model analysis</div>', unsafe_allow_html=True)
        ready_media = [m for m in media if m["status"] == "ready"]
        ids = [m["id"] for m in ready_media]
        cur = st.session_state.get("media_id")
        c1, c2, c3 = st.columns([5, 5, 2], vertical_alignment="bottom")
        sel_media = c1.selectbox("Uploaded media", ids, index=ids.index(cur) if cur in ids else None,
                                 format_func=lambda i: next(m["original_name"] + f"  (#{m['id']})" for m in ready_media
                                                            if m["id"] == i), placeholder="Select uploaded media")
        if sel_media != cur:
            st.session_state.media_id = sel_media
            st.session_state.analysis_id = None
            st.session_state.show_compare = False
        opts = [m.key for m in registry]
        default_model = st.session_state.get("model_key") if st.session_state.get("model_key") in opts else (
            approved[0].key if approved else None)
        model_sel = c2.selectbox("Approved model", opts, index=opts.index(default_model) if default_model else None,
                                 format_func=lambda k: next(f"{m.name} — {'ready' if m.approved else 'unavailable'}"
                                                            for m in registry if m.key == k),
                                 placeholder="No model found")
        st.session_state.model_key = model_sel
        info = next((m for m in registry if m.key == model_sel), None)
        sel = next((m for m in ready_media if m["id"] == sel_media), None)
        start = c3.button("Start analysis", key="start_btn", width="stretch", disabled=not (sel and info and info.approved))
        if info:
            measured = {r["model"] for r in eval_results_table()[0]}
            note = ("measured on the source test sets (see Model performance)" if short_name(info.name) in measured
                    or info.key in measured else "not evaluated on this project's test split")
            text = (f"Ready for local demo inference: external {info.name} Fire/Smoke checkpoint; {note}"
                    if info.approved else info.status)
            st.markdown(f'<div class="status-line"><b>{"READY" if info.approved else "UNAVAILABLE"}</b> · {text}</div>',
                        unsafe_allow_html=True)
        with st.expander("Analysis options · confidence threshold, video stride, compare models"):
            o1, o2, o3 = st.columns([4, 3, 5])
            conf = o1.slider("Confidence threshold", 0.05, 0.95, float(settings["conf"]), 0.05)
            stride = o2.number_input("Video stride (every Nth frame)", 1, 1000, int(settings["stride"]),
                                     disabled=not (sel and sel["kind"] == "video"))
            compare_all = o3.checkbox(f"Run all {len(approved)} approved models on this file",
                                      disabled=len(approved) < 2)
        if start and sel:
            targets = approved if compare_all else [info]
            bar = st.progress(0.0, "Starting")
            last = None
            for n, mi in enumerate(targets, 1):
                bar.progress(0.0, f"Loading {mi.name} ({n}/{len(targets)})")
                try:
                    model = get_model(mi)
                except Exception as exc:
                    st.error(f"{mi.name}: could not load ({exc})")
                    continue
                last = run_analysis(sel["id"], mi, model, settings, conf, int(stride),
                                    progress=lambda p, t: bar.progress(p, t))
                a = one("SELECT status, error FROM analyses WHERE id=?", (last,))
                if a["status"] == "failed":
                    st.error(f"{mi.name}: {a['error']}")
            bar.progress(1.0, "Done")
            if last:
                st.session_state.analysis_id = last
                st.session_state.show_compare = compare_all
                st.rerun()

    # ---------------- media detail, history and results
    if not st.session_state.get("media_id"):
        return
    media_row = one("SELECT * FROM media WHERE id=?", (st.session_state.media_id,))
    if not media_row:
        return
    if media_row["kind"] == "video":
        show_video_metadata(media_row)
    hist = rows("SELECT * FROM analyses WHERE media_id=? ORDER BY id DESC", (media_row["id"],))
    if hist and not st.session_state.get("analysis_id"):
        st.session_state.analysis_id = hist[0]["id"]
    lcol, rcol = st.columns([2, 3], gap="medium")
    with lcol.container(border=True, key="history_list"):
        st.markdown('<div class="card-title">Analysis history</div>', unsafe_allow_html=True)
        if not hist:
            st.markdown('<div class="empty"><div class="ring">⟳</div><b>No analysis for this file yet</b>'
                        'Choose a model and press Start analysis.</div>', unsafe_allow_html=True)
        with st.container(key="navlist_hist"):
            for a in hist:
                label = (f"Analysis #{a['id']} · {short_name(a['model_name'])} · {a['status']} · "
                         f"{a['detection_count']} detections")
                active = a["id"] == st.session_state.get("analysis_id") and not st.session_state.get("show_compare")
                if st.button(label, key=f"hist_{a['id']}", type="primary" if active else "secondary", width="stretch"):
                    st.session_state.analysis_id = a["id"]
                    st.session_state.show_compare = False
                    st.rerun()
        if len({a["model_key"] for a in hist if a["status"] == "completed"}) > 1:
            if st.button("Compare models on this file", icon=":material/compare:", width="stretch"):
                st.session_state.show_compare = True
                st.rerun()
    with rcol.container(border=True, key="results_card"):
        st.markdown('<div class="card-title">Selected analysis results</div>', unsafe_allow_html=True)
        if st.session_state.get("show_compare"):
            show_comparison(media_row, hist)
        elif st.session_state.get("analysis_id"):
            show_analysis(st.session_state.analysis_id)
        else:
            st.markdown('<div class="empty"><div class="ring">▣</div><b>No result selected</b>'
                        'Run an analysis to see the model output.</div>', unsafe_allow_html=True)


def show_video_metadata(m: dict) -> None:
    frames = rows("SELECT * FROM media_frames WHERE media_id=? ORDER BY frame_index", (m["id"],))
    with st.container(border=True, key="media_detail"):
        c1, c2 = st.columns([8, 1])
        c1.markdown(f'<div class="eyebrow">Media detail · #{m["id"]}</div>'
                    f'<div class="card-title" style="font-size:20px;font-weight:700;margin-top:8px">{m["original_name"]}</div>'
                    f'<div style="color:#8a97a8;font-size:13.5px;margin-top:6px">Metadata: {m["width"]} × {m["height"]} · '
                    f'{(m["duration_s"] or 0):.2f} s · {m["fps"]} FPS · {m["decoded_frames"] or m["frame_count"]} source '
                    f'frames · metadata frames every {load_settings()["preview_interval"]}</div>'
                    f'<div style="color:#e6edf3;font-size:15px;margin:6px 0 8px">Extracted metadata frames</div>',
                    unsafe_allow_html=True)
        if c2.button("Delete", icon=":material/delete:", key=f"del_media_{m['id']}"):
            st.session_state.confirm_delete = m["id"]
        if st.session_state.get("confirm_delete") == m["id"]:
            st.warning(f"Delete {m['original_name']} and all its analyses?")
            d1, d2, _ = st.columns([1, 1, 6])
            if d1.button("Yes, delete", key="del_yes"):
                delete_media(m["id"])
                st.session_state.media_id = st.session_state.analysis_id = st.session_state.confirm_delete = None
                st.rerun()
            if d2.button("Cancel", key="del_no"):
                st.session_state.confirm_delete = None
                st.rerun()
        shown = frames[:8]
        for i in range(0, len(shown), 4):
            cols = st.columns(4)
            for col, fr in zip(cols, shown[i:i + 4]):
                col.image(str(FRAMES / fr["stored_name"]), width="stretch")
                col.markdown(f'<div class="frame-cap">Frame {fr["frame_index"]} · {fr["timestamp_s"]:.3f} s</div>',
                             unsafe_allow_html=True)


def verdict_html(fire: int, smoke: int, conf: float) -> str:
    if fire or smoke:
        txt = "🔥 Fire and smoke detected" if fire and smoke else "🔥 Fire detected" if fire else "💨 Smoke detected"
        cls = "fire" if fire else "smoke"
    else:
        txt, cls = "✓ No fire or smoke detected", "none"
    return (f'<div class="verdict {cls}">{txt} &nbsp;·&nbsp; <span style="font-weight:500">{fire} fire · {smoke} smoke '
            f'boxes at confidence ≥ {conf:.2f}</span></div>')


def _set_state(key: str, value) -> None:
    st.session_state[key] = value


def show_analysis(aid: int) -> None:
    import functools
    a = one("SELECT a.*, m.kind, m.stored_name, m.original_name FROM analyses a JOIN media m ON m.id=a.media_id "
            "WHERE a.id=?", (aid,))
    if not a:
        return
    st.markdown(f'<div class="res-title">Analysis #{a["id"]} · {short_name(a["model_name"])} · <b>{a["status"]}</b></div>'
                f'<div class="res-sub">{a["detection_count"]} actual model detections. · {a["model_ms_total"]:.1f} ms '
                f'total inference · {a["device"]} · stride {a["stride"]}</div>', unsafe_allow_html=True)
    if a["status"] == "failed":
        st.error(a["error"])
        return
    dets = analysis_dets(aid)
    out = OUTPUTS / (a["output_name"] or "")

    def coords(d):
        return f'[{int(d["x1"])}, {int(d["y1"])}, {int(d["x2"])}, {int(d["y2"])}]'

    if a["kind"] == "image":
        if out.is_file():
            st.image(str(out), width="stretch")
        if not dets:
            st.markdown('<div class="pred">No fire or smoke prediction at confidence ≥ '
                        f'{a["conf_threshold"]:.2f}.</div>', unsafe_allow_html=True)
        st.markdown("".join(f'<div class="pred"><span class="c">{d["class_name"].upper()}</span> · '
                            f'{d["confidence"] * 100:.1f}% · <span class="mono">{coords(d)}</span></div>' for d in dets),
                    unsafe_allow_html=True)
        with st.expander("Original photograph · model version · download"):
            st.image(str(ORIGINALS / a["stored_name"]), width="stretch")
            st.caption(f"Model version {a['model_version']} · file {a['model_file']} · conf ≥ {a['conf_threshold']} · "
                       f"NMS IoU {a['iou_threshold']}")
            if out.is_file():
                st.download_button("Download annotated image", out.read_bytes(),
                                   file_name=f"{short_name(a['model_name'])}_{a['original_name']}", mime="image/jpeg")
        return

    # ---------------- video: frame view + rows with "View frame"
    frames_with = sorted({d["frame_index"] for d in dets})
    fkey = f"view_frame_{aid}"
    if frames_with and st.session_state.get(fkey) not in frames_with:
        st.session_state[fkey] = frames_with[0]
    fsel = st.session_state.get(fkey)
    if fsel is not None:
        fd = [d for d in dets if d["frame_index"] == fsel]
        img = read_frame_at(ORIGINALS / a["stored_name"], fsel)
        if img is not None:
            st.image(to_rgb(draw(img, as_dets(fd))), width="stretch")
            st.markdown(f'<div class="frame-cap">Frame {fsel} · {fd[0]["timestamp_s"]:.3f} s · {len(fd)} prediction rows '
                        f'· redrawn from the saved predictions on the original frame</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="pred">No examined frame contained a prediction.</div>', unsafe_allow_html=True)
    if frames_with:
        n1, n2, n3 = st.columns([1, 1, 3])
        pos = frames_with.index(fsel)
        n1.button("◀ Previous", key=f"prev_{aid}", disabled=pos == 0,
                  on_click=functools.partial(_set_state, fkey, frames_with[max(0, pos - 1)]))
        n2.button("Next ▶", key=f"next_{aid}", disabled=pos == len(frames_with) - 1,
                  on_click=functools.partial(_set_state, fkey, frames_with[min(len(frames_with) - 1, pos + 1)]))
        n3.markdown(f'<div style="color:#8a97a8;font-size:12px;padding-top:10px">{len(frames_with)} examined frames with '
                    f'predictions</div>', unsafe_allow_html=True)
    # rows: current frame first, then the others, paginated
    ordered = [d for d in dets if d["frame_index"] == fsel] + [d for d in dets if d["frame_index"] != fsel]
    per = 15
    pkey = f"rows_page_{aid}"
    pages = max(1, math.ceil(len(ordered) / per))
    page = min(st.session_state.get(pkey, 0), pages - 1)
    for d in ordered[page * per:(page + 1) * per]:
        sel = "sel" if d["frame_index"] == fsel else ""
        with st.container(key=f"prow_{sel}{d['id']}"):
            c1, c2, c3 = st.columns([5.2, 1.6, 2.6], vertical_alignment="center")
            c1.markdown(f'<div class="prow"><span class="c">{d["class_name"].upper()}</span> · {d["confidence"] * 100:.1f}% · '
                        f'frame {d["frame_index"]} · {d["timestamp_s"]:.3f} s</div>', unsafe_allow_html=True)
            c2.button("View frame", key=f"vf_{d['id']}", on_click=functools.partial(_set_state, fkey, d["frame_index"]))
            c3.markdown(f'<div class="prow"><span class="mono">· {coords(d)}</span></div>', unsafe_allow_html=True)
    if pages > 1:
        p1, p2, p3 = st.columns([1, 1, 3])
        p1.button("◀ Rows", key=f"rp_{aid}", disabled=page == 0, on_click=functools.partial(_set_state, pkey, page - 1))
        p2.button("Rows ▶", key=f"rn_{aid}", disabled=page >= pages - 1,
                  on_click=functools.partial(_set_state, pkey, page + 1))
        p3.markdown(f'<div style="color:#8a97a8;font-size:12px;padding-top:10px">Rows page {page + 1} of {pages} · '
                    f'{len(dets)} prediction rows</div>', unsafe_allow_html=True)
    with st.expander("Annotated video output"):
        if out.is_file():
            if a["browser_playable"]:
                st.video(str(out))
            else:
                st.info("This MP4 uses the mp4v codec, which browsers cannot play. Install imageio-ffmpeg and re-run "
                        "the analysis for an H.264 file. The frame view above works either way.")
            st.download_button("Download annotated video", out.read_bytes(),
                               file_name=f"{short_name(a['model_name'])}_{a['original_name']}", mime="video/mp4")
    tr = rows("SELECT * FROM tracks WHERE analysis_id=? ORDER BY first_frame", (aid,))
    if tr:
        with st.expander(f"Temporal confirmations · {sum(t['confirmed'] for t in tr)} confirmed tracks "
                         f"(3 hits within 5 examined frames)"):
            st.markdown(html_table(["Track", "Class", "First seen", "Confirmed", "Last seen", "Hits", "Max conf"],
                                   [[t["track_id"], badge(t["class_name"]), f"frame {t['first_frame']} · {t['first_ts']:.3f} s",
                                     f"frame {t['confirm_frame']} · {t['confirm_ts']:.3f} s" if t["confirmed"] else "no",
                                     f"frame {t['last_frame']} · {t['last_ts']:.3f} s", t["hits"],
                                     f"{t['max_conf'] * 100:.1f}%"] for t in tr]), unsafe_allow_html=True)


def show_comparison(media_row: dict, hist: list[dict]) -> None:
    latest: dict[str, dict] = {}
    for a in hist:
        if a["status"] == "completed" and a["model_key"] not in latest:
            latest[a["model_key"]] = a
    st.markdown(f'<div class="status-line">Same file, {len(latest)} checkpoints · <b>{media_row["original_name"]}</b>'
                f'</div>', unsafe_allow_html=True)
    import pandas as pd
    summary = []
    for a in latest.values():
        d = analysis_dets(a["id"])
        f = [x["confidence"] for x in d if x["class_name"] == "fire"]
        s = [x["confidence"] for x in d if x["class_name"] == "smoke"]
        summary.append({"Model": short_name(a["model_name"]), "Analysis": f"#{a['id']}", "Fire boxes": len(f), "Smoke boxes": len(s),
                        "Highest fire": f"{max(f) * 100:.1f}%" if f else "-",
                        "Highest smoke": f"{max(s) * 100:.1f}%" if s else "-",
                        "Mean model call (ms)": round(a["model_ms_mean"] or 0, 1)})
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
    items = list(latest.values())
    for i in range(0, len(items), 2):
        cols = st.columns(2)
        for col, a in zip(cols, items[i:i + 2]):
            d = analysis_dets(a["id"])
            with col:
                st.markdown(f"**{short_name(a['model_name'])}: {len(d)} predictions**")
                if media_row["kind"] == "image":
                    st.image(str(OUTPUTS / a["output_name"]), width="stretch")
                else:
                    fr = max({x["frame_index"] for x in d}, key=lambda f: sum(x["frame_index"] == f for x in d)) if d else None
                    if fr is not None:
                        img = read_frame_at(ORIGINALS / media_row["stored_name"], fr)
                        if img is not None:
                            st.image(to_rgb(draw(img, as_dets([x for x in d if x["frame_index"] == fr]))),
                                     caption=f"frame {fr}", width="stretch")
    st.caption("Checkpoints from different publishers: differences describe these files, not architectures alone.")
    if st.button("Back to single analysis"):
        st.session_state.show_compare = False
        st.rerun()


def page_events(settings: dict, registry: list[ModelInfo]) -> None:
    import functools
    header("Uploaded media", "Detection history", "Actual frame detections saved by image and prerecorded-video analyses.")
    banner("Frame detections are model predictions",
           "They are separate from temporal confirmations and do not prove a real fire or smoke incident.", icon="🔍")
    with st.container(border=True, key="events_card"):
        c1, c2, c3 = st.columns([6, 2, 1], vertical_alignment="center")
        q = c1.text_input("Search", placeholder="🔍  Search file, model or analysis", label_visibility="collapsed")
        cls = c2.selectbox("Class", ["Fire and smoke", "Fire", "Smoke"], label_visibility="collapsed")
        sql = ("SELECT d.*, m.original_name, a.model_name FROM detections d JOIN media m ON m.id=d.media_id "
               "JOIN analyses a ON a.id=d.analysis_id WHERE a.status='completed'")
        params: list = []
        if cls != "Fire and smoke":
            sql += " AND d.class_name=?"
            params.append(cls.lower())
        if q.strip():
            sql += (" AND (m.original_name LIKE ? OR a.model_name LIKE ? OR d.model_key LIKE ? "
                    "OR CAST(d.analysis_id AS TEXT) LIKE ?)")
            params += [f"%{q.strip().lstrip('#')}%"] * 4
        data = rows(sql + " ORDER BY d.id DESC LIMIT 5000", params)
        c3.markdown(f'<div class="count">{len(data)} detections</div>', unsafe_allow_html=True)
        if not data:
            st.markdown('<div class="empty"><div class="ring">〽</div><b>No detections saved</b>'
                        'Run an analysis in Image &amp; Video Analysis.</div>', unsafe_allow_html=True)
            return
        widths = [1.2, 2.2, 1.4, 1.2, 1.9, 2.0, 1.8]
        grid = " ".join(f"{w}fr" for w in widths)
        st.markdown(f'<div class="thead" style="grid-template-columns:{grid}"><span>Detection</span><span>File</span>'
                    f'<span>Model</span><span>Confidence</span><span>Video position</span><span>Saved</span>'
                    f'<span>Result</span></div>', unsafe_allow_html=True)
        per = 25
        pages = max(1, math.ceil(len(data) / per))
        page = min(st.session_state.get("events_page", 0), pages - 1)
        for d in data[page * per:(page + 1) * per]:
            with st.container(key=f"ev_{d['id']}"):
                cols = st.columns(widths, vertical_alignment="center")
                cols[0].markdown(badge(d["class_name"]), unsafe_allow_html=True)
                cols[1].markdown(d["original_name"])
                cols[2].markdown(short_name(d["model_name"]))
                cols[3].markdown(f"{d['confidence'] * 100:.1f}%")
                cols[4].markdown("Image" if d["frame_index"] is None else
                                 f"frame {d['frame_index']} · {d['timestamp_s']:.3f} s")
                cols[5].markdown(fmt_ts(d["created_at"]))
                with cols[6].container(key=f"open_{d['id']}"):
                    if st.button(f"Open analysis #{d['analysis_id']}", key=f"openbtn_{d['id']}"):
                        go("analysis", media_id=d["media_id"], analysis_id=d["analysis_id"], show_compare=False)
        if pages > 1:
            p1, p2, p3 = st.columns([1, 1, 6])
            p1.button("◀ Previous", key="ev_prev", disabled=page == 0,
                      on_click=functools.partial(_set_state, "events_page", page - 1))
            p2.button("Next ▶", key="ev_next", disabled=page >= pages - 1,
                      on_click=functools.partial(_set_state, "events_page", page + 1))
            p3.markdown(f'<div class="count" style="text-align:left">Page {page + 1} of {pages}</div>',
                        unsafe_allow_html=True)


def page_alerts(settings: dict, registry: list[ModelInfo]) -> None:
    header("Review workspace", "Alerts", "Persisted alert records and recent uploaded-media predictions are shown separately.")
    if settings.get("alerts_from_tracks"):
        banner("Alerts are created from confirmed video tracks",
               "A track is confirmed after 3 detections within 5 examined frames. A single prediction never creates an "
               "alert.", icon="🔔")
    else:
        banner("Uploaded-media detections do not automatically create alarms",
               "The analysis worker saves predictions and temporal confirmations. Alert creation from confirmed video "
               "tracks is off (Settings).", icon="🔔")
    al = rows("SELECT * FROM alerts ORDER BY id DESC")
    with st.container(border=True, key="alerts_card"):
        st.markdown('<div class="eyebrow">Database alerts</div><div class="card-title">Recorded alerts</div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns([4, 1], vertical_alignment="center")
        try:
            flt = c1.segmented_control("Filter", ["All", "Active", "Acknowledged"], default="All",
                                       label_visibility="collapsed") or "All"
        except Exception:
            flt = c1.radio("Filter", ["All", "Active", "Acknowledged"], horizontal=True, label_visibility="collapsed")
        shown = [a for a in al if flt == "All" or a["status"] == flt.lower()]
        c2.markdown(f'<div class="count">{len(shown)} records</div>', unsafe_allow_html=True)
        st.markdown('<hr style="border-color:#1d2733;margin:4px 0">', unsafe_allow_html=True)
        if not shown:
            st.markdown('<div class="empty"><div class="ring">((•))</div><b>No alerts recorded</b>'
                        'No alarm is inferred from an uploaded-media prediction.</div>', unsafe_allow_html=True)
        for a in shown:
            d1, d2 = st.columns([6, 1], vertical_alignment="center")
            d1.markdown(f'<div class="pred">{badge(a["class_name"])} &nbsp; {a["message"]} · {fmt_ts(a["created_at"])} · '
                        f'<i>{a["status"]}</i></div>', unsafe_allow_html=True)
            if a["status"] == "active" and d2.button("Acknowledge", key=f"ack_{a['id']}"):
                with db() as con:
                    con.execute("UPDATE alerts SET status='acknowledged' WHERE id=?", (a["id"],))
                st.rerun()
    with st.container(border=True, key="recent_card"):
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
        c1.markdown('<div class="eyebrow">Model predictions</div><div class="card-title">Recent detections to review'
                    '</div>', unsafe_allow_html=True)
        if c2.button("Detection history", key="to_events", type="tertiary"):
            go("events")
        recent = rows("SELECT d.class_name, m.original_name, a.model_name, d.confidence, d.analysis_id FROM detections d "
                      "JOIN media m ON m.id=d.media_id JOIN analyses a ON a.id=d.analysis_id ORDER BY d.id DESC LIMIT 25")
        if recent:
            st.markdown(html_table(["Class", "File", "Model", "Confidence", "Analysis"],
                                   [[badge(r["class_name"]), r["original_name"], short_name(r["model_name"]),
                                     f"{r['confidence'] * 100:.1f}%", f"#{r['analysis_id']}"] for r in recent]),
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="empty"><b>No predictions yet</b></div>', unsafe_allow_html=True)


def page_analytics(settings: dict, registry: list[ModelInfo]) -> None:
    import altair as alt
    import pandas as pd
    header("Saved predictions", "Analytics", "Counts and timings of the predictions stored by this installation.")
    d = rows("SELECT d.class_name, d.confidence, d.created_at, a.model_name FROM detections d "
             "JOIN analyses a ON a.id=d.analysis_id")
    an = rows("SELECT model_name, model_ms_mean, device FROM analyses WHERE status='completed' AND model_ms_mean IS NOT NULL")
    if not d and not an:
        st.markdown('<div class="empty"><b>No data yet</b>Run some analyses first.</div>', unsafe_allow_html=True)
        return
    colour = alt.Scale(domain=["fire", "smoke"], range=["#ff6b57", "#4fc3c7"])
    df = pd.DataFrame(d)
    c1, c2 = st.columns(2)
    if not df.empty:
        df["day"] = pd.to_datetime(df["created_at"]).dt.date.astype(str)
        with c1.container(border=True):
            st.markdown('<div class="card-title">Predictions by model and class</div>', unsafe_allow_html=True)
            st.altair_chart(alt.Chart(df).mark_bar().encode(
                x=alt.X("model_name:N", title=None), y=alt.Y("count():Q", title="Predictions"),
                color=alt.Color("class_name:N", scale=colour, title="Class"), xOffset="class_name:N"),
                width="stretch")
        with c2.container(border=True):
            st.markdown('<div class="card-title">Confidence distribution</div>', unsafe_allow_html=True)
            st.altair_chart(alt.Chart(df).mark_bar(opacity=0.85).encode(
                x=alt.X("confidence:Q", bin=alt.Bin(step=0.05), title="Confidence"), y=alt.Y("count():Q", title=None),
                color=alt.Color("class_name:N", scale=colour, title="Class")), width="stretch")
        with c1.container(border=True):
            st.markdown('<div class="card-title">Predictions per day</div>', unsafe_allow_html=True)
            st.altair_chart(alt.Chart(df).mark_line(point=True).encode(
                x=alt.X("day:N", title=None), y=alt.Y("count():Q", title=None),
                color=alt.Color("class_name:N", scale=colour, title="Class")), width="stretch")
    if an:
        with c2.container(border=True):
            st.markdown('<div class="card-title">Mean model-call time per image (this computer)</div>',
                        unsafe_allow_html=True)
            st.altair_chart(alt.Chart(pd.DataFrame(an)).mark_bar(color="#4fc3c7").encode(
                x=alt.X("model_name:N", title=None), y=alt.Y("mean(model_ms_mean):Q", title="ms"),
                tooltip=["model_name", "mean(model_ms_mean)"]), width="stretch")


def eval_results_table() -> tuple[list[dict], str]:
    """Measured results saved by the evaluation tab, or the thesis Table 9 values."""
    path = EVAL_DIR / "results.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8")), "your evaluation runs (storage/evaluation)"
    keys = ["source", "model", "images", "micro_f1", "macro_f1", "map50", "map50_95", "precision", "recall"]
    return [dict(zip(keys, r)) for r in THESIS_TABLE9], "values reported in the thesis (Table 9)"


def page_performance(settings: dict, registry: list[ModelInfo]) -> None:
    import altair as alt
    import pandas as pd
    header("Measured evaluation", "Model performance",
           "Saved source-test measurements for external checkpoints, separate from uploaded-media demo predictions.")
    res, source = eval_results_table()
    measured = sorted({r["model"] for r in res})
    words = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}
    others = [m.name for m in registry if m.approved and short_name(m.name) not in measured and m.key not in measured]
    banner(f"{words.get(len(measured), len(measured))} checkpoints have measured source-test results",
           (f"{' and '.join(others) if len(others) <= 2 else ', '.join(others)} "
            f"{'is' if len(others) == 1 else 'are'} available for inference but "
            f"{'has' if len(others) == 1 else 'have'} no comparable dataset scores yet. " if others else "")
           + "Publisher training procedures differ, so these values do not isolate architecture effects.", icon="⚗")
    pooled = [r for r in res if r["source"] == "Both external sources"]
    ext = pooled or res
    # one bar pair per row: label with the source when no pooled rows exist
    lab = (lambda r: r["model"]) if pooled else (lambda r: f'{r["model"]} · {r["source"]}')
    with st.container(border=True, key="perf_chart"):
        st.markdown('<div class="eyebrow">External source test sets</div><div class="card-title">F1 and mAP at IoU 0.50</div>',
                    unsafe_allow_html=True)
        long = pd.DataFrame([{"model": lab(r), "metric": m, "value": r[k]} for r in ext
                             for m, k in (("F1", "micro_f1"), ("mAP@0.5", "map50")) if r.get(k) is not None])
        if not long.empty:
            chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
                x=alt.X("model:N", title=None, axis=alt.Axis(labelAngle=0, labelFontSize=15 if pooled else 11, labelLimit=260, labelColor="#c3cdd9",
                                                              domainColor="#3a4757", tickColor="#3a4757")),
                xOffset=alt.XOffset("metric:N", sort=["F1", "mAP@0.5"]),
                y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1]), title=None,
                        axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1], labelFontSize=14, labelColor="#c3cdd9",
                                      gridColor="#26313d", gridDash=[4, 4], domainColor="#3a4757")),
                color=alt.Color("metric:N", scale=alt.Scale(domain=["F1", "mAP@0.5"], range=["#4fb8c4", "#f26b5b"]),
                                legend=None),
                tooltip=["model", "metric", alt.Tooltip("value:Q", format=".4f")]
            ).properties(height=330).configure_view(strokeWidth=0).configure(background="transparent")
            st.altair_chart(chart, width="stretch")
            st.markdown('<div class="legend"><i style="background:#4fb8c4"></i>F1 (conf 0.25, IoU 0.50)'
                        '<i style="background:#f26b5b"></i>mAP@0.5 &nbsp;·&nbsp; pooled external sources</div>',
                        unsafe_allow_html=True)

    def f4(v):
        return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"

    with st.container(border=True, key="perf_table"):
        st.markdown('<div class="eyebrow">Saved metrics</div><div class="card-title">Measured model comparison</div>',
                    unsafe_allow_html=True)
        heads = ["Model", "Test images", "Precision", "Recall", "F1", "mAP@0.5", "mAP@0.5:0.95"]
        body = [[r["model"], f"{r['images']:,}", f4(r.get("precision")), f4(r.get("recall")),
                 f4(r.get("micro_f1")), f4(r.get("map50")), f4(r.get("map50_95"))] for r in ext]
        if not pooled:
            heads = ["Source"] + heads
            body = [[r["source"]] + b for r, b in zip(ext, body)]
        st.markdown(html_table(heads, body), unsafe_allow_html=True)
        if not pooled:
            st.caption("Run two sources with role 'external' to get the pooled 'Both external sources' rows.")
        st.markdown(f'<div class="count" style="text-align:left;margin-top:8px">Source: {source}</div>',
                    unsafe_allow_html=True)
    with st.container(border=True, key="perf_sources"):
        st.markdown('<div class="eyebrow">Per source test folder</div><div class="card-title">Fixed-threshold F1 and '
                    'average precision by source and model</div>', unsafe_allow_html=True)
        st.markdown(html_table(["Source", "Model", "Scored images", "Micro-F1", "Macro-F1", "mAP50", "mAP50–95"],
                               [[r["source"], r["model"], f"{r['images']:,}", f4(r.get("micro_f1")), f4(r.get("macro_f1")),
                                 f4(r.get("map50")), f4(r.get("map50_95"))] for r in res]), unsafe_allow_html=True)
        if "thesis" in source:
            c1, c2 = st.columns(2)
            c1.markdown('<div class="card-title" style="margin-top:18px">External-source class-specific performance'
                        '</div>' + html_table(["Model", "Class", "GT boxes", "Precision", "Recall", "F1", "AP50"],
                                              [[m, badge(c), f"{g:,}", f"{p:.4f}", f"{r:.4f}", f"{f:.4f}", f"{ap:.4f}"]
                                               for m, c, g, p, r, f, ap in THESIS_TABLE10]), unsafe_allow_html=True)
            c2.markdown('<div class="card-title" style="margin-top:18px">CPU model-call latency and checkpoint size</div>'
                        + html_table(["Model", "D-Fire ms", "FireAndSmoke ms", "Home Fire ms", "Weight MB", "Parameters"],
                                     [[m, f"{a:.2f}", f"{b:.2f}", f"{c:.2f}", f"{w:.2f}", f"{p:,}"]
                                      for m, a, b, c, w, p in THESIS_TABLE11]), unsafe_allow_html=True)
        else:
            st.markdown('<div class="card-title" style="margin-top:18px">Class-specific results and timing</div>' +
                        html_table(["Source", "Model", "Class", "GT", "TP", "FP", "FN", "Precision", "Recall", "F1",
                                    "AP50", "AP50–95"],
                                   [[r["source"], r["model"], badge(c), r["per_class"][c]["gt"], r["per_class"][c]["tp"],
                                     r["per_class"][c]["fp"], r["per_class"][c]["fn"], f4(r["per_class"][c]["precision"]),
                                     f4(r["per_class"][c]["recall"]), f4(r["per_class"][c]["f1"]),
                                     f4(r["per_class"][c]["ap50"]), f4(r["per_class"][c]["ap50_95"])]
                                    for r in res if "per_class" in r for c in PROJECT_CLASSES]), unsafe_allow_html=True)
            tim = [r for r in res if r.get("mean_ms")]
            if tim:
                st.markdown(html_table(["Source", "Model", "Mean ms", "Median ms", "P95 ms", "Images / s"],
                                       [[r["source"], r["model"], f"{r['mean_ms']:.1f}", f"{r['median_ms']:.1f}",
                                         f"{r['p95_ms']:.1f}", f"{r['throughput']:.2f}"] for r in tim]),
                            unsafe_allow_html=True)
            if st.button("Reset to the thesis values (delete my evaluation results)"):
                shutil.rmtree(EVAL_DIR, ignore_errors=True)
                EVAL_DIR.mkdir()
                st.rerun()
    with st.expander("Run evaluation on a test folder (D-Fire, FireAndSmoke, Home Fire)"):
        evaluation_form(settings, registry)


def evaluation_form(settings: dict, registry: list[ModelInfo]) -> None:
    st.markdown("Scores a model on an **original test folder** (YOLO `.txt` labels) with the thesis rules: input 640, "
                "prediction floor 0.001, NMS IoU 0.45, max 300 boxes, fixed point **confidence 0.25 + IoU 0.50**, "
                "101-point AP over IoU 0.50:0.95. Sources marked *external* are also pooled into "
                "\"Both external sources\".")
    approved = [m for m in registry if m.approved]
    with st.form("eval"):
        c1, c2 = st.columns(2)
        name = c1.text_input("Source name", "D-Fire")
        role = c2.selectbox("Role", ["in_domain", "external"], help="D-Fire = in_domain; FireAndSmoke, Home Fire = external")
        images = st.text_input("Images folder", placeholder=r"F:\datasets\D-Fire\test\images")
        labels = st.text_input("Labels folder", placeholder=r"F:\datasets\D-Fire\test\labels")
        c3, c4 = st.columns(2)
        names = c3.text_input("Class names in label order (comma separated)", "smoke, fire",
                              help="D-Fire: smoke, fire · FireAndSmokeFinal1: see its data.yaml (e.g. fire, other, smoke)")
        keep_empty = c4.checkbox("Keep empty label files as verified negatives (D-Fire)", value=True)
        models = st.multiselect("Models", [m.key for m in approved], default=[m.key for m in approved],
                                format_func=lambda k: next(m.name for m in approved if m.key == k))
        c5, c6 = st.columns(2)
        limit = c5.number_input("Quick test: score N images spread across the folder (0 = all)", 0, 100000, 0)
        tol = c6.number_input("Box-edge tolerance (normalised)", 0.0, 0.05, 0.001, step=0.0005, format="%.4f",
                              help="How far a box edge may lie outside the image before the whole image is excluded. "
                                   "Smaller = stricter (more images excluded).")
        go_btn = st.form_submit_button("Run evaluation", type="primary")
    if not go_btn:
        return
    ip, lp = Path(images.strip().strip('"')), Path(labels.strip().strip('"'))
    if not ip.is_dir() or not lp.is_dir():
        st.error("Images or labels folder not found.")
        return
    class_names = [c.strip() for c in names.split(",") if c.strip()]
    items, audit = audit_dataset(ip, lp, class_names, keep_empty, tol=float(tol))
    audit["edge_tolerance"] = float(tol)
    st.write("Annotation audit:", audit)
    if limit and int(limit) < len(items):
        step = len(items) / int(limit)  # evenly spread sample: fire, smoke and empty images mixed
        items = [items[int(i * step)] for i in range(int(limit))]
    st.write(f"Scoring {len(items)} images · "
             f"{sum(1 for _, r in items if r)} contain fire/smoke annotations · "
             f"{sum(len(r) for _, r in items)} annotated boxes")
    if not items:
        st.error("No eligible image.")
        return
    device = resolve_device(settings["device"])
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name)
    meta_path = EVAL_DIR / "sources.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta[safe] = {"name": name, "role": role, "audit": audit}
    meta_path.write_text(json.dumps(meta, indent=2))
    timing: dict = json.loads((EVAL_DIR / "timing.json").read_text()) if (EVAL_DIR / "timing.json").is_file() else {}
    for key in models:
        mi = next(m for m in approved if m.key == key)
        model = get_model(mi)
        blank = np.zeros((640, 640, 3), np.uint8)
        for _ in range(2):  # warm-up (Section 4.10)
            predict(model, mi.class_map, blank, 0.25, 0.45, 640, 300, device)
        bar = st.progress(0.0, f"{mi.name} on {name}")
        recs, ms_list = [], []
        t0 = time.perf_counter()
        for n, (path, lrows) in enumerate(items, 1):
            img = imread(path)
            if img is None:
                continue
            h, w = img.shape[:2]
            gt = [[c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h] for c, cx, cy, bw, bh in lrows]
            dets, ms = predict(model, mi.class_map, img, 0.001, 0.45, 640, 300, device)
            ms_list.append(ms)
            recs.append({"image": path.stem, "gt": gt,
                         "pred": [[d.class_id, d.confidence, d.x1, d.y1, d.x2, d.y2] for d in dets]})
            if n % 10 == 0:
                bar.progress(n / len(items), f"{mi.name} on {name}: {n}/{len(items)}")
        loop = time.perf_counter() - t0
        mname = short_name(mi.name)
        (EVAL_DIR / f"{safe}__{mname}.json").write_text(json.dumps(recs))
        timing[f"{safe}__{mname}"] = {"mean_ms": float(np.mean(ms_list)), "median_ms": float(np.median(ms_list)),
                                       "p95_ms": float(np.percentile(ms_list, 95)), "throughput": len(recs) / loop}
        bar.progress(1.0, f"{mi.name} done")
    (EVAL_DIR / "timing.json").write_text(json.dumps(timing, indent=2))
    rebuild_eval_results()
    st.success("Evaluation finished. See the Results tab.")
    st.rerun()


def rebuild_eval_results() -> None:
    meta = json.loads((EVAL_DIR / "sources.json").read_text()) if (EVAL_DIR / "sources.json").is_file() else {}
    timing = json.loads((EVAL_DIR / "timing.json").read_text()) if (EVAL_DIR / "timing.json").is_file() else {}
    by_model: dict[str, dict[str, list]] = {}
    for f in EVAL_DIR.glob("*__*.json"):
        src, mk = f.stem.split("__", 1)
        if src in meta:
            by_model.setdefault(mk, {})[src] = json.loads(f.read_text())
    out = []
    for mk, srcs in sorted(by_model.items()):
        for src, recs in srcs.items():
            r = score_records(recs)
            out.append({"source": meta[src]["name"], "model": mk, **r, **timing.get(f"{src}__{mk}", {})})
        ext = [s for s in srcs if meta[s]["role"] == "external"]
        if len(ext) > 1:
            pooled = [x for s in ext for x in srcs[s]]
            out.append({"source": "Both external sources", "model": mk, **score_records(pooled)})
    (EVAL_DIR / "results.json").write_text(json.dumps(out, indent=2, default=float))


def page_settings(settings: dict, registry: list[ModelInfo]) -> None:
    header("Configuration", "Settings", "Model checkpoints, inference defaults and storage of this installation.")
    with st.container(border=True):
        st.markdown('<div class="card-title">Model checkpoints</div>', unsafe_allow_html=True)
        st.caption("Every .pt file in these folders is listed. A checkpoint is approved when its class names include "
                   "fire and smoke; predictions are mapped to the project classes by name (0 = fire, 1 = smoke).")
        folders = st.text_area("Model folders (one per line; relative paths are inside this project)",
                               "\n".join(settings["model_folders"]),
                               help=r"Example: F:\YOLOv10-Fire-and-Smoke-Detection-main\models")
        c1, c2 = st.columns(2)
        if c1.button("Save folders and re-scan", type="primary"):
            settings["model_folders"] = [x.strip().strip('"') for x in folders.splitlines() if x.strip()]
            save_settings(settings)
            get_registry(settings, force=True)
            st.rerun()
        if c2.button("Re-check all models"):
            st.cache_resource.clear()
            get_registry(settings, force=True)
            st.rerun()
        up = st.file_uploader("Add a .pt checkpoint (copied into the weights folder)", type=["pt"], key="pt_up")
        if up is not None and st.button(f"Install {up.name}"):
            dest = WEIGHTS_DIR / clean_display_name(up.name)
            dest.write_bytes(up.getvalue())
            info = inspect_model(dest)
            if info.approved:
                st.success(f"{info.name} installed: {info.status}")
            else:
                st.error(f"{up.name}: {info.status}")
                dest.unlink(missing_ok=True)
            get_registry(settings, force=True)
        import pandas as pd
        if registry:
            st.dataframe(pd.DataFrame([{"Model": m.name, "File": str(m.path), "Status": m.status,
                                        "Classes": ", ".join(f"{k}:{v}" for k, v in m.names.items()),
                                        "Size MB": round(m.size_bytes / 1048576, 2),
                                        "Parameters": f"{m.params:,}" if m.params else "-",
                                        "SHA-256": m.sha256[:16], "Runtime": m.runtime} for m in registry]),
                         hide_index=True, width="stretch")
        else:
            st.warning("No .pt file found. Copy your checkpoints into the 'weights' folder of this project or add "
                       "their folder above.")
    with st.container(border=True):
        st.markdown('<div class="card-title">Inference and video</div>', unsafe_allow_html=True)
        with st.form("settings_form"):
            c1, c2, c3 = st.columns(3)
            s = dict(settings)
            s["conf"] = c1.slider("Default confidence", 0.05, 0.95, float(settings["conf"]), 0.05)
            s["nms_iou"] = c2.slider("NMS IoU", 0.1, 0.9, float(settings["nms_iou"]), 0.05)
            s["imgsz"] = c3.selectbox("Input size", [320, 416, 512, 640, 800, 960, 1280],
                                      index=[320, 416, 512, 640, 800, 960, 1280].index(int(settings["imgsz"])))
            c4, c5, c6 = st.columns(3)
            s["device"] = c4.selectbox("Device", ["auto", "cpu", "0"], index=["auto", "cpu", "0"].index(settings["device"]),
                                       help="auto = NVIDIA GPU if available; 0 = first CUDA GPU")
            s["stride"] = c5.number_input("Default video stride", 1, 1000, int(settings["stride"]))
            s["max_upload_mb"] = c6.number_input("Upload limit (MB)", 1, 2000, int(settings["max_upload_mb"]))
            c7, c8 = st.columns(2)
            s["frame_count_tolerance"] = c7.number_input("Frame-count tolerance (0 = strict thesis check)", 0, 1000,
                                                         int(settings["frame_count_tolerance"]))
            s["alerts_from_tracks"] = c8.checkbox("Create an alert when a video track is confirmed",
                                                  bool(settings["alerts_from_tracks"]))
            if st.form_submit_button("Save settings", type="primary"):
                save_settings(s)
                st.success("Saved.")
                st.rerun()
    with st.container(border=True):
        st.markdown('<div class="card-title">Storage</div>', unsafe_allow_html=True)
        st.caption(f"Database: {DB_PATH} · originals: {ORIGINALS} · outputs: {OUTPUTS} · "
                   f"ffmpeg for browser video: {'found' if find_ffmpeg() else 'not found (pip install imageio-ffmpeg)'}")
        if st.checkbox("I want to delete all uploads, analyses, detections and alerts"):
            if st.button("Delete everything", type="primary"):
                for t in ("alerts", "tracks", "detections", "analyses", "media_frames", "media"):
                    with db() as con:
                        con.execute(f"DELETE FROM {t}")
                for d in (ORIGINALS, OUTPUTS, FRAMES):
                    shutil.rmtree(d, ignore_errors=True)
                    d.mkdir()
                st.session_state.media_id = st.session_state.analysis_id = None
                st.success("Cleared.")


def _init_once_impl() -> bool:
    init_db()
    return True


_init_once = st.cache_resource(show_spinner=False)(_init_once_impl) if st is not None else _init_once_impl

PAGES = {"overview": page_overview, "analysis": page_analysis, "events": page_events, "alerts": page_alerts,
         "analytics": page_analytics, "performance": page_performance, "settings": page_settings}


def main() -> None:
    st.set_page_config(page_title="Sentinel · Fire & Smoke Detection", page_icon="🔥", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    _init_once()
    st.session_state.setdefault("page", "analysis")
    settings = load_settings()
    registry = get_registry(settings)
    sidebar(settings, registry)
    topbar(registry)
    PAGES[st.session_state.page](settings, registry)


if __name__ == "__main__":
    main()
