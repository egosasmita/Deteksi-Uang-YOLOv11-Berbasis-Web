"""Aplikasi web deteksi objek YOLO (Ultralytics) dengan Flask.

Jalankan:  python app.py
Ganti model lewat variabel lingkungan:  MODEL_PATH=models/best.pt
"""
import base64
import os
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = os.environ.get("MODEL_PATH")
if MODEL_PATH:
    MODEL_PATH = str((BASE_DIR / MODEL_PATH).resolve())
else:
    candidates = [
        BASE_DIR / "runs" / "detect" / "rupiah" / "weights" / "best.pt",
        BASE_DIR / "runs" / "rupiah" / "weights" / "best.pt",
        BASE_DIR / "models" / "best.pt",
        BASE_DIR / "Indonesia Rupiah yolov11" / "weights" / "best.pt",
    ]
    existing = next((path for path in candidates if path.is_file()), None)
    if existing is None:
        raise FileNotFoundError(
            "Model Rupiah belum ditemukan. Latih model terlebih dahulu dengan "
            "python train.py, lalu jalankan dengan MODEL_PATH yang menunjuk "
            "ke file runs/detect/rupiah/weights/best.pt."
        )
    MODEL_PATH = str(existing)
MAX_UPLOAD_MB = 10

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

model = YOLO(MODEL_PATH)
CLASS_NAMES = model.names  # {0: 'nama_kelas', ...}


def decode_image(file_bytes: bytes):
    arr = np.frombuffer(file_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def to_data_url(img_bgr, quality=88) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def remove_overlapping_predictions(detections, iou_threshold=0.85):
    """Keep only the most confident detection among almost-identical boxes."""
    kept = []
    ordered = sorted(detections, key=lambda item: item["confidence"], reverse=True)

    for current in ordered:
        x1, y1, x2, y2 = current["box"]
        duplicate = False

        for existing in kept:
            ex1, ey1, ex2, ey2 = existing["box"]
            ix1, iy1 = max(x1, ex1), max(y1, ey1)
            ix2, iy2 = min(x2, ex2), min(y2, ey2)
            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area = max(0, x2 - x1) * max(0, y2 - y1)
            existing_area = max(0, ex2 - ex1) * max(0, ey2 - ey1)
            union = area + existing_area - intersection
            iou = intersection / union if union else 0

            if iou >= iou_threshold:
                duplicate = True
                break

        if not duplicate:
            kept.append(current)

    return kept


@app.route("/")
def index():
    return render_template("index.html", classes=list(CLASS_NAMES.values()),
                           max_mb=MAX_UPLOAD_MB)


@app.route("/predict", methods=["POST"])
def predict():
    # Gambar datang dari unggah file ("image") atau tangkapan kamera ("frame", data URL)
    if "image" in request.files:
        data = request.files["image"].read()
    elif request.form.get("frame"):
        data = base64.b64decode(request.form["frame"].split(",")[-1])
    else:
        return jsonify(error="Tidak ada gambar yang dikirim."), 400

    img = decode_image(data)
    if img is None:
        return jsonify(error="File bukan gambar yang valid (gunakan JPG atau PNG)."), 400

    try:
        conf = min(max(float(request.form.get("conf", 0.25)), 0.01), 0.99)
    except ValueError:
        conf = 0.25

    t0 = time.perf_counter()
    result = model.predict(img, conf=conf, verbose=False)[0]
    ms = round((time.perf_counter() - t0) * 1000)

    detections = []
    for b in result.boxes:
        x1, y1, x2, y2 = [round(float(v)) for v in b.xyxy[0]]
        cls = int(b.cls[0])
        detections.append({
            "label": CLASS_NAMES[cls],
            "confidence": round(float(b.conf[0]), 3),
            "box": [x1, y1, x2, y2],
        })

    detections = remove_overlapping_predictions(detections)

    counts = {}
    for d in detections:
        counts[d["label"]] = counts.get(d["label"], 0) + 1

    return jsonify(
        image=to_data_url(result.plot()),  # gambar dengan bounding box
        detections=detections,
        counts=counts,
        inference_ms=ms,
        size=[img.shape[1], img.shape[0]],
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"Ukuran file maksimal {MAX_UPLOAD_MB} MB."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
