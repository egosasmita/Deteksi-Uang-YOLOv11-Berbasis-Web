import os
import cv2
import time
import base64
import numpy as np

from pathlib import Path
from collections import Counter
from flask import Flask, request, jsonify, render_template
from ultralytics import YOLO


# Konfigurasi direktori dan model
ROOT_DIR = Path(__file__).resolve().parent
MAX_FILE_SIZE = 10

model_location = os.getenv("MODEL_PATH")

if model_location:
    model_location = str((ROOT_DIR / model_location).resolve())
else:
    model_options = [
        ROOT_DIR / "runs/detect/rupiah/weights/best.pt",
        ROOT_DIR / "runs/rupiah/weights/best.pt",
        ROOT_DIR / "models/best.pt",
        ROOT_DIR / "Indonesia Rupiah yolov11/weights/best.pt"
    ]

    model_location = next(
        (str(item) for item in model_options if item.exists()),
        None
    )

    if model_location is None:
        raise FileNotFoundError(
            "File model tidak ditemukan. Pastikan best.pt tersedia."
        )


# Inisialisasi Flask dan YOLO
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE * 1024 * 1024

detector = YOLO(model_location)
labels = detector.names


def read_image(binary_data):
    """Mengubah data gambar menjadi format OpenCV."""
    image_array = np.frombuffer(binary_data, dtype=np.uint8)
    return cv2.imdecode(image_array, cv2.IMREAD_COLOR)


def convert_to_base64(image, jpeg_quality=88):
    """Mengubah gambar hasil deteksi menjadi Base64."""
    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    )

    if not success:
        raise ValueError("Gagal mengubah gambar ke format JPEG.")

    encoded_string = base64.b64encode(encoded).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded_string}"


def calculate_iou(box_a, box_b):
    """Menghitung tingkat tumpang tindih dua bounding box."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    left = max(ax1, bx1)
    top = max(ay1, by1)
    right = min(ax2, bx2)
    bottom = min(ay2, by2)

    intersection = max(0, right - left) * max(0, bottom - top)

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


def filter_duplicate_boxes(predictions, threshold=0.85):
    """Menghilangkan bounding box yang hampir sama."""
    filtered = []

    sorted_predictions = sorted(
        predictions,
        key=lambda prediction: prediction["confidence"],
        reverse=True
    )

    for prediction in sorted_predictions:
        is_duplicate = any(
            calculate_iou(prediction["box"], saved["box"]) >= threshold
            for saved in filtered
        )

        if not is_duplicate:
            filtered.append(prediction)

    return filtered


def detect_rupiah(image, confidence):
    """Menjalankan deteksi nominal uang menggunakan YOLO."""
    start = time.perf_counter()

    prediction = detector.predict(
        source=image,
        conf=confidence,
        verbose=False
    )[0]

    duration = round((time.perf_counter() - start) * 1000)

    objects = []

    for box in prediction.boxes:
        class_id = int(box.cls[0])
        coordinates = [
            round(float(value))
            for value in box.xyxy[0]
        ]

        objects.append({
            "label": labels[class_id],
            "confidence": round(float(box.conf[0]), 3),
            "box": coordinates
        })

    objects = filter_duplicate_boxes(objects)

    object_counts = dict(
        Counter(item["label"] for item in objects)
    )

    return {
        "image": convert_to_base64(prediction.plot()),
        "detections": objects,
        "counts": object_counts,
        "inference_ms": duration,
        "size": [image.shape[1], image.shape[0]]
    }


@app.route("/")
def home():
    """Menampilkan halaman utama aplikasi."""
    return render_template(
        "index.html",
        classes=list(labels.values()),
        max_mb=MAX_FILE_SIZE
    )


@app.route("/predict", methods=["POST"])
def predict_image():
    """Menerima gambar dan mengembalikan hasil deteksi."""

    if "image" in request.files:
        image_data = request.files["image"].read()

    elif request.form.get("frame"):
        try:
            frame_data = request.form["frame"].split(",")[-1]
            image_data = base64.b64decode(frame_data, validate=True)
        except (ValueError, base64.binascii.Error):
            return jsonify(error="Format gambar kamera tidak valid."), 400

    else:
        return jsonify(error="Gambar belum dikirim."), 400

    image = read_image(image_data)

    if image is None:
        return jsonify(
            error="Gambar tidak valid. Gunakan JPG atau PNG."
        ), 400

    try:
        confidence = float(request.form.get("conf", 0.25))
        if not np.isfinite(confidence):
            confidence = 0.25
        confidence = max(0.01, min(confidence, 0.99))
    except (ValueError, TypeError):
        confidence = 0.25

    result = detect_rupiah(image, confidence)

    return jsonify(result)


@app.errorhandler(413)
def file_too_large(error):
    return jsonify(
        error=f"Ukuran gambar maksimal {MAX_FILE_SIZE} MB."
    ), 413


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
