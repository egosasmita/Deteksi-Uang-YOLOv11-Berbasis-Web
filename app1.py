"""Aplikasi Flask untuk deteksi Rupiah menggunakan model ONNX tanpa PyTorch."""
import base64
import binascii
import os
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
CLASS_NAMES = ["1000", "10000", "100000", "2000", "20000", "5000", "50000"]
MAX_UPLOAD_MB = 10


def find_model():
    configured = os.environ.get("ONNX_MODEL")
    candidates = []
    if configured:
        candidates.append(Path(configured) if Path(configured).is_absolute()
                          else BASE_DIR / configured)
    candidates.extend([
        BASE_DIR / "runs" / "rupiah" / "weights" / "best.onnx",
        BASE_DIR / "models" / "best.onnx",
        BASE_DIR / "best.onnx",
    ])

    existing = next((path.resolve() for path in candidates if path.is_file()), None)
    if existing is None:
        raise FileNotFoundError(
            "Model ONNX belum ditemukan. Export model menjadi "
            "runs/rupiah/weights/best.onnx atau set ONNX_MODEL."
        )
    return str(existing)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

MODEL_PATH = find_model()
net = cv2.dnn.readNetFromONNX(MODEL_PATH)

input_shape = net.getLayerNames()
input_size = 640
if os.environ.get("ONNX_IMGSZ"):
    input_size = int(os.environ["ONNX_IMGSZ"])


def decode_image(file_bytes):
    arr = np.frombuffer(file_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def letterbox(image, size):
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    resized_w = int(round(w * scale))
    resized_h = int(round(h * scale))
    resized = cv2.resize(image, (resized_w, resized_h),
                          interpolation=cv2.INTER_LINEAR)

    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - resized_w) // 2
    pad_y = (size - resized_h) // 2
    canvas[pad_y:pad_y + resized_h, pad_x:pad_x + resized_w] = resized
    return canvas, scale, pad_x, pad_y


def parse_output(output, conf_threshold):
    predictions = np.asarray(output)
    if predictions.ndim == 3:
        predictions = predictions[0]

    if predictions.ndim != 2:
        return []

    # Output Ultralytics: (4 + jumlah kelas, anchor)
    if predictions.shape[0] <= predictions.shape[1]:
        predictions = predictions.T

    boxes = []
    confidences = []
    class_ids = []

    for row in predictions:
        if len(row) < 5:
            continue

        # Format end-to-end: (x1, y1, x2, y2, confidence, class_id)
        if len(row) >= 6 and np.any(row[5:] > 1.01):
            x1, y1, x2, y2 = row[:4]
            confidence = float(row[4])
            class_id = int(row[5])
            if confidence >= conf_threshold:
                boxes.append([float(x1), float(y1),
                              float(x2), float(y2)])
                confidences.append(confidence)
                class_ids.append(class_id)
            continue

        # Format Ultralytics standar: (cx, cy, w, h, class scores...)
        class_scores = row[4:4 + len(CLASS_NAMES)]
        if len(class_scores) == 0:
            continue
        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])
        if confidence < conf_threshold:
            continue

        cx, cy, width, height = [float(value) for value in row[:4]]
        boxes.append([cx - width / 2, cy - height / 2,
                      cx + width / 2, cy + height / 2])
        confidences.append(confidence)
        class_ids.append(class_id)

    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(
        boxes, confidences, conf_threshold, 0.45
    )
    if len(indices) == 0:
        return []

    detections = []
    for idx in indices.flatten():
        class_id = class_ids[idx]
        detections.append({
            "box": [round(value) for value in boxes[idx]],
            "confidence": round(confidences[idx], 3),
            "label": CLASS_NAMES[class_id]
            if 0 <= class_id < len(CLASS_NAMES)
            else str(class_id),
        })
    return detections


def to_original_coords(detections, scale, pad_x, pad_y):
    converted = []
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        converted.append({
            **detection,
            "box": [
                round(max(0, (x1 - pad_x) / scale)),
                round(max(0, (y1 - pad_y) / scale)),
                round(max(0, (x2 - pad_x) / scale)),
                round(max(0, (y2 - pad_y) / scale)),
            ],
        })
    return converted


def remove_overlapping_predictions(detections, iou_threshold=0.85):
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


def draw_detections(image, detections):
    output = image.copy()
    colors = [
        (11, 107, 92), (45, 119, 186), (220, 92, 46),
        (180, 92, 170), (44, 160, 44), (255, 127, 14),
        (31, 119, 180),
    ]
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        label = detection["label"]
        confidence = detection["confidence"]
        try:
            class_id = CLASS_NAMES.index(label)
        except ValueError:
            class_id = 0
        color = colors[class_id % len(colors)]
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {confidence:.0%}"
        (text_w, text_h), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
        )
        cv2.rectangle(output, (x1, max(0, y1 - text_h - baseline - 4)),
                      (x1 + text_w + 4, y1), color, -1)
        cv2.putText(output, text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255),
                    1, cv2.LINE_AA)
    return output


def to_data_url(img_bgr, quality=88):
    ok, buf = cv2.imencode(".jpg", img_bgr,
                            [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Gagal mengubah gambar hasil menjadi JPEG.")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


@app.route("/")
def index():
    return render_template(
        "index.html",
        classes=CLASS_NAMES,
        max_mb=MAX_UPLOAD_MB,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if "image" in request.files:
        data = request.files["image"].read()
    elif request.form.get("frame"):
        try:
            data = base64.b64decode(request.form["frame"].split(",", 1)[-1])
        except (ValueError, binascii.Error):
            return jsonify(error="Data gambar kamera tidak valid."), 400
    else:
        return jsonify(error="Tidak ada gambar yang dikirim."), 400

    image = decode_image(data)
    if image is None:
        return jsonify(error="File bukan gambar yang valid (gunakan JPG atau PNG)."), 400

    try:
        conf = min(max(float(request.form.get("conf", 0.25)), 0.01), 0.99)
    except ValueError:
        conf = 0.25

    letterboxed, scale, pad_x, pad_y = letterbox(image, input_size)
    blob = cv2.dnn.blobFromImage(
        letterboxed,
        scalefactor=1 / 255.0,
        size=(input_size, input_size),
        mean=(0, 0, 0),
        swapRB=True,
        crop=False,
    )

    t0 = time.perf_counter()
    net.setInput(blob)
    outputs = net.forward(net.getUnconnectedOutLayersNames())
    ms = round((time.perf_counter() - t0) * 1000)

    detections = []
    for output in outputs:
        detections.extend(parse_output(output, conf))

    detections = to_original_coords(detections, scale, pad_x, pad_y)
    detections = remove_overlapping_predictions(detections)

    counts = {}
    for detection in detections:
        label = detection["label"]
        counts[label] = counts.get(label, 0) + 1

    result_image = draw_detections(image, detections)

    return jsonify(
        image=to_data_url(result_image),
        detections=detections,
        counts=counts,
        inference_ms=ms,
        size=[image.shape[1], image.shape[0]],
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"Ukuran file maksimal {MAX_UPLOAD_MB} MB."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
