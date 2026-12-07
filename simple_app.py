#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Versi Simplifikasi: Web Upload Gambar dengan UI yang lebih sederhana
Tidak perlu browser tools kompleks - hanya file pick dan upload
"""

import cv2
import numpy as np
import onnxruntime as ort
from flask import Flask, render_template, request, jsonify
from pathlib import Path
import base64
import traceback

from labels import get_class_names
from model_config import get_detection_config

app = Flask(__name__, template_folder='templates')

config = get_detection_config()
MODEL_PATH = config["model_path"]
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'bmp', 'tiff'}

classNames = config["class_names"]

# Load model
try:
    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    print(f"✓ Model loaded: {MODEL_PATH}")
except Exception as e:
    print(f"✗ Model error: {e}")
    session = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def letterbox_image(image, target_size=(320, 320)):
    """Resize gambar sambil menjaga rasio dengan padding hitam."""
    h, w = image.shape[:2]
    target_w, target_h = target_size
    scale = min(target_w / w, target_h / h)
    resized_w = max(1, int(round(w * scale)))
    resized_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    top = (target_h - resized_h) // 2
    left = (target_w - resized_w) // 2
    canvas[top:top + resized_h, left:left + resized_w] = resized
    return canvas, scale, (left, top)


def postprocess_yolov8(preds, original_shape, input_shape=(320, 320), pad=(0, 0), scale=1.0, conf_threshold=0.5, iou_threshold=0.4):
    """Decode output YOLOv8 ONNX dan lakukan NMS."""
    boxes = []
    scores = []
    class_ids = []

    if preds is None or len(preds) == 0:
        return [], [], []

    predictions = preds[0][0].T if len(preds) > 0 else []
    for det in predictions:
        if len(det) < 4:
            continue

        x_center, y_center, width, height = det[:4]
        class_scores = det[4:]
        if class_scores.size == 0:
            continue

        class_id = int(np.argmax(class_scores))
        score = float(class_scores[class_id])
        if score < conf_threshold:
            continue

        x1 = int(x_center - width / 2)
        y1 = int(y_center - height / 2)
        x2 = int(x_center + width / 2)
        y2 = int(y_center + height / 2)

        x1 = int((x1 - pad[0]) / scale)
        y1 = int((y1 - pad[1]) / scale)
        x2 = int((x2 - pad[0]) / scale)
        y2 = int((y2 - pad[1]) / scale)

        x1 = max(0, min(original_shape[1] - 1, x1))
        y1 = max(0, min(original_shape[0] - 1, y1))
        x2 = max(0, min(original_shape[1] - 1, x2))
        y2 = max(0, min(original_shape[0] - 1, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(score)
        class_ids.append(class_id)

    if len(boxes) == 0:
        return [], [], []

    indices = cv2.dnn.NMSBoxes(boxes, scores, conf_threshold, iou_threshold)
    filtered_boxes = []
    filtered_scores = []
    filtered_class_ids = []
    if len(indices) > 0:
        for i in indices.flatten():
            filtered_boxes.append(boxes[i])
            filtered_scores.append(scores[i])
            filtered_class_ids.append(class_ids[i])

    return filtered_boxes, filtered_scores, filtered_class_ids


def detect_objects(frame):
    """Deteksi objek dalam frame"""
    h, w = frame.shape[:2]

    # Preprocess dengan letterbox
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img, scale, pad = letterbox_image(img_rgb, target_size=(320, 320))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)

    # Inference
    outputs = session.run(None, {"images": img})
    boxes, scores, class_ids = postprocess_yolov8(
        outputs,
        original_shape=(h, w),
        input_shape=(320, 320),
        pad=pad,
        scale=scale,
        conf_threshold=0.5,
        iou_threshold=0.4,
    )

    detections = []

    for (x, y, bw, bh), score, class_id in zip(boxes, scores, class_ids):
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

        label = classNames[class_id] if class_id < len(classNames) else str(class_id)
        cv2.putText(frame, f"{label} {score:.2f}", (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        detections.append({'label': label, 'confidence': score})

    return frame, detections

@app.route('/')
def index():
    return render_template('simple.html')

@app.route('/api/upload', methods=['POST'])
def upload():
    try:
        if session is None:
            return jsonify({'error': 'Model tidak dimuat'}), 500
        
        if 'file' not in request.files:
            return jsonify({'error': 'Tidak ada file'}), 400
        
        file = request.files['file']
        
        if not file or file.filename == '':
            return jsonify({'error': 'File tidak dipilih'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Format tidak didukung'}), 400
        
        # Read & decode
        img_data = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'error': 'Gagal membaca gambar'}), 400
        
        # Detect
        result_frame, detections = detect_objects(frame)
        
        # Encode
        _, buffer = cv2.imencode('.jpg', result_frame)
        img_b64 = base64.b64encode(buffer).decode()
        
        return jsonify({
            'success': True,
            'image': f'data:image/jpeg;base64,{img_b64}',
            'count': len(detections),
            'detections': [{'label': d['label'], 'confidence': f"{d['confidence']:.2%}"} for d in detections]
        })
    
    except Exception as e:
        print(f"ERROR: {e}\n{traceback.format_exc()}")
        return jsonify({'error': f'Error: {str(e)}'}), 500

if __name__ == '__main__':
    print("🚀 Server berjalan di http://localhost:5000")
    app.run(debug=True, port=5000)
