import cv2
import numpy as np
import time
import torch
import ultralytics
try:
    import psutil
except Exception:
    psutil = None

# Import kelas DetectionModel secara spesifk
from ultralytics.nn.tasks import DetectionModel 

# Daftarkan kelas tersebut ke dalam daftar aman (whitelist)
torch.serialization.add_safe_globals([DetectionModel])
MODEL_PATH = "model/yolov8.pt"

DEFAULT_LABEL = "wajah"  # bisa diganti menjadi "person"
classNames = [DEFAULT_LABEL] * 15

model_type = MODEL_PATH.split('.')[-1].lower()
use_pt = model_type == 'pt'
use_onnx = model_type == 'onnx'

session = None
pt_model = None

if use_onnx:
    import onnxruntime as ort
    session = ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )
elif use_pt:
    try:
        from ultralytics import YOLO
    except Exception:
        YOLO = None
    if YOLO is None:
        raise ImportError(
            "ultralytics package is required to load .pt models. "
            "Install it with `pip install ultralytics torch`"
        )
    pt_model = YOLO(MODEL_PATH)
else:
    raise ValueError("Unsupported model format. Use .pt or .onnx")

# Performance monitoring
process = psutil.Process() if psutil is not None else None
start_time = time.perf_counter()
total_frames = 0
total_inference_time = 0.0  # seconds
total_cpu = 0.0
total_ram = 0.0  # MB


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


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame_start = time.perf_counter()
    h, w = frame.shape[:2]

    boxes, scores, class_ids = [], [], []
    inf_start = time.perf_counter()

    if use_onnx:
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img, scale, pad = letterbox_image(img_rgb, target_size=(320, 320))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)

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
    else:
        # PT model inference using Ultralytics YOLO
        results = pt_model(frame, imgsz=320, conf=0.5)
        result = results[0]
        xyxy = result.boxes.xyxy.cpu().numpy() if len(result.boxes) > 0 else np.zeros((0, 4))
        confs = result.boxes.conf.cpu().numpy().flatten() if len(result.boxes) > 0 else np.array([])
        class_ids = result.boxes.cls.cpu().numpy().flatten().astype(int) if len(result.boxes) > 0 else np.array([], dtype=int)
        for box, score, class_id in zip(xyxy, confs, class_ids):
            x1, y1, x2, y2 = box
            boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
            scores.append(float(score))

    inf_end = time.perf_counter()
    inference_time = inf_end - inf_start
    total_inference_time += inference_time

    # Draw detections (unchanged logic)
    for (x, y, bw, bh), score, class_id in zip(boxes, scores, class_ids):
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        label = classNames[class_id] if class_id < len(classNames) else DEFAULT_LABEL
        cv2.putText(
            frame,
            f"{label} {score:.2f}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Performance stats
    frame_end = time.perf_counter()
    frame_time = frame_end - frame_start
    fps = 1.0 / frame_time if frame_time > 0 else 0.0

    total_frames += 1
    elapsed = frame_end - start_time if (frame_end - start_time) > 0 else 1e-6
    avg_fps = total_frames / elapsed
    avg_inference_ms = (total_inference_time / total_frames) * 1000.0

    # CPU and RAM (process)
    if psutil is not None:
        cpu = psutil.cpu_percent(interval=None)
        ram = process.memory_info().rss / (1024 * 1024) if process is not None else 0.0
    else:
        cpu = None
        ram = None

    if cpu is not None:
        total_cpu += cpu
    if ram is not None:
        total_ram += ram

    avg_cpu = (total_cpu / total_frames) if total_frames > 0 and cpu is not None else None
    avg_ram = (total_ram / total_frames) if total_frames > 0 and ram is not None else None

    # Overlay text
    y0, dy = 20, 20
    info_lines = [
        f"FPS: {fps:.2f}",
        f"Average FPS: {avg_fps:.2f}",
        f"Inference Time (ms): {inference_time*1000.0:.2f}",
        f"Avg Inference (ms): {avg_inference_ms:.2f}",
    ]
    if cpu is not None:
        info_lines.append(f"CPU Usage (%): {cpu:.1f}")
    else:
        info_lines.append("CPU Usage (%): N/A")
    if ram is not None:
        info_lines.append(f"RAM Usage (MB): {ram:.1f}")
    else:
        info_lines.append("RAM Usage (MB): N/A")

    for i, line in enumerate(info_lines):
        y = y0 + i * dy
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    prev_frame_time = frame_end

    cv2.imshow("YOLOv8 PT", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        # summary
        total_time = time.perf_counter() - start_time
        avg_fps_final = total_frames / total_time if total_time > 0 else 0.0
        avg_inf_ms_final = (total_inference_time / total_frames) * 1000.0 if total_frames > 0 else 0.0
        avg_cpu_final = (total_cpu / total_frames) if total_frames > 0 and psutil is not None else None
        avg_ram_final = (total_ram / total_frames) if total_frames > 0 and psutil is not None else None

        print("\n=== Performance Summary ===")
        print(f"Average FPS: {avg_fps_final:.2f}")
        print(f"Average Inference Time (ms): {avg_inf_ms_final:.2f}")
        if avg_cpu_final is not None:
            print(f"Average CPU Usage (%): {avg_cpu_final:.2f}")
        else:
            print("Average CPU Usage (%): N/A (psutil not installed)")
        if avg_ram_final is not None:
            print(f"Average RAM Usage (MB): {avg_ram_final:.2f}")
        else:
            print("Average RAM Usage (MB): N/A (psutil not installed)")
        print(f"Total Frames: {total_frames}")
        print(f"Total Time (s): {total_time:.2f}")
        break

cap.release()

try:
    cv2.destroyAllWindows()
except Exception:
    pass