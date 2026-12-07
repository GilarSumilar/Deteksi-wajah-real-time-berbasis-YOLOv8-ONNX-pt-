import cv2
import numpy as np
import onnxruntime as ort
import os
from pathlib import Path

from labels import get_class_names
from model_config import get_detection_config

config = get_detection_config()
MODEL_PATH = config["model_path"]

# Nama kelas model
classNames = config["class_names"]

# Inisialisasi session ONNX
session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

# Buat folder output jika belum ada
output_dir = "output"
Path(output_dir).mkdir(exist_ok=True)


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


def detect_objects(image_path):
    """
    Mendeteksi objek dalam gambar
    """
    # Baca gambar
    frame = cv2.imread(image_path)

    if frame is None:
        print(f"Gagal membaca gambar: {image_path}")
        return None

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

    # Draw hasil deteksi
    for (x, y, bw, bh), score, class_id in zip(boxes, scores, class_ids):
        cv2.rectangle(
            frame,
            (x, y),
            (x + bw, y + bh),
            (0, 255, 0),
            2
        )

        label = (
            classNames[class_id]
            if class_id < len(classNames)
            else str(class_id)
        )

        cv2.putText(
            frame,
            f"{label} {score:.2f}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    return frame

def process_image(image_path, show_image=True):
    """
    Memproses satu gambar dan menyimpan hasilnya
    """
    print(f"Memproses: {image_path}")
    
    result = detect_objects(image_path)
    
    if result is None:
        return
    
    # Simpan hasil
    filename = Path(image_path).stem
    output_path = os.path.join(output_dir, f"{filename}_detected.jpg")
    cv2.imwrite(output_path, result)
    print(f"Hasil disimpan ke: {output_path}")
    
    # Tampilkan gambar jika diminta
    if show_image:
        cv2.imshow(f"Deteksi: {filename}", result)
        print("Tekan 'q' untuk menutup atau tekan key apapun untuk lanjut...")
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                cv2.destroyAllWindows()
                break
            elif key != 255:  # Key lain ditekan
                cv2.destroyAllWindows()
                break

def process_folder(folder_path):
    """
    Memproses semua gambar dalam folder
    """
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    
    # Cari semua file gambar
    for ext in image_extensions:
        image_files.extend(Path(folder_path).glob(f'*{ext}'))
        image_files.extend(Path(folder_path).glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"Tidak ada file gambar ditemukan di: {folder_path}")
        return
    
    print(f"Ditemukan {len(image_files)} gambar\n")
    
    for image_path in sorted(image_files):
        process_image(str(image_path), show_image=False)
    
    print("\nSemua gambar sudah diproses!")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
        
        if os.path.isfile(input_path):
            # Proses file tunggal
            process_image(input_path, show_image=True)
        elif os.path.isdir(input_path):
            # Proses semua gambar dalam folder
            process_folder(input_path)
        else:
            print(f"Path tidak valid: {input_path}")
    else:
        # Interaktif
        print("=== Deteksi Objek Gambar ===\n")
        print("1. Proses file gambar tunggal")
        print("2. Proses semua gambar dalam folder")
        choice = input("\nPilih opsi (1/2): ").strip()
        
        if choice == "1":
            image_path = input("Masukkan path gambar: ").strip()
            if os.path.isfile(image_path):
                process_image(image_path, show_image=True)
            else:
                print("File tidak ditemukan!")
        
        elif choice == "2":
            folder_path = input("Masukkan path folder: ").strip()
            if os.path.isdir(folder_path):
                process_folder(folder_path)
            else:
                print("Folder tidak ditemukan!")
        
        else:
            print("Opsi tidak valid!")
