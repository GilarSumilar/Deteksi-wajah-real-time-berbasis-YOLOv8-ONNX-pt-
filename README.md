# RANCANGAN BANGUN & ANALISIS PERFORMA MODEL YOLOV8 TEROPTIMASI ONNX UNTUK DETEKSI WAJAH SECARA REAL TIME

Proyek ini membangun sistem deteksi wajah secara real-time menggunakan model YOLOv8 yang diekspor ke format ONNX, lalu dijalankan dengan ONNXRuntime. Selain mode webcam real-time, tersedia juga deteksi gambar (CLI) dan antarmuka web (Flask).

## Struktur Proyek

```
Kamera deteksi/
├── oncam.py              # Deteksi real-time via webcam (ONNX/PT)
├── oncam2.py             # Varian webcam (eksperimen)
├── image_detection.py    # CLI deteksi gambar tunggal/batch
├── app.py                # Web version (full featured)
├── simple_app.py         # Web version (simple, drag & drop)
├── model_config.py       # Resolver path model & konfigurasi
├── labels.py             # Daftar kelas (COCO + custom)
├── templates/
│   ├── index.html
│   └── simple.html
├── model/
│   ├── yolov8.onnx       # Model YOLOv8 (ONNX)
│   └── yolov8.pt         # Model YOLOv8 (PyTorch)
├── tests/
│   ├── test_labels.py
│   └── test_model_config.py
├── requirements.txt
├── README.md
└── USAGE.md
```

## Fitur

- Deteksi wajah real-time via webcam dengan overlay bounding box dan label + confidence.
- Analisis performa: FPS, rata-rata FPS, inference time (ms), rata-rata inference, CPU usage (%), RAM usage (MB), total frame & total waktu.
- Dukungan dua format model: `.onnx` (ONNXRuntime, CPUExecutionProvider) dan `.pt` (Ultralytics).
- Letterboxing 320×320 dengan padding, postprocess, NMS.
- Deteksi gambar: single file, batch folder, mode interaktif.
- Web app: upload drag-and-drop, preview asli & hasil, daftar objek terdeteksi.
- Label set: `custom` (15 nama) atau `coco` (80 kelas) via env `DETECTION_LABEL_SET`.
- Override path model via env `DETECTION_MODEL_PATH`.

## Instalasi

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`:
```
opencv-python
numpy
onnxruntime
flask
pillow
ultralytics
torch
psutil
```

## Penggunaan

### Webcam real-time
```bash
python oncam.py
# Tekan 'q' untuk keluar; ringkasan performa dicetak di terminal.
```

### CLI gambar
```bash
python image_detection.py "path/to/image.jpg"
python image_detection.py "path/to/folder"
python image_detection.py   # mode interaktif
```

### Web
```bash
python simple_app.py   # atau python app.py
# Buka http://localhost:5000
```

## Konfigurasi (env)

- `DETECTION_LABEL_SET` = `custom` (default) | `coco`
- `DETECTION_MODEL_PATH` = path ke file model

## Testing

```bash
python -m pytest tests/
```

## Catatan Performa

Input di-resize ke 320×320 via letterbox untuk menyeimbangkan kecepatan & akurasi. Inference diukur dengan `time.perf_counter()`. CPU/RAM diukur per-frame via psutil (opsional; jika tidak terpasang, tampil N/A).