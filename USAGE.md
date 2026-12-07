# 🎯 Deteksi Objek - Upload Gambar

**✅ STATUS: Upload Gambar SUDAH BERFUNGSI DENGAN BAIK!**

---

## 🚀 Mulai Sekarang - 30 Detik Setup

### CARA TERMUDAH (Simple Version)

```bash
# 1. Install dependencies (hanya sekali)
pip install flask opencv-python numpy onnxruntime

# 2. Jalankan
python simple_app.py

# 3. Buka browser ke:
http://localhost:5000
```

**Kemudian:**

- Drag & drop gambar
- Atau klik "Pilih Gambar"
- Tunggu hasil deteksi ✨

---

## 📦 Versi-Versi Tersedia

| Versi         | File                 | Penggunaan        | Terbaik Untuk       |
| ------------- | -------------------- | ----------------- | ------------------- |
| ⭐ **Simple** | `simple_app.py`      | Web + Drag&Drop   | Daily use, Testing  |
| 🎨 **Full**   | `app.py`             | Web + Advanced UI | Production, Demo    |
| 🖥️ **CLI**    | `image_detection.py` | Terminal/Batch    | Automation, Scripts |
| 📹 **Webcam** | `oncam.py`           | Real-time         | Live Detection      |

---

## 🔧 Instalasi

### Requirements

```bash
pip install -r requirements.txt
```

### File Structure

```
Kamera deteksi/
├── simple_app.py           ← Jalankan ini! (paling sederhana)
├── app.py                  ← Alternatif (full featured)
├── image_detection.py      ← CLI version
├── oncam.py                ← Webcam real-time
├── templates/
│   ├── simple.html
│   └── index.html
├── model/
│   └── yolov8.onnx        ← Model file (HARUS ADA!)
├── requirements.txt
└── README.md
```

---

## 📖 Cara Pakai

### 1️⃣ Web Version (REKOMENDASI)

**Simple (Paling Mudah):**

```bash
python simple_app.py
# Buka: http://localhost:5000
```

**Full Featured:**

```bash
python app.py
# Buka: http://localhost:5000
```

**Fitur:**

- ✅ Drag & drop atau click untuk upload
- ✅ Preview gambar asli + hasil deteksi
- ✅ Lihat daftar objek yang terdeteksi
- ✅ Support: JPG, PNG, BMP, TIFF
- ✅ Max size: 50MB

---

### 2️⃣ Command Line Version

**Interactive Mode:**

```bash
python image_detection.py
# Pilih: 1 (file) atau 2 (folder)
```

**Direct Mode:**

```bash
# Single file
python image_detection.py "path/to/photo.jpg"

# Batch (semua gambar dalam folder)
python image_detection.py "path/to/folder"
```

**Output:**

- Hasil disimpan di folder `output/`
- Format: `filename_detected.jpg`

---

### 3️⃣ Webcam Real-Time

```bash
python oncam.py
# Tekan 'q' untuk keluar
```

---

## ⚙️ Konfigurasi

### Ubah Confidence Threshold

Buka `simple_app.py` atau `app.py`, cari:

```python
if score > 0.5:  # ← Ubah 0.5 ke nilai lain (0.0-1.0)
```

### Ubah Port (kalau 5000 sudah digunakan)

Buka file `.py`, baris terakhir:

```python
app.run(debug=True, port=5001)  # ← Ganti 5000 ke port lain
```

### Ubah Daftar Kelas

Di semua file (simple_app.py, app.py, oncam.py):

```python
classNames = [
    "Algi",        # ← Ubah sesuai kebutuhan
    "Anin",
    "DaffaTuf",
    # ... dst
]
```

---

## 🐛 Troubleshooting

### ❌ "Model not found"

```
Solusi: Pastikan file ada di:
model/yolov8.onnx

Jika belum ada:
- Unduh model dari sumber
- Atau periksa lokasi folder yang benar
```

### ❌ "Port 5000 already in use"

```python
# Buka simple_app.py atau app.py, ubah port:
app.run(debug=True, port=5001)
```

### ❌ "ModuleNotFoundError: No module named 'flask'"

```bash
pip install flask
# atau
pip install -r requirements.txt
```

### ❌ Upload tidak menampilkan hasil

1. **Check Browser Console** (F12 → Console tab)
   - Ada red error messages?
2. **Check Network tab** (F12 → Network tab)
   - Status POST request ke `/upload` atau `/api/upload` apa?
   - Response ada data base64?
3. **Check Python Terminal**
   - Ada error message?

### ❌ Gambar tidak terdeteksi

- Model mungkin tidak dilatih untuk objek tersebut
- Coba gambar lain
- Sesuaikan `confidence > 0.5` ke nilai lebih rendah (0.3, 0.4)

---

## 📊 Testing

### Test dengan Gambar Lokal

```bash
# Upload file lokal via CLI
python image_detection.py "./path/ke/gambar.jpg"
```

### Test dengan Test Image

```bash
python -c "
import cv2
import numpy as np
img = np.ones((320, 320, 3), np.uint8) * 200
cv2.rectangle(img, (50,50), (150,150), (0,255,0), 3)
cv2.imwrite('test.jpg', img)
print('Created: test.jpg')
"

# Kemudian upload test.jpg dari web
```

---

## 🎯 Perbandingan

| Fitur          | Simple   | Full    | CLI     |
| -------------- | -------- | ------- | ------- |
| Web UI         | ✅       | ✅      | ❌      |
| Drag&Drop      | ✅       | ✅      | ❌      |
| Batch Process  | ❌       | ❌      | ✅      |
| Detail Results | ⭐       | ⭐⭐⭐  | ⭐⭐    |
| Performa       | ⚡       | ⚡      | ⚡⚡    |
| Setup          | Tercepat | Standar | Standar |

---

## 💡 Tips

1. **Kualitas Gambar**: Resolusi lebih besar = deteksi lebih baik
2. **Ukuran File**: Max 50MB
3. **Format**: JPG/PNG recommended (lebih cepat)
4. **Confidence**: Lebih rendah = lebih banyak deteksi (tapi false positive)
5. **Server**: Jangan tutup terminal saat server berjalan

---

## 📞 Support

**Masalah?**

1. Check troubleshooting section di atas
2. Baca terminal output (ada error message)
3. Lihat browser console (F12)
4. Coba port berbeda

---

## 📝 Requirements

```
flask>=2.0.0
opencv-python>=4.5.0
numpy>=1.19.0
onnxruntime>=1.9.0
pillow>=8.0.0
```

Install sekaligus:

```bash
pip install -r requirements.txt
```

---

**Versi: 2.0 | Upload Status: ✅ Working | Last Updated: 2026-06-25**
