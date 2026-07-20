# Klasifikasi Sampah Organik dan Anorganik pada Tempat Sampah di Perumahan Menggunakan YOLOv8 dan EfficientNet

![Python](https://img.shields.io/badge/python-3.10+-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19-orange?logo=tensorflow)
![YOLOv8](https://img.shields.io/badge/YOLOv8-8.3-red?logo=ultralytics)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45-FF4B4B?logo=streamlit)
![GitHub last commit](https://img.shields.io/github/last-commit/rizky-rmdhn/sampah-klasifikasi-YOLOv8-dan-EfficientNet)
![GitHub repo size](https://img.shields.io/github/repo-size/rizky-rmdhn/sampah-klasifikasi-YOLOv8-dan-EfficientNet)
[![Hak Cipta](https://img.shields.io/badge/Hak%20Cipta-EC002025147393-green)](https://pdki-indonesia.dgip.go.id/detail/EC002025147393)

An end-to-end Computer Vision system for real-time waste detection and categorization in residential waste bins.

---

## 📌 Tentang Penelitian
Penumpukan sampah campuran di kawasan perumahan menjadi isu lingkungan yang krusial akibat rendahnya pemilahan mandiri dari sumbernya. Inspeksi manual oleh petugas juga tidak efisien serta berisiko bagi kesehatan. 

Proyek ini mengusulkan **TrashSCAN**: sebuah sistem cerdas berbasis *Deep Learning* yang mengintegrasikan dua arsitektur state-of-the-art secara sekuensial (pipeline):
1. **YOLOv8** sebagai *object detector* untuk melokalisasi koordinat spasial (`bounding box`) dari objek sampah di dalam tempat sampah dari sudut pandang atas (*top-down view*).
2. **EfficientNet-B0** sebagai *feature extractor* dan pengklasifikasi biner (*classifier*) untuk menentukan jenis material sampah apakah termasuk kategori **Organik** atau **Anorganik**.

Sistem akhir diimplementasikan ke dalam antarmuka web interaktif menggunakan framework **Streamlit**.

---

## 🚀 Alur Kerja Sistem (Pipeline)

Sistem memproses gambar dari hulu ke hilir menggunakan mekanisme inferensi beruntun:
1. **Input Citra**: Pengguna mengunggah foto tempat sampah melalui web app.
2. **Object Detection**: Model YOLOv8 memindai gambar utuh untuk mencari wilayah objek sampah (Region of Interest / ROI).
3. **Cropping & Preprocessing**: Wilayah objek di-crop secara otomatis, disesuaikan dimensinya (resized menjadi 224x224 piksel), dan dikonversi menjadi matriks tensor sesuai standar normalisasi ImageNet.
4. **Classification**: Gambar potongan (cropped) dianalisis oleh EfficientNet-B0 untuk memprediksi probabilitas materialnya.
5. **Output**: Web app menampilkan visualisasi bounding box, label kelas akhir (Organik/Anorganik), serta tingkat keyakinan (confidence score).

---

## 📊 Dataset & Pra-pemrosesan

Eksperimen menggunakan gabungan data primer (lapangan nyata) dan sekunder (publik):
* **Model Deteksi (YOLOv8)**: 6.396 citra utuh (6.000 TACO Dataset + 396 Data Lapangan Primer).
* **Model Klasifikasi (EfficientNet)**: 22.564 citra potongan (12.565 Sampah Organik + 9.999 Sampah Anorganik).

### Tahapan Preprocessing & Augmentasi:
* **YOLOv8**: Auto-orient, Resize ke 512x512 piksel, konversi ke Grayscale (agar model fokus pada fitur kontur/geometri objek), serta augmentasi berupa *Horizontal Flip*, *Rotation*, *Saturation*, dan *Exposure*.
* **EfficientNet-B0**: Resize ke 224x224 piksel dengan mempertahankan ruang warna RGB (karena warna/tekstur sangat vital untuk membedakan material), normalisasi ImageNet, serta augmentasi dinamis (*on-the-fly*) via PyTorch (*Random Horizontal Flip*, *Random Rotation*).

---

## 📈 Hasil Eksperimen & Performa Model

### 1. Model Deteksi Objek (YOLOv8)
Dilatih selama 50 epoch dan menunjukkan tren konvergensi loss yang stabil:
* **Precision**: 62%
* **mAP50**: 47%
* *Catatan*: Model memiliki tantangan minor berupa kerentanan terhadap *ghost detection* (salah mendeteksi latar belakang kosong tempat sampah sebagai sampah).

<p align="center">
  <img src="docs/images/results.png" alt="Training Curves" width="600">
</p>

### 2. Model Klasifikasi (EfficientNet-B0)
Dilatih selama 10 epoch menggunakan framework PyTorch dengan Optimizer Adam dan akselerasi GPU:
* **Akurasi Pengujian (Test Set)**: 96%
* **Akurasi Pelatihan (Training Set)**: 99.03%
* **Classification Report**:
  | Kategori | Precision | Recall | F1-Score |
  | :--- | :---: | :---: | :---: |
  | **Organik** | 0.97 | 0.96 | 0.96 |
  | **Anorganik** | 0.95 | 0.97 | 0.96 |

Sistem menunjukkan nilai variasi generalisasi yang wajar (*Acceptable Variance*) dengan gap performa yang sangat kecil (3.03%), menandakan model bebas dari fenomena *severe overfitting*.

<p align="center">
  <img src="docs/images/confusion_matrix.png" alt="CM" width="600">
</p>
---

## 💻 Fitur Aplikasi Web (TrashSCAN)

Aplikasi berbasis web **TrashSCAN** menyediakan antarmuka pengguna interaktif yang meliputi:
* **Panel Pengaturan Inferensi (Sidebar)**: Penyesuaian dinamis untuk *Confidence Threshold*, *IoU Threshold*, dan jumlah *Maksimum Deteksi*.
* **Panel Komparasi Visual**: Menampilkan citra asli berdampingan langsung dengan citra hasil prediksi model.
* **Panel Hasil Analisis**: Ringkasan interaktif dalam bentuk metrik jumlah total objek yang berhasil terdeteksi serta rincian klasifikasi per kategori sampah.

---

## 🖥️ TrashSCAN CLI

Selain web app, proyek ini juga punya **Command-Line Interface (CLI)** buat yang lebih suka kerja di terminal.

### Cara Pake

Buka **CMD** dari folder project:

```cmd
cd C:/Users/rizki/Documents/sampah
trashscan
```

Nanti muncul menu interaktif. Atau langsung pake perintah:

| Perintah | Fungsi |
|---|---|
| `trashscan` | Menu interaktif |
| `trashscan predict <file>` | Deteksi 1 gambar |
| `trashscan batch <folder>` | Proses semua gambar di folder |
| `trashscan web` | Buka web app Streamlit |
| `trashscan --version` | Cek versi |

### Contoh

```cmd
trashscan predict "data/foto.jpg" -o hasil/
trashscan batch ./dataset-lapangan/
trashscan predict sampah.jpeg --conf 0.2
trashscan web
```

### Output CLI

```
╔══════════════════════════════════╗
║        TrashSCAN v1.0           ║
║  Waste Detection & Classification ║
╚══════════════════════════════════╝

  📷 Processing: sampah.jpg
  Hasil Deteksi:
  ──────────────────────────────────────────────
  #   Kategori       Confidence   Posisi
  ──────────────────────────────────────────────
  1   🔴 anorganik    100.0%      (304,177)→(700,599)
  ──────────────────────────────────────────────
  Total: 1 objek  0 Organik  1 Anorganik
  📁 Output: hasil/sampah_result.jpg
```
