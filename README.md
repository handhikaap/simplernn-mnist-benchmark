# Eksperimen Jaringan Syaraf Tiruan

Aplikasi Streamlit proyek kelompok membandingkan **MLP, LSTM, CNN, dan Simple RNN** pada **MNIST, Kannada-MNIST, Fashion-MNIST, dan Kuzushiji-MNIST (KMNIST)**. Setiap anggota menguji enam konfigurasi arsitekturnya pada empat dataset, dengan **24 percobaan per anggota dan 96 percobaan Streamlit** untuk laporan kelompok.

- [Panduan instalasi, penggunaan, dan hasil Streamlit](streamlit-jst/README.md)
- [Dataset dan sumber unduhan](streamlit-jst/DATASETS.md)
- [Dokumentasi pengumpulan UAS JST](https://drive.google.com/drive/folders/1iVA4SUhk3LcynODTTZaYj7Sin2ubDiwA)

## Studi Simple RNN pada tiga dataset

Projek mata kuliah **Jaringan Syaraf Tiruan (JST)** yang mengimplementasikan, mengoptimalkan, dan mengevaluasi arsitektur **Simple Recurrent Neural Network (Simple RNN / Elman RNN)** pada tiga dataset citra grayscale `28×28` (10 kelas), lengkap dengan visualisasi otomatis, **REST API (FastAPI)**, **Landing Page Interaktif**, dan generator **Dokumen Laporan Akademik (`.docx`)**.

---

### Pembagian Kelompok

| No | Nama Anggota | Dataset Usulan | Arsitektur JST | Sumber Dataset |
|---:|---|---|---|---|
| 1 | Samuel Tambunan | MNIST | Multi-Layer Perceptron (MLP) | [Kaggle MNIST](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) |
| 2 | Ilham Rizky Fauli | Fashion-MNIST | Convolutional Neural Network (CNN) | [Kaggle Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist) |
| 3 | **Handhika Adhitya Pranata** | **Kuzushiji-MNIST (KMNIST)** | **Simple Recurrent Neural Network (Simple RNN)** | [GitHub KMNIST](https://github.com/rois-codh/kmnist) |

---

### Ringkasan Hasil Terbaik Simple RNN (`E6_BiRNN_2L_AdamW_Tuned`)

Diperoleh melalui 18 eksperimen sistematis (`E1`–`E6` × 3 dataset, 15 epoch, batch size 128, GPU NVIDIA GeForce RTX 3050 Ti):

| Dataset | Model Terbaik | Parameter | Val Acc | Test Acc | Macro F1 | Waktu Train (15 ep) |
|---|---|---:|---:|---:|---:|---:|
| **MNIST** | `E6_BiRNN_2L_AdamW_Tuned` | 173.962 | 98.73% | **98.81%** | 98.80% | 70.25s |
| **Fashion-MNIST** | `E6_BiRNN_2L_AdamW_Tuned` | 173.962 | 90.18% | **89.76%** | 89.75% | 49.34s |
| **Kuzushiji-MNIST (KMNIST)** | `E6_BiRNN_2L_AdamW_Tuned` | 173.962 | 96.33% | **91.07%** | 91.07% | 49.65s |

#### Ringkasan Evolusi Eksperimen (`E1` → `E6`)
- **`E1_Baseline_SGD_Tanh_64`** (`6.666` params): Baseline 1-layer, 64 unit, `tanh`, `SGD`, tanpa gradient clipping → terjadi *exploding gradient* di Fashion-MNIST (`61.99%`) & KMNIST (`62.19%`).
- **`E2_Adam_Tanh_64`** (`6.666` params): Ganti `SGD` → `Adam` + `grad_clip=1.0` → langsung stabil & melonjak drastis (`95.22%`, `83.68%`, `76.89%`).
- **`E3_Adam_ReLU_64`** (`6.666` params): Uji aktivasi `tanh` → `relu` → unggul tipis di MNIST (`95.58%`) & Fashion-MNIST (`84.12%`), tetapi `tanh` lebih unggul di KMNIST (`76.89%` vs `75.96%`).
- **`E4_RMSprop_Tanh_128`** (`21.514` params): Perbesar kapasitas `64 → 128` unit + `RMSprop` → KMNIST naik `+6.82%` (`83.71%`).
- **`E5_Stacked2L_Adam_Tanh_128`** (`54.794` params): 2-Layer bertumpuk + Standardisasi Z-score + `LayerNorm` + `Dropout 0.2` + `ReduceLROnPlateau` → (`98.32%`, `87.48%`, `88.55%`).
- **`E6_BiRNN_2L_AdamW_Tuned`** (`173.962` params): Bidirectional 2-Layer Simple RNN + FC Head (`256→128→10`) + `AdamW` + `CosineAnnealingLR` + `Label Smoothing 0.05` → **terbaik di seluruh dataset**.

---

### Struktur Folder & Penjelasan Isi Setiap File

```text
Jst/
├── data/                             # Dataset mentah lokal (di-ignore Git, otomatis diunduh via prepare_datasets.py)
│   ├── MNIST/
│   ├── FashionMNIST/
│   └── KMNIST/
│
├── src/                              # Modul kode inti (modular & reusable)
│   ├── __init__.py                   # Penanda package Python untuk folder src
│   ├── data_loader.py                # Load 3 dataset, konversi TensorDataset, normalisasi/standardisasi, split Train/Val/Test
│   ├── models.py                     # Definisi arsitektur SimpleRNNClassifier (nn.RNN) & fungsi hitung parameter
│   └── trainer.py                    # Engine training (BPTT, grad clip, optimizer, scheduler), validasi, testing, & metrik
│
├── web/                              # Frontend Landing Page Interaktif (HTML/CSS/JS murni)
│   ├── index.html                    # Struktur halaman: Hero, KPI, Live Demo 3 Mode, Tabel 18 Eksperimen, Galeri Grafik
│   ├── style.css                     # Styling tema modern dark-slate & responsif
│   └── app.js                        # Integrasi fetch API ke FastAPI, kanvas gambar, upload file, & lightbox zoom
│
├── results/                          # Seluruh output hasil eksperimen
│   ├── figures/                      # 11 gambar visualisasi (.png): sampel citra, distribusi kelas, diagram arsitektur, kurva, confusion matrix
│   ├── metrics/                      # Rekap angka eksperimen (.csv & .json)
│   └── models/                       # Bobot model Simple RNN terbaik untuk 3 dataset (.pth)
│
├── report/                           # Dokumen laporan akhir
│   └── Laporan_SimpleRNN_Handhika.docx  # Laporan lengkap standar makalah akademik (A4, Times New Roman, 10 tabel, 11 gambar)
│
├── prepare_datasets.py               # [Tahap 1] Unduh, verifikasi 3 dataset, & buat visualisasi sampel/distribusi kelas
├── run_experiments.py                # [Tahap 2] Jalankan 18 eksperimen (E1–E6 × 3 dataset) & simpan model terbaik (.pth)
├── generate_visualizations.py        # [Tahap 3] Generate diagram arsitektur, kurva training, confusion matrix, & grafik parameter/waktu
├── api_server.py                     # [Tahap 4] Server FastAPI REST API + penyaji Landing Page web/
├── generate_report.py                # [Tahap 5] Generate dokumen laporan Word (.docx) otomatis dari hasil eksperimen
├── requirements.txt                  # Daftar library Python yang dibutuhkan
├── .gitignore                        # Aturan file/folder yang tidak ikut di-push ke GitHub
└── README.md                         # Dokumentasi utama projek
```

---

### Alur Kerja Program (Pipeline End-to-End)

```text
[1] prepare_datasets.py ──► Unduh & verifikasi MNIST, Fashion-MNIST, KMNIST (data/) + plot sampel
            │
            ▼
[2] run_experiments.py  ──► Panggil src/data_loader.py + src/models.py + src/trainer.py
            │               Latih E1–E6 pada 3 dataset (15 epoch, batch 128)
            │               Simpan metrik (results/metrics/) & bobot terbaik (results/models/*.pth)
            ▼
[3] generate_visualizations.py ──► Baca results/metrics/ ──► Generate 7 grafik & diagram arsitektur (results/figures/)
            │
            ▼
[4] api_server.py       ──► Muat model .pth & web/ ──► Jalankan REST API + Landing Page di http://127.0.0.1:8000
            │
            ▼
[5] generate_report.py  ──► Gabungkan metrik & seluruh 11 gambar ──► report/Laporan_SimpleRNN_Handhika.docx
```

---

### Cara Instalasi & Menjalankan

#### 1. Clone Repository & Install Dependensi
```bash
git clone <url-repository-github-kamu>
cd Jst
pip install -r requirements.txt
```
> **Catatan GPU:** Projek ini diuji menggunakan **Python 3.13 + PyTorch 2.6.0 (CUDA 12.4)** pada NVIDIA RTX 3050 Ti, namun tetap berjalan normal di CPU apabila CUDA tidak tersedia.

#### 2. Jalankan Berdasarkan Kebutuhan

##### Opsi A — Langsung Jalankan Aplikasi Web & REST API (Tanpa Training Ulang)
Karena bobot model terbaik (`.pth`) dan metrik sudah disertakan di `results/`, kamu hanya perlu menyiapkan dataset (untuk fitur sampel acak) lalu menjalankan server:
```bash
python prepare_datasets.py
python api_server.py
```
Buka di browser:
- **Landing Page Interaktif:** `http://127.0.0.1:8000`
- **Dokumentasi Swagger API:** `http://127.0.0.1:8000/docs`

##### Opsi B — Jalankan Seluruh Pipeline dari Nol (Tahap 1 sampai Tahap 5)
```bash
# Tahap 1: Unduh & verifikasi 3 dataset
python prepare_datasets.py

# Tahap 2: Jalankan 18 eksperimen Simple RNN (E1–E6 × 3 dataset)
python run_experiments.py

# Tahap 3: Buat seluruh diagram arsitektur & grafik evaluasi
python generate_visualizations.py

# Tahap 4: Jalankan REST API & Landing Page
python api_server.py

# Tahap 5 (Opsional): Generate ulang laporan Word (.docx)
python generate_report.py
```

---

### Daftar Endpoint REST API (`api_server.py`)

| Method | Endpoint | Deskripsi |
|---|---|---|
| `GET` | `/` | Menampilkan Landing Page interaktif (`web/index.html`) |
| `GET` | `/api/health` | Status server, perangkat (CUDA/CPU), dan daftar dataset aktif |
| `GET` | `/api/summary` | Ringkasan seluruh 18 eksperimen dan 3 model terbaik |
| `GET` | `/api/sample/{dataset}` | Mengambil 1 sampel uji acak (`mnist`, `fashion_mnist`, atau `kmnist`) + hasil prediksi live |
| `POST` | `/api/predict` | Menerima gambar Base64 (dari kanvas / upload), resize `28×28`, dan mengembalikan prediksi Top-5 kelas + waktu inferensi (ms) |
| `GET` | `/figures/{filename}` | Mengakses gambar visualisasi & diagram arsitektur hasil eksperimen |
| `GET` | `/docs` | Dokumentasi interaktif Swagger UI bawaan FastAPI |
