# Eksperimen JST dengan Streamlit

Aplikasi ini membandingkan MLP, LSTM, CNN, dan Simple RNN pada empat dataset citra grayscale 28 × 28 dengan 10 kelas. Dataset dan arsitektur dapat dipilih secara independen.

| Anggota | Dataset usulan | Arsitektur |
| --- | --- | --- |
| Samuel Tambunan | MNIST | Multi-Layer Perceptron (MLP) |
| Karen Anggelia Pasaribu | Kannada-MNIST | Long Short-Term Memory (LSTM) |
| Ilham Rizky Fauli | Fashion-MNIST | Convolutional Neural Network (CNN) |
| Handhika Adhitya Pranata | Kuzushiji-MNIST (KMNIST) | Simple Recurrent Neural Network (Simple RNN) |

## Menjalankan aplikasi

Gunakan Python 3.12. Perintah berikut dijalankan di PowerShell.

```powershell
git clone --branch jst-streamlit-samuel https://github.com/handhikaap/simplernn-mnist-benchmark.git
cd .\simplernn-mnist-benchmark\streamlit-jst
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka alamat yang tampil di terminal. Skrip `prepare_data.py` mengunduh dan memvalidasi berkas IDX resmi di `data/`. Untuk menyiapkan satu dataset, gunakan `.\.venv\Scripts\python.exe prepare_data.py --dataset kannada_mnist` atau pilih kunci lain dari [daftar sumber dataset](DATASETS.md).

- **Arsitektur & pelatihan** menampilkan visualisasi interaktif yang mengikuti susunan layer, jumlah unit atau filter, serta aktivasi yang dipilih. Optimizer, learning rate, epoch, batch size, dan seed dapat diatur. Nilai awal pelatihan aplikasi dapat berbeda dari konfigurasi percobaan laporan.
- **Hasil** menampilkan metrik evaluasi, kurva pembelajaran, dan matriks konfusi.
- **Perbandingan** menampilkan konfigurasi dengan macro-F1 validasi terbaik per arsitektur pada dataset yang dipilih.
- **Riwayat** menampilkan eksperimen tersimpan dan menyediakan ekspor ringkasan ke CSV. **Sampel uji** menampilkan prediksi dari checkpoint yang sedang ditinjau.

## Hasil laporan kelompok

Setiap arsitektur diuji dengan enam konfigurasi pada empat dataset, sehingga ada 24 percobaan per anggota dan **96 percobaan Streamlit**. Data resmi dibagi menjadi 54.000 citra latih dan 6.000 citra validasi. Evaluasi akhir memakai 10.000 citra dari partisi uji resmi. Eksperimen laporan menggunakan seed 42, tiga epoch, batch size 256, dan `CrossEntropyLoss`. Variasi yang diuji mencakup lebar layer, fungsi aktivasi, optimizer, dan learning rate.

Model terpilih berdasarkan **macro-F1 validasi**. Loss validasi menjadi pemecah seri. Akurasi uji dihitung pada checkpoint terpilih.

| Dataset | Konfigurasi terbaik | Macro-F1 validasi | Akurasi uji |
| --- | --- | ---: | ---: |
| MNIST | CNN E6 | 97,83% | 98,13% |
| Kannada-MNIST | CNN E6 | 98,55% | 95,02% |
| Fashion-MNIST | CNN E6 | 88,53% | 86,71% |
| Kuzushiji-MNIST (KMNIST) | CNN E6 | 95,84% | 88,74% |

Untuk membuka hasil di aplikasi tanpa melatih ulang, unduh `experiments.sqlite3` dari [folder hasil Streamlit di Google Drive](https://drive.google.com/drive/folders/1gVuWlOArkDvTZKacCFnVI0bl2744DCPk). Hentikan Streamlit, simpan salinan database lokal yang sudah ada bila perlu, lalu letakkan file unduhan di `streamlit-jst/results/experiments.sqlite3`. Jalankan Streamlit dan pilih **Perbandingan → Seluruh riwayat** pada versi GitHub. Rincian tiap percobaan dapat dibuka di tab **Riwayat**.

## Menjalankan benchmark acuan

```powershell
.\.venv\Scripts\python.exe benchmark.py --group --resume --seed 42
```

Perintah tersebut menjalankan **16 kombinasi acuan** dengan satu konfigurasi untuk setiap pasangan arsitektur dan dataset. Hasil acuan tersedia di [benchmark_4x4.csv](benchmark_4x4.csv). Ke-96 percobaan laporan mencakup 16 percobaan acuan dan 80 percobaan lanjutan. Untuk mengulang benchmark awal MLP pada MNIST saja, jalankan `.\.venv\Scripts\python.exe benchmark.py`.

## Mengunggah dataset CSV

Pilih **Unggah CSV** pada pilihan dataset. Gunakan CSV UTF-8 dengan satu baris header, satu kolom label, dan 784 kolom piksel numerik yang diurutkan per baris citra. Pemisah dapat berupa koma atau titik koma. Piksel dapat memakai skala 0–255 atau 0–1 secara konsisten dalam satu file. Dataset harus berisi minimal dua kelas dan minimal tiga sampel per kelas. Aplikasi membagi data per kelas dengan proporsi latih, validasi, dan uji yang mendekati 70%, 10%, dan 20%.
