# Eksperimen JST

Aplikasi Streamlit membandingkan **MLP**, **CNN**, **Simple RNN**, dan **LSTM** pada dataset citra 28 × 28. Dataset dan arsitektur dipilih secara independen.

| Anggota | Dataset | Arsitektur utama |
| --- | --- | --- |
| Samuel Tambunan | MNIST | MLP |
| Ilham Rizky Fauli | Fashion-MNIST | CNN |
| Handhika Adhitya Pranata | Kuzushiji-MNIST (KMNIST) | Simple RNN |
| Karen Anggelia Pasaribu | Kannada-MNIST | LSTM |

## Menjalankan aplikasi

Gunakan Python 3.12. Dari PowerShell di folder `streamlit-jst`, buat lingkungan virtual dan pasang dependensi jika belum tersedia.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka alamat yang muncul di terminal. Skrip `prepare_data.py` mengunduh empat dataset resmi ke folder `data/` dan memvalidasi file IDX. Jalankan skrip sebelum membuka aplikasi. Untuk satu dataset, gunakan `python prepare_data.py --dataset kannada_mnist` atau kunci dataset lain di [DATASETS.md](DATASETS.md).

1. Pilih **Dataset anggota** dan **Arsitektur JST**. Aplikasi menampilkan contoh citra uji dan jumlah data tiap partisi.
2. Buka **Arsitektur & pelatihan** untuk mengubah lapisan, aktivasi, optimizer, learning rate, epoch, batch size, dan seed. Grafik interaktif mengikuti konfigurasi aktif. Nilai awal MLP, CNN, dan Simple RNN memakai SGD, learning rate 0,01, 20 epoch, dan batch 32. Nilai awal LSTM mengikuti benchmark kelompok dengan Adam, learning rate 0,001, tiga epoch, dan batch 256. Keduanya menggunakan seed 42.
3. Buka **Hasil** untuk melihat metrik, ringkasan analisis, kurva latih dan validasi, serta matriks konfusi. **Perbandingan** menampilkan hasil benchmark kelompok atau seluruh riwayat pada dataset yang dipilih. Pilih **Benchmark kelompok 4 × 4** untuk melihat rangkaian yang digunakan dalam tabel laporan. **Sampel uji** menampilkan prediksi dari checkpoint yang sedang dilihat. Untuk menyimpan hasil ke PDF, cetak halaman saat tab **Hasil** aktif.
4. Buka **Riwayat** untuk melihat eksperimen sebelumnya atau mengunduh ringkasan hasil ke CSV. Rincian, metrik, seed, dan checkpoint disimpan di `results/experiments.sqlite3` dan tetap tersedia setelah aplikasi ditutup.

Dataset resmi memakai 54.000 citra untuk train, 6.000 untuk validasi, dan 10.000 untuk test. Pemilihan checkpoint dan konfigurasi terbaik memakai macro-F1 validasi, dengan loss validasi sebagai pemecah seri. Mulai pelatihan dari aplikasi atau jalankan benchmark untuk mengisi riwayat eksperimen.

## Mengunggah dataset CSV

Pilih **Unggah CSV** dari pilihan dataset. Gunakan CSV UTF-8 dengan satu baris header, satu kolom label, dan 784 kolom piksel numerik. Piksel disusun dari kiri ke kanan lalu dari atas ke bawah. Pemisah bisa koma atau titik koma. Pilih kolom label setelah mengunggah file.

Piksel dapat berskala 0–255 atau sudah dinormalisasi ke 0–1. Gunakan satu skala yang sama dalam satu file. Dataset harus berisi setidaknya dua kelas dan minimal tiga sampel per kelas. Aplikasi membagi data per kelas menjadi train, validasi, dan test dengan proporsi mendekati 70%, 10%, dan 20%. Proporsi dapat disesuaikan oleh pembagian untuk memastikan setiap kelas terwakili, terutama pada CSV kecil.

## Menjalankan benchmark di terminal

```powershell
.\.venv\Scripts\python.exe benchmark.py
```

Perintah ini mengulang benchmark MLP 784–64–10 pada MNIST dan memperbarui berkas benchmark Samuel di `results/`. Jalankan `python benchmark.py --group` dengan Python lingkungan virtual untuk menambah 16 kombinasi model dan dataset ke riwayat dengan Adam, learning rate 0,001, tiga epoch, dan batch 256. Tambahkan `--resume` untuk melanjutkan kombinasi yang belum selesai dengan seed yang sama. Kedua perintah menerima `--seed`, misalnya `python benchmark.py --seed 123`. Gunakan dataset, konfigurasi, seed, dan lingkungan komputasi yang sama saat mengulang pelatihan.

Untuk memilih pasangan awal sesuai anggota, simpan `project_profile.json` di folder aplikasi dengan isi seperti `{"dataset": "kannada_mnist"}`. Aplikasi menyediakan pilihan dataset dan arsitektur secara independen.

Snapshot 16 hasil benchmark kelompok tercatat di [benchmark_4x4.csv](benchmark_4x4.csv).

Sumber dataset dan lokasi file tersedia di [DATASETS.md](DATASETS.md).
