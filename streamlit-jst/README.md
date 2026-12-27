# Eksperimen JST

Aplikasi Streamlit membandingkan **MLP**, **CNN**, dan **Simple RNN** pada dataset citra 28 × 28. Dataset dan arsitektur dipilih secara independen.

| Anggota | Dataset | Arsitektur utama |
| --- | --- | --- |
| Samuel Tambunan | MNIST | MLP |
| Ilham Rizky Fauli | Fashion-MNIST | CNN |
| Handhika Adhitya Pranata | Kuzushiji-MNIST (KMNIST) | Simple RNN |

## Menjalankan aplikasi

Gunakan Python 3.12. Dari PowerShell di folder `streamlit-jst`, buat lingkungan virtual dan pasang dependensi jika belum tersedia.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka alamat yang muncul di terminal. Skrip `prepare_data.py` mengunduh tiga dataset resmi ke folder `data/` dan memvalidasi file IDX. Jalankan skrip sebelum membuka aplikasi.

1. Pilih **Dataset anggota** dan **Arsitektur JST**. Buka **Konfigurasi arsitektur** untuk mengubah jumlah hidden layer, jumlah neuron atau filter, dan aktivasi. Grafik interaktif langsung mengikuti konfigurasi.
2. Atur optimizer, learning rate, epoch, batch size, dan random seed pada **Konfigurasi pelatihan aktif**. Tiap eksperimen membuat model baru dengan seed tersebut. Nilai awalnya SGD, learning rate 0,01, 20 epoch, batch size 32, dan seed 42. Data memakai pembagian tetap agar hasil dapat dibandingkan.
3. Buka **Hasil pengujian** untuk melihat konfigurasi tersimpan, metrik, kurva train/validasi, confusion matrix, dan analisis. **Perbandingan** menampilkan hasil terbaik berdasarkan validasi pada dataset yang dipilih. **Sampel dataset** menampilkan prediksi dari checkpoint eksperimen yang sedang dilihat. Untuk menyimpan hasil ke PDF, cetak tab **Hasil pengujian** dari browser.
4. Buka **Riwayat** untuk melihat eksperimen sebelumnya atau mengunduh ringkasan hasil ke CSV. Rincian, metrik, seed, dan checkpoint disimpan di `results/experiments.sqlite3` dan tetap tersedia setelah aplikasi ditutup.

Dataset resmi memakai 54.000 citra untuk train, 6.000 untuk validasi, dan 10.000 untuk test. Pemilihan checkpoint dan konfigurasi terbaik memakai macro-F1 validasi, dengan loss validasi sebagai pemecah seri. Mulai pelatihan dari aplikasi atau jalankan benchmark untuk mengisi riwayat eksperimen.

## Mengunggah dataset CSV

Pilih **Unggah CSV** dari pilihan dataset. Gunakan CSV UTF-8 dengan satu baris header, satu kolom label, dan 784 kolom piksel numerik. Piksel disusun dari kiri ke kanan lalu dari atas ke bawah. Pemisah bisa koma atau titik koma. Pilih kolom label setelah mengunggah file.

Piksel dapat berskala 0–255 atau sudah dinormalisasi ke 0–1. Gunakan satu skala yang sama dalam satu file. Dataset harus berisi setidaknya dua kelas dan minimal tiga sampel per kelas. Aplikasi membagi data per kelas menjadi train, validasi, dan test dengan proporsi mendekati 70%, 10%, dan 20%. Proporsi dapat disesuaikan oleh pembagian untuk memastikan setiap kelas terwakili, terutama pada CSV kecil.

## Mengulang benchmark Samuel di terminal

```powershell
.\.venv\Scripts\python.exe benchmark.py
```

Perintah ini mengulang benchmark MLP 784–64–10 pada MNIST dan memperbarui berkas benchmark Samuel di `results/`. Jalankan `python benchmark.py --group` dengan Python lingkungan virtual untuk menambah sembilan eksperimen pembanding ke riwayat. Kedua perintah menerima `--seed`, misalnya `python benchmark.py --seed 123`. Gunakan dataset, konfigurasi, seed, dan lingkungan komputasi yang sama saat mengulang pelatihan.

Sumber dataset dan lokasi file tersedia di [DATASETS.md](DATASETS.md).
