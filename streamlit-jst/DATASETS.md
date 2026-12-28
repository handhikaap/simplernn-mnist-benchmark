# Sumber dataset JST

Keempat dataset memakai citra grayscale 28 × 28 dalam format IDX dan disimpan sebagai empat berkas gzip per dataset. Setiap folder berisi citra dan label partisi train resmi dengan 60.000 sampel, serta citra dan label test resmi dengan 10.000 sampel.

| Folder | Dataset dan sumber |
| --- | --- |
| `mnist/` | Digit tulisan tangan. [Dataset MNIST di Kaggle](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) |
| `fashion_mnist/` | 10 kategori fesyen. [Fashion-MNIST di Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist), [sumber file Zalando](https://github.com/zalandoresearch/fashion-mnist#get-the-data) |
| `kmnist/` | 10 kelas karakter Kuzushiji. [Sumber file resmi Kuzushiji-MNIST](https://github.com/rois-codh/kmnist#kuzushiji-mnist) |

| `kannada_mnist/` | Digit tulisan tangan Kannada. [Sumber Kannada-MNIST resmi](https://github.com/vinayprabhu/Kannada_MNIST) |

Nama berkas yang dibaca pada tiap folder adalah `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, dan `t10k-labels-idx1-ubyte.gz`. Normalisasi dilakukan saat dataset dibaca.

Untuk Kannada-MNIST, skrip persiapan memakai partisi latih dan uji berlabel dari rilis resmi. Nama berkas rilis disesuaikan ke nama IDX di atas saat disimpan.
