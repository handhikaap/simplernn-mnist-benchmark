"""Unduh file IDX yang dibaca aplikasi Eksperimen JST."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from jst_data import ROOT, read_idx, read_partition

SOURCES = {
    "mnist": "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "fashion_mnist": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "kmnist": "https://codh.rois.ac.jp/kmnist/dataset/kmnist/",
    "kannada_mnist": (
        "https://raw.githubusercontent.com/vinayprabhu/Kannada_MNIST/master/data/output_tensors/MNIST_format/"
    ),
}
PARTITIONS = {"train": 60_000, "t10k": 10_000}
FILES = {"images-idx3-ubyte": "images", "labels-idx1-ubyte": "labels"}
KANNADA_FILENAMES = {
    "train-images-idx3-ubyte": "X_kannada_MNIST_train-idx3-ubyte.gz",
    "train-labels-idx1-ubyte": "y_kannada_MNIST_train-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte": "X_kannada_MNIST_test-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte": "y_kannada_MNIST_test-idx1-ubyte.gz",
}


def download(base_url, directory, stem, kind, count, source_filename=None):
    filename = stem + ".gz"
    target = directory / filename
    if target.is_file():
        return
    with TemporaryDirectory(dir=directory) as scratch:
        partial = Path(scratch) / filename
        print(f"Mengunduh {directory.name}/{filename}", flush=True)
        with urlopen(base_url + (source_filename or filename), timeout=45) as response, partial.open("wb") as output:
            copyfileobj(response, output)
        if len(read_idx(stem, kind, partial.parent)) != count:
            raise ValueError(f"Jumlah sampel tidak sesuai pada {filename}")
        partial.replace(target)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SOURCES, help="Unduh satu dataset.")
    args = parser.parse_args()
    for dataset in (args.dataset,) if args.dataset else SOURCES:
        url = SOURCES[dataset]
        filenames = KANNADA_FILENAMES if dataset == "kannada_mnist" else {}
        folder = ROOT / "data" / dataset
        folder.mkdir(parents=True, exist_ok=True)
        for partition, count in PARTITIONS.items():
            for suffix, kind in FILES.items():
                stem = f"{partition}-{suffix}"
                download(url, folder, stem, kind, count, filenames.get(stem))
            read_partition(partition, dataset)
        print(f"{dataset} siap digunakan.", flush=True)


if __name__ == "__main__":
    main()
