"""Unduh file IDX yang dibaca aplikasi Eksperimen JST."""

from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from jst_data import ROOT, read_idx, read_partition

SOURCES = {
    "mnist": "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "fashion_mnist": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "kmnist": "https://codh.rois.ac.jp/kmnist/dataset/kmnist/",
}
PARTITIONS = {"train": 60_000, "t10k": 10_000}
FILES = {"images-idx3-ubyte": "images", "labels-idx1-ubyte": "labels"}


def download(base_url, directory, stem, kind, count):
    filename = stem + ".gz"
    target = directory / filename
    if target.is_file():
        return
    with TemporaryDirectory(dir=directory) as scratch:
        partial = Path(scratch) / filename
        print(f"Mengunduh {directory.name}/{filename}", flush=True)
        with urlopen(base_url + filename, timeout=45) as response, partial.open("wb") as output:
            copyfileobj(response, output)
        if len(read_idx(stem, kind, partial.parent)) != count:
            raise ValueError(f"Jumlah sampel tidak sesuai pada {filename}")
        partial.replace(target)


def main():
    for dataset, url in SOURCES.items():
        folder = ROOT / "data" / dataset
        folder.mkdir(parents=True, exist_ok=True)
        for partition, count in PARTITIONS.items():
            for suffix, kind in FILES.items():
                download(url, folder, f"{partition}-{suffix}", kind, count)
            read_partition(partition, dataset)
        print(f"{dataset} siap digunakan.", flush=True)


if __name__ == "__main__":
    main()
