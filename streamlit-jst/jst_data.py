"""Baca dataset citra dari IDX resmi atau unggahan CSV berlabel."""

from dataclasses import dataclass
import gzip
from io import BytesIO
from pathlib import Path
from struct import unpack

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
MNIST_DIR = ROOT / "data" / "mnist"
MNIST_SOURCE = "https://www.kaggle.com/datasets/hojjatk/mnist-dataset"
CLASSES = tuple(str(digit) for digit in range(10))
SPLIT_SEED = 42
PIXELS = 28 * 28


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    member: str
    source: str
    classes: tuple[str, ...]
    architecture: str


DATASETS = {
    "mnist": DatasetSpec("MNIST", "Samuel Tambunan", MNIST_SOURCE, CLASSES, "MLP"),
    "fashion_mnist": DatasetSpec(
        "Fashion-MNIST", "Ilham Rizky Fauli",
        "https://www.kaggle.com/datasets/zalando-research/fashionmnist",
        ("Kaos/Atasan", "Celana", "Pulover", "Gaun", "Mantel", "Sandal",
         "Kemeja", "Sneaker", "Tas", "Sepatu bot"), "CNN",
    ),
    "kmnist": DatasetSpec(
        "Kuzushiji-MNIST", "Handhika Adhitya Pranata", "https://github.com/rois-codh/kmnist",
        ("お", "き", "す", "つ", "な", "は", "ま", "や", "れ", "を"), "Simple RNN",
    ),
    "kannada_mnist": DatasetSpec(
        "Kannada-MNIST", "Karen Anggelia Pasaribu",
        "https://github.com/vinayprabhu/Kannada_MNIST", CLASSES, "LSTM",
    ),
}


@dataclass
class Split:
    x: torch.Tensor
    y: torch.Tensor


@dataclass
class PreparedDataset:
    train: Split
    validation: Split
    test: Split
    train_indices: np.ndarray
    validation_indices: np.ndarray
    classes: tuple[str, ...] = CLASSES


def read_idx(filename, kind, data_dir=MNIST_DIR):
    path = data_dir / f"{filename}.gz"
    with gzip.open(path, "rb") as stream:
        raw = stream.read()
    if kind == "images":
        magic, count, height, width = unpack(">4I", raw[:16])
        if (magic, height, width) != (2051, 28, 28):
            raise ValueError(f"Header gambar IDX tidak valid: {path.name}")
        return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, height, width)
    magic, count = unpack(">2I", raw[:8])
    if magic != 2049:
        raise ValueError(f"Header label IDX tidak valid: {path.name}")
    return np.frombuffer(raw, dtype=np.uint8, offset=8).reshape(count)


def read_partition(partition, dataset_key="mnist"):
    if partition not in ("train", "t10k"):
        raise ValueError(f"Partisi dataset tidak dikenal: {partition}")
    classes = DATASETS[dataset_key].classes
    path = ROOT / "data" / dataset_key
    images = read_idx(f"{partition}-images-idx3-ubyte", "images", path)
    labels = read_idx(f"{partition}-labels-idx1-ubyte", "labels", path)
    expected = 60000 if partition == "train" else 10000
    if len(images) != expected or len(labels) != expected or labels.max() >= len(classes):
        raise ValueError(f"Jumlah sampel atau label tidak valid: {partition}")
    return images, labels


def to_split(images, labels, divisor=255):
    return Split(
        torch.from_numpy(images.astype(np.float32)).flatten(1).div_(divisor),
        torch.from_numpy(labels.astype(np.int64)),
    )


def prepare_dataset(dataset_key="mnist"):
    images, labels = read_partition("train", dataset_key)
    train, validation = train_test_split(
        np.arange(len(labels)), test_size=0.10, stratify=labels, random_state=SPLIT_SEED
    )
    return PreparedDataset(
        to_split(images[train], labels[train]),
        to_split(images[validation], labels[validation]),
        to_split(*read_partition("t10k", dataset_key)),
        train, validation, DATASETS[dataset_key].classes,
    )


def csv_columns(payload, delimiter):
    columns = pd.read_csv(BytesIO(payload), sep=delimiter, nrows=0, encoding="utf-8-sig").columns
    if len(columns) != PIXELS + 1:
        raise ValueError(f"CSV perlu satu kolom label dan {PIXELS} kolom piksel. "
                         f"Header yang terbaca memiliki {len(columns)} kolom.")
    return tuple(columns)


def prepare_csv(payload, delimiter, label_column, columns):
    pixel_columns = [column for column in columns if column != label_column]
    column_types = dict.fromkeys(pixel_columns, np.float32)
    column_types[label_column] = str
    frame = pd.read_csv(BytesIO(payload), sep=delimiter, encoding="utf-8-sig",
                        dtype=column_types, keep_default_na=False)
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("Jumlah nilai pada baris CSV perlu sama dengan jumlah kolom header.")
    names = frame.pop(label_column).str.strip()
    if names.empty or names.isna().any() or names.eq("").any():
        raise ValueError("Isi setiap label kelas dan sertakan minimal satu baris data.")
    pixels = frame.to_numpy(dtype=np.float32)
    if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 255:
        raise ValueError("Isi setiap piksel dengan angka antara 0 dan 255 tanpa nilai kosong.")
    classes, labels = np.unique(names.to_numpy(dtype=str), return_inverse=True)
    if len(classes) < 2:
        raise ValueError("Dataset perlu minimal dua kelas untuk klasifikasi.")
    counts = np.bincount(labels)
    if counts.min() < 3:
        raise ValueError("Setiap kelas perlu minimal tiga sampel agar hadir pada train, validasi, dan test.")

    # Sisihkan sampel per kelas supaya kelas langka juga muncul di setiap subset.
    rng = np.random.default_rng(SPLIT_SEED)
    groups = np.split(np.argsort(labels, kind="stable"), counts.cumsum()[:-1])
    train_groups, validation_groups, test_groups = [], [], []
    for indices in groups:
        shuffled = rng.permutation(indices)
        validation_count = max(1, round(len(shuffled) * 0.10))
        test_count = max(1, round(len(shuffled) * 0.20))
        boundary = validation_count + test_count
        validation_groups.append(shuffled[:validation_count])
        test_groups.append(shuffled[validation_count:boundary])
        train_groups.append(shuffled[boundary:])
    train, validation, test = (
        rng.permutation(np.concatenate(group)) for group in (train_groups, validation_groups, test_groups)
    )
    divisor = 255 if pixels.max() > 1 else 1
    return PreparedDataset(
        to_split(pixels[train], labels[train], divisor),
        to_split(pixels[validation], labels[validation], divisor),
        to_split(pixels[test], labels[test], divisor),
        train, validation, tuple(classes.tolist()),
    )
