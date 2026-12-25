"""
Modul Data Loader untuk 3 dataset kelompok:
1. MNIST (Samuel Tambunan)
2. Fashion-MNIST (Ilham Rizky Fauli)
3. Kuzushiji-MNIST / KMNIST (Handhika Adhitya Pranata)

Semua dataset memiliki dimensi seragam 28x28 grayscale dengan 10 kelas,
sehingga dapat langsung diproses oleh Simple RNN sebagai sekuens
(seq_len=28 baris, input_size=28 piksel per baris).
"""

from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

DATASET_INFO: Dict[str, Dict] = {
    "mnist": {
        "display_name": "MNIST",
        "owner": "Samuel Tambunan",
        "source": "https://www.kaggle.com/datasets/hojjatk/mnist-dataset",
        "classes": [str(i) for i in range(10)],
        "mean": (0.1307,),
        "std": (0.3081,),
    },
    "fashion_mnist": {
        "display_name": "Fashion-MNIST",
        "owner": "Ilham Rizky Fauli",
        "source": "https://www.kaggle.com/datasets/zalando-research/fashionmnist",
        "classes": [
            "T-shirt/top",
            "Trouser",
            "Pullover",
            "Dress",
            "Coat",
            "Sandal",
            "Shirt",
            "Sneaker",
            "Bag",
            "Ankle boot",
        ],
        "mean": (0.2860,),
        "std": (0.3530,),
    },
    "kmnist": {
        "display_name": "Kuzushiji-MNIST (KMNIST)",
        "owner": "Handhika Adhitya Pranata",
        "source": "https://github.com/rois-codh/kmnist",
        "classes": [
            "0: o",
            "1: ki",
            "2: su",
            "3: tsu",
            "4: na",
            "5: ha",
            "6: ma",
            "7: ya",
            "8: re",
            "9: wo",
        ],
        "mean": (0.1918,),
        "std": (0.3483,),
    },
}

_DATASET_CLASSES = {
    "mnist": datasets.MNIST,
    "fashion_mnist": datasets.FashionMNIST,
    "kmnist": datasets.KMNIST,
}


def get_dataset_names() -> List[str]:
    """Mengembalikan daftar key dataset yang didukung."""
    return list(DATASET_INFO.keys())


def build_transform(dataset_name: str, standardize: bool = False) -> transforms.Compose:
    """Membuat pipeline transformasi gambar 28x28 grayscale."""
    steps = [transforms.ToTensor()]
    if standardize:
        info = DATASET_INFO[dataset_name]
        steps.append(transforms.Normalize(info["mean"], info["std"]))
    return transforms.Compose(steps)


def load_raw_datasets(
    dataset_name: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    standardize: bool = False,
    download: bool = True,
):
    """Memuat objek dataset train dan test asli dari torchvision."""
    if dataset_name not in _DATASET_CLASSES:
        raise ValueError(
            f"Dataset '{dataset_name}' tidak dikenal. Pilih dari: {get_dataset_names()}"
        )

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    transform = build_transform(dataset_name, standardize=standardize)
    ds_cls = _DATASET_CLASSES[dataset_name]

    train_dataset = ds_cls(
        root=str(data_dir), train=True, download=download, transform=transform
    )
    test_dataset = ds_cls(
        root=str(data_dir), train=False, download=download, transform=transform
    )
    return train_dataset, test_dataset


def get_dataloaders(
    dataset_name: str,
    batch_size: int = 128,
    val_ratio: float = 0.1,
    standardize: bool = False,
    seed: int = 42,
    data_dir: Path = DEFAULT_DATA_DIR,
    num_workers: int = 0,
    download: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """
    Membuat DataLoader train, validation, dan test secara deterministik.

    Returns:
        train_loader, val_loader, test_loader, metadata
    """
    full_train, test_ds = load_raw_datasets(
        dataset_name=dataset_name,
        data_dir=data_dir,
        standardize=standardize,
        download=download,
    )

    total_train = len(full_train)
    val_size = int(total_train * val_ratio)
    train_size = total_train - val_size

    # Pre-konversi seluruh dataset ke TensorDataset (float32 [0, 1]) sekali saja di RAM
    # untuk menghilangkan bottleneck PIL per-epoch saat training di GPU.
    info = DATASET_INFO[dataset_name]
    train_x = full_train.data.float().unsqueeze(1) / 255.0
    train_y = full_train.targets.long()
    test_x = test_ds.data.float().unsqueeze(1) / 255.0
    test_y = test_ds.targets.long()

    if standardize:
        mean_val = info["mean"][0]
        std_val = info["std"][0]
        train_x = (train_x - mean_val) / std_val
        test_x = (test_x - mean_val) / std_val

    full_train_tensor = TensorDataset(train_x, train_y)
    test_tensor = TensorDataset(test_x, test_y)

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(
        full_train_tensor, [train_size, val_size], generator=generator
    )

    pin_mem = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_tensor,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    metadata = {
        "key": dataset_name,
        "display_name": info["display_name"],
        "owner": info["owner"],
        "source": info["source"],
        "classes": info["classes"],
        "num_classes": len(info["classes"]),
        "input_shape": (1, 28, 28),
        "rnn_sequence_shape": (28, 28),
        "train_size": train_size,
        "val_size": val_size,
        "test_size": len(test_ds),
        "batch_size": batch_size,
        "standardize": standardize,
    }
    return train_loader, val_loader, test_loader, metadata
