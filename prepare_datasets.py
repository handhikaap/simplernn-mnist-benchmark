"""
Tahap 1: Setup & Verifikasi Dataset
- Mengunduh dan memverifikasi 3 dataset kelompok: MNIST, Fashion-MNIST, KMNIST.
- Menyimpan ringkasan statistik dataset ke results/metrics/dataset_summary.json.
- Membuat visualisasi sampel gambar & distribusi kelas ke results/figures/.
"""

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import (
    DATASET_INFO,
    DEFAULT_DATA_DIR,
    PROJECT_ROOT,
    get_dataloaders,
    get_dataset_names,
    load_raw_datasets,
)

FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"


def plot_sample_grid(dataset_name: str, train_ds, save_path: Path) -> None:
    """Menampilkan 1 contoh gambar untuk setiap kelas (10 kelas) per dataset."""
    info = DATASET_INFO[dataset_name]
    classes = info["classes"]

    samples = {}
    for img, label in train_ds:
        label_int = int(label)
        if label_int not in samples:
            samples[label_int] = img.squeeze(0).numpy()
        if len(samples) == len(classes):
            break

    fig, axes = plt.subplots(2, 5, figsize=(11, 4.8))
    fig.suptitle(
        f"Sampel Citra 10 Kelas - {info['display_name']} (28x28 Grayscale)",
        fontsize=13,
        fontweight="bold",
    )

    for idx, ax in enumerate(axes.flat):
        ax.imshow(samples[idx], cmap="gray")
        ax.set_title(classes[idx], fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(summaries: list, save_path: Path) -> None:
    """Membuat diagram batang perbandingan distribusi kelas train untuk 3 dataset."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    fig.suptitle(
        "Distribusi Jumlah Sampel Training per Kelas (3 Dataset Kelompok)",
        fontsize=13,
        fontweight="bold",
    )

    colors = ["#2563eb", "#059669", "#d97706"]
    for ax, summary, color in zip(axes, summaries, colors):
        counts = summary["train_class_distribution"]
        labels = [str(i) for i in range(10)]
        values = [counts[str(i)] for i in range(10)]
        ax.bar(labels, values, color=color, alpha=0.88)
        ax.set_title(summary["display_name"], fontsize=11, fontweight="bold")
        ax.set_xlabel("Indeks Kelas")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[0].set_ylabel("Jumlah Sampel Training")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "results" / "models").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "notebooks").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "report").mkdir(parents=True, exist_ok=True)

    summaries = []

    print("=" * 72)
    print("TAHAP 1: DOWNLOAD & VERIFIKASI 3 DATASET (MNIST, FASHION-MNIST, KMNIST)")
    print("=" * 72)

    for ds_key in get_dataset_names():
        print(f"\n[>] Memproses dataset: {DATASET_INFO[ds_key]['display_name']} ...")
        train_raw, test_raw = load_raw_datasets(
            dataset_name=ds_key, data_dir=DEFAULT_DATA_DIR, download=True
        )
        train_loader, val_loader, test_loader, meta = get_dataloaders(
            dataset_name=ds_key, batch_size=128, val_ratio=0.1, download=False
        )

        # Cek satu batch untuk verifikasi bentuk tensor
        sample_x, sample_y = next(iter(train_loader))
        rnn_view = sample_x.squeeze(1)  # (batch, 28, 28) -> (batch, seq_len, input_size)

        # Hitung distribusi kelas
        train_targets = [int(t) for t in train_raw.targets]
        test_targets = [int(t) for t in test_raw.targets]
        train_dist = Counter(train_targets)
        test_dist = Counter(test_targets)

        summary = {
            **meta,
            "raw_train_total": len(train_raw),
            "raw_test_total": len(test_raw),
            "pixel_min": float(sample_x.min().item()),
            "pixel_max": float(sample_x.max().item()),
            "batch_image_shape": list(sample_x.shape),
            "batch_rnn_shape": list(rnn_view.shape),
            "train_class_distribution": {str(k): train_dist[k] for k in range(10)},
            "test_class_distribution": {str(k): test_dist[k] for k in range(10)},
        }
        summaries.append(summary)

        # Simpan visualisasi sampel citra
        fig_path = FIGURES_DIR / f"samples_{ds_key}.png"
        plot_sample_grid(ds_key, train_raw, fig_path)

        print(f"    Pemilik/Pengusul : {meta['owner']}")
        print(
            f"    Split Data       : Train={meta['train_size']:,} | Val={meta['val_size']:,} | Test={meta['test_size']:,}"
        )
        print(
            f"    Shape Tensor     : Image={tuple(sample_x.shape)} -> RNN={tuple(rnn_view.shape)}"
        )
        print(
            f"    Rentang Piksel   : [{summary['pixel_min']:.2f}, {summary['pixel_max']:.2f}]"
        )
        print(f"    Sampel disimpan  : {fig_path}")

    # Simpan grafik distribusi kelas & ringkasan JSON
    dist_path = FIGURES_DIR / "dataset_class_distribution.png"
    plot_class_distribution(summaries, dist_path)

    summary_path = METRICS_DIR / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("TAHAP 1 SELESAI!")
    print(f"- Ringkasan statistik : {summary_path}")
    print(f"- Grafik distribusi   : {dist_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
