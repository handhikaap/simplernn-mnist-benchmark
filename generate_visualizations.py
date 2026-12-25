"""
Tahap 3: Generator Visualisasi Otomatis untuk Laporan & Analisis Simple RNN
Menghasilkan gambar .png siap masuk laporan di results/figures/:
1. architecture_simplernn.png         : Diagram arsitektur Simple RNN terbaik (E6) + rincian parameter tiap layer
2. comparison_configs_accuracy.png    : Perbandingan Test Accuracy 6 konfigurasi di 3 dataset
3. learning_curves_best_models.png    : Kurva Train/Val Accuracy & Loss untuk 3 dataset (model terbaik)
4. confusion_matrix_<dataset>.png     : Confusion Matrix masing-masing dataset (3 gambar)
5. params_vs_accuracy_and_time.png    : Pengaruh jumlah parameter terhadap akurasi & waktu eksekusi
"""

import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.data_loader import DATASET_INFO, PROJECT_ROOT, get_dataset_names

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["font.size"] = 10


def plot_architecture_diagram(save_path: Path) -> None:
    """Menggambar diagram arsitektur Simple RNN terbaik (E6_BiRNN_2L_AdamW_Tuned)."""
    layers = [
        (
            "Input Citra & Reshape Sekuens",
            "Input: (Batch, 1, 28, 28)  ->  Squeeze: (Batch, 28 timesteps, 28 fitur)",
            "Params: 0",
            "#e0f2fe",
            "#0284c7",
        ),
        (
            "Bidirectional Simple RNN - Layer 1",
            "nn.RNN(input=28, hidden=128, bidirectional=True, activation='tanh')\nOutput: (Batch, 28, 256)  [128 forward + 128 backward]",
            "Params: 40,448",
            "#dbeafe",
            "#2563eb",
        ),
        (
            "Dropout Antar-Layer",
            "Dropout(p = 0.25)  ->  Regularisasi untuk mencegah overfitting",
            "Params: 0",
            "#f3f4f6",
            "#6b7280",
        ),
        (
            "Bidirectional Simple RNN - Layer 2",
            "nn.RNN(input=256, hidden=128, bidirectional=True, activation='tanh')\nAmbil Last Hidden State: concat(h_fwd, h_bwd) -> (Batch, 256)",
            "Params: 98,816",
            "#dbeafe",
            "#1d4ed8",
        ),
        (
            "Layer Normalization + Dropout",
            "LayerNorm(256) + Dropout(p = 0.25)  ->  Stabilisasi distribusi fitur",
            "Params: 512",
            "#fef3c7",
            "#d97706",
        ),
        (
            "Fully Connected Hidden Layer",
            "Linear(256 -> 128) + ReLU + Dropout(p = 0.25)",
            "Params: 32,896",
            "#dcfce7",
            "#16a34a",
        ),
        (
            "Output Classifier Layer",
            "Linear(128 -> 10 kelas)  ->  Logits (CrossEntropyLoss + Label Smoothing 0.05)",
            "Params: 1,290",
            "#fee2e2",
            "#dc2626",
        ),
    ]

    fig, ax = plt.subplots(figsize=(11.5, 11.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(layers) * 1.55 + 1.1)
    ax.axis("off")

    ax.text(
        5.0,
        len(layers) * 1.55 + 0.65,
        "Arsitektur Model Terbaik: Bidirectional 2-Layer Simple RNN (E6)",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#111827",
    )
    ax.text(
        5.0,
        len(layers) * 1.55 + 0.22,
        "Optimizer: AdamW (lr=1e-3, wd=1e-4) | Scheduler: CosineAnnealingLR | Grad Clip: 1.0 | Total Params: 173,962",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#374151",
    )

    box_w = 8.8
    box_h = 1.05
    x0 = 0.6

    for idx, (title, detail, param_txt, bg, edge) in enumerate(layers):
        y_center = (len(layers) - 1 - idx) * 1.55 + 0.75
        y0 = y_center - box_h / 2

        rect = patches.FancyBboxPatch(
            (x0, y0),
            box_w,
            box_h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=2.0,
            edgecolor=edge,
            facecolor=bg,
        )
        ax.add_patch(rect)

        ax.text(
            x0 + 0.25,
            y_center + 0.26,
            f"{idx + 1}. {title}",
            ha="left",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="#111827",
        )
        ax.text(
            x0 + box_w - 0.25,
            y_center + 0.26,
            param_txt,
            ha="right",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=edge,
        )
        ax.text(
            x0 + 0.25,
            y_center - 0.18,
            detail,
            ha="left",
            va="center",
            fontsize=9,
            color="#374151",
        )

        # Panah ke layer berikutnya
        if idx < len(layers) - 1:
            next_top = (len(layers) - 2 - idx) * 1.55 + 0.75 + box_h / 2 + 0.08
            ax.annotate(
                "",
                xy=(5.0, next_top),
                xytext=(5.0, y0 - 0.06),
                arrowprops=dict(arrowstyle="-|>", color="#4b5563", lw=2.0),
            )

    plt.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_configs_comparison(full_results: dict, save_path: Path) -> None:
    """Diagram batang perbandingan Test Accuracy 6 konfigurasi pada 3 dataset."""
    ds_keys = get_dataset_names()
    exp_ids = [r["exp_id"] for r in full_results[ds_keys[0]]]
    short_labels = [
        "E1\nSGD+Tanh\n(64u, 1L)",
        "E2\nAdam+Tanh\n(64u, 1L)",
        "E3\nAdam+ReLU\n(64u, 1L)",
        "E4\nRMSprop\n(128u, 1L)",
        "E5\nStacked 2L\n(128u, LN)",
        "E6\nBiRNN 2L\n(AdamW)",
    ]

    x = np.arange(len(exp_ids))
    width = 0.26
    colors = ["#2563eb", "#059669", "#d97706"]

    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    for i, ds_key in enumerate(ds_keys):
        accs = [r["test_acc"] * 100.0 for r in full_results[ds_key]]
        bars = ax.bar(
            x + (i - 1) * width,
            accs,
            width=width,
            label=DATASET_INFO[ds_key]["display_name"],
            color=colors[i],
            alpha=0.9,
        )
        for bar, val in zip(bars, accs):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.6,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#1f2937",
            )

    ax.set_title(
        "Perbandingan Test Accuracy 6 Konfigurasi Simple RNN pada 3 Dataset Kelompok",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9.5)
    ax.set_ylim(50, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=10, loc="lower right")

    plt.tight_layout()
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curves(best_models: dict, save_path: Path) -> None:
    """Kurva Train/Val Accuracy dan Loss untuk model terbaik pada 3 dataset."""
    ds_keys = get_dataset_names()
    fig, axes = plt.subplots(3, 2, figsize=(13, 11.5))
    fig.suptitle(
        "Kurva Training & Validation Model Simple RNN Terbaik (E6) pada 3 Dataset",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    for row, ds_key in enumerate(ds_keys):
        rec = best_models[ds_key]
        hist = rec["history"]
        epochs = list(range(1, len(hist["train_acc"]) + 1))
        best_ep = rec["best_epoch"]

        # Accuracy subplot
        ax_acc = axes[row, 0]
        ax_acc.plot(
            epochs,
            [v * 100 for v in hist["train_acc"]],
            marker="o",
            markersize=4,
            label="Train Acc",
            color="#2563eb",
            lw=2,
        )
        ax_acc.plot(
            epochs,
            [v * 100 for v in hist["val_acc"]],
            marker="s",
            markersize=4,
            label="Val Acc",
            color="#dc2626",
            lw=2,
        )
        ax_acc.axvline(
            best_ep, color="#059669", linestyle="--", alpha=0.75, label=f"Best Ep ({best_ep})"
        )
        ax_acc.set_title(
            f"{rec['dataset_name']} - Accuracy (Test: {rec['test_acc']*100:.2f}%)",
            fontweight="bold",
        )
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.grid(True, linestyle="--", alpha=0.35)
        ax_acc.legend(loc="lower right", fontsize=8.5)

        # Loss subplot
        ax_loss = axes[row, 1]
        ax_loss.plot(
            epochs,
            hist["train_loss"],
            marker="o",
            markersize=4,
            label="Train Loss",
            color="#2563eb",
            lw=2,
        )
        ax_loss.plot(
            epochs,
            hist["val_loss"],
            marker="s",
            markersize=4,
            label="Val Loss",
            color="#dc2626",
            lw=2,
        )
        ax_loss.axvline(
            best_ep, color="#059669", linestyle="--", alpha=0.75, label=f"Best Ep ({best_ep})"
        )
        ax_loss.set_title(
            f"{rec['dataset_name']} - Loss (Test Loss: {rec['test_loss']:.4f})",
            fontweight="bold",
        )
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Cross-Entropy Loss")
        ax_loss.grid(True, linestyle="--", alpha=0.35)
        ax_loss.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(best_models: dict) -> list:
    """Membuat Confusion Matrix untuk masing-masing dataset."""
    saved_paths = []
    for ds_key in get_dataset_names():
        rec = best_models[ds_key]
        cm = np.array(rec["confusion_matrix"])
        classes = DATASET_INFO[ds_key]["classes"]

        fig, ax = plt.subplots(figsize=(8.6, 7.2))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=classes,
            yticklabels=classes,
            cbar=True,
            linewidths=0.4,
            ax=ax,
        )
        ax.set_title(
            f"Confusion Matrix - {rec['dataset_name']} ({rec['exp_id']})\n"
            f"Test Accuracy: {rec['test_acc']*100:.2f}% | Macro F1: {rec['test_macro_f1']*100:.2f}%",
            fontsize=11.5,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Label Prediksi", fontweight="bold")
        ax.set_ylabel("Label Aktual", fontweight="bold")
        plt.xticks(rotation=35, ha="right")
        plt.yticks(rotation=0)

        out_path = FIGURES_DIR / f"confusion_matrix_{ds_key}.png"
        plt.tight_layout()
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)
    return saved_paths


def plot_params_vs_perf_and_time(full_results: dict, save_path: Path) -> None:
    """Grafik pengaruh jumlah parameter terhadap akurasi & waktu eksekusi."""
    ds_keys = get_dataset_names()
    colors = {"mnist": "#2563eb", "fashion_mnist": "#059669", "kmnist": "#d97706"}

    # Ambil hanya eksperimen dengan optimizer adaptif yang representatif terhadap skala arsitektur
    # (E2: 6.6K, E4: 21.5K, E5: 54.8K, E6: 174K) + tetap tampilkan semua di panel waktu
    scale_ids = [
        "E2_Adam_Tanh_64",
        "E4_RMSprop_Tanh_128",
        "E5_Stacked2L_Adam_Tanh_128",
        "E6_BiRNN_2L_AdamW_Tuned",
    ]
    scale_labels = ["E2\n(6.7K)", "E4\n(21.5K)", "E5\n(54.8K)", "E6\n(174.0K)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    fig.suptitle(
        "Pengaruh Kompleksitas Arsitektur Simple RNN terhadap Parameter, Akurasi, dan Waktu Eksekusi",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Jumlah Parameter vs Test Accuracy
    for ds_key in ds_keys:
        rec_map = {r["exp_id"]: r for r in full_results[ds_key]}
        params = [rec_map[eid]["total_params"] for eid in scale_ids]
        accs = [rec_map[eid]["test_acc"] * 100.0 for eid in scale_ids]
        ax1.plot(
            params,
            accs,
            marker="o",
            markersize=7,
            linewidth=2.2,
            color=colors[ds_key],
            label=DATASET_INFO[ds_key]["display_name"],
        )
        for p, a in zip(params, accs):
            ax1.annotate(
                f"{a:.1f}%",
                (p, a),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8.5,
                color=colors[ds_key],
                fontweight="bold",
            )

    ax1.set_xscale("log")
    ax1.set_title("Jumlah Parameter (Log) vs Test Accuracy", fontweight="bold")
    ax1.set_xlabel("Jumlah Parameter Model (Skala Logaritmik)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_ylim(72, 103)
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right")

    # Panel 2: Waktu Training (detik) per skala arsitektur
    x = np.arange(len(scale_ids))
    width = 0.25
    for i, ds_key in enumerate(ds_keys):
        rec_map = {r["exp_id"]: r for r in full_results[ds_key]}
        times = [rec_map[eid]["train_time_sec"] for eid in scale_ids]
        bars = ax2.bar(
            x + (i - 1) * width,
            times,
            width=width,
            color=colors[ds_key],
            alpha=0.88,
            label=DATASET_INFO[ds_key]["display_name"],
        )
        for bar, t in zip(bars, times):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                t + 1.0,
                f"{t:.1f}s",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax2.set_title("Pengaruh Arsitektur terhadap Waktu Training (15 Epoch)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scale_labels)
    ax2.set_ylabel("Total Waktu Training (detik)")
    ax2.set_ylim(0, 86)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with open(METRICS_DIR / "simplernn_experiments_full.json", "r", encoding="utf-8") as f:
        full_results = json.load(f)
    with open(METRICS_DIR / "simplernn_best_models.json", "r", encoding="utf-8") as f:
        best_models = json.load(f)

    print("Generating visualizations for Tahap 3...")

    arch_path = FIGURES_DIR / "architecture_simplernn.png"
    plot_architecture_diagram(arch_path)
    print(f"[OK] {arch_path}")

    comp_path = FIGURES_DIR / "comparison_configs_accuracy.png"
    plot_configs_comparison(full_results, comp_path)
    print(f"[OK] {comp_path}")

    curve_path = FIGURES_DIR / "learning_curves_best_models.png"
    plot_learning_curves(best_models, curve_path)
    print(f"[OK] {curve_path}")

    cm_paths = plot_confusion_matrices(best_models)
    for p in cm_paths:
        print(f"[OK] {p}")

    param_path = FIGURES_DIR / "params_vs_accuracy_and_time.png"
    plot_params_vs_perf_and_time(full_results, param_path)
    print(f"[OK] {param_path}")

    print("\nTAHAP 3 SELESAI! Semua visualisasi siap digunakan untuk laporan.")


if __name__ == "__main__":
    main()
