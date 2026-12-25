"""
Tahap 2: Eksperimen & Tuning Simple RNN pada 3 Dataset Kelompok
(MNIST, Fashion-MNIST, Kuzushiji-MNIST / KMNIST)

Menguji 6 konfigurasi Simple RNN secara sistematis untuk melihat pengaruh:
1. Optimizer (SGD vs Adam vs RMSprop vs AdamW)
2. Fungsi Aktivasi (tanh vs relu)
3. Kapasitas Hidden Units (64 vs 128) & Kedalaman Layer (1 layer vs 2 layer)
4. Arah Pembacaan Sekuens (Unidirectional vs Bidirectional)
5. Regularisasi & Stabilitas (Dropout, LayerNorm, Gradient Clipping, Label Smoothing, LR Scheduler)
6. Pengaruh Arsitektur terhadap Jumlah Parameter & Waktu Eksekusi
"""

import csv
import json
from pathlib import Path
from typing import Dict, List

import torch

from src.data_loader import DATASET_INFO, PROJECT_ROOT, get_dataloaders, get_dataset_names
from src.models import SimpleRNNClassifier
from src.trainer import train_and_evaluate

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
MODELS_DIR = PROJECT_ROOT / "results" / "models"

EPOCHS = 15
BATCH_SIZE = 128
SEED = 42

# 6 Konfigurasi Eksperimen Simple RNN
EXPERIMENTS: List[Dict] = [
    {
        "exp_id": "E1_Baseline_SGD_Tanh_64",
        "description": "Baseline Simple RNN 1-layer (64 unit, tanh, SGD, tanpa clipping)",
        "model_cfg": {
            "hidden_size": 64,
            "num_layers": 1,
            "nonlinearity": "tanh",
            "dropout": 0.0,
            "bidirectional": False,
            "use_layernorm": False,
            "fc_hidden": 0,
        },
        "train_cfg": {
            "optimizer_name": "sgd",
            "lr": 0.01,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "grad_clip": None,
            "scheduler_name": "none",
            "standardize": False,
        },
    },
    {
        "exp_id": "E2_Adam_Tanh_64",
        "description": "Pengaruh Optimizer: SGD -> Adam (1-layer, 64 unit, tanh)",
        "model_cfg": {
            "hidden_size": 64,
            "num_layers": 1,
            "nonlinearity": "tanh",
            "dropout": 0.0,
            "bidirectional": False,
            "use_layernorm": False,
            "fc_hidden": 0,
        },
        "train_cfg": {
            "optimizer_name": "adam",
            "lr": 1e-3,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "grad_clip": 1.0,
            "scheduler_name": "none",
            "standardize": False,
        },
    },
    {
        "exp_id": "E3_Adam_ReLU_64",
        "description": "Pengaruh Aktivasi: tanh -> relu (1-layer, 64 unit, Adam + grad clip)",
        "model_cfg": {
            "hidden_size": 64,
            "num_layers": 1,
            "nonlinearity": "relu",
            "dropout": 0.0,
            "bidirectional": False,
            "use_layernorm": False,
            "fc_hidden": 0,
        },
        "train_cfg": {
            "optimizer_name": "adam",
            "lr": 1e-3,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "grad_clip": 1.0,
            "scheduler_name": "none",
            "standardize": False,
        },
    },
    {
        "exp_id": "E4_RMSprop_Tanh_128",
        "description": "Pengaruh Optimizer RMSprop & Kapasitas 128 unit (1-layer, tanh)",
        "model_cfg": {
            "hidden_size": 128,
            "num_layers": 1,
            "nonlinearity": "tanh",
            "dropout": 0.0,
            "bidirectional": False,
            "use_layernorm": False,
            "fc_hidden": 0,
        },
        "train_cfg": {
            "optimizer_name": "rmsprop",
            "lr": 1e-3,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "grad_clip": 1.0,
            "scheduler_name": "none",
            "standardize": False,
        },
    },
    {
        "exp_id": "E5_Stacked2L_Adam_Tanh_128",
        "description": "Stacked 2-Layer Simple RNN (128 unit, tanh, Dropout 0.2, LayerNorm, Plateau LR)",
        "model_cfg": {
            "hidden_size": 128,
            "num_layers": 2,
            "nonlinearity": "tanh",
            "dropout": 0.2,
            "bidirectional": False,
            "use_layernorm": True,
            "fc_hidden": 0,
        },
        "train_cfg": {
            "optimizer_name": "adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "label_smoothing": 0.0,
            "grad_clip": 1.0,
            "scheduler_name": "plateau",
            "standardize": True,
        },
    },
    {
        "exp_id": "E6_BiRNN_2L_AdamW_Tuned",
        "description": "Bidirectional 2-Layer Simple RNN (128 unit/arah, tanh, LayerNorm, FC 128, AdamW, Cosine LR, Label Smoothing)",
        "model_cfg": {
            "hidden_size": 128,
            "num_layers": 2,
            "nonlinearity": "tanh",
            "dropout": 0.25,
            "bidirectional": True,
            "use_layernorm": True,
            "fc_hidden": 128,
        },
        "train_cfg": {
            "optimizer_name": "adamw",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "label_smoothing": 0.05,
            "grad_clip": 1.0,
            "scheduler_name": "cosine",
            "standardize": True,
        },
    },
]


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    print("=" * 80)
    print("TAHAP 2: EKSPERIMEN & TUNING SIMPLE RNN PADA 3 DATASET")
    print(f"Device: {device} ({device_name}) | Epochs: {EPOCHS} | Batch Size: {BATCH_SIZE}")
    print("=" * 80)

    all_results: Dict[str, List[Dict]] = {}
    best_per_dataset: Dict[str, Dict] = {}
    flat_rows: List[Dict] = []

    dataset_names = get_dataset_names()
    total_runs = len(dataset_names) * len(EXPERIMENTS)
    run_idx = 0

    for ds_key in dataset_names:
        ds_display = DATASET_INFO[ds_key]["display_name"]
        print(f"\n{'#' * 80}")
        print(f"DATASET: {ds_display} ({ds_key})")
        print(f"{'#' * 80}")

        # Siapkan dua versi loader (tanpa & dengan standardisasi)
        loaders_raw = get_dataloaders(
            dataset_name=ds_key,
            batch_size=BATCH_SIZE,
            val_ratio=0.1,
            standardize=False,
            seed=SEED,
            download=False,
        )
        loaders_std = get_dataloaders(
            dataset_name=ds_key,
            batch_size=BATCH_SIZE,
            val_ratio=0.1,
            standardize=True,
            seed=SEED,
            download=False,
        )

        ds_results: List[Dict] = []
        best_acc = -1.0
        best_model_state = None
        best_record = None

        for exp in EXPERIMENTS:
            exp_id = exp["exp_id"]
            m_cfg = exp["model_cfg"]
            t_cfg = exp["train_cfg"]

            train_loader, val_loader, test_loader, meta = (
                loaders_std if t_cfg["standardize"] else loaders_raw
            )

            model = SimpleRNNClassifier(
                input_size=28,
                num_classes=meta["num_classes"],
                **m_cfg,
            )

            run_idx += 1
            print(f"\n[{run_idx}/{total_runs}] {ds_display} | {exp_id}")
            print(f"    Deskripsi : {exp['description']}")

            trained_model, summary = train_and_evaluate(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                class_names=meta["classes"],
                device=device,
                epochs=EPOCHS,
                optimizer_name=t_cfg["optimizer_name"],
                lr=t_cfg["lr"],
                weight_decay=t_cfg["weight_decay"],
                label_smoothing=t_cfg["label_smoothing"],
                grad_clip=t_cfg["grad_clip"],
                scheduler_name=t_cfg["scheduler_name"],
                seed=SEED,
            )

            record = {
                "dataset_key": ds_key,
                "dataset_name": ds_display,
                "exp_id": exp_id,
                "description": exp["description"],
                "model_cfg": m_cfg,
                "train_cfg": t_cfg,
                "device": device_name,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                **summary,
            }
            ds_results.append(record)

            print(
                f"    Params: {summary['total_params']:,} | "
                f"Val Acc: {summary['best_val_acc']*100:.2f}% (ep {summary['best_epoch']}) | "
                f"Test Acc: {summary['test_acc']*100:.2f}% | "
                f"Test F1: {summary['test_macro_f1']*100:.2f}% | "
                f"Train Time: {summary['train_time_sec']:.2f}s"
            )

            flat_rows.append(
                {
                    "dataset": ds_display,
                    "dataset_key": ds_key,
                    "exp_id": exp_id,
                    "hidden_size": m_cfg["hidden_size"],
                    "num_layers": m_cfg["num_layers"],
                    "bidirectional": m_cfg["bidirectional"],
                    "activation": m_cfg["nonlinearity"],
                    "optimizer": t_cfg["optimizer_name"].upper(),
                    "lr": t_cfg["lr"],
                    "dropout": m_cfg["dropout"],
                    "layernorm": m_cfg["use_layernorm"],
                    "grad_clip": t_cfg["grad_clip"] or 0.0,
                    "label_smoothing": t_cfg["label_smoothing"],
                    "scheduler": t_cfg["scheduler_name"],
                    "total_params": summary["total_params"],
                    "best_epoch": summary["best_epoch"],
                    "best_val_acc_pct": round(summary["best_val_acc"] * 100, 2),
                    "test_acc_pct": round(summary["test_acc"] * 100, 2),
                    "test_loss": round(summary["test_loss"], 4),
                    "test_macro_f1_pct": round(summary["test_macro_f1"] * 100, 2),
                    "train_time_sec": summary["train_time_sec"],
                    "avg_epoch_time_sec": summary["avg_epoch_time_sec"],
                    "test_inference_time_sec": summary["test_inference_time_sec"],
                }
            )

            if summary["test_acc"] > best_acc:
                best_acc = summary["test_acc"]
                best_model_state = trained_model.state_dict()
                best_record = record

        all_results[ds_key] = ds_results
        best_per_dataset[ds_key] = best_record

        # Simpan bobot model terbaik untuk dataset ini
        best_model_path = MODELS_DIR / f"best_simplernn_{ds_key}.pth"
        torch.save(
            {
                "dataset_key": ds_key,
                "dataset_name": ds_display,
                "exp_id": best_record["exp_id"],
                "model_cfg": best_record["model_cfg"],
                "train_cfg": best_record["train_cfg"],
                "classes": DATASET_INFO[ds_key]["classes"],
                "test_acc": best_record["test_acc"],
                "test_loss": best_record["test_loss"],
                "total_params": best_record["total_params"],
                "state_dict": best_model_state,
            },
            best_model_path,
        )
        print(
            f"\n[*] MODEL TERBAIK {ds_display}: {best_record['exp_id']} "
            f"(Test Acc = {best_record['test_acc']*100:.2f}%) -> {best_model_path}"
        )

    # Simpan hasil lengkap JSON
    full_json_path = METRICS_DIR / "simplernn_experiments_full.json"
    with open(full_json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Simpan ringkasan tabel CSV
    csv_path = METRICS_DIR / "simplernn_experiments_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flat_rows)

    # Simpan ringkasan model terbaik per dataset
    best_json_path = METRICS_DIR / "simplernn_best_models.json"
    with open(best_json_path, "w", encoding="utf-8") as f:
        json.dump(best_per_dataset, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("TAHAP 2 SELESAI! RINGKASAN MODEL TERBAIK PER DATASET:")
    print("=" * 80)
    for ds_key, rec in best_per_dataset.items():
        print(
            f"- {rec['dataset_name']:25s} | {rec['exp_id']:26s} | "
            f"Test Acc: {rec['test_acc']*100:6.2f}% | "
            f"Params: {rec['total_params']:>8,} | "
            f"Train Time: {rec['train_time_sec']:6.2f}s"
        )
    print(f"\nFile hasil disimpan di:\n- {csv_path}\n- {full_json_path}\n- {best_json_path}")


if __name__ == "__main__":
    main()
