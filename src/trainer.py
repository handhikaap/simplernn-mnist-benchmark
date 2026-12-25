"""
Modul Training & Evaluasi untuk eksperimen Simple RNN.
Mencatat:
- History loss & akurasi (train & validation) per epoch
- Evaluasi akhir pada data test (accuracy, loss, macro F1, classification report, confusion matrix)
- Jumlah parameter model
- Waktu eksekusi (training total, rata-rata per epoch, dan waktu inferensi data test)
"""

import copy
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.models import count_parameters


def set_seed(seed: int = 42) -> None:
    """Mengatur random seed agar hasil eksperimen reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(
    model: nn.Module,
    optimizer_name: str,
    lr: float,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    """Membuat optimizer berdasarkan nama konfigurasi."""
    name = optimizer_name.lower()
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay
        )
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Optimizer '{optimizer_name}' tidak didukung.")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: Optional[str],
    epochs: int,
):
    """Membuat learning rate scheduler opsional."""
    if not scheduler_name or scheduler_name.lower() == "none":
        return None
    name = scheduler_name.lower()
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5
        )
    raise ValueError(f"Scheduler '{scheduler_name}' tidak didukung.")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    return_predictions: bool = False,
) -> Dict:
    """Mengevaluasi model pada validation atau test DataLoader."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total_samples += batch_size

        if return_predictions:
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(y.cpu().tolist())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - start_time

    result = {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "eval_time_sec": elapsed_sec,
        "ms_per_sample": (elapsed_sec / total_samples) * 1000.0,
    }
    if return_predictions:
        result["y_pred"] = all_preds
        result["y_true"] = all_targets
        result["macro_f1"] = float(f1_score(all_targets, all_preds, average="macro"))
        result["confusion_matrix"] = confusion_matrix(all_targets, all_preds).tolist()
    return result


def train_and_evaluate(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_names: List[str],
    device: torch.device,
    epochs: int = 15,
    optimizer_name: str = "adam",
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    label_smoothing: float = 0.0,
    grad_clip: Optional[float] = None,
    scheduler_name: Optional[str] = None,
    seed: int = 42,
) -> Tuple[nn.Module, Dict]:
    """
    Melatih model, menyimpan bobot dengan validation accuracy terbaik,
    lalu menguji bobot terbaik pada test_loader.
    """
    set_seed(seed)
    model = model.to(device)
    param_info = count_parameters(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, optimizer_name, lr=lr, weight_decay=weight_decay)
    scheduler = build_scheduler(optimizer, scheduler_name, epochs=epochs)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "epoch_time_sec": [],
    }

    best_val_acc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_start = time.perf_counter()

        model.train()
        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()

            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

            optimizer.step()

            batch_size = y.size(0)
            running_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            running_correct += (preds == y).sum().item()
            running_samples += batch_size

        train_loss = running_loss / running_samples
        train_acc = running_correct / running_samples

        val_metrics = evaluate_loader(
            model, val_loader, eval_criterion, device, return_predictions=False
        )
        val_loss = val_metrics["loss"]
        val_acc = val_metrics["accuracy"]

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_time = time.perf_counter() - ep_start

        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["lr"].append(float(current_lr))
        history["epoch_time_sec"].append(round(ep_time, 4))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        # Progress bar live per epoch
        bar_len = 25
        filled = int(bar_len * epoch / epochs)
        bar = "#" * filled + "-" * (bar_len - filled)
        sys.stdout.write(
            f"\r    [{bar}] Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:5.2f}% | "
            f"Val Acc: {val_acc*100:5.2f}% | {ep_time:.2f}s/ep"
        )
        sys.stdout.flush()

    print()  # pindah baris setelah semua epoch selesai

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_train_time = time.perf_counter() - train_start

    # Muat bobot terbaik berdasarkan validation accuracy untuk uji akhir (testing)
    model.load_state_dict(best_state)
    test_metrics = evaluate_loader(
        model, test_loader, eval_criterion, device, return_predictions=True
    )
    cls_report = classification_report(
        test_metrics["y_true"],
        test_metrics["y_pred"],
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    summary = {
        **param_info,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 5),
        "test_acc": round(test_metrics["accuracy"], 5),
        "test_loss": round(test_metrics["loss"], 5),
        "test_macro_f1": round(test_metrics["macro_f1"], 5),
        "train_time_sec": round(total_train_time, 3),
        "avg_epoch_time_sec": round(total_train_time / epochs, 4),
        "test_inference_time_sec": round(test_metrics["eval_time_sec"], 4),
        "ms_per_test_sample": round(test_metrics["ms_per_sample"], 5),
        "history": history,
        "confusion_matrix": test_metrics["confusion_matrix"],
        "classification_report": cls_report,
    }
    return model, summary
