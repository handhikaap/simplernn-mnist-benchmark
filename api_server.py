"""
Tahap 4: Backend REST API (FastAPI) untuk Landing Page Demo Simple RNN
Menyediakan endpoint:
- GET  /api/health              : Status server, GPU/CPU, dan model terpasang
- GET  /api/summary             : Ringkasan 18 eksperimen & model terbaik per dataset
- GET  /api/sample/{dataset}    : Ambil sampel acak dari data test + prediksi langsung
- POST /api/predict             : Prediksi gambar dari kanvas / upload (base64 PNG/JPG)
- GET  /figures/<filename>      : Akses gambar grafik hasil Tahap 1 & Tahap 3
- GET  /                        : Landing page interaktif (web/index.html)
"""

import base64
import csv
import io
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

from src.data_loader import DATASET_INFO, DEFAULT_DATA_DIR, PROJECT_ROOT, load_raw_datasets
from src.models import SimpleRNNClassifier

MODELS_DIR = PROJECT_ROOT / "results" / "models"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
WEB_DIR = PROJECT_ROOT / "web"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE_NAME = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"

app = FastAPI(
    title="Simple RNN JST API",
    description="REST API untuk inferensi & evaluasi Simple RNN pada MNIST, Fashion-MNIST, dan KMNIST",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache model & test set di memori
LOADED_MODELS: Dict[str, Dict] = {}
TEST_DATASETS: Dict[str, tuple] = {}


def load_model_for_dataset(ds_key: str) -> Dict:
    """Memuat checkpoint model Simple RNN terbaik untuk dataset tertentu."""
    if ds_key not in DATASET_INFO:
        raise HTTPException(status_code=404, detail=f"Dataset '{ds_key}' tidak ditemukan.")

    if ds_key in LOADED_MODELS:
        return LOADED_MODELS[ds_key]

    ckpt_path = MODELS_DIR / f"best_simplernn_{ds_key}.pth"
    if not ckpt_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Model checkpoint belum ada di {ckpt_path}. Jalankan run_experiments.py dulu.",
        )

    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model = SimpleRNNClassifier(
        input_size=28,
        num_classes=len(ckpt["classes"]),
        **ckpt["model_cfg"],
    ).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    bundle = {
        "model": model,
        "ckpt": ckpt,
        "standardize": bool(ckpt["train_cfg"].get("standardize", False)),
        "mean": DATASET_INFO[ds_key]["mean"][0],
        "std": DATASET_INFO[ds_key]["std"][0],
        "classes": ckpt["classes"],
    }
    LOADED_MODELS[ds_key] = bundle
    return bundle


def get_test_tensors(ds_key: str) -> tuple:
    """Memuat tensor test set (uint8 image + label) sekali saja di memori."""
    if ds_key not in TEST_DATASETS:
        _, test_ds = load_raw_datasets(
            dataset_name=ds_key, data_dir=DEFAULT_DATA_DIR, download=False
        )
        TEST_DATASETS[ds_key] = (test_ds.data.numpy(), test_ds.targets.numpy())
    return TEST_DATASETS[ds_key]


def run_inference(ds_key: str, img_28x28_float01: np.ndarray) -> Dict:
    """Menjalankan forward pass Simple RNN pada array float32 [0, 1] berukuran 28x28."""
    bundle = load_model_for_dataset(ds_key)
    arr = img_28x28_float01.astype(np.float32)

    if bundle["standardize"]:
        arr = (arr - bundle["mean"]) / bundle["std"]

    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1, 1, 28, 28)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        logits = bundle["model"](tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    classes = bundle["classes"]
    top_indices = np.argsort(probs)[::-1]
    pred_idx = int(top_indices[0])

    top_probs = [
        {
            "class_index": int(idx),
            "label": classes[int(idx)],
            "probability": round(float(probs[int(idx)]), 5),
            "probability_pct": round(float(probs[int(idx)] * 100.0), 2),
        }
        for idx in top_indices[:5]
    ]

    return {
        "dataset": ds_key,
        "dataset_name": DATASET_INFO[ds_key]["display_name"],
        "exp_id": bundle["ckpt"]["exp_id"],
        "predicted_index": pred_idx,
        "predicted_label": classes[pred_idx],
        "confidence_pct": round(float(probs[pred_idx] * 100.0), 2),
        "inference_ms": round(elapsed_ms, 3),
        "top_probs": top_probs,
    }


def array_to_base64_png(img_uint8: np.ndarray, scale: int = 8) -> str:
    """Mengubah array uint8 28x28 menjadi data URI PNG yang diperbesar agar tajam."""
    pil_img = Image.fromarray(img_uint8, mode="L").resize(
        (28 * scale, 28 * scale), resample=Image.Resampling.NEAREST
    )
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class PredictRequest(BaseModel):
    dataset: str
    image_base64: str
    invert: bool = False


@app.get("/api/health")
def health_check() -> Dict:
    return {
        "status": "ok",
        "device": str(DEVICE),
        "device_name": DEVICE_NAME,
        "datasets": list(DATASET_INFO.keys()),
        "loaded_models": list(LOADED_MODELS.keys()),
    }


@app.get("/api/summary")
def get_summary() -> Dict:
    csv_path = METRICS_DIR / "simplernn_experiments_summary.csv"
    best_path = METRICS_DIR / "simplernn_best_models.json"
    ds_path = METRICS_DIR / "dataset_summary.json"

    experiments: List[Dict] = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            experiments = list(csv.DictReader(f))

    best_models_raw = {}
    if best_path.exists():
        with open(best_path, "r", encoding="utf-8") as f:
            best_models_raw = json.load(f)

    best_cards = []
    for ds_key in DATASET_INFO:
        rec = best_models_raw.get(ds_key)
        if rec:
            best_cards.append(
                {
                    "dataset_key": ds_key,
                    "dataset_name": rec["dataset_name"],
                    "owner": DATASET_INFO[ds_key]["owner"],
                    "exp_id": rec["exp_id"],
                    "total_params": rec["total_params"],
                    "best_val_acc_pct": round(rec["best_val_acc"] * 100.0, 2),
                    "test_acc_pct": round(rec["test_acc"] * 100.0, 2),
                    "test_macro_f1_pct": round(rec["test_macro_f1"] * 100.0, 2),
                    "test_loss": round(rec["test_loss"], 4),
                    "train_time_sec": rec["train_time_sec"],
                    "classes": DATASET_INFO[ds_key]["classes"],
                }
            )

    dataset_stats = []
    if ds_path.exists():
        with open(ds_path, "r", encoding="utf-8") as f:
            dataset_stats = json.load(f)

    return {
        "device_name": DEVICE_NAME,
        "best_models": best_cards,
        "experiments": experiments,
        "datasets": dataset_stats,
    }


@app.get("/api/sample/{dataset}")
def sample_and_predict(dataset: str) -> Dict:
    if dataset not in DATASET_INFO:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset}' tidak valid.")

    images, labels = get_test_tensors(dataset)
    idx = random.randint(0, len(images) - 1)
    img_uint8 = images[idx]
    true_idx = int(labels[idx])
    true_label = DATASET_INFO[dataset]["classes"][true_idx]

    pred = run_inference(dataset, img_uint8.astype(np.float32) / 255.0)
    return {
        "sample_index": idx,
        "true_index": true_idx,
        "true_label": true_label,
        "is_correct": pred["predicted_index"] == true_idx,
        "image_base64": array_to_base64_png(img_uint8, scale=8),
        **pred,
    }


@app.post("/api/predict")
def predict_image(req: PredictRequest) -> Dict:
    if req.dataset not in DATASET_INFO:
        raise HTTPException(status_code=404, detail=f"Dataset '{req.dataset}' tidak valid.")

    raw_b64 = req.image_base64
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]

    try:
        img_bytes = base64.b64decode(raw_b64)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("L")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Format gambar tidak valid: {exc}")

    if req.invert:
        pil_img = ImageOps.invert(pil_img)

    pil_28 = pil_img.resize((28, 28), resample=Image.Resampling.BILINEAR)
    img_uint8 = np.array(pil_28, dtype=np.uint8)
    pred = run_inference(req.dataset, img_uint8.astype(np.float32) / 255.0)

    return {
        "processed_preview_base64": array_to_base64_png(img_uint8, scale=6),
        **pred,
    }


# Mount folder figures dan web static
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_landing_page():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="web/index.html belum tersedia.")
    return FileResponse(str(index_path))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api_server:app", host="127.0.0.1", port=8000, reload=False)
