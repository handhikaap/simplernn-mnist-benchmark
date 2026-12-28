"""Penyimpanan SQLite dan evaluasi eksperimen JST yang selesai."""

from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from io import BytesIO
import json
import sqlite3
from uuid import uuid4

import torch

from jst_data import ROOT
from models import DEFAULT_MODELS, ModelSpec, build_model
from training import MODEL_INIT_LOCK, Config, evaluate_test, fit_model

RESULTS_DIR = ROOT / "results"
DB_PATH = RESULTS_DIR / "experiments.sqlite3"
BASELINE_ID = "mnist-mlp-samuel"
GROUP_BENCHMARK_SOURCE = "Benchmark kelompok 4 × 4"


def validation_rank(run):
    return run["validation_f1"], -run["validation_loss"]


class ExperimentStore:
    def __init__(self, path=DB_PATH):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS experiment (
                    id TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    details TEXT NOT NULL,
                    weights BLOB
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS dataset_experiments ON experiment(dataset_id, created_at)")

    def connect(self):
        return sqlite3.connect(self.path, timeout=15)

    def save(self, summary, details, weights):
        with closing(self.connect()) as db, db:
            db.execute("""
                INSERT INTO experiment (id, dataset_id, created_at, summary, details, weights)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO NOTHING
            """, (summary["id"], summary["dataset_id"], summary["created_at"],
                  json.dumps(summary, ensure_ascii=False, allow_nan=False),
                  json.dumps(details, ensure_ascii=False, allow_nan=False), weights))

    def summaries(self, dataset_id=None):
        with closing(self.connect()) as db:
            if dataset_id is None:
                rows = db.execute("SELECT summary FROM experiment ORDER BY created_at DESC, id DESC")
            else:
                rows = db.execute("""
                    SELECT summary FROM experiment WHERE dataset_id = ? ORDER BY created_at DESC, id DESC
                """, (dataset_id,))
            return [json.loads(row[0]) for row in rows]

    def details(self, experiment_id):
        with closing(self.connect()) as db:
            row = db.execute("SELECT details FROM experiment WHERE id = ?", (experiment_id,)).fetchone()
        if row is None:
            raise KeyError(experiment_id)
        return json.loads(row[0])

    def load_model(self, summary):
        with closing(self.connect()) as db:
            row = db.execute("SELECT weights FROM experiment WHERE id = ?", (summary["id"],)).fetchone()
        if row is None or row[0] is None:
            return None
        # Membangun model yang akan langsung diisi checkpoint tidak perlu mengubah RNG pelatihan.
        with MODEL_INIT_LOCK, torch.random.fork_rng(devices=[]):
            model = build_model(ModelSpec(**summary["model"]), len(summary["classes"]))
        model.load_state_dict(torch.load(BytesIO(row[0]), weights_only=True, map_location="cpu"))
        return model.eval()

    def import_baseline(self):
        with closing(self.connect()) as db:
            exists = db.execute("SELECT 1 FROM experiment WHERE id = ?", (BASELINE_ID,)).fetchone()
        source = RESULTS_DIR / "benchmark.json"
        if exists or not source.is_file():
            return
        result = json.loads(source.read_text(encoding="utf-8"))
        if result.get("dataset") != "MNIST" or result.get("architecture") != "MLP":
            return
        training_config = {field: result["config"][field] for field in ("epochs", "batch_size", "learning_rate")}
        seed = result["metadata"]["train_seed"]
        config = Config(**training_config, optimizer=result["config"].get("optimizer", "SGD"), seed=seed)
        summary, details = experiment_record(
            "mnist", "MNIST", result["classes"], result["splits"], DEFAULT_MODELS["MLP"], config,
            seed, result, "Awal Samuel", BASELINE_ID,
            datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat(),
        )
        checkpoint = RESULTS_DIR / "mnist_mlp.pt"
        self.save(summary, details, checkpoint.read_bytes() if checkpoint.is_file() else None)


def experiment_record(dataset_id, dataset_name, classes, splits, model_spec, config, seed, result, source,
                      experiment_id, created_at):
    best = next(row for row in result["history"] if row["epoch"] == result["best_epoch"])
    summary = {
        "id": experiment_id,
        "created_at": created_at,
        "dataset_id": dataset_id,
        "dataset": dataset_name,
        "classes": classes,
        "splits": splits,
        "source": source,
        "model": asdict(model_spec),
        "config": {**asdict(config), "seed": seed},
        "seed": seed,
        **{name: result[name] for name in ("parameters", "best_epoch", "train_seconds",
                                          "inference_ms", "test_accuracy", "test_f1")},
        "test_loss": result.get("test_loss"),
        **{name: best[name] for name in ("validation_f1", "validation_accuracy", "validation_loss")},
    }
    return summary, {name: result[name] for name in ("history", "confusion_matrix", "class_report")}


def save_experiment(store, dataset_id, dataset_name, dataset, model_spec, config, fit, metrics, source):
    result = {
        **metrics,
        "history": fit.history,
        "best_epoch": fit.best_epoch,
        "parameters": fit.parameters,
        "train_seconds": fit.train_seconds,
    }
    splits = {name: len(split.y) for name, split in (
        ("train", dataset.train), ("validation", dataset.validation), ("test", dataset.test)
    )}
    summary, details = experiment_record(
        dataset_id, dataset_name, dataset.classes, splits, model_spec, config, fit.seed, result,
        source, uuid4().hex, datetime.now(timezone.utc).isoformat(),
    )
    weights = BytesIO()
    torch.save(fit.model.state_dict(), weights)
    store.save(summary, details, weights.getvalue())
    return summary


def run_experiment(store, dataset_id, dataset_name, dataset, model_spec, config, progress=None,
                   source="Aplikasi"):
    fit = fit_model(dataset, config, progress=progress, model_spec=model_spec)
    return save_experiment(store, dataset_id, dataset_name, dataset, model_spec, config,
                           fit, evaluate_test(fit, dataset), source)
