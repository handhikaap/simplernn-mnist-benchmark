"""Jalankan konfigurasi Samuel atau eksperimen silang seluruh anggota."""

from argparse import ArgumentParser
import json
import platform
from dataclasses import asdict, replace

import pandas as pd
import sklearn
import torch

from experiments import GROUP_BENCHMARK_SOURCE, ExperimentStore, run_experiment, save_experiment
from jst_data import CLASSES, DATASETS, ROOT, SPLIT_SEED, prepare_dataset
from models import DEFAULT_MODELS
from training import BASELINE, CPU_THREADS, GROUP_BENCHMARK, TRAIN_SEED, evaluate_test, fit_model

RESULTS_DIR = ROOT / "results"


def print_progress(epoch, total):
    print(f"Epoch {epoch['epoch']:02d}/{total} | loss validasi {epoch['validation_loss']:.4f} | "
          f"akurasi validasi {epoch['validation_accuracy']:.2%}", flush=True)


def run_benchmark(seed=TRAIN_SEED):
    RESULTS_DIR.mkdir(exist_ok=True)
    store = ExperimentStore()
    store.import_baseline()
    data = prepare_dataset()
    config = replace(BASELINE, seed=seed)
    fit = fit_model(data, config, progress=print_progress)
    test = evaluate_test(fit, data)
    save_experiment(store, "mnist", "MNIST", data, DEFAULT_MODELS["MLP"], config, fit, test,
                    "Benchmark terminal")
    results = {
        "dataset": "MNIST",
        "architecture": "MLP",
        "layers": [784, 64, 10],
        "classes": CLASSES,
        "splits": {"train": len(data.train.y), "validation": len(data.validation.y), "test": len(data.test.y)},
        "config": {**asdict(config), "activation_hidden": "ReLU", "activation_output": "Softmax",
                   "optimizer": "SGD", "loss": "Sparse Categorical Crossentropy"},
        "parameters": fit.parameters,
        "best_epoch": fit.best_epoch,
        "train_seconds": fit.train_seconds,
        "history": fit.history,
        **test,
        "metadata": {
            "python": platform.python_version(), "torch": torch.__version__,
            "sklearn": sklearn.__version__, "platform": platform.platform(),
            "threads": CPU_THREADS, "split_seed": SPLIT_SEED, "train_seed": fit.seed,
        },
    }

    pd.DataFrame(fit.history).to_csv(RESULTS_DIR / "history.csv", index=False)
    pd.DataFrame(test["confusion_matrix"], index=CLASSES, columns=CLASSES).to_csv(
        RESULTS_DIR / "confusion_matrix.csv", index_label="actual/predicted"
    )
    pd.DataFrame([
        {"train_partition_index": int(index), "split": name}
        for name, subset in (("train", data.train_indices), ("validation", data.validation_indices))
        for index in sorted(subset)
    ]).to_csv(RESULTS_DIR / "split_indices.csv", index=False)
    checkpoint = RESULTS_DIR / "mnist_mlp.tmp"
    torch.save(fit.model.state_dict(), checkpoint)
    checkpoint.replace(RESULTS_DIR / "mnist_mlp.pt")
    temporary = RESULTS_DIR / "benchmark.tmp"
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(RESULTS_DIR / "benchmark.json")
    print(f"Checkpoint epoch {fit.best_epoch} | akurasi test {test['test_accuracy']:.2%} | "
          f"macro-F1 test {test['test_f1']:.2%}", flush=True)


def run_group(seed=TRAIN_SEED, resume=False):
    store = ExperimentStore()
    store.import_baseline()
    config = replace(GROUP_BENCHMARK, seed=seed)
    completed = {
        (run["dataset_id"], run["model"]["architecture"])
        for run in store.summaries()
        if resume and run["source"] == GROUP_BENCHMARK_SOURCE and run["config"] == asdict(config)
    }
    for dataset_id, spec in DATASETS.items():
        pending = [model for model in DEFAULT_MODELS.values()
                   if (dataset_id, model.architecture) not in completed]
        if not pending:
            continue
        dataset = prepare_dataset(dataset_id)
        for model in pending:
            print(f"{spec.name} / {model.architecture}", flush=True)
            result = run_experiment(store, dataset_id, spec.name, dataset, model, config,
                                    progress=print_progress, source=GROUP_BENCHMARK_SOURCE)
            print(f"Macro-F1 validasi {result['validation_f1']:.2%} | "
                  f"akurasi test {result['test_accuracy']:.2%}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="store_true", help="Latih empat arsitektur pada empat dataset.")
    parser.add_argument("--resume", action="store_true", help="Lanjutkan kombinasi benchmark kelompok yang belum selesai.")
    parser.add_argument("--seed", type=int, default=TRAIN_SEED, help="Seed inisialisasi dan urutan batch.")
    args = parser.parse_args()
    if args.group:
        run_group(args.seed, resume=args.resume)
    else:
        run_benchmark(args.seed)
