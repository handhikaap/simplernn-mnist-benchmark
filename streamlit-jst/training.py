"""Latih arsitektur JST dan pilih checkpoint menggunakan data validasi."""

from dataclasses import dataclass
from math import isfinite
from statistics import median
from threading import Lock
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import classification_report
from torch import nn

from models import DEFAULT_MODELS, ImageClassifier, build_model

CPU_THREADS = 1
TRAIN_SEED = 42
MAX_TRAIN_SEED = 2 ** 63 - 1
EVAL_BATCH_SIZE = 512
MODEL_INIT_LOCK = Lock()
torch.set_num_threads(CPU_THREADS)
OPTIMIZERS = {"SGD": torch.optim.SGD, "Adam": torch.optim.Adam, "RMSprop": torch.optim.RMSprop}


@dataclass(frozen=True)
class Config:
    learning_rate: float = 0.01
    epochs: int = 20
    batch_size: int = 32
    optimizer: str = "SGD"
    seed: int = TRAIN_SEED

    def __post_init__(self):
        if self.optimizer not in OPTIMIZERS:
            raise ValueError("Optimizer tidak dikenal.")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0 or self.epochs < 1 or self.batch_size < 1:
            raise ValueError("Isi learning rate, epoch, dan batch size yang positif.")
        if type(self.seed) is not int or not 0 <= self.seed <= MAX_TRAIN_SEED:
            raise ValueError(f"Random seed harus berupa bilangan bulat dari 0 sampai {MAX_TRAIN_SEED}.")


BASELINE = Config()
GROUP_BENCHMARK = Config(learning_rate=0.001, epochs=3, batch_size=256, optimizer="Adam")


@dataclass
class FitResult:
    model: ImageClassifier
    parameters: int
    train_seconds: float
    best_epoch: int
    history: list
    seed: int


def scores(outputs, labels):
    predicted = outputs.argmax(1)
    classes = outputs.shape[1]
    matrix = torch.bincount(labels * classes + predicted, minlength=classes ** 2)
    matrix = matrix.reshape(classes, classes)
    denominator = matrix.sum(dim=0) + matrix.sum(dim=1)
    f1 = (2 * matrix.diag().double() / denominator.clamp_min(1)).mean()
    return f1.item(), matrix.trace().item() / len(labels), matrix.tolist()


def predict_logits(model, features):
    return torch.cat([model.logits(batch) for batch in features.split(EVAL_BATCH_SIZE)])


def fit_model(dataset, config=BASELINE, seed=None, progress=None, *, architecture="MLP", model_spec=None):
    start = perf_counter()
    if seed is None:
        seed = config.seed
    spec = model_spec or DEFAULT_MODELS[architecture]
    with MODEL_INIT_LOCK, torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = build_model(spec, len(dataset.classes))
    batch_rng = torch.Generator().manual_seed(seed)
    optimizer = OPTIMIZERS[config.optimizer](model.parameters(), lr=config.learning_rate)
    # Label berupa indeks kelas. CrossEntropyLoss menerima logit dan menerapkan log-softmax.
    criterion = nn.CrossEntropyLoss()
    best_key, best_state, best_epoch = (-1, float("-inf")), None, 0
    history = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        order = torch.randperm(len(dataset.train.y), generator=batch_rng)
        total_loss, correct = 0.0, 0
        for idx in order.split(config.batch_size):
            labels = dataset.train.y[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model.logits(dataset.train.x[idx])
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
            correct += (logits.detach().argmax(1) == labels).sum().item()

        model.eval()
        with torch.inference_mode():
            logits = predict_logits(model, dataset.validation.x)
            val_f1, val_acc, _ = scores(logits, dataset.validation.y)
            val_loss = criterion(logits, dataset.validation.y).item()
        if not isfinite(val_loss) or not isfinite(total_loss):
            raise ValueError("Loss pelatihan tidak stabil. Coba learning rate yang lebih kecil.")
        record = {
            "epoch": epoch, "train_loss": total_loss / len(order), "train_accuracy": correct / len(order),
            "validation_loss": val_loss, "validation_accuracy": val_acc, "validation_f1": val_f1,
        }
        history.append(record)
        if (val_f1, -val_loss) > best_key:
            best_key = (val_f1, -val_loss)
            best_epoch = epoch
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
        if progress:
            progress(record, config.epochs)

    model.load_state_dict(best_state)
    parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return FitResult(model, parameters, perf_counter() - start, best_epoch, history, seed)


@torch.inference_mode()
def evaluate_test(fit, dataset):
    x, y = dataset.test.x, dataset.test.y
    logits = predict_logits(fit.model, x)
    f1, accuracy, matrix = scores(logits, y)
    predicted = logits.argmax(1).numpy()
    latency = []
    for _ in range(5):
        start = perf_counter()
        predict_logits(fit.model, x)
        latency.append((perf_counter() - start) * 1000)
    report = classification_report(
        y.numpy(), predicted, labels=np.arange(len(dataset.classes)),
        output_dict=True, zero_division=0,
    )
    return {
        "test_f1": f1, "test_accuracy": accuracy, "inference_ms": median(latency),
        "test_loss": nn.functional.cross_entropy(logits, y).item(),
        "confusion_matrix": matrix, "class_report": report,
    }
