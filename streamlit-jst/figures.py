"""Buat diagram MLP dan kurva hasil benchmark MNIST."""

import json
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.ticker import MaxNLocator

from architecture_view import INK, WIRE, architecture_graph

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
TRAIN_COLOR = "#64748B"
VALIDATION_COLOR = "#2554C6"


def architecture_figure(architecture, num_classes):
    graph = architecture_graph(architecture, num_classes)
    figure = Figure(figsize=(graph.width, graph.height), facecolor="white")
    axes = figure.add_axes([0.02, 0.02, 0.96, 0.96])
    axes.set(xlim=graph.xlim, ylim=graph.ylim, aspect="equal")
    axes.axis("off")
    lines = []
    for edge in graph.edges:
        start = (edge["x"], edge["y"])
        end = (edge["x2"], edge["y2"])
        if edge["head"]:
            axes.add_patch(FancyArrowPatch(
                start, end, arrowstyle="-|>", color=WIRE, linewidth=1.25, mutation_scale=11,
                shrinkA=1, shrinkB=1, linestyle="--" if edge["style"] == "dashed" else "-", zorder=2,
            ))
        else:
            lines.append((start, end))
    axes.add_collection(LineCollection(lines, colors=WIRE, linewidths=0.9, alpha=0.81, zorder=1))
    for node in graph.nodes:
        position = (node["x"], node["y"])
        axes.add_patch(Circle(position, node["radius"], facecolor=node["fill"], edgecolor=node["border"],
                              linewidth=1, zorder=3))
        if node["label"]:
            axes.text(*position, node["label"], color=INK, ha="center", va="center", fontsize=10, zorder=4)
    for label in graph.labels:
        axes.text(label["x"], label["y"], label["text"], color=INK, ha=label["align"],
                  va="center", fontsize=label["size"] * 0.76, fontweight=label["weight"], zorder=4)
    output = BytesIO()
    figure.savefig(output, format="png", dpi=165)
    return output.getvalue()


def make_architecture():
    FIGURES.mkdir(exist_ok=True)
    (FIGURES / "mlp.png").write_bytes(architecture_figure("MLP", 10))


def learning_curves_figure(history, checkpoint):
    figure = Figure(figsize=(10.2, 3.15), layout="constrained")
    axes = figure.subplots(ncols=2)
    epochs = [row["epoch"] for row in history]
    for axis, measure, label in zip(axes, ("loss", "accuracy"), ("Cross-entropy", "Akurasi")):
        scale = 100 if measure == "accuracy" else 1
        for subset, name, color in (("train", "Latih", TRAIN_COLOR), ("validation", "Validasi", VALIDATION_COLOR)):
            axis.plot(epochs, [row[f"{subset}_{measure}"] * scale for row in history],
                      color=color, label=name, linewidth=1.8, marker="o" if len(epochs) == 1 else None)
        axis.axvline(checkpoint, color="#63708A", linewidth=0.8, linestyle="--")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(label + (" (%)" if measure == "accuracy" else ""))
        if len(epochs) == 1:
            axis.set_xticks(epochs)
        else:
            axis.set_xlim(epochs[0], epochs[-1])
            axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        axis.grid(alpha=0.18)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
    return figure


def make_learning_curves(results):
    figure = learning_curves_figure(results["history"], results["best_epoch"])
    figure.savefig(FIGURES / "learning_curves.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    make_architecture()
    path = ROOT / "results" / "benchmark.json"
    if path.exists():
        make_learning_curves(json.loads(path.read_text(encoding="utf-8")))
