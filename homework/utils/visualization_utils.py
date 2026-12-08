"""Графики для экспериментов. Все функции принимают обычные списки и массивы NumPy и сохраняют картинку в файл."""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                                  # рисуем в файлы, без всплывающих окон
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)


def plot_curves(curves_by_label, metrics, title, path):
    """Кривые обучения: по одному графику на метрику, по одной линии на модель.

    curves_by_label: {название: {'train_loss': [...], 'test_acc': [...], ...}}
    metrics: список пар (ключ, подпись по оси Y).
    """
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.5 * len(metrics), 4), squeeze=False)
    for ax, (key, ylabel) in zip(axes[0], metrics):
        for label, curves in curves_by_label.items():
            ax.plot(range(1, len(curves[key]) + 1), curves[key], label=str(label))
        ax.set_xlabel("Эпоха")
        ax.set_ylabel(ylabel)
        ax.grid(True)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    return _save(fig, path)


def plot_train_test(curves_by_label, title, path, ncols=3):
    """Точность на train и test по эпохам: отдельный график для каждой модели (видно переобучение)."""
    labels = list(curves_by_label)
    ncols = min(ncols, len(labels))
    nrows = math.ceil(len(labels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows), squeeze=False)
    all_values = [v for c in curves_by_label.values() for v in c["train_acc"] + c["test_acc"]]
    low, high = min(all_values), max(all_values)
    for ax, label in zip(axes.ravel(), labels):
        curves = curves_by_label[label]
        epochs = range(1, len(curves["train_acc"]) + 1)
        ax.plot(epochs, curves["train_acc"], label="train")
        ax.plot(epochs, curves["test_acc"], label="test")
        ax.set_title(str(label), fontsize=10)
        ax.set_ylim(max(0.0, low - 0.02), min(1.0, high + 0.02))
        ax.set_xlabel("Эпоха")
        ax.set_ylabel("Accuracy")
        ax.grid(True)
        ax.legend(fontsize=8)
    for ax in axes.ravel()[len(labels):]:
        ax.axis("off")
    fig.suptitle(title)
    return _save(fig, path)


def plot_bars(labels, values, ylabel, title, path, errors=None, annotate=True, fmt="{:.3f}"):
    """Столбчатая диаграмма (необязательно с «усами» стандартного отклонения)."""
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(labels) + 2), 4))
    positions = range(len(labels))
    bars = ax.bar(positions, values, yerr=errors, capsize=3)
    if annotate:
        for bar, value in zip(bars, values):
            ax.annotate(fmt.format(value), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(positions))
    ax.set_xticklabels([str(label) for label in labels], rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y")
    return _save(fig, path)


def plot_heatmap(matrix, row_labels, col_labels, title, path, fmt="{:.3f}", cmap="viridis",
                 colorbar_label=None):
    """Тепловая карта с числами в ячейках. Пустые ячейки (NaN) не закрашиваются."""
    data = np.array(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(1.3 * len(col_labels) + 3, 0.8 * len(row_labels) + 2.5))
    image = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, aspect="auto")
    finite = data[np.isfinite(data)]
    middle = (finite.min() + finite.max()) / 2 if finite.size else 0.0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if np.isfinite(data[i, j]):
                color = "black" if data[i, j] > middle and cmap == "viridis" else "white"
                if cmap != "viridis":
                    color = "black"
                ax.text(j, i, fmt.format(data[i, j]), ha="center", va="center", color=color, fontsize=9)
    ax.set_xticks(range(len(col_labels)))
    ax.set_yticks(range(len(row_labels)))
    ax.set_xticklabels([str(c) for c in col_labels])
    ax.set_yticklabels([str(r) for r in row_labels])
    ax.set_title(title)
    colorbar = fig.colorbar(image, ax=ax)
    if colorbar_label:
        colorbar.set_label(colorbar_label)
    return _save(fig, path)


def plot_weight_histograms(weights_by_label, title, path, bins=60, ncols=3):
    """Гистограммы весов: по одному графику на вариант модели, с одинаковыми осями для сравнения."""
    labels = list(weights_by_label)
    ncols = min(ncols, len(labels))
    nrows = math.ceil(len(labels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.4 * nrows), squeeze=False)
    limit = max(float(np.abs(np.asarray(w)).max()) for w in weights_by_label.values())
    limit = min(limit, 0.5)                              # хвосты обрезаем, иначе гистограмма «сплющится»
    for ax, label in zip(axes.ravel(), labels):
        weights = np.asarray(weights_by_label[label])
        ax.hist(weights, bins=bins, range=(-limit, limit))
        ax.set_title(f"{label}\nstd={weights.std():.4f}", fontsize=9)
        ax.set_xlabel("Значение веса")
        ax.set_ylabel("Количество")
    for ax in axes.ravel()[len(labels):]:
        ax.axis("off")
    fig.suptitle(title)
    return _save(fig, path)


def plot_scatter(xs, ys, labels, xlabel, ylabel, title, path, logx=False):
    """Точки с подписями (например, точность в зависимости от числа параметров)."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(xs, ys)
    for x, y, label in zip(xs, ys, labels):
        ax.annotate(str(label), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True)
    return _save(fig, path)