"""Домашнее задание 3, задание 3: регуляризация полносвязных сетей.

3.1  Сравнение техник: без регуляризации, Dropout (0.1, 0.3, 0.5), BatchNorm, Dropout + BatchNorm,
     L2 (weight decay). Точность, стабильность обучения, распределение весов.
3.2  Адаптивные техники: dropout с изменяющимся коэффициентом, BatchNorm с разным momentum,
     комбинации, влияние на разные слои.

Запуск (из папки homework):
    python homework_regularization_experiments.py --profile quick
    python homework_regularization_experiments.py
Результаты: results/regularization_experiments/, графики: plots/.
"""
import argparse
import logging
from functools import partial

import numpy as np

from utils import visualization_utils as viz
from utils.experiment_utils import (
    PLOTS_DIR, RESULTS_DIR, add_common_args, aggregate_runs, format_percent, load_dataset,
    markdown_table, move_data, resolve_device, resolve_settings, run_with_seeds, save_json,
    setup_logging, write_text,
)
from utils.model_utils import (
    MLP, collect_layer_weights, make_dropout_hook, weight_statistics,
)

logger = logging.getLogger(__name__)
OUT_DIR = RESULTS_DIR / "regularization_experiments"

HIDDEN = [512, 256, 128]             # одна и та же архитектура во всех экспериментах

# Задание 3.1. Формат варианта: model (параметры MLP), weight_decay, dropout_schedule (начало, конец)
VARIANTS_31 = {
    "без регуляризации": {},
    "dropout 0.1": {"model": {"dropout": 0.1}},
    "dropout 0.3": {"model": {"dropout": 0.3}},
    "dropout 0.5": {"model": {"dropout": 0.5}},
    "batch_norm": {"model": {"batch_norm": True}},
    "dropout 0.3 + batch_norm": {"model": {"dropout": 0.3, "batch_norm": True}},
    "L2 (weight decay 1e-4)": {"weight_decay": 1e-4},
    "L2 (weight decay 1e-3)": {"weight_decay": 1e-3},
}

# Задание 3.2
GROUPS_32 = {
    "Dropout с изменяющимся коэффициентом": {
        "dropout 0.3 (постоянный)": {"model": {"dropout": 0.3}, "dropout_schedule": (0.3, 0.3)},
        "растущий 0.1 -> 0.5": {"model": {"dropout": 0.1}, "dropout_schedule": (0.1, 0.5)},
        "убывающий 0.5 -> 0.1": {"model": {"dropout": 0.5}, "dropout_schedule": (0.5, 0.1)},
    },
    "BatchNorm с разным momentum": {
        "momentum 0.01": {"model": {"batch_norm": True, "bn_momentum": 0.01}},
        "momentum 0.1 (по умолчанию)": {"model": {"batch_norm": True, "bn_momentum": 0.1}},
        "momentum 0.5": {"model": {"batch_norm": True, "bn_momentum": 0.5}},
    },
    "Комбинации техник": {
        "dropout 0.3 + batch_norm": {"model": {"dropout": 0.3, "batch_norm": True}},
        "dropout 0.3 + L2 1e-4": {"model": {"dropout": 0.3}, "weight_decay": 1e-4},
        "batch_norm + L2 1e-4": {"model": {"batch_norm": True}, "weight_decay": 1e-4},
        "dropout 0.3 + batch_norm + L2 1e-4": {"model": {"dropout": 0.3, "batch_norm": True},
                                               "weight_decay": 1e-4},
    },
    "Dropout в разных слоях": {
        "только 1-й слой (0.3)": {"model": {"dropout": [0.3, 0.0, 0.0]}},
        "только последний скрытый (0.3)": {"model": {"dropout": [0.0, 0.0, 0.3]}},
        "все слои (0.3)": {"model": {"dropout": [0.3, 0.3, 0.3]}},
        "растёт по слоям (0.1, 0.3, 0.5)": {"model": {"dropout": [0.1, 0.3, 0.5]}},
        "убывает по слоям (0.5, 0.3, 0.1)": {"model": {"dropout": [0.5, 0.3, 0.1]}},
    },
}


def run_variants(data, variants, settings, device, hidden=HIDDEN):
    """Обучает все варианты. Возвращает (результаты, веса скрытых слоёв каждого варианта для гистограмм)."""
    results, weights = {}, {}
    for name, spec in variants.items():
        factory = partial(MLP, data["input_size"], hidden, data["num_classes"], **spec.get("model", {}))
        schedule = spec.get("dropout_schedule")
        hook = make_dropout_hook(*schedule) if schedule else None
        runs = run_with_seeds(factory, data, settings["seeds"], epochs=settings["epochs"],
                              batch_size=settings["batch_size"], device=device,
                              weight_decay=spec.get("weight_decay", 0.0), epoch_hook=hook)
        entry = aggregate_runs(runs["histories"])
        entry["parameters"] = runs["parameters"]
        arrays = collect_layer_weights(runs["model"], include_output=False)
        entry["weight_stats"] = weight_statistics(arrays)
        weights[name] = np.concatenate(arrays)
        results[name] = entry
        s = entry["summary"]
        logger.info("%s: train=%s, test=%s, разрыв=%s, стабильность (std)=%.4f", name,
                    format_percent(s["final_train_acc"]["mean"]), format_percent(s["final_test_acc"]["mean"]),
                    format_percent(s["gap"]["mean"]), s["stability_std"]["mean"])
    return results, weights


def results_table(results):
    """Сводная таблица: точность, стабильность и свойства весов."""
    rows = []
    for name, entry in results.items():
        s, w = entry["summary"], entry["weight_stats"]
        rows.append([name, format_percent(s["final_train_acc"]["mean"]), format_percent(s["final_test_acc"]["mean"]),
                     format_percent(s["best_test_acc"]["mean"]), format_percent(s["gap"]["mean"]),
                     f"{s['stability_std']['mean']:.4f}", f"{s['max_acc_drop']['mean']:.4f}",
                     f"{s['loss_increase']['mean']:.3f}", f"{w['std']:.4f}", f"{w['fraction_near_zero']:.3f}"])
    headers = ["Вариант", "Train acc", "Test acc (конец)", "Test acc (лучшая)", "Разрыв", "Разброс acc (последние 5 эпох)",
               "Макс. падение acc", "Рост test loss", "std весов", "Доля весов |w|<0.01"]
    return markdown_table(headers, rows)


def plot_group(prefix, dataset, title, results):
    """Графики для группы вариантов: кривые, итоговая точность и стабильность."""
    curves = {name: entry["curves"] for name, entry in results.items()}
    labels = list(results)
    viz.plot_curves(curves, [("test_loss", "Потеря (test)"), ("test_acc", "Accuracy (test)")],
                    f"{dataset}: {title}", PLOTS_DIR / f"{prefix}_curves_{dataset}.png")
    viz.plot_bars(labels, [e["summary"]["final_test_acc"]["mean"] for e in results.values()],
                  "Accuracy (test), конец обучения", f"{dataset}: {title}", PLOTS_DIR / f"{prefix}_accuracy_{dataset}.png",
                  errors=[e["summary"]["final_test_acc"]["std"] for e in results.values()])
    viz.plot_bars(labels, [e["summary"]["gap"]["mean"] for e in results.values()],
                  "Разрыв train - test", f"{dataset}: переобучение ({title})",
                  PLOTS_DIR / f"{prefix}_gap_{dataset}.png")


def run_dataset(dataset, settings, device):
    logger.info("=== Датасет: %s ===", dataset)
    data = move_data(load_dataset(dataset, settings["train_size"], settings["test_size"]), device)
    report = [f"# Эксперименты с регуляризацией: {dataset}\n",
              f"Настройки: {settings}. Архитектура: скрытые слои {HIDDEN}.\n"]
    saved = {"settings": settings}

    logger.info("--- 3.1 Сравнение техник регуляризации ---")
    results, weights = run_variants(data, VARIANTS_31, settings, device)
    plot_group("reg31", dataset, "сравнение техник регуляризации", results)
    viz.plot_train_test({n: e["curves"] for n, e in results.items()},
                        f"{dataset}: точность на train и test (3.1)", PLOTS_DIR / f"reg31_train_test_{dataset}.png")
    viz.plot_weight_histograms(weights, f"{dataset}: распределение весов скрытых слоёв",
                               PLOTS_DIR / f"reg31_weights_{dataset}.png")
    report += ["## 3.1 Сравнение техник\n", results_table(results), ""]
    saved["3.1"] = results

    for index, (group, variants) in enumerate(GROUPS_32.items(), start=1):
        logger.info("--- 3.2 %s ---", group)
        group_results, _ = run_variants(data, variants, settings, device)
        plot_group(f"reg32_{index}", dataset, group, group_results)
        report += [f"## 3.2.{index} {group}\n", results_table(group_results), ""]
        saved[f"3.2.{index} {group}"] = group_results

    save_json(saved, OUT_DIR / f"results_{dataset}.json")
    write_text(OUT_DIR / f"results_{dataset}.md", "\n".join(report))
    logger.info("Результаты сохранены в %s", OUT_DIR)
    return saved


def main(argv=None):
    parser = add_common_args(argparse.ArgumentParser(description="Эксперименты с регуляризацией"))
    args = parser.parse_args(argv)
    setup_logging(log_file=OUT_DIR / "regularization_experiments.log")
    settings = resolve_settings(args)
    settings["epochs"] = args.epochs if args.epochs is not None else settings["reg_epochs"]
    device = resolve_device(args.device)
    logger.info("Устройство: %s, настройки: %s", device, settings)
    for dataset in args.datasets:
        run_dataset(dataset, settings, device)


if __name__ == "__main__":
    main()