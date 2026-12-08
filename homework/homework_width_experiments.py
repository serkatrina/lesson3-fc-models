"""Домашнее задание 3, задание 2: влияние ширины полносвязной сети.

2.1  Сравнение сетей с тремя скрытыми слоями разной ширины (точность, время, число параметров).
2.2  Grid search: сочетание базовой ширины и схемы изменения ширины (постоянная, сужение, расширение).

Запуск (из папки homework):
    python homework_width_experiments.py --profile quick
    python homework_width_experiments.py
Результаты: results/width_experiments/, графики: plots/.
"""
import argparse
import logging
from functools import partial

from utils import visualization_utils as viz
from utils.experiment_utils import (
    PLOTS_DIR, RESULTS_DIR, add_common_args, aggregate_runs, format_percent, load_dataset,
    markdown_table, move_data, resolve_device, resolve_settings, run_with_seeds, save_json,
    setup_logging, write_text,
)
from utils.model_utils import MLP, WIDTH_SCHEMES, width_scheme

logger = logging.getLogger(__name__)
OUT_DIR = RESULTS_DIR / "width_experiments"

WIDTH_CONFIGS = {                    # размеры трёх скрытых слоёв (плюс выходной слой на 10 классов)
    "узкие [64, 32, 16]": [64, 32, 16],
    "средние [256, 128, 64]": [256, 128, 64],
    "широкие [1024, 512, 256]": [1024, 512, 256],
    "очень широкие [2048, 1024, 512]": [2048, 1024, 512],
}
GRID_WIDTHS = [32, 64, 128, 256, 512]
SCHEME_NAMES = {"constant": "постоянная", "narrowing": "сужение", "expanding": "расширение"}


def train_architecture(data, hidden_sizes, settings, epochs, device):
    """Обучает сеть с заданными скрытыми слоями. Возвращает агрегированные результаты и число параметров."""
    factory = partial(MLP, data["input_size"], hidden_sizes, data["num_classes"])
    runs = run_with_seeds(factory, data, settings["seeds"], epochs=epochs,
                          batch_size=settings["batch_size"], device=device)
    entry = aggregate_runs(runs["histories"])
    entry["parameters"] = runs["parameters"]
    entry["hidden_sizes"] = list(hidden_sizes)
    return entry


def run_width_experiment(data, configs, settings, device):
    """Задание 2.1: все конфигурации ширины при одинаковой глубине."""
    results = {}
    for name, hidden in configs.items():
        results[name] = train_architecture(data, hidden, settings, settings["epochs"], device)
        s = results[name]["summary"]
        logger.info("%s: параметров=%s, train=%s, test=%s, время=%.1f с", name, f"{results[name]['parameters']:,}",
                    format_percent(s["final_train_acc"]["mean"]), format_percent(s["final_test_acc"]["mean"]),
                    s["total_time"]["mean"])
    return results


def grid_configs(widths=GRID_WIDTHS, schemes=WIDTH_SCHEMES, n_layers=3):
    """Все комбинации (схема, базовая ширина) и соответствующие размеры слоёв."""
    return {(scheme, base): width_scheme(base, scheme, n_layers) for scheme in schemes for base in widths}


def run_grid_search(data, settings, device, widths=GRID_WIDTHS, schemes=WIDTH_SCHEMES):
    """Задание 2.2: grid search по базовой ширине и схеме изменения ширины."""
    results = {}
    for (scheme, base), hidden in grid_configs(widths, schemes).items():
        entry = train_architecture(data, hidden, settings, settings["grid_epochs"], device)
        results[(scheme, base)] = entry
        logger.info("схема=%s, база=%d, слои=%s: test=%s, параметров=%s", scheme, base, hidden,
                    format_percent(entry["summary"]["best_test_acc"]["mean"]), f"{entry['parameters']:,}")
    return results


def best_grid_cell(results, tolerance=0.002):
    """Лучшая комбинация по точности и самая лёгкая комбинация (меньше всего параметров) в пределах tolerance."""
    scores = {key: entry["summary"]["best_test_acc"]["mean"] for key, entry in results.items()}
    best = max(scores, key=scores.get)
    close = [key for key in scores if scores[key] >= scores[best] - tolerance]
    lightest = min(close, key=lambda key: results[key]["parameters"])
    return best, lightest


def grid_matrix(results, widths, schemes, getter):
    """Матрица (схемы x ширины) значений getter(entry)."""
    return [[getter(results[(scheme, base)]) for base in widths] for scheme in schemes]


def width_table(results):
    rows = []
    for name, entry in results.items():
        s = entry["summary"]
        rows.append([name, f"{entry['parameters']:,}", format_percent(s["final_train_acc"]["mean"]),
                     format_percent(s["final_test_acc"]["mean"]), format_percent(s["gap"]["mean"]),
                     f"{s['mean_epoch_time']['mean']:.2f}", f"{s['total_time']['mean']:.1f}"])
    headers = ["Конфигурация", "Параметров", "Train acc", "Test acc", "Разрыв", "Время эпохи, с", "Время всего, с"]
    return markdown_table(headers, rows)


def make_plots(dataset, width_results, grid_results, widths=GRID_WIDTHS, schemes=WIDTH_SCHEMES):
    curves = {name: entry["curves"] for name, entry in width_results.items()}
    labels = list(curves)
    viz.plot_curves(curves, [("train_loss", "Потеря (train)"), ("test_loss", "Потеря (test)"),
                             ("test_acc", "Accuracy (test)")],
                    f"{dataset}: кривые обучения для разной ширины", PLOTS_DIR / f"width_curves_{dataset}.png")
    viz.plot_bars(labels, [e["summary"]["final_test_acc"]["mean"] for e in width_results.values()],
                  "Accuracy (test)", f"{dataset}: точность", PLOTS_DIR / f"width_accuracy_{dataset}.png")
    viz.plot_bars(labels, [e["summary"]["total_time"]["mean"] for e in width_results.values()],
                  "Время обучения, с", f"{dataset}: время обучения", PLOTS_DIR / f"width_time_{dataset}.png",
                  fmt="{:.1f}")
    viz.plot_scatter([e["parameters"] for e in width_results.values()],
                     [e["summary"]["final_test_acc"]["mean"] for e in width_results.values()], labels,
                     "Число параметров (логарифмическая шкала)", "Accuracy (test)",
                     f"{dataset}: точность и число параметров", PLOTS_DIR / f"width_params_{dataset}.png", logx=True)
    scheme_labels = [SCHEME_NAMES[s] for s in schemes]
    viz.plot_heatmap(grid_matrix(grid_results, widths, schemes, lambda e: e["summary"]["best_test_acc"]["mean"]),
                     scheme_labels, widths, f"{dataset}: grid search, лучшая точность на test",
                     PLOTS_DIR / f"width_grid_acc_{dataset}.png", colorbar_label="accuracy")
    viz.plot_heatmap(grid_matrix(grid_results, widths, schemes, lambda e: e["parameters"] / 1e6),
                     scheme_labels, widths, f"{dataset}: число параметров, млн",
                     PLOTS_DIR / f"width_grid_params_{dataset}.png", fmt="{:.2f}", cmap="magma",
                     colorbar_label="млн параметров")


def make_report(dataset, settings, width_results, grid_results, widths=GRID_WIDTHS):
    best, lightest = best_grid_cell(grid_results)
    lines = [f"# Эксперименты с шириной: {dataset}\n", f"Настройки: {settings}.\n",
             "## 2.1 Сравнение ширины (три скрытых слоя)\n", width_table(width_results), "",
             "## 2.2 Grid search\n",
             f"Базовая ширина: {widths}; схемы: " + ", ".join(SCHEME_NAMES.values()) +
             f". Эпох на модель: {settings['grid_epochs']}.\n"]
    rows = []
    for scheme in WIDTH_SCHEMES:
        rows.append([SCHEME_NAMES[scheme]] + [
            f"{format_percent(grid_results[(scheme, b)]['summary']['best_test_acc']['mean'])}" for b in widths])
    lines += ["Лучшая точность на test:\n", markdown_table(["Схема"] + [str(w) for w in widths], rows), "",
              f"Лучшая комбинация: схема «{SCHEME_NAMES[best[0]]}», база {best[1]}, слои "
              f"{grid_results[best]['hidden_sizes']}, точность "
              f"{format_percent(grid_results[best]['summary']['best_test_acc']['mean'])}, "
              f"параметров {grid_results[best]['parameters']:,}.\n",
              f"Самая лёгкая комбинация в пределах 0.2 процентного пункта от лучшей: схема "
              f"«{SCHEME_NAMES[lightest[0]]}», база {lightest[1]}, слои {grid_results[lightest]['hidden_sizes']}, "
              f"параметров {grid_results[lightest]['parameters']:,}.\n"]
    return "\n".join(lines)


def grid_to_json(results):
    """Ключи (схема, ширина) нельзя записать в JSON, поэтому превращаем их в строки."""
    return {f"{scheme}_{base}": entry for (scheme, base), entry in results.items()}


def run_dataset(dataset, settings, device):
    logger.info("=== Датасет: %s ===", dataset)
    data = move_data(load_dataset(dataset, settings["train_size"], settings["test_size"]), device)
    logger.info("--- 2.1 Сравнение ширины ---")
    width_results = run_width_experiment(data, WIDTH_CONFIGS, settings, device)
    logger.info("--- 2.2 Grid search ---")
    grid_results = run_grid_search(data, settings, device)
    make_plots(dataset, width_results, grid_results)
    save_json({"settings": settings, "width": width_results, "grid": grid_to_json(grid_results)},
              OUT_DIR / f"results_{dataset}.json")
    write_text(OUT_DIR / f"results_{dataset}.md", make_report(dataset, settings, width_results, grid_results))
    logger.info("Результаты сохранены в %s", OUT_DIR)
    return width_results, grid_results


def main(argv=None):
    parser = add_common_args(argparse.ArgumentParser(description="Эксперименты с шириной сети"))
    args = parser.parse_args(argv)
    setup_logging(log_file=OUT_DIR / "width_experiments.log")
    settings = resolve_settings(args)
    device = resolve_device(args.device)
    logger.info("Устройство: %s, настройки: %s", device, settings)
    for dataset in args.datasets:
        run_dataset(dataset, settings, device)


if __name__ == "__main__":
    main()