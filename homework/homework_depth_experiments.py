"""Домашнее задание 3, задание 1: влияние глубины полносвязной сети.

1.1  Сравнение моделей с 1, 2, 3, 5 и 7 линейными слоями (точность, кривые обучения, время).
1.2  Анализ переобучения, оптимальная глубина, сравнение с Dropout и BatchNorm.

Запуск (из папки homework):
    python homework_depth_experiments.py --profile quick        # быстрая проверка
    python homework_depth_experiments.py                         # основной запуск
Результаты: results/depth_experiments/, графики: plots/.
"""
import argparse
import logging
from functools import partial

from utils import visualization_utils as viz
from utils.experiment_utils import (
    PLOTS_DIR, RESULTS_DIR, add_common_args, aggregate_runs, format_percent, load_dataset,
    markdown_table, move_data, resolve_device, resolve_settings, run_with_seeds, save_json,
    select_best, setup_logging, write_text,
)
from utils.model_utils import MLP, depth_to_hidden

logger = logging.getLogger(__name__)
OUT_DIR = RESULTS_DIR / "depth_experiments"

DEPTHS = [1, 2, 3, 5, 7]            # число линейных слоёв (1 это линейный классификатор)
HIDDEN_WIDTH = 256                   # ширина скрытых слоёв
VARIANTS = {                         # варианты регуляризации для задания 1.2
    "без регуляризации": {},
    "dropout 0.3": {"dropout": 0.3},
    "batch_norm": {"batch_norm": True},
    "dropout 0.3 + batch_norm": {"dropout": 0.3, "batch_norm": True},
}


def run_depth_experiment(data, depths, variant, settings, device, hidden_width=HIDDEN_WIDTH):
    """Обучает модели всех глубин с одним вариантом регуляризации. Возвращает {глубина: результаты}."""
    results = {}
    for depth in depths:
        factory = partial(MLP, data["input_size"], depth_to_hidden(depth, hidden_width),
                          data["num_classes"], **variant)
        runs = run_with_seeds(factory, data, settings["seeds"], epochs=settings["epochs"],
                              batch_size=settings["batch_size"], device=device)
        entry = aggregate_runs(runs["histories"])
        entry["parameters"] = runs["parameters"]
        results[depth] = entry
        summary = entry["summary"]
        logger.info("глубина=%d, параметров=%d: train=%s, test=%s, время=%.1f с", depth, entry["parameters"],
                    format_percent(summary["final_train_acc"]["mean"]),
                    format_percent(summary["final_test_acc"]["mean"]), summary["total_time"]["mean"])
    return results


def best_depth(results, tolerance=0.002):
    """Лучшая глубина по максимальной точности на test и самая простая глубина, не хуже лучшей более чем на tolerance."""
    scores = {depth: entry["summary"]["best_test_acc"]["mean"] for depth, entry in results.items()}
    return select_best(scores, tolerance)


def depth_table(results):
    """Сводная таблица для одного варианта регуляризации."""
    rows = []
    for depth, entry in results.items():
        s = entry["summary"]
        rows.append([depth, f"{entry['parameters']:,}", format_percent(s["final_train_acc"]["mean"]),
                     format_percent(s["final_test_acc"]["mean"]), format_percent(s["best_test_acc"]["mean"]),
                     format_percent(s["gap"]["mean"]), int(round(s["overfit_epoch"]["mean"])),
                     f"{s['loss_increase']['mean']:.3f}", f"{s['mean_epoch_time']['mean']:.2f}",
                     f"{s['total_time']['mean']:.1f}"])
    headers = ["Слоёв", "Параметров", "Train acc", "Test acc (конец)", "Test acc (лучшая)", "Разрыв train-test",
               "Эпоха мин. test loss", "Рост test loss", "Время эпохи, с", "Время всего, с"]
    return markdown_table(headers, rows)


def variants_matrix(all_results, key):
    """Матрица (варианты x глубины) значений показателя key."""
    depths = list(next(iter(all_results.values())).keys())
    return [[all_results[v][d]["summary"][key]["mean"] for d in depths] for v in all_results], depths


def make_plots(dataset, plain, all_results):
    """Графики для одного датасета."""
    curves = {f"{depth} сл.": entry["curves"] for depth, entry in plain.items()}
    viz.plot_curves(curves, [("train_loss", "Потеря (train)"), ("test_loss", "Потеря (test)"),
                             ("test_acc", "Accuracy (test)")],
                    f"{dataset}: кривые обучения для разной глубины", PLOTS_DIR / f"depth_curves_{dataset}.png")
    viz.plot_train_test(curves, f"{dataset}: точность на train и test по эпохам",
                        PLOTS_DIR / f"depth_train_test_{dataset}.png")
    labels = list(curves)
    viz.plot_bars(labels, [e["summary"]["total_time"]["mean"] for e in plain.values()],
                  "Время обучения, с", f"{dataset}: время обучения", PLOTS_DIR / f"depth_time_{dataset}.png",
                  fmt="{:.1f}")
    matrix, depths = variants_matrix(all_results, "best_test_acc")
    viz.plot_heatmap(matrix, list(all_results), [f"{d} сл." for d in depths],
                     f"{dataset}: лучшая точность на test", PLOTS_DIR / f"depth_variants_acc_{dataset}.png",
                     colorbar_label="accuracy")
    matrix, _ = variants_matrix(all_results, "gap")
    viz.plot_heatmap(matrix, list(all_results), [f"{d} сл." for d in depths],
                     f"{dataset}: разрыв train-test (меньше значит меньше переобучение)",
                     PLOTS_DIR / f"depth_variants_gap_{dataset}.png", cmap="magma", colorbar_label="train acc - test acc")


def make_report(dataset, settings, all_results):
    """Текст results_<dataset>.md с таблицами и вычисленными выводами."""
    plain = all_results["без регуляризации"]
    best, simplest = best_depth(plain)
    lines = [f"# Эксперименты с глубиной: {dataset}\n",
             f"Настройки: {settings}. Ширина скрытых слоёв: {HIDDEN_WIDTH}.\n",
             "## 1.1 Сравнение глубины (без регуляризации)\n", depth_table(plain), "",
             f"Лучшая глубина по точности на test: **{best}** слоёв; самая простая глубина, не уступающая "
             f"лучшей более чем на 0.2 процентного пункта: **{simplest}** слоёв.\n",
             "## 1.2 Переобучение\n",
             "Эпоха минимальной потери на test показывает, когда начинается переобучение: если она раньше "
             "последней эпохи, а потеря потом растёт («Рост test loss» больше нуля), модель переобучается.\n"]
    rows = []
    for variant, results in all_results.items():
        b, s = best_depth(results)
        rows.append([variant] + [f"{format_percent(results[d]['summary']['best_test_acc']['mean'])} "
                                 f"(разрыв {format_percent(results[d]['summary']['gap']['mean'], 1)})"
                                 for d in results] + [b])
    headers = ["Вариант"] + [f"{d} сл." for d in next(iter(all_results.values()))] + ["Лучшая глубина"]
    lines += ["Лучшая точность на test (в скобках разрыв train-test в конце обучения):\n",
              markdown_table(headers, rows), ""]
    return "\n".join(lines)


def run_dataset(dataset, settings, device, depths=DEPTHS):
    """Все эксперименты задания 1 для одного датасета."""
    logger.info("=== Датасет: %s ===", dataset)
    data = move_data(load_dataset(dataset, settings["train_size"], settings["test_size"]), device)
    all_results = {}
    for variant_name, variant in VARIANTS.items():
        logger.info("--- Вариант: %s ---", variant_name)
        all_results[variant_name] = run_depth_experiment(data, depths, variant, settings, device)
    make_plots(dataset, all_results["без регуляризации"], all_results)
    save_json({"settings": settings, "results": all_results}, OUT_DIR / f"results_{dataset}.json")
    write_text(OUT_DIR / f"results_{dataset}.md", make_report(dataset, settings, all_results))
    logger.info("Результаты сохранены в %s", OUT_DIR)
    return all_results


def main(argv=None):
    parser = add_common_args(argparse.ArgumentParser(description="Эксперименты с глубиной сети"))
    args = parser.parse_args(argv)
    setup_logging(log_file=OUT_DIR / "depth_experiments.log")
    settings = resolve_settings(args)
    device = resolve_device(args.device)
    logger.info("Устройство: %s, настройки: %s", device, settings)
    for dataset in args.datasets:
        run_dataset(dataset, settings, device)


if __name__ == "__main__":
    main()