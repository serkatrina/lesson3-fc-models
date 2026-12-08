"""Тесты графиков: каждая функция должна создавать непустой файл."""
import numpy as np

from utils import visualization_utils as viz


def make_curves(offset=0.0, epochs=6):
    base = [0.5 + 0.08 * i + offset for i in range(epochs)]
    return {"train_loss": [1.0 - 0.1 * i for i in range(epochs)], "test_loss": [1.1 - 0.08 * i for i in range(epochs)],
            "train_acc": base, "test_acc": [v - 0.05 for v in base]}


def assert_file(path):
    assert path.exists() and path.stat().st_size > 0


def test_plot_curves(tmp_path):
    curves = {"A": make_curves(), "B": make_curves(0.02)}
    path = viz.plot_curves(curves, [("train_loss", "Потеря"), ("test_acc", "Accuracy")], "тест",
                           tmp_path / "curves.png")
    assert_file(path)


def test_plot_train_test_with_several_rows(tmp_path):
    curves = {f"модель {i}": make_curves(0.01 * i) for i in range(5)}
    assert_file(viz.plot_train_test(curves, "тест", tmp_path / "train_test.png", ncols=2))


def test_plot_bars_with_and_without_errors(tmp_path):
    assert_file(viz.plot_bars(["a", "b", "c"], [0.9, 0.95, 0.93], "acc", "тест", tmp_path / "bars.png"))
    assert_file(viz.plot_bars(["a", "b"], [1.0, 2.0], "время", "тест", tmp_path / "bars_err.png",
                              errors=[0.1, 0.2], fmt="{:.1f}"))


def test_plot_heatmap_handles_missing_cells(tmp_path):
    matrix = [[0.9, 0.92, float("nan")], [0.95, 0.94, 0.96]]
    assert_file(viz.plot_heatmap(matrix, ["строка 1", "строка 2"], [1, 2, 3], "тест", tmp_path / "heat.png"))
    assert_file(viz.plot_heatmap(matrix, ["a", "b"], [1, 2, 3], "тест", tmp_path / "heat2.png", cmap="magma"))


def test_plot_weight_histograms(tmp_path):
    rng = np.random.default_rng(0)
    weights = {f"вариант {i}": rng.normal(0, 0.05 * (i + 1), 2000) for i in range(4)}
    assert_file(viz.plot_weight_histograms(weights, "тест", tmp_path / "weights.png", ncols=2))


def test_plot_scatter_with_log_axis(tmp_path):
    assert_file(viz.plot_scatter([1e4, 1e5, 1e6], [0.8, 0.9, 0.95], ["a", "b", "c"], "параметры", "acc", "тест",
                                 tmp_path / "scatter.png", logx=True))


def test_creates_missing_folders(tmp_path):
    path = viz.plot_bars(["a"], [1.0], "y", "t", tmp_path / "new" / "folder" / "bars.png")
    assert_file(path)