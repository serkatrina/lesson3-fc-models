"""Тесты чистых функций (анализ результатов, схемы, расписания): не требуют обучения моделей."""
import argparse
import statistics

import numpy as np
import pytest

import homework_depth_experiments as depth
import homework_width_experiments as width
from utils import experiment_utils as eu
from utils import model_utils as mu


def make_history(test_acc, test_loss, train_acc=None, times=None):
    n = len(test_acc)
    return {"train_loss": [0.5] * n, "train_acc": train_acc or [0.95] * n, "test_loss": test_loss,
            "test_acc": test_acc, "epoch_time": times or [1.0] * n}


# ------------------------------- итоги запуска -------------------------------
def test_summarize_history_values():
    history = make_history([0.5, 0.8, 0.9, 0.85, 0.88], [1.0, 0.6, 0.4, 0.5, 0.55],
                           train_acc=[0.6, 0.9, 0.95, 0.97, 0.98], times=[1.0, 2.0, 3.0, 4.0, 5.0])
    s = eu.summarize_history(history)
    assert s["final_test_acc"] == 0.88 and s["best_test_acc"] == 0.9 and s["best_epoch"] == 3
    assert s["gap"] == pytest.approx(0.98 - 0.88)
    assert s["overfit_epoch"] == 3 and s["loss_increase"] == pytest.approx(0.15)
    assert s["max_acc_drop"] == pytest.approx(0.05)
    assert s["stability_std"] == pytest.approx(statistics.pstdev([0.5, 0.8, 0.9, 0.85, 0.88]))
    assert s["total_time"] == 15.0 and s["mean_epoch_time"] == 3.0


def test_summarize_history_without_overfitting():
    s = eu.summarize_history(make_history([0.5, 0.6, 0.7], [1.0, 0.8, 0.6]))
    assert s["overfit_epoch"] == 3 and s["loss_increase"] == 0.0 and s["max_acc_drop"] == 0.0


def test_summarize_history_single_epoch():
    s = eu.summarize_history(make_history([0.7], [0.9]))
    assert s["stability_std"] == 0.0 and s["best_epoch"] == 1


def test_aggregate_runs_mean_and_std():
    first = make_history([0.8, 0.9], [0.5, 0.4])
    second = make_history([0.6, 0.7], [0.7, 0.6])
    result = eu.aggregate_runs([first, second])
    assert result["n_runs"] == 2
    assert result["curves"]["test_acc"] == pytest.approx([0.7, 0.8])
    assert result["summary"]["final_test_acc"]["mean"] == pytest.approx(0.8)
    assert result["summary"]["final_test_acc"]["std"] == pytest.approx(0.1)      # (0.9 - 0.7) / 2
    with pytest.raises(ValueError):
        eu.aggregate_runs([])


def test_aggregate_single_run_has_zero_std():
    result = eu.aggregate_runs([make_history([0.8, 0.9], [0.5, 0.4])])
    assert result["summary"]["final_test_acc"]["std"] == 0.0


def test_select_best_and_simplest():
    scores = {1: 0.90, 2: 0.95, 3: 0.951, 5: 0.94}
    assert eu.select_best(scores, tolerance=0.002) == (3, 2)
    assert eu.select_best(scores, tolerance=0.0) == (3, 3)


def fake_entry(acc, params=100):
    return {"summary": {"best_test_acc": {"mean": acc}}, "parameters": params}


def test_best_depth_helper():
    results = {1: fake_entry(0.90), 2: fake_entry(0.95), 3: fake_entry(0.951)}
    assert depth.best_depth(results, tolerance=0.002) == (3, 2)


def test_best_grid_cell_prefers_fewer_parameters():
    results = {("constant", 64): fake_entry(0.950, 5000), ("narrowing", 64): fake_entry(0.9505, 9000),
               ("expanding", 64): fake_entry(0.90, 100)}
    best, lightest = width.best_grid_cell(results, tolerance=0.002)
    assert best == ("narrowing", 64) and lightest == ("constant", 64)


# ---------------------------- схемы, расписания, веса ----------------------------
def test_width_schemes():
    assert mu.width_scheme(512, "constant") == [512, 512, 512]
    assert mu.width_scheme(512, "narrowing") == [512, 256, 128]
    assert mu.width_scheme(512, "expanding") == [128, 256, 512]
    assert mu.width_scheme(8, "narrowing", n_layers=5) == [8, 4, 2, 1, 1]       # меньше 1 не бывает
    with pytest.raises(ValueError):
        mu.width_scheme(64, "unknown")


def test_depth_to_hidden_and_dropout_expansion():
    assert mu.depth_to_hidden(1, 256) == []
    assert mu.depth_to_hidden(3, 256) == [256, 256]
    with pytest.raises(ValueError):
        mu.depth_to_hidden(0, 256)
    assert mu.expand_dropout(0.3, 3) == [0.3, 0.3, 0.3]
    assert mu.expand_dropout([0.1, 0.2], 2) == [0.1, 0.2]
    with pytest.raises(ValueError):
        mu.expand_dropout([0.1], 2)


def test_scheduled_rate_is_linear():
    rates = [mu.scheduled_rate(0.1, 0.5, epoch, 5) for epoch in range(1, 6)]
    assert rates == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])
    assert mu.scheduled_rate(0.5, 0.1, 3, 5) == pytest.approx(0.3)                 # убывание
    assert mu.scheduled_rate(0.3, 0.3, 2, 4) == pytest.approx(0.3)                 # постоянный
    assert mu.scheduled_rate(0.1, 0.5, 1, 1) == 0.1                                # одна эпоха
    with pytest.raises(ValueError):
        mu.scheduled_rate(0.1, 0.5, 6, 5)


def test_weight_statistics():
    stats = mu.weight_statistics([np.array([0.0, 0.02]), np.array([-0.02, 0.0])])
    assert stats["mean"] == pytest.approx(0.0, abs=1e-12)
    assert stats["std"] == pytest.approx(0.0141421356, abs=1e-8)
    assert stats["mean_abs"] == pytest.approx(0.01)
    assert stats["max_abs"] == pytest.approx(0.02)
    assert stats["fraction_near_zero"] == pytest.approx(0.5)


# ----------------------------- сетки и таблицы -----------------------------
def test_grid_configs():
    grid = width.grid_configs()
    assert len(grid) == 15
    assert grid[("narrowing", 512)] == [512, 256, 128]
    assert grid[("expanding", 512)] == [128, 256, 512]
    assert grid[("constant", 32)] == [32, 32, 32]
    assert list(width.grid_to_json(grid))[0] == "constant_32"


def test_grid_matrix_layout():
    results = {(s, b): fake_entry(b / 1000) for s in width.WIDTH_SCHEMES for b in (32, 64)}
    matrix = width.grid_matrix(results, [32, 64], width.WIDTH_SCHEMES, lambda e: e["summary"]["best_test_acc"]["mean"])
    assert matrix == [[0.032, 0.064]] * 3


def test_markdown_table_and_percent():
    table = eu.markdown_table(["a", "b"], [[1, 2], [3, 4]])
    assert table.splitlines() == ["| a | b |", "|---|---|", "| 1 | 2 |", "| 3 | 4 |"]
    assert eu.format_percent(0.9731) == "97.31%"
    assert eu.format_percent(0.5, 1) == "50.0%"


def test_save_json_handles_numpy_and_int_keys(tmp_path):
    import json
    path = eu.save_json({1: {"x": np.float32(0.5), "arr": np.array([1, 2])}, "s": np.int64(3)}, tmp_path / "a" / "r.json")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == {"1": {"x": 0.5, "arr": [1, 2]}, "s": 3}


# ----------------------------- параметры командной строки -----------------------------
def test_resolve_settings_overrides_profile():
    parser = eu.add_common_args(argparse.ArgumentParser())
    quick = eu.resolve_settings(parser.parse_args(["--profile", "quick"]))
    assert quick["train_size"] == 3000 and quick["epochs"] == 3 and quick["batch_size"] == 128
    custom = eu.resolve_settings(parser.parse_args(["--epochs", "2", "--seeds", "3", "--train-size", "500",
                                                    "--batch-size", "32"]))
    assert custom["epochs"] == custom["grid_epochs"] == custom["reg_epochs"] == 2
    assert custom["seeds"] == 3 and custom["train_size"] == 500 and custom["batch_size"] == 32
    assert parser.parse_args([]).device == "cpu" and parser.parse_args([]).datasets == ["mnist", "cifar10"]