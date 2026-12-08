"""Тесты обучения и экспериментов на небольшом искусственном датасете (без скачивания данных)."""
import json

import pytest
import torch

import homework_depth_experiments as depth
import homework_regularization_experiments as regularization
import homework_width_experiments as width
from utils import experiment_utils as eu
from utils import model_utils as mu

SETTINGS = {"train_size": 600, "test_size": 200, "epochs": 2, "grid_epochs": 1, "reg_epochs": 2,
            "seeds": 1, "batch_size": 64}


@pytest.fixture(scope="module")
def data():
    return eu.make_synthetic_data(n_train=600, n_test=200, input_size=20, num_classes=3)


def test_synthetic_data_shapes(data):
    assert tuple(data["X_train"].shape) == (600, 20) and tuple(data["y_test"].shape) == (200,)
    assert data["num_classes"] == 3 and data["input_size"] == 20


def test_evaluate_returns_valid_numbers(data):
    model = mu.MLP(20, [16], 3)
    loss, accuracy = eu.evaluate(model, data["X_test"], data["y_test"])
    assert loss > 0 and 0.0 <= accuracy <= 1.0


def test_model_learns_synthetic_data(data):
    torch.manual_seed(0)
    model = mu.MLP(20, [32], 3)
    history = eu.train_and_evaluate(model, data, epochs=15, lr=0.01, batch_size=64)
    assert len(history["test_acc"]) == 15 and set(history) == {"train_loss", "train_acc", "test_loss",
                                                                "test_acc", "epoch_time"}
    assert history["test_acc"][-1] > 0.9 and history["train_loss"][-1] < history["train_loss"][0]
    assert all(t > 0 for t in history["epoch_time"])


def test_training_is_reproducible(data):
    runs = []
    for _ in range(2):
        out = eu.run_with_seeds(lambda: mu.MLP(20, [16], 3, dropout=0.3), data, 1, epochs=3, batch_size=64)
        runs.append(out["histories"][0]["test_acc"])
    assert runs[0] == runs[1]


def test_run_with_seeds_returns_all_runs(data):
    out = eu.run_with_seeds(lambda: mu.MLP(20, [8], 3), data, 2, epochs=1, batch_size=64)
    assert len(out["histories"]) == 2 and out["parameters"] == 20 * 8 + 8 + 8 * 3 + 3


def test_weight_decay_shrinks_weights(data):
    norms = {}
    for decay in (0.0, 0.1):
        out = eu.run_with_seeds(lambda: mu.MLP(20, [32], 3), data, 1, epochs=10, batch_size=64, weight_decay=decay)
        norms[decay] = sum(w.abs().sum().item() for w in map(torch.as_tensor, mu.collect_layer_weights(out["model"])))
    assert norms[0.1] < norms[0.0]


def test_epoch_hook_is_called_every_epoch_and_schedules_dropout(data):
    calls = []
    hook_rate = mu.make_dropout_hook(0.1, 0.5)

    def hook(model, epoch, epochs):
        calls.append((epoch, epochs))
        hook_rate(model, epoch, epochs)

    model = mu.MLP(20, [16], 3, dropout=0.1)
    eu.train_and_evaluate(model, data, epochs=4, batch_size=64, epoch_hook=hook)
    assert calls == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert next(l for l in model.net if isinstance(l, mu.ScheduledDropout)).p == pytest.approx(0.5)


def test_batch_norm_survives_last_batch_of_one_sample():
    small = eu.make_synthetic_data(n_train=129, n_test=50, input_size=20, num_classes=3)
    model = mu.MLP(20, [16], 3, batch_norm=True)
    history = eu.train_and_evaluate(model, small, epochs=1, batch_size=128)     # последний батч: 1 объект
    assert len(history["test_acc"]) == 1


def test_train_validation_errors(data):
    with pytest.raises(ValueError):
        eu.train_and_evaluate(mu.MLP(20, [8], 3), data, epochs=0)


def test_resolve_device():
    assert eu.resolve_device("cpu") == "cpu"
    assert eu.resolve_device("auto") in ("cpu", "cuda", "mps")
    with pytest.raises(ValueError):
        eu.resolve_device("tpu")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            eu.resolve_device("cuda")


def test_load_dataset_errors():
    with pytest.raises(ValueError):
        eu.load_dataset("imagenet")
    assert eu.load_dataset("synthetic")["name"] == "synthetic"


@pytest.mark.skipif(not (eu.DATA_DIR / "MNIST").exists(), reason="MNIST ещё не скачан в data/")
def test_load_real_mnist_subset():
    mnist = eu.load_dataset("mnist", train_size=500, test_size=200)
    assert tuple(mnist["X_train"].shape) == (500, 784) and tuple(mnist["y_test"].shape) == (200,)
    assert mnist["num_classes"] == 10 and abs(mnist["X_train"].mean().item()) < 0.5


# --------------------------- эксперименты целиком (на искусственных данных) ---------------------------
def test_depth_experiment_pipeline(data, tmp_path, monkeypatch):
    monkeypatch.setattr(depth, "PLOTS_DIR", tmp_path / "plots")
    monkeypatch.setattr(depth, "OUT_DIR", tmp_path / "results")
    results = depth.run_dataset("synthetic", SETTINGS, "cpu", depths=[1, 2, 3])
    assert set(results) == set(depth.VARIANTS) and list(results["без регуляризации"]) == [1, 2, 3]
    assert results["без регуляризации"][1]["parameters"] == 20 * 3 + 3                  # линейный классификатор
    assert (tmp_path / "plots" / "depth_curves_synthetic.png").exists()
    assert (tmp_path / "plots" / "depth_variants_acc_synthetic.png").exists()
    saved = json.loads((tmp_path / "results" / "results_synthetic.json").read_text(encoding="utf-8"))
    assert "без регуляризации" in saved["results"]
    assert "Лучшая глубина" in (tmp_path / "results" / "results_synthetic.md").read_text(encoding="utf-8")


def test_width_experiment_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(width, "PLOTS_DIR", tmp_path / "plots")
    monkeypatch.setattr(width, "OUT_DIR", tmp_path / "results")
    width_results, grid_results = width.run_dataset("synthetic", SETTINGS, "cpu")
    assert list(width_results) == list(width.WIDTH_CONFIGS) and len(grid_results) == 15
    params = [e["parameters"] for e in width_results.values()]
    assert params == sorted(params)                                                      # шире значит больше параметров
    assert (tmp_path / "plots" / "width_grid_acc_synthetic.png").exists()
    assert "Лучшая комбинация" in (tmp_path / "results" / "results_synthetic.md").read_text(encoding="utf-8")


def test_regularization_experiment_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(regularization, "PLOTS_DIR", tmp_path / "plots")
    monkeypatch.setattr(regularization, "OUT_DIR", tmp_path / "results")
    saved = regularization.run_dataset("synthetic", SETTINGS, "cpu")
    assert set(saved["3.1"]) == set(regularization.VARIANTS_31)
    assert len(saved) == 2 + len(regularization.GROUPS_32)                            # настройки, 3.1 и группы 3.2
    stats = saved["3.1"]["без регуляризации"]["weight_stats"]
    assert stats["std"] > 0 and 0.0 <= stats["fraction_near_zero"] <= 1.0
    assert (tmp_path / "plots" / "reg31_weights_synthetic.png").exists()
    assert (tmp_path / "plots" / "reg32_1_curves_synthetic.png").exists()


@pytest.mark.parametrize("module, name", [(depth, "depth"), (width, "width"), (regularization, "regularization")])
def test_main_runs_with_command_line(module, name, tmp_path, monkeypatch):
    monkeypatch.setattr(module, "PLOTS_DIR", tmp_path / "plots")
    monkeypatch.setattr(module, "OUT_DIR", tmp_path / "results")
    module.main(["--profile", "quick", "--datasets", "synthetic", "--epochs", "1"])
    assert (tmp_path / "results" / "results_synthetic.json").exists()