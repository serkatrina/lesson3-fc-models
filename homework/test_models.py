"""Тесты моделей: структура сети, число параметров, dropout, BatchNorm."""
import pytest
import torch
import torch.nn as nn

from utils import model_utils as mu


def layer_types(model):
    return [type(layer).__name__ for layer in model.net]


def test_mlp_layer_order_with_dropout_and_batch_norm():
    model = mu.MLP(10, [8, 4], 3, dropout=0.2, batch_norm=True)
    assert layer_types(model) == ["Linear", "BatchNorm1d", "ReLU", "ScheduledDropout",
                                  "Linear", "BatchNorm1d", "ReLU", "ScheduledDropout", "Linear"]


def test_mlp_without_hidden_layers_is_linear_classifier():
    model = mu.MLP(784, [], 10)
    assert layer_types(model) == ["Linear"]
    assert mu.count_parameters(model) == 784 * 10 + 10 == 7850


def test_parameter_counts():
    assert mu.count_parameters(mu.MLP(784, [256], 10)) == 784 * 256 + 256 + 256 * 10 + 10 == 203530
    # BatchNorm добавляет по 2 обучаемых параметра (масштаб и сдвиг) на каждый нейрон
    assert mu.count_parameters(mu.MLP(10, [8], 3, batch_norm=True)) == 10 * 8 + 8 + 2 * 8 + 8 * 3 + 3 == 131


def test_forward_flattens_images():
    model = mu.MLP(28 * 28, [16], 10)
    assert tuple(model(torch.randn(4, 1, 28, 28)).shape) == (4, 10)
    assert tuple(model(torch.randn(4, 784)).shape) == (4, 10)


def test_per_layer_dropout_rates_skip_zero_layers():
    model = mu.MLP(10, [8, 8, 8], 3, dropout=[0.3, 0.0, 0.5])
    rates = [layer.p for layer in model.net if isinstance(layer, mu.ScheduledDropout)]
    assert rates == [0.3, 0.5]
    with pytest.raises(ValueError):
        mu.MLP(10, [8, 8], 3, dropout=[0.3])


def test_scheduled_dropout_train_and_eval():
    layer = mu.ScheduledDropout(0.5)
    x = torch.ones(1000, 10)
    layer.eval()
    assert torch.equal(layer(x), x)                       # в режиме eval dropout ничего не меняет
    layer.train()
    out = layer(x)
    assert 0.3 < (out == 0).float().mean().item() < 0.7   # около половины значений обнулено
    assert out.max().item() == pytest.approx(2.0)         # остальные масштабируются на 1/(1-p)
    layer.set_rate(0.0)
    assert torch.equal(layer(x), x)
    with pytest.raises(ValueError):
        layer.set_rate(1.0)


def test_set_dropout_rate_updates_all_layers():
    model = mu.MLP(10, [8, 8], 3, dropout=0.1)
    mu.set_dropout_rate(model, 0.4)
    assert [l.p for l in model.net if isinstance(l, mu.ScheduledDropout)] == [0.4, 0.4]


def test_dropout_hook_follows_schedule():
    model = mu.MLP(10, [8], 3, dropout=0.1)
    hook = mu.make_dropout_hook(0.1, 0.5)
    hook(model, 3, 5)
    layer = next(l for l in model.net if isinstance(l, mu.ScheduledDropout))
    assert layer.p == pytest.approx(0.3)
    hook(model, 5, 5)
    assert layer.p == pytest.approx(0.5)


def test_batch_norm_momentum_is_applied():
    model = mu.MLP(10, [8], 3, batch_norm=True, bn_momentum=0.5)
    norm = next(l for l in model.modules() if isinstance(l, nn.BatchNorm1d))
    assert norm.momentum == 0.5


def test_other_activations_and_errors():
    assert "Tanh" in layer_types(mu.MLP(10, [8], 3, activation="tanh"))
    with pytest.raises(ValueError):
        mu.MLP(10, [8], 3, activation="unknown")


def test_collect_layer_weights():
    model = mu.MLP(10, [8, 4], 3)
    all_layers = mu.collect_layer_weights(model)
    assert [w.size for w in all_layers] == [80, 32, 12]
    assert [w.size for w in mu.collect_layer_weights(model, include_output=False)] == [80, 32]