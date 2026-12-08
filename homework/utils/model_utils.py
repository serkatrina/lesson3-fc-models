"""Модели и вспомогательные функции для экспериментов с полносвязными сетями."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
WIDTH_SCHEMES = ("constant", "narrowing", "expanding")


class ScheduledDropout(nn.Module):
    """Dropout, коэффициент которого можно менять прямо во время обучения.

    Обычный nn.Dropout хранит коэффициент p, который не принято менять. Здесь p доступен
    как атрибут и меняется методом set_rate(), что нужно для адаптивного dropout.
    """

    def __init__(self, p=0.5):
        super().__init__()
        self.set_rate(p)

    def set_rate(self, p):
        if not 0.0 <= p < 1.0:
            raise ValueError("Коэффициент dropout должен быть в диапазоне [0, 1)")
        self.p = float(p)

    def forward(self, x):
        return F.dropout(x, p=self.p, training=self.training)

    def extra_repr(self):
        return f"p={self.p}"


def make_activation(name):
    """Создаёт функцию активации по названию."""
    if name not in ACTIVATIONS:
        raise ValueError(f"Неизвестная активация {name!r}. Доступны: {list(ACTIVATIONS)}")
    return ACTIVATIONS[name]()


def expand_dropout(dropout, n_layers):
    """Превращает число или список в список коэффициентов dropout по одному на скрытый слой."""
    if isinstance(dropout, (list, tuple)):
        if len(dropout) != n_layers:
            raise ValueError(f"Нужно {n_layers} коэффициентов dropout, а передано {len(dropout)}")
        return [float(p) for p in dropout]
    return [float(dropout)] * n_layers


class MLP(nn.Module):
    """Полносвязная сеть: [Linear -> (BatchNorm) -> активация -> (Dropout)] x N -> Linear.

    hidden_sizes: размеры скрытых слоёв. Пустой список даёт линейный классификатор.
    dropout: число (для всех скрытых слоёв) или список (по одному коэффициенту на слой).
    bn_momentum: параметр momentum у BatchNorm (скорость обновления накопленных статистик).
    """

    def __init__(self, input_size, hidden_sizes, num_classes=10, activation="relu",
                 dropout=0.0, batch_norm=False, bn_momentum=0.1):
        super().__init__()
        hidden_sizes = list(hidden_sizes)
        rates = expand_dropout(dropout, len(hidden_sizes))
        layers = []
        previous = input_size
        for size, rate in zip(hidden_sizes, rates):
            layers.append(nn.Linear(previous, size))
            if batch_norm:
                layers.append(nn.BatchNorm1d(size, momentum=bn_momentum))
            layers.append(make_activation(activation))
            if rate > 0:
                layers.append(ScheduledDropout(rate))
            previous = size
        layers.append(nn.Linear(previous, num_classes))
        self.net = nn.Sequential(*layers)
        self.hidden_sizes = hidden_sizes

    def forward(self, x):
        return self.net(x.flatten(1))                      # картинки превращаем в векторы


def count_parameters(model):
    """Число обучаемых параметров."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def depth_to_hidden(depth, width):
    """Глубина (число линейных слоёв) -> размеры скрытых слоёв. depth=1 это линейный классификатор."""
    if depth < 1:
        raise ValueError("Глубина должна быть не меньше 1")
    return [width] * (depth - 1)


def width_scheme(base, scheme, n_layers=3):
    """Размеры скрытых слоёв по схеме: constant (одинаковые), narrowing (сужение), expanding (расширение)."""
    if scheme not in WIDTH_SCHEMES:
        raise ValueError(f"Неизвестная схема {scheme!r}. Доступны: {list(WIDTH_SCHEMES)}")
    narrowing = [max(base // (2 ** i), 1) for i in range(n_layers)]      # base, base/2, base/4
    if scheme == "constant":
        return [base] * n_layers
    if scheme == "narrowing":
        return narrowing
    return narrowing[::-1]                                              # base/4, base/2, base


def scheduled_rate(start, end, epoch, epochs):
    """Коэффициент dropout на эпохе epoch (с 1 по epochs): линейно от start до end."""
    if epochs < 1 or not 1 <= epoch <= epochs:
        raise ValueError("epoch должна быть в диапазоне 1..epochs")
    fraction = (epoch - 1) / max(epochs - 1, 1)
    return start + (end - start) * fraction


def set_dropout_rate(model, p):
    """Устанавливает один коэффициент dropout во всех слоях ScheduledDropout."""
    for module in model.modules():
        if isinstance(module, ScheduledDropout):
            module.set_rate(p)


def make_dropout_hook(start, end):
    """Функция для train_and_evaluate: перед каждой эпохой меняет коэффициент dropout."""
    def hook(model, epoch, epochs):
        set_dropout_rate(model, scheduled_rate(start, end, epoch, epochs))
    return hook


def collect_layer_weights(model, include_output=True):
    """Веса всех линейных слоёв (каждый слой как плоский массив NumPy)."""
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if not include_output:
        linears = linears[:-1]
    return [m.weight.detach().cpu().numpy().ravel() for m in linears]


def weight_statistics(weight_arrays, near_zero=0.01):
    """Статистика распределения весов: среднее, стандартное отклонение, доля почти нулевых весов."""
    weights = np.concatenate([np.asarray(w).ravel() for w in weight_arrays])
    return {
        "mean": float(weights.mean()),
        "std": float(weights.std()),
        "mean_abs": float(np.abs(weights).mean()),
        "max_abs": float(np.abs(weights).max()),
        "fraction_near_zero": float((np.abs(weights) < near_zero).mean()),
    }