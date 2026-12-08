"""Данные, цикл обучения, агрегирование результатов и сохранение для экспериментов."""
import json
import logging
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from utils.model_utils import count_parameters

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"

# Размеры выборок и число эпох. quick это быстрая проверка, standard это основной запуск.
PROFILES = {
    "quick": dict(train_size=3000, test_size=1000, epochs=3, grid_epochs=2, reg_epochs=4, seeds=1),
    "standard": dict(train_size=20000, test_size=10000, epochs=12, grid_epochs=8, reg_epochs=20, seeds=1),
}


def add_common_args(parser):
    """Общие параметры командной строки для всех скриптов экспериментов."""
    parser.add_argument("--profile", choices=list(PROFILES), default="standard",
                        help="quick: быстрая проверка (несколько минут), standard: основной запуск")
    parser.add_argument("--datasets", nargs="+", default=["mnist", "cifar10"],
                        choices=["mnist", "cifar10", "synthetic"], help="на каких датасетах запускать")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps", "auto"],
                        help="устройство для обучения (по умолчанию cpu)")
    parser.add_argument("--seeds", type=int, default=None, help="сколько раз повторять обучение с разными seed")
    parser.add_argument("--epochs", type=int, default=None, help="число эпох (заменяет значение из профиля)")
    parser.add_argument("--train-size", type=int, default=None, help="размер обучающей выборки")
    parser.add_argument("--batch-size", type=int, default=128)
    return parser


def resolve_settings(args):
    """Собирает настройки запуска: значения профиля, поверх них параметры из командной строки."""
    settings = dict(PROFILES[args.profile])
    if args.epochs is not None:
        settings["epochs"] = settings["grid_epochs"] = settings["reg_epochs"] = args.epochs
    if args.seeds is not None:
        settings["seeds"] = args.seeds
    if args.train_size is not None:
        settings["train_size"] = args.train_size
    settings["batch_size"] = args.batch_size
    return settings


def setup_logging(level=logging.INFO, log_file=None):
    """Логи в консоль и (по желанию) в файл."""
    handlers = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=handlers, force=True)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


def set_seed(seed):
    """Фиксирует случайность для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name="cpu"):
    """Выбор устройства: 'cpu', 'cuda', 'mps' или 'auto' (лучшее из доступных)."""
    mps = getattr(torch.backends, "mps", None)
    mps_ok = mps is not None and mps.is_available()
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if mps_ok else "cpu"
    if name not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Неизвестное устройство {name!r}")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна на этом компьютере")
    if name == "mps" and not mps_ok:
        raise RuntimeError("MPS недоступен на этом компьютере")
    return name


def synchronize(device):
    """Ждёт завершения операций на GPU (они выполняются асинхронно), нужно для точных замеров времени."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------
def make_synthetic_data(n_train=600, n_test=200, input_size=20, num_classes=3, seed=0, noise=1.0):
    """Небольшой искусственный датасет (облака точек) для быстрых проверок без скачивания."""
    generator = torch.Generator().manual_seed(seed)
    centers = 2.0 * torch.randn(num_classes, input_size, generator=generator)

    def sample(n):
        y = torch.randint(0, num_classes, (n,), generator=generator)
        X = centers[y] + noise * torch.randn(n, input_size, generator=generator)
        return X, y

    X_train, y_train = sample(n_train)
    X_test, y_test = sample(n_test)
    return {"name": "synthetic", "X_train": X_train, "y_train": y_train, "X_test": X_test,
            "y_test": y_test, "input_size": input_size, "num_classes": num_classes}


def _take_subset(X, y, size, seed):
    """Случайная подвыборка из size объектов (если size не задан или больше размера, берётся всё)."""
    if size is None or size >= len(X):
        return X, y
    generator = torch.Generator().manual_seed(seed)
    index = torch.randperm(len(X), generator=generator)[:size]
    return X[index], y[index]


def load_dataset(name: str, train_size: int | None = None, test_size: int | None = None, data_dir: Path = DATA_DIR) -> dict:
    from datasets import load_dataset as hf_load

    name = name.lower()
    if name == "mnist":
        ds = hf_load("ylecun/mnist")
        tr = ds["train"] if train_size is None else ds["train"].select(range(min(train_size, len(ds["train"]))))
        te = ds["test"] if test_size is None else ds["test"].select(range(min(test_size, len(ds["test"]))))
        X_train = torch.tensor(np.stack([np.array(x, dtype=np.float32) for x in tr["image"]])).view(-1, 784) / 255.0
        y_train = torch.tensor(tr["label"], dtype=torch.long)
        X_test = torch.tensor(np.stack([np.array(x, dtype=np.float32) for x in te["image"]])).view(-1, 784) / 255.0
        y_test = torch.tensor(te["label"], dtype=torch.long)
        return {"X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test, "input_size": 784, "num_classes": 10}

    if name == "cifar10":
        ds = hf_load("uoft-cs/cifar10")
        tr = ds["train"] if train_size is None else ds["train"].select(range(min(train_size, len(ds["train"]))))
        te = ds["test"] if test_size is None else ds["test"].select(range(min(test_size, len(ds["test"]))))
        X_train = torch.tensor(np.stack([np.array(x, dtype=np.float32) for x in tr["img"]])).permute(0, 3, 1, 2).reshape(-1, 3072) / 255.0
        y_train = torch.tensor(tr["label"], dtype=torch.long)
        X_test = torch.tensor(np.stack([np.array(x, dtype=np.float32) for x in te["img"]])).permute(0, 3, 1, 2).reshape(-1, 3072) / 255.0
        y_test = torch.tensor(te["label"], dtype=torch.long)
        return {"X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test, "input_size": 3072, "num_classes": 10}

    raise ValueError(f"Неизвестный датасет: {name}")


def make_synthetic_data(n_train=600, n_test=200, input_size=20, num_classes=3, seed=0, noise=1.0):
    """Небольшой искусственный датасет (облака точек) для быстрых проверок без скачивания."""
    generator = torch.Generator().manual_seed(seed)
    centers = 2.0 * torch.randn(num_classes, input_size, generator=generator)

    def sample(n):
        y = torch.randint(0, num_classes, (n,), generator=generator)
        X = centers[y] + noise * torch.randn(n, input_size, generator=generator)
        return X, y

    X_train, y_train = sample(n_train)
    X_test, y_test = sample(n_test)
    return {"name": "synthetic", "X_train": X_train, "y_train": y_train, "X_test": X_test,
            "y_test": y_test, "input_size": input_size, "num_classes": num_classes}


def _take_subset(X, y, size, seed):
    """Случайная подвыборка из size объектов (если size не задан или больше размера, берётся всё)."""
    if size is None or size >= len(X):
        return X, y
    generator = torch.Generator().manual_seed(seed)
    index = torch.randperm(len(X), generator=generator)[:size]
    return X[index], y[index]


def load_dataset(name, train_size=None, test_size=None, seed=0, data_dir=DATA_DIR):
    """Загружает MNIST или CIFAR-10 целиком в память в виде тензоров.

    Нормализация та же, что на уроке. Картинки сразу превращаются в векторы
    (784 числа для MNIST, 3072 для CIFAR-10). Загрузка в память один раз намного быстрее,
    чем преобразование каждой картинки заново на каждой эпохе.
    """
    if name == "synthetic":
        return make_synthetic_data(seed=seed)
    if name not in ("mnist", "cifar10"):
        raise ValueError(f"Неизвестный датасет {name!r}. Доступны: mnist, cifar10, synthetic")
    from torchvision import datasets                       # импорт здесь, чтобы тесты не требовали torchvision

    Path(data_dir).mkdir(parents=True, exist_ok=True)
    if name == "mnist":
        train = datasets.MNIST(str(data_dir), train=True, download=True)
        test = datasets.MNIST(str(data_dir), train=False, download=True)

        def convert(dataset):
            X = dataset.data.float().div(255.0).sub(0.1307).div(0.3081)
            return X.reshape(len(X), -1), dataset.targets.clone()
    else:
        train = datasets.CIFAR10(str(data_dir), train=True, download=True)
        test = datasets.CIFAR10(str(data_dir), train=False, download=True)
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
        std = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)

        def convert(dataset):
            X = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).float().div(255.0)
            X = (X - mean) / std
            return X.reshape(len(X), -1), torch.tensor(dataset.targets)

    X_train, y_train = _take_subset(*convert(train), train_size, seed)
    X_test, y_test = _take_subset(*convert(test), test_size, seed + 1)
    return {"name": name, "X_train": X_train, "y_train": y_train, "X_test": X_test,
            "y_test": y_test, "input_size": X_train.shape[1], "num_classes": 10}


def move_data(data, device):
    """Копирует тензоры датасета на выбранное устройство (один раз)."""
    moved = dict(data)
    for key in ("X_train", "y_train", "X_test", "y_test"):
        moved[key] = data[key].to(device)
    return moved


# ---------------------------------------------------------------------------
# Обучение
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, X, y, batch_size=2048):
    """Средняя потеря и точность модели (режим eval: dropout выключен, BatchNorm использует накопленные статистики)."""
    model.eval()
    total_loss, correct = 0.0, 0
    for start in range(0, len(X), batch_size):
        batch_x = X[start:start + batch_size]
        batch_y = y[start:start + batch_size]
        output = model(batch_x)
        total_loss += F.cross_entropy(output, batch_y, reduction="sum").item()
        correct += (output.argmax(dim=1) == batch_y).sum().item()
    return total_loss / len(X), correct / len(X)


def train_and_evaluate(model, data, epochs, lr=1e-3, weight_decay=0.0, batch_size=128, seed=0,
                       device="cpu", epoch_hook=None, eval_train_size=10000):
    """Обучает модель и после каждой эпохи считает потери и точность на train и test.

    Точность на train считается в режиме eval на первых eval_train_size объектах, чтобы её
    можно было честно сравнивать с точностью на test (при dropout обычная «обучающая»
    точность занижена). epoch_hook(model, epoch, epochs) вызывается перед каждой эпохой
    (используется для изменения коэффициента dropout по расписанию).
    """
    if epochs < 1:
        raise ValueError("epochs должен быть не меньше 1")
    model.to(device)
    X_train, y_train = data["X_train"].to(device), data["y_train"].to(device)
    X_test, y_test = data["X_test"].to(device), data["y_test"].to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)           # одинаковое перемешивание при одном seed
    n = len(X_train)
    m = min(n, eval_train_size)
    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [], "epoch_time": []}

    for epoch in range(1, epochs + 1):
        if epoch_hook is not None:
            epoch_hook(model, epoch, epochs)
        model.train()
        synchronize(device)
        started = time.perf_counter()
        order = torch.randperm(n, generator=generator)
        for start in range(0, n, batch_size):
            index = order[start:start + batch_size].to(device)
            if len(index) < 2:                                # BatchNorm не работает на батче из одного объекта
                continue
            optimizer.zero_grad()
            loss = F.cross_entropy(model(X_train[index]), y_train[index])
            loss.backward()
            optimizer.step()
        synchronize(device)
        history["epoch_time"].append(time.perf_counter() - started)

        train_loss, train_acc = evaluate(model, X_train[:m], y_train[:m])
        test_loss, test_acc = evaluate(model, X_test, y_test)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
    return history


def run_with_seeds(model_factory, data, seeds, **train_kwargs):
    """Обучает новую модель model_factory() для каждого seed.

    Возвращает истории всех запусков, последнюю обученную модель (для анализа весов) и число параметров.
    """
    histories, model = [], None
    for seed in range(seeds):
        set_seed(seed)
        model = model_factory()
        histories.append(train_and_evaluate(model, data, seed=seed, **train_kwargs))
    return {"histories": histories, "model": model, "parameters": count_parameters(model)}


# ---------------------------------------------------------------------------
# Анализ результатов (чистый Python, не требует torch)
# ---------------------------------------------------------------------------
def summarize_history(history, last_k=5):
    """Итоговые показатели одного запуска.

    stability_std: разброс точности на test в последних last_k эпохах (меньше значит стабильнее).
    max_acc_drop: наибольшее падение точности на test между соседними эпохами.
    overfit_epoch: эпоха с минимальной потерей на test; loss_increase: на сколько потеря на test
    к концу обучения выше этого минимума (признак переобучения).
    """
    test_acc, test_loss = history["test_acc"], history["test_loss"]
    best_epoch = max(range(len(test_acc)), key=lambda i: test_acc[i])
    min_loss_epoch = min(range(len(test_loss)), key=lambda i: test_loss[i])
    tail = test_acc[-last_k:]
    drops = [test_acc[i - 1] - test_acc[i] for i in range(1, len(test_acc))]
    return {
        "final_train_acc": history["train_acc"][-1],
        "final_test_acc": test_acc[-1],
        "best_test_acc": test_acc[best_epoch],
        "best_epoch": best_epoch + 1,
        "gap": history["train_acc"][-1] - test_acc[-1],
        "final_test_loss": test_loss[-1],
        "min_test_loss": test_loss[min_loss_epoch],
        "overfit_epoch": min_loss_epoch + 1,
        "loss_increase": test_loss[-1] - test_loss[min_loss_epoch],
        "stability_std": statistics.pstdev(tail) if len(tail) > 1 else 0.0,
        "max_acc_drop": max([0.0] + drops),
        "total_time": sum(history["epoch_time"]),
        "mean_epoch_time": statistics.mean(history["epoch_time"]),
    }


def aggregate_runs(histories):
    """Усредняет несколько запусков (разные seed): средние кривые и среднее ± отклонение итоговых показателей."""
    if not histories:
        raise ValueError("Нет запусков для агрегирования")
    curves = {}
    for key in histories[0]:
        curves[key] = [statistics.mean(values) for values in zip(*(h[key] for h in histories))]
    summaries = [summarize_history(h) for h in histories]
    summary = {}
    for key in summaries[0]:
        values = [s[key] for s in summaries]
        summary[key] = {"mean": statistics.mean(values),
                        "std": statistics.pstdev(values) if len(values) > 1 else 0.0}
    return {"curves": curves, "summary": summary, "n_runs": len(histories)}


def select_best(scores, tolerance=0.0):
    """Лучший ключ по значению (больше лучше) и «самый простой» ключ, не хуже лучшего более чем на tolerance.

    «Простота» это порядок ключей в словаре (в экспериментах от простых моделей к сложным).
    """
    best = max(scores, key=scores.get)
    simplest = next(k for k in scores if scores[k] >= scores[best] - tolerance)
    return best, simplest


# ---------------------------------------------------------------------------
# Сохранение
# ---------------------------------------------------------------------------
def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Нельзя сохранить объект типа {type(value).__name__}")


def save_json(obj, path):
    """Сохраняет словарь в JSON (ключи-числа превращаются в строки)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(obj, file, indent=2, ensure_ascii=False, default=_json_default)
    return Path(path)


def markdown_table(headers, rows):
    """Таблица в формате Markdown."""
    lines = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def write_text(path, text):
    """Записывает текст в файл (создавая папки)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return Path(path)


def format_percent(value, digits=2):
    """0.9731 -> '97.31%'."""
    return f"{100 * value:.{digits}f}%"
def load_dataset(name: str, train_size: int | None = None, test_size: int | None = None, data_dir: Path = DATA_DIR) -> dict:
    from datasets import load_dataset as hf_load

    name = name.lower()
    if name == "mnist":
        ds = hf_load("ylecun/mnist")
        tr = ds["train"] if train_size is None else ds["train"].select(range(min(train_size, len(ds["train"]))))
        te = ds["test"] if test_size is None else ds["test"].select(range(min(test_size, len(ds["test"]))))
        X_train = torch.tensor(np.stack([np.array(x, dtype=np.float32) for x in tr["image"]])).view(-1, 784) / 255.0
        y_train = torch.tensor(tr["label"], dtype=torch.long)
        X_test = torch.tensor(np.stack([np.array(x, dtype=np.float32) for x in te["image"]])).view(-1, 784) / 255.0
        y_test = torch.tensor(te["label"], dtype=torch.long)
        return {"X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test, "input_size": 784, "num_classes": 10}

    if name == "cifar10":
        ds = hf_load("uoft-cs/cifar10")
        tr = ds["train"] if train_size is None else ds["train"].select(range(min(train_size, len(ds["train"]))))
        te = ds["test"] if test_size is None else ds["test"].select(range(min(test_size, len(ds["test"]))))
        X_train = torch.tensor(np.stack([np.array(x, dtype=np.float32) for x in tr["img"]])).permute(0, 3, 1, 2).reshape(-1, 3072) / 255.0
        y_train = torch.tensor(tr["label"], dtype=torch.long)
        X_test = torch.tensor(np.stack([np.array(x, dtype=np.float32) for x in te["img"]])).permute(0, 3, 1, 2).reshape(-1, 3072) / 255.0
        y_test = torch.tensor(te["label"], dtype=torch.long)
        return {"X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test, "input_size": 3072, "num_classes": 10}

    raise ValueError(f"Неизвестный датасет: {name}")
