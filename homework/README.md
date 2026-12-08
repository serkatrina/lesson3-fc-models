# Домашнее задание к уроку 3: полносвязные сети

Эксперименты с глубиной, шириной и регуляризацией полносвязных сетей на MNIST и CIFAR-10.

## Структура

```
homework/
├── homework_depth_experiments.py           # задание 1: глубина сети, переобучение
├── homework_width_experiments.py           # задание 2: ширина сети, grid search
├── homework_regularization_experiments.py  # задание 3: Dropout, BatchNorm, L2, адаптивная регуляризация
├── utils/
│   ├── model_utils.py                      # модель MLP, Dropout с расписанием, схемы ширины
│   ├── experiment_utils.py                 # данные, цикл обучения, агрегирование, сохранение
│   └── visualization_utils.py              # графики (кривые, столбцы, тепловые карты, гистограммы)
├── results/
│   ├── depth_experiments/                  # results_<датасет>.json и .md
│   ├── width_experiments/
│   └── regularization_experiments/
├── plots/                                  # все графики
├── test_*.py                               # тесты
├── data/                                   # MNIST и CIFAR-10 (скачиваются сами, в git не попадают)
└── requirements.txt
```

## Как запустить

```bash
pip install -r requirements.txt
python -m pytest -v                                    # тесты (без скачивания данных)
python homework_depth_experiments.py --profile quick   # быстрая проверка, несколько минут
python homework_depth_experiments.py                   # основной запуск
python homework_width_experiments.py
python homework_regularization_experiments.py
```

Полезные параметры (есть у всех трёх скриптов):

| Параметр | Что делает |
|---|---|
| `--profile quick` / `standard` | быстрая проверка или основной запуск |
| `--datasets mnist cifar10` | на каких датасетах запускать (есть ещё `synthetic` для проверки без скачивания) |
| `--epochs N`, `--train-size N`, `--seeds N` | заменяют значения профиля |
| `--device cpu` / `mps` / `cuda` / `auto` | устройство (по умолчанию `cpu`) |

Датасеты скачиваются в `data/` при первом запуске (MNIST около 11 МБ, CIFAR-10 около 170 МБ).
Они грузятся в память один раз, поэтому обучение быстрее, чем с обычным DataLoader.

## Что сделано

**Задание 1 (глубина).** Сети с 1, 2, 3, 5 и 7 линейными слоями (ширина скрытых слоёв 256): точность на
train и test, кривые обучения, время обучения, анализ переобучения (по эпохам, эпоха минимальной потери на
test), оптимальная глубина и сравнение вариантов без регуляризации, с Dropout, с BatchNorm и с обоими.

**Задание 2 (ширина).** Сети с тремя скрытыми слоями: [64, 32, 16], [256, 128, 64], [1024, 512, 256],
[2048, 1024, 512]: точность, время, число параметров. Grid search по базовой ширине (32..512) и схеме
(постоянная, сужение, расширение) с тепловыми картами.

**Задание 3 (регуляризация).** Одна архитектура ([512, 256, 128]): без регуляризации, Dropout 0.1 / 0.3 /
0.5, BatchNorm, Dropout + BatchNorm, L2 (weight decay): точность, стабильность обучения, гистограммы весов.
Адаптивные техники: Dropout с растущим и убывающим коэффициентом, BatchNorm с разным momentum, комбинации,
Dropout в разных слоях сети.

## Результаты

Таблицы создаются при запуске: `results/*/results_<датасет>.md`, графики в `plots/`.