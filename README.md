# Gesture Classification

Проект классифицирует десять жестов руки из HaGRID с помощью EfficientNet-B0.
Он включает подготовку сбалансированной выборки, обучение модели, оценку на
test и предсказание класса для одного изображения.

## Датасет и классы

Используется подвыборка HaGRIDv2: `call`, `dislike`, `fist`, `four`, `like`,
`ok`, `one`, `palm`, `peace`, `stop`. Описание источника и формирования выборки
находится в [docs/dataset.md](docs/dataset.md). Исходные аннотации и изображения
должны быть доступны локально в `data/raw/annotations/` и
`data/processed/images/`; большие данные и результаты обучения в Git не хранятся.

## Структура проекта

- `src/` — подготовка данных, загрузка изображений, обучение, оценка и inference.
- `configs/` — конфигурации модели и экспериментов.
- `data/` — локальные аннотации, manifest, split CSV и изображения.
- `results/` — локальные checkpoints, метрики и артефакты анализа.
- `tests/` — тесты модулей проекта.
- `docs/` — описание датасета, экспериментов и результатов.

## Установка

Требуется Python 3.10 или новее. В корне репозитория создайте окружение и
установите зависимости:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Для GPU или Apple Silicon сверьте установку PyTorch и torchvision с поддержкой
устройства в вашей среде.

## Последовательность работы

Подготовка manifest требует JSON-аннотаций выбранных классов в
`data/raw/annotations/train/`. Затем split-скрипт создаёт CSV для трёх выборок:

```bash
python -m src.prepare_dataset
python -m src.split_dataset
```

Загрузка выбранных изображений из удалённых архивов выполняется отдельно и
записывает их в `data/processed/images/`:

```bash
python -m src.download_dataset
```

Скрипты анализа исходных аннотаций и проверки доступности пользователей:

```bash
python -m src.analyze_dataset
python -m src.check_user_split
```

## Обучение, оценка и inference

Обучение принимает `--config`; по умолчанию используется
`configs/model.yaml`. Checkpoint, история и metadata записываются по путям из
конфига:

```bash
python -m src.train --config configs/best_config.yaml
```

Оценка test и анализ ошибок по умолчанию используют
`configs/best_config.yaml`:

```bash
python -m src.evaluate --config configs/best_config.yaml
python -m src.analyze_errors --config configs/best_config.yaml
```

Оценка сохраняет JSON с метриками и CSV-отчёты в `results/`; анализ ошибок
создаёт таблицы, график и контактные листы в `results/error_analysis/`.

Для одного изображения inference требует `--image`; `--config` необязателен и
по умолчанию равен `configs/best_config.yaml`:

```bash
python -m src.inference --image path/to/image.jpg
```

## Документация

- [Выбор модели](docs/model-selection.md)
- [Настройка гиперпараметров](docs/hyperparameter-tuning.md)
- [Сводка экспериментов](docs/experiment-results.md)
- [Оценка на test](docs/test-evaluation.md)
- [Анализ ошибок](docs/error-analysis.md)
- [Inference](docs/inference.md)
- [Датасет и разбиение](docs/dataset.md)
