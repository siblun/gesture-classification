# Gesture Classification

Проект классифицирует изображения жестов руки из HaGRIDv2 с помощью
EfficientNet-B0. В репозитории есть инструменты отбора данных, обучения,
оценки модели и предсказания класса для отдельного изображения.

Используемые классы: `call`, `dislike`, `fist`, `four`, `like`, `ok`, `one`,
`palm`, `peace`, `stop`.

## Развёртывание на новом компьютере

Команды ниже выполняйте из терминала. После clone перейдите в каталог проекта:

```bash
git clone https://github.com/siblun/gesture-classification
cd gesture-classification
```

Создайте виртуальное окружение в корне репозитория.

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell:**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Установите зависимости (команда одинакова для активированного окружения на всех
платформах):

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Проект использует синтаксис Python 3.10 или новее. Если команда `python` не
указывает на установленный Python 3.10+, выберите нужный интерпретатор при
создании окружения. Для Windows могут потребоваться разрешённые PowerShell
скрипты активации; альтернативно окружение можно активировать из `cmd`:

```bat
.venv\Scripts\activate.bat
```

После установки проверьте зависимости и импорты из корня проекта:

```bash
python -m pip check
python -c "import torch, torchvision, yaml; import src.train, src.evaluate, src.inference; print('Импорты выполнены')"
python -m pytest
```

Ожидаемый результат: `pip check` не сообщает о конфликтующих пакетах,
импортная команда печатает `Импорты выполнены`, тесты завершаются без ошибок.
Эти проверки не скачивают HaGRID и не запускают обучение или оценку модели.

## Данные и файлы, которых нет в clone

Git намеренно игнорирует весь каталог `data/`, каталог `results/` и файлы
checkpoint (`*.pth`, `*.pt`, `*.ckpt`). Поэтому после клонирования локальных
данных и обученной модели нет; полный запуск обучения или оценки требует
подготовить их отдельно.

| Что требуется | Где ожидается | Откуда берётся |
|---|---|---|
| JSON-аннотации HaGRID для выбранных классов | `data/raw/annotations/train/<class>.json` | Получите HaGRID отдельно из [официального проекта](https://github.com/hukenovs/hagrid) и вручную поместите нужные train-аннотации в эту структуру. В репозитории нет скрипта скачивания аннотаций. |
| Manifest | `data/processed/manifest.csv` | Создаётся `src.prepare_dataset` из JSON-аннотаций. |
| Split CSV | `data/processed/splits/{train,validation,test}.csv` | Создаются `src.split_dataset` из manifest. |
| Изображения | `data/processed/images/<class>/<image_id>.jpg` | Скачиваются скриптом `src.download_dataset` по image ID из manifest из удалённых ZIP-архивов HaGRID. Для этого нужен доступ к указанным в `src/hagrid_config.py` URL. |
| Checkpoint модели | путь из секции `checkpoint.path` выбранного YAML | После обучения создаётся `src.train`. Для запуска уже обученной модели checkpoint нужно получить отдельно и положить по пути, указанному в конфиге, либо изменить локальную копию конфига. |
| История, metadata и результаты экспериментов | пути из конфигов и каталог `results/` | История и metadata создаются при обучении; JSON/CSV метрики — при оценке; отчёты и изображения ошибок — при `src.analyze_errors`. После clone эти файлы отсутствуют. |

Manifest и split-файлы также игнорируются Git, хотя сами CSV небольшие. Для
обучения требуется полный комплект: manifest, три split CSV и изображения,
которые соответствуют записям CSV.

## Сценарий A: подготовить данные и обучить модель

Все команды выполняйте из корня `gesture-classification` с активированным
виртуальным окружением.

### 1. Получите исходные аннотации

Вручную скачайте/получите из HaGRID JSON-аннотации классов `call`, `dislike`,
`fist`, `four`, `like`, `ok`, `one`, `palm`, `peace`, `stop` для исходного
train-раздела. Поместите их, например, в `data/raw/annotations/train/` с именами
`call.json`, `dislike.json` и так далее. Скрипт подготовки ожидает именно эти
пути и имена.

### 2. Создайте manifest и split-файлы

```bash
python -m src.prepare_dataset
python -m src.split_dataset
```

Первая команда создаёт `data/processed/manifest.csv`; вторая читает этот файл,
проверяет разбиение и создаёт `train.csv`, `validation.csv`, `test.csv` в
`data/processed/splits/`.

### 3. Скачайте изображения

```bash
python -m src.download_dataset
```

Команда читает manifest и записывает изображения в `data/processed/images/`.
Она пропускает файлы, которые уже существуют, и выводит число неудачных
загрузок. При ненулевом числе ошибок проверьте сеть и адреса архивов, затем
повторите команду.

### 4. Проверьте наличие входных данных

Из корня проекта выполните:

```bash
python -c "from pathlib import Path; paths=[Path('data/processed/manifest.csv'), Path('data/processed/splits/train.csv'), Path('data/processed/splits/validation.csv'), Path('data/processed/splits/test.csv'), Path('data/processed/images')]; missing=[str(p) for p in paths if not p.exists()]; print('Не найдены:', ', '.join(missing) if missing else 'нет') ; raise SystemExit(bool(missing))"
```

Это проверяет наличие основных файлов и каталога изображений, но не проверяет,
что в каталоге есть каждое изображение из CSV. Загрузчик датасета проверяет
наличие файлов при создании датасета и сообщит путь отсутствующего изображения.

### 5. Обучите модель

```bash
python -m src.train --config configs/best_config.yaml
```

Параметры обучения берутся из YAML. Для этого конфига лучший checkpoint
сохраняется в `results/experiment_05_batch_16.pth`, история — в
`results/best_efficientnet_b0.csv`, metadata — рядом с checkpoint. При
`pretrained: true` torchvision использует веса EfficientNet ImageNet; если они
ещё не установлены локально, для их получения потребуется сетевой доступ.

## Сценарий B: запустить отдельно полученный checkpoint

Если обучать модель не нужно, получите checkpoint отдельно и разместите его по
пути `checkpoint.path` в выбранном конфиге. Например,
`configs/best_config.yaml` ожидает
`results/experiment_05_batch_16.pth`. Сам файл не входит в clone.

Для оценки checkpoint на test потребуются также `test.csv` и изображения из
`data/processed/images/`:

```bash
python -m src.evaluate --config configs/best_config.yaml
```

Оценка создаёт `results/test_metrics.json`,
`results/test_classification_report.csv` и
`results/test_confusion_matrix.csv`.

Для inference по одному изображению укажите путь к доступному JPEG-файлу:

```bash
python -m src.inference --image path/to/image.jpg --config configs/best_config.yaml
```

Здесь `path/to/image.jpg` — пример-заполнитель, его нужно заменить путём к
реальному изображению. Для inference нужны checkpoint и конфигурация; тестовые
CSV и весь набор HaGRID не требуются. Скрипт выведет предсказанный класс и
confidence.

## Конфигурации и оборудование

В `configs/` находятся:

- `model.yaml` — конфиг по умолчанию для обучения (`src.train`), baseline с
  замороженным backbone;
- `baseline_config.yaml` — конфигурация baseline-эксперимента;
- `experiment_01_augmentation.yaml` — fine-tuning с аугментацией;
- `experiment_02_finetuning_no_augmentation.yaml` — fine-tuning без аугментации;
- `experiment_03_lr_0001.yaml` и `experiment_04_lr_0005.yaml` — варианты
  learning rate;
- `experiment_05_batch_16.yaml` — вариант с batch size 16;
- `best_config.yaml` — выбранная конфигурация; её используют по умолчанию
  оценка, анализ ошибок и inference.

Пути к данным, checkpoint и истории указаны внутри YAML. Если checkpoint
получен отдельно, проверьте и при необходимости поправьте локальное значение
`checkpoint.path` перед запуском.

`select_device()` выбирает CUDA, если она доступна, затем Apple MPS, иначе CPU.
Конфигурация лучшего эксперимента использует вход 224×224 и batch size 16;
другие конфиги используют batch size 32. Обучение полной EfficientNet-B0 и
обработка изображений требуют вычислительных ресурсов; конкретные требования
к памяти и время на новом компьютере проектом не гарантируются. Уменьшить
batch size можно в локальной копии конфига, учитывая, что это изменит условия
эксперимента.

## Дополнительные документы

- [Датасет и разбиение](docs/dataset.md)
- [Выбор модели](docs/model-selection.md)
- [Подбор гиперпараметров](docs/hyperparameter-tuning.md)
- [Сводка экспериментов](docs/experiment-results.md)
- [Оценка на test](docs/test-evaluation.md)
- [Анализ ошибок](docs/error-analysis.md)
- [Inference](docs/inference.md)
