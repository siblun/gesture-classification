# Инференс модели

## Что нужно

- Установленные зависимости проекта.
- Изображение в формате, который поддерживает Pillow, например JPG или PNG.
- Checkpoint по пути из выбранной конфигурации. `configs/best_config.yaml` ожидает `results/experiment_05_batch_16.pth`; этот файл не включён в репозиторий.

Модель — EfficientNet-B0 с десятью выходными классами: `call`, `dislike`, `fist`, `four`, `like`, `ok`, `one`, `palm`, `peace`, `stop`.

## Запуск

Команду выполняйте из корня проекта:

```bash
python -m src.inference --image "path/to/image.jpg"
```

По умолчанию используется `configs/best_config.yaml`. Другую конфигурацию можно передать явно:

```bash
python -m src.inference --image "example.jpg" --config "configs/best_config.yaml"
```

Скрипт преобразует изображение в RGB, меняет размер на 224 × 224 пикселя и применяет нормализацию ImageNet (`mean`: `[0.485, 0.456, 0.406]`, `std`: `[0.229, 0.224, 0.225]`).

## Результат

Скрипт выводит предсказанный класс и confidence — максимальную вероятность после Softmax. Пример формата вывода:

```text
Predicted class: dislike
Confidence: 98.44%
```

Число confidence в примере иллюстративное и не является сохранённым результатом запуска.
