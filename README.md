# ct3d

3D-модель внутренних органов, сосудов и мягких тканей по КТ-снимкам с последующим планированием траекторий инструментов, обходящих критические структуры. Область интереса: от аорты до мочевого пузыря.

## Что делает проект

1. Импортирует КТ из DICOM с анонимизацией.
2. Сегментирует органы и сосуды с помощью [TotalSegmentator](https://github.com/wasserth/TotalSegmentator).
3. Позволяет вручную исправлять маски (через 3D Slicer), не теряя исходный результат модели.
4. Строит 3D-меши для просмотра и экспорта.
5. (Планируется) рассчитывает траектории инструментов с оценкой зазора до запретных структур.

Всё работает локально, данные не покидают машину.

## Требования

| Компонент | Минимум                      | Комментарий                       |
| --------- | ---------------------------- | --------------------------------- |
| ОС        | Windows или Linux            | macOS без гарантий (нет CUDA)     |
| Python    | 3.10+                        | Два окружения: ядро и сегментация |
| 3D Slicer | актуальная стабильная версия | Основной интерфейс                |

## Установка

Перед началом разработки необходимо установить

- Python 3.11
- uv
- 3D Slicer

```bash
python --version
uv --version
```

Для создания виртуального окружения и установки зависимостей выполнить:

```bash
uv sync --locked
```

Для активации окружения:

```bash
source .venv/bin/activate # linux

.venv\Scripts\activate # windows
```

TotalSegmentator и PyTorch устанавливаются в отдельное окружение `.venv-seg`.
Команды установки для CUDA и CPU, загрузки весов и тестового запуска приведены в
[руководстве по окружению сегментации](docs/segmentation-environment.md).

Для проверки установки:

```bash
python -c "import numpy, scipy, SimpleITK, skimage, pydicom; print('Core dependencies OK')"

pytest --version
ruff --version
mypy --version
```

## Быстрый старт

`CaseDirectory` автоматически создаёт директорию кейса и `manifest.json`.
Этот пример публикует условный отчёт и при повторном запуске берёт его из кэша.

```python
from pathlib import Path

from ct3d.core.case import CaseDirectory


def write_report(output_dir: Path) -> None:
    (output_dir / "report.txt").write_text("Example report", encoding="utf-8")


case = CaseDirectory("case_001")
report_dir = case.run_stage(
    "reports", write_report, version="1", inputs={}, parameters={}
)
```

`CaseDirectory()` без аргументов выдаёт случайный псевдоним. Для этапов,
читающих файлы, передайте пути во входах по логическим именам, например
`inputs={"volume": volume_path}`. См. [контракт хранения](docs/architecture.md#5-директория-кейса-и-кэширование).

## Импорт DICOM в NIfTI

```python
from ct3d.io.dicom_loader import import_dicom_series, load_case_volume

case = import_dicom_series("path/to/dicom", profile="standard")
volume = load_case_volume(case)
image = volume.image
```

В манифесте сохраняются исходные размер, шаг, начало координат и матрица
направления в LPS (мм), имя переданного профиля и хэши SHA-256 входных файлов.
`load_case_volume` сверяет геометрию версионированного NIfTI с манифестом и
восстанавливает исходную точность. Для прямого открытия в другом ПО доступен
`00_input/volume.nii.gz` с геометрией в пределах точности формата NIfTI.

## CT3D Planner в 3D Slicer

1. Установите ядро и его зависимости из корня репозитория командой
   `PythonSlicer -m pip install -e .`. На Windows используйте
   `bin/PythonSlicer.exe` из каталога установки Slicer.
2. В **Edit → Application Settings → Modules → Additional module paths**
   добавьте абсолютный путь к `apps/slicer_module` и перезапустите Slicer.
   Для запуска с временным путём используйте
   `Slicer --additional-module-paths "<путь к репозиторию>/apps/slicer_module"`.
   См. [настройки модулей Slicer](https://slicer.readthedocs.io/en/latest/user_guide/settings.html#additional-module-paths).
3. В списке модулей откройте **CT3D → CT3D Planner**. Нажмите
   **Открыть папку DICOM…** и выберите каталог с одной серией однокадровой КТ.
   Для подготовленного объёма используйте **Открыть NIfTI…** и выберите
   скалярный 3D файл `.nii` или `.nii.gz` со значениями HU в `int16`.
4. Импортированный том автоматически появится в аксиальном, сагиттальном и
   корональном окнах. Кнопка **Отменить импорт** позволяет отбросить результат
   текущего чтения до добавления тома в сцену.
5. Чтобы наложить карту меток, загрузите её как **LabelMap**, выберите в
   панели и нажмите **Показать на срезах**. Выбор узлов сохраняется со сценой.
   Профиль по умолчанию берётся из `configs/pipeline.yaml` той же копии
   репозитория.

Дымовой тест проверяет импорт синтетических КТ обоих форматов, физическую
геометрию, три проекции и восстановление выбора узлов из сохранённой сцены.
Он запускается в отдельном экземпляре Slicer и завершает его с кодом 0 при
успехе. Укажите абсолютные пути к файлу теста и каталогу модуля.

```text
Slicer --testing --python-script "<путь к репозиторию>/tests/smoke_ct3d_planner.py" --additional-module-paths "<путь к репозиторию>/apps/slicer_module"
```

## Структура репозитория

```txt
configs/        структуры, профили пайплайна, инструменты
schemas/        JSON Schema форматов
docs/           архитектура и ADR
src/ct3d/       библиотека (ядро)
apps/           CLI и модуль для 3D Slicer
agents/         инструкции для ИИ-агентов
tests/          тесты на синтетических фантомах
```

## Документация

| Файл                                           | Содержание                                |
| ---------------------------------------------- | ----------------------------------------- |
| [`docs/architecture.md`](docs/architecture.md) | Архитектура и решения `D-NN`              |
| [`docs/adr/`](docs/adr/)                       | Записи об архитектурных решениях          |
| [`docs/conventions.md`](docs/conventions.md)   | Соглашения: координаты, имена, тесты, git |
| [`AGENTS.md`](AGENTS.md)                       | Точка входа для ИИ-агентов                |
