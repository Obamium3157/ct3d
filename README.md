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

## Построение и экспорт мешей в VTP

Для кейса с опубликованной эффективной маской вызовите
`build_case_meshes(case)` из `ct3d.pipeline`. Функция возвращает каталог
`04_meshes/<run_id>/` с отдельным файлом `label_<id>.vtp` для каждой
структуры. ID соответствует метке эффективной маски.

Чтобы открыть отдельную модель в 3D Slicer, выберите **Add Data**, укажите
файл VTP и загрузите его как **Model**. Для этого достаточно самого файла.
Вершины сохранены в физических координатах LPS в миллиметрах. 3D Slicer
читает поле `SPACE` и переводит координаты во внутреннюю систему RAS.

Чтобы ограничить число
треугольников в каждом меше, задайте `mesh_decimation.max_triangles` в
`configs/pipeline.yaml`. `mesh_decimation.max_surface_error_mm` задаёт допуск
децимации в миллиметрах. Если оба условия одновременно выполнить не удаётся,
этап завершится ошибкой без публикации нового запуска.

Включите `mesh_smoothing.enabled` в `configs/pipeline.yaml`, чтобы рядом с
`label_<id>.vtp` сохранялся `label_<id>_smoothed.vtp`. Там же задаются
`iterations` и `relaxation`.
[Формат результатов и настройки](docs/architecture.md#92-децимация-сглаживание-и-публикация-мешей).

### Цвет и прозрачность в 3D Slicer

В [`configs/structures.yaml`](configs/structures.yaml) задайте для каждой
структуры `color` (три компоненты RGB от 0 до 1) и `opacity`
(0 — полностью прозрачная, 1 — непрозрачная). Чтобы использовать другую
палитру, сохраните копию файла с нужными значениями и передайте её путь.

Откройте нужные VTP из одного каталога запуска через **Add Data** как модели.
В консоли Python приложения 3D Slicer выполните следующий код, подставив свои
пути. Для чтения YAML в Python Slicer нужны PyYAML и Pydantic из зависимостей ct3d.

```python
import sys
from pathlib import Path

repo = Path(r"C:\path\to\ct3d")
sys.path[:0] = [str(repo), str(repo / "src")]
from apps.slicer_module.structure_display import apply_structure_styles

mesh_run = Path(r"C:\path\to\case\04_meshes\run_id")
apply_structure_styles(mesh_run, repo / "configs" / "structures.yaml")
```

Функция возвращает число обновлённых моделей. После правки YAML вызовите
её ещё раз, чтобы обновить текущую сцену без повторной загрузки или построения
мешей. Если параметр отсутствует, равен `null` или метки нет в справочнике,
соответствующие настройки модели сохраняются.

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
