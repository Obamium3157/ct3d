# Окружение сегментации

Окружение `.venv-seg` запускает TotalSegmentator 2.18.0 с PyTorch 2.7.1
отдельным процессом. `segmentation/uv.lock` фиксирует прямые и транзитивные
зависимости для Windows и Linux x86-64 с Python 3.11.
Lock-файл создан с `uv` 0.13.14.

Корневой `pyproject.toml` ядра не задаёт `tool.uv.environments`. Для сегментации
эта настройка ограничивает разрешение зависимостей в `uv` платформами Windows
AMD64 и Linux x86-64. В закреплённой сборке PyTorch с CUDA 12.8 колёса для
Python 3.11 в lock-файле соответствуют этим двум платформам. Сборка для CPU
использует тот же набор платформ. У ядра собственный lock-файл.

## Установка

Выберите `cuda` для NVIDIA с драйвером, совместимым с CUDA 12.8, или `cpu` для
сборки без CUDA. Из корня репозитория выполните команды для вашей оболочки.

```powershell
$env:UV_PROJECT_ENVIRONMENT = Join-Path $PWD '.venv-seg'
$env:TOTALSEG_HOME_DIR = Join-Path $PWD '.totalseg-cache'
uv sync --project segmentation --locked --extra cuda
```

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-seg"
export TOTALSEG_HOME_DIR="$PWD/.totalseg-cache"
uv sync --project segmentation --locked --extra cuda
```

## Подготовка весов

Для `standard` и `cpu` загрузите модели задачи `total` отдельной командой.
Для `debug` передайте `total_fast`. Команда берёт веса из релиза
`v2.0.0-weights` и сохраняет их в кэш.

```bash
uv run --project segmentation --locked --no-sync totalseg_download_weights --task total
```

При отсутствии нужного набора весов процесс завершится с ошибкой и укажет ID
набора в логе. После установки окружения и загрузки весов расчёт работает офлайн.

## Запуск из ядра

Откройте импортированный кейс из Python-окружения ядра. В примере
`case_id` — псевдоним уже импортированного кейса.

```python
from ct3d.core.case import CaseDirectory
from ct3d.pipeline import prepare_working_volume
from ct3d.segmentation import TotalSegmentator

case = CaseDirectory(case_id)
prepare_working_volume(case, profile="debug")
result_dir = TotalSegmentator(case, profile="debug").segment_case(["aorta"])
```

В `result_dir` находятся `auto_labels.nii.gz`, `labels.json` и
`provenance.json`. Фактическое устройство записывается в параметр `device`
в provenance. stderr попыток и причины ошибок остаются в `logs/totalseg-*.log`
внутри кейса. По умолчанию одна попытка ограничена 3600 секундами. Измените
`timeout_seconds` нужного профиля в `configs/pipeline.yaml` при необходимости.

Для проверки автоматического перехода на CPU задайте `CUDA_VISIBLE_DEVICES=-1`
в окружении ядра и передайте `force=True` в `segment_case`, чтобы выполнить
новый расчёт вместо чтения кэша. Профиль `cpu` выбирает CPU сразу.
`debug` использует быструю модель 3 мм. `standard` и `cpu` используют модель
1,5 мм с разбиением объёма и ROI по выбранным структурам.
