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

Запускайте команды из корня репозитория. На Windows используйте Git Bash,
на Linux — Bash. Общие настройки установки, загрузки весов и проверочного
запуска находятся в [`scripts/segmentation-env.sh`](../scripts/segmentation-env.sh).
По умолчанию скрипты используют `.venv-seg` и `.totalseg-cache` в корне
репозитория. Относительные пути отсчитываются от корня репозитория.

Выберите `cuda` для NVIDIA с драйвером, совместимым с CUDA 12.8, или `cpu` для
сборки без CUDA. Из корня репозитория выполните команды для вашей оболочки.

```powershell
$env:UV_PROJECT_ENVIRONMENT = Join-Path $PWD '.venv-seg'
$env:TOTALSEG_HOME_DIR = Join-Path $PWD '.totalseg-cache'
uv sync --project segmentation --locked --extra cuda
```

```bash
bash scripts/install-segmentation.sh cuda
```

## Подготовка весов

Скрипт отключает отправку статистики использования и загружает веса в
локальный кэш. Для проверочного запуска `--fast` используется `Dataset297` (3 мм).
Команда `total_fast` также загружает `Dataset298` (6 мм) для предварительной
обрезки. Для обычного профиля передайте `total`. В закреплённой версии оба
набора берутся из релиза `v2.0.0-weights`.

```bash
bash scripts/download-segmentation-weights.sh total_fast
```

После загрузки библиотек и весов сегментацию можно запускать офлайн.
Панель CT3D Planner по умолчанию использует `.venv-seg` и `.totalseg-cache`
из корня репозитория.

При отсутствии нужного набора весов процесс завершится с ошибкой и укажет ID
набора в логе.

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

## Проверочный запуск

```bash
bash scripts/check-segmentation.sh /path/to/example_ct_sm.nii.gz
```

Если PyTorch видит CUDA, скрипт сначала проверяет GPU. Затем он скрывает GPU
для одного процесса, применив настройку из `scripts/segmentation-env.sh`, и
проверяет переход на CPU. Для каждой маски скрипт проверяет непустые метки,
совпадение геометрии с входом и поле `device` в отчёте. Результаты сохраняются в
новой папке `smoke.*` внутри `TOTALSEG_HOME_DIR`.
