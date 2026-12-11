# Окружение сегментации

Окружение `.venv-seg` запускает TotalSegmentator 2.18.0 с PyTorch 2.7.1
отдельным процессом. `segmentation/uv.lock` фиксирует прямые и транзитивные
зависимости для Windows и Linux x86-64 с Python 3.11.
Lock-файл создан с `uv` 0.13.14.

## Установка

Выполните из корня репозитория. Выберите `cuda` для NVIDIA с драйвером,
совместимым с CUDA 12.8, или `cpu` для сборки без CUDA. Для смены сборки
повторите `uv sync --locked` с нужным `--extra`.

Windows PowerShell

```powershell
$segEnv = Join-Path (Get-Location).Path '.venv-seg'
$previousProjectEnvironment = $env:UV_PROJECT_ENVIRONMENT
try {
    $env:UV_PROJECT_ENVIRONMENT = $segEnv
    uv sync --project segmentation --locked --extra cuda
} finally {
    $env:UV_PROJECT_ENVIRONMENT = $previousProjectEnvironment
}
$seg = Join-Path $segEnv 'Scripts'
& "$seg/TotalSegmentator.exe" --version
```

Linux

```bash
seg_env="$PWD/.venv-seg"
UV_PROJECT_ENVIRONMENT="$seg_env" uv sync --project segmentation --locked --extra cuda
seg="$seg_env/bin"
"$seg/TotalSegmentator" --version
```

## Подготовка весов

Выделите собственный кэш для проекта, отключите статистику использования и
скачайте веса явной командой. Для проверочного запуска `--fast` используется
`Dataset297` (3 мм). Команда `total_fast` также загружает `Dataset298` (6 мм)
для предварительной обрезки. Для обычного профиля скачайте `total` вместо
`total_fast`. В закреплённой версии оба набора берутся из релиза `v2.0.0-weights`.

Windows PowerShell

```powershell
$env:TOTALSEG_HOME_DIR = Join-Path (Get-Location).Path '.totalseg-cache'
& "$seg/python.exe" -c "from totalsegmentator.config import setup_totalseg, set_config_key; setup_totalseg(); set_config_key('send_usage_stats', False)"
& "$seg/totalseg_download_weights.exe" --task total_fast
```

Linux

```bash
export TOTALSEG_HOME_DIR="$PWD/.totalseg-cache"
"$seg/python" -c "from totalsegmentator.config import setup_totalseg, set_config_key; setup_totalseg(); set_config_key('send_usage_stats', False)"
"$seg/totalseg_download_weights" --task total_fast
```

При последующих запусках указывайте тот же `TOTALSEG_HOME_DIR`. После загрузки
библиотек и весов сегментацию можно запускать офлайн.

## Проверочный запуск

Возьмите [`example_ct_sm.nii.gz`](../THIRD_PARTY.md) из открытых тестов
TotalSegmentator. SHA-256 файла `e50c00b2914e2cac0aaee8e7f3b5f57d44d9f21bfd5c0577271c54c0cb49e9fb`.
Храните вход и результаты вне Git. Команды ниже запускаются в PowerShell из
папки с тестовым объёмом после настройки `$seg` и `TOTALSEG_HOME_DIR`.

```powershell
& "$seg/python.exe" -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
& "$seg/TotalSegmentator.exe" -i example_ct_sm.nii.gz -o mask-gpu.nii.gz --fast --ml --device gpu --report gpu.json

$previousCudaVisibility = $env:CUDA_VISIBLE_DEVICES
try {
    $env:CUDA_VISIBLE_DEVICES = '-1'
    & "$seg/TotalSegmentator.exe" -i example_ct_sm.nii.gz -o mask-cpu.nii.gz --fast --ml --device gpu --report cpu.json
} finally {
    $env:CUDA_VISIBLE_DEVICES = $previousCudaVisibility
}
```

На Linux используйте `"$seg/python"` и `"$seg/TotalSegmentator"`, а для второго
запуска перед командой задайте `CUDA_VISIBLE_DEVICES=-1`.

Проверьте наличие ненулевых меток в обоих NIfTI-файлах и поле `device` в
отчётах. При доступной CUDA ожидается `gpu`, при скрытой CUDA ожидается `cpu`
и предупреждение о более медленной работе. `--device cpu` задаёт CPU явно.

### Результат проверки CT3D-04

Все три запуска на Windows с Python 3.11.18 завершились с кодом 0.
В каждой маске было 40 непустых меток. Размер `122 × 101 × 30` и аффинное
преобразование совпали с входным NIfTI.

| Запуск | Сборка PyTorch | `device` в отчёте | Время по отчёту |
| --- | --- | --- | --- |
| NVIDIA GeForce RTX 3080 | `2.7.1+cu128` | `gpu` | 19,25 с |
| CUDA скрыта через `CUDA_VISIBLE_DEVICES=-1` | `2.7.1+cu128` | `cpu` | 12,35 с |
| Окружение с `--extra cpu` | `2.7.1+cpu` | `cpu` | 20,18 с |
