# Сторонние компоненты сегментации

| Компонент | Лицензия и источник |
| --- | --- |
| AVS 1.0.0, веса для двух фаз, fold 0 | [Zenodo, Apache-2.0](https://zenodo.org/records/18712077), [код и описание авторов](https://github.com/LERCO-FNO/Abdominal-Vessels-Segmentation). Только исследовательский режим. [SHA-256 и установка](docs/multiphase.md) |
| TotalSegmentator 2.18.0 | [Apache-2.0](https://github.com/wasserth/TotalSegmentator/blob/v2.18.0/LICENSE) |
| nnU-Net v2 | [Apache-2.0](https://github.com/MIC-DKFZ/nnUNet/blob/master/LICENSE) |
| PyTorch 2.7.1 | [BSD-3-Clause](https://github.com/pytorch/pytorch/blob/v2.7.1/LICENSE) |
| TorchVision 0.22.1 | [BSD-3-Clause](https://github.com/pytorch/vision/blob/v0.22.1/LICENSE) |
| Веса `total` и `total_fast` | [Открытая задача `total` под Apache-2.0](https://github.com/wasserth/TotalSegmentator/blob/v2.18.0/README.md#subtasks), [релиз весов `v2.0.0-weights`](https://github.com/wasserth/TotalSegmentator/releases/tag/v2.0.0-weights) |
| `example_ct_sm.nii.gz` | [Публичный тестовый образец TotalSegmentator](https://github.com/wasserth/TotalSegmentator/blob/184fa4765456492b2ab81a981cc387465906b003/tests/reference_files/example_ct_sm.nii.gz) из репозитория под [Apache-2.0](https://github.com/wasserth/TotalSegmentator/blob/v2.18.0/LICENSE) |
| `example_seg_fast.nii.gz` | [Маска регрессии из тестов TotalSegmentator](https://github.com/wasserth/TotalSegmentator/blob/184fa4765456492b2ab81a981cc387465906b003/tests/reference_files/example_seg_fast.nii.gz) из репозитория под [Apache-2.0](https://github.com/wasserth/TotalSegmentator/blob/v2.18.0/LICENSE) |
| AMOS22 CT | Ji и соавт., [официальный выпуск на Zenodo](https://zenodo.org/records/7262581) под CC BY 4.0, [зеркало NIfTI на Hugging Face](https://huggingface.co/datasets/MedOtter/amos22-ct-dataset/tree/c67f7c01e66277038d87975b03b73ece489a3035). В описании внутри исходного архива указана CC BY-SA 4.0. Для проверки используются только локальные копии КТ и масок, с атрибуцией источника. |

Транзитивные библиотеки и хэши пакетов зафиксированы в [`segmentation/uv.lock`](segmentation/uv.lock).

Контрольные суммы архивов весов для `--fast` и предварительной обрезки

| Архив | SHA-256 |
| --- | --- |
| `Dataset297_TotalSegmentator_total_3mm_1559subj.zip` | `0baa2c8de2975600eb31801dd5c1825cd2b356f794498659cf3348714c073394` |
| `Dataset298_TotalSegmentator_total_6mm_1559subj.zip` | `b1832acde46c0f76cc9aba599e49e986c21c94e522ade4d920602b227e9d6c63` |

## Зависимости конфигурации ядра

| Компонент | Назначение | Лицензия и источник |
| --- | --- | --- |
| PyYAML | Чтение YAML | [MIT](https://pypi.org/project/PyYAML/) |
| Pydantic | Валидация моделей и генерация JSON Schema | [MIT](https://pypi.org/project/pydantic/) |
| types-PyYAML | Аннотации типов для mypy | [Apache-2.0](https://pypi.org/project/types-PyYAML/) |

Версии и хэши зависимостей ядра зафиксированы в [`uv.lock`](uv.lock).
