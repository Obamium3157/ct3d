"""Compose automatic labels and convert edited layers to project labels."""

from collections.abc import Iterable

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray

from ct3d.core.config import ComposeConfig
from ct3d.core.grid import Grid
from ct3d.core.models import LabelMap

UNCHANGED = -1


def compose(auto: LabelMap, edits: LabelMap, config: ComposeConfig) -> LabelMap:
    """Apply edits on the same LPS mm grid without modifying either image.

    The edit values -1, 0 and positive IDs mean unchanged, erased and assigned.
    Explicit erasures apply under either priority. Automatic priority preserves
    an existing nonzero label when a positive assignment disagrees with it.
    Raises ValueError for mismatched grids or invalid edit IDs.
    """
    if not edits.grid.is_close(auto.grid, position_atol_mm=1e-6, direction_atol=1e-8):
        raise ValueError(
            "Сетка правок отличается от сетки КТ, на которой их сохранили."
        )
    base = sitk.GetArrayViewFromImage(auto.image)
    changes = sitk.GetArrayViewFromImage(edits.image)
    names = auto.names | edits.names
    result = np.empty(base.shape, dtype=np.int16)
    present: set[int] = set()
    # Work one (y, x) plane at a time to bound scratch space.
    for source, delta, output in zip(base, changes, result, strict=True):
        ids = set(np.unique(delta)) - {UNCHANGED, 0}
        if ids - edits.names.keys() or any(value < 0 for value in ids):
            raise ValueError("NRRD правок содержит неизвестные метки.")
        replace = delta != UNCHANGED
        if config.priority == "auto":
            replace &= (source == 0) | (delta == 0)
        output[:] = source
        np.copyto(output, delta, where=replace)
        present.update(map(int, np.unique(output)))
    image = sitk.GetImageFromArray(result)
    # SimpleITK's generated CopyInformation binding has no type annotations.
    image.CopyInformation(auto.image)  # type: ignore[no-untyped-call]
    return LabelMap(image, {key: names[key] for key in sorted(present - {0})})


def merge_edit_layers(
    grid: Grid,
    layers: Iterable[tuple[np.ndarray, list[tuple[int | None, int]]]],
) -> NDArray[np.int16]:
    """Flatten aligned edit layers on the grid in LPS mm, indexed (z, y, x).

    Each layer pairs its pixels with (project ID, voxel value) mappings.
    A missing project ID is allowed for empty segments. Raises ValueError for
    unknown nonempty segments or overlaps between different project IDs.
    """
    modified = np.zeros(grid.size, dtype=np.int16)
    for pixels, segments in layers:
        for label, value in segments:
            for plane, output in zip(pixels, modified, strict=True):
                mask = plane == value
                if not mask.any():
                    continue
                if label is None:
                    raise ValueError(
                        "Имя нового сегмента должно быть из справочника CT3D."
                    )
                if np.any((output != 0) & (output != label) & mask):
                    raise ValueError(
                        "Устраните перекрытие сегментов перед сохранением."
                    )
                output[mask] = label
    return modified
