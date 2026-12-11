"""Convert edited layers to project labels."""

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from ct3d.core.grid import Grid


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
