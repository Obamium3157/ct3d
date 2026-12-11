"""Apply a voxel edit layer to an automatic label map."""

import numpy as np
import SimpleITK as sitk

from ct3d.core.config import ComposeConfig
from ct3d.core.models import LabelMap

UNCHANGED = -1


def compose(
    auto: LabelMap, edits: LabelMap, config: ComposeConfig | None = None
) -> LabelMap:
    """Return a new map on the automatic map's LPS grid in mm.

    An edit of -1 leaves a voxel unchanged, 0 erases it, and a positive ID
    assigns a structure. Edits take precedence by default. With priority
    'auto', nonzero automatic labels take precedence over positive assignments.
    Explicit erasures apply under both priorities.

    Raises ValueError for different grids, edit values below -1, or
    conflicting names for a project ID.
    """
    if not auto.grid.is_close(edits.grid, position_atol_mm=1e-3, direction_atol=1e-5):
        raise ValueError("automatic labels and edits must share the same LPS grid")
    # Both NumPy views share the same (z, y, x) index order.
    original = sitk.GetArrayViewFromImage(auto.image)
    patch = sitk.GetArrayViewFromImage(edits.image)
    if patch.min() < UNCHANGED:
        raise ValueError("manual edits cannot contain values below -1")
    for label, name in edits.names.items():
        if label in auto.names and auto.names[label] != name:
            raise ValueError(f"conflicting names for project label {label}")

    dtype = np.int16 if patch.max() > 255 else original.dtype
    result = original.astype(dtype, copy=True)
    prefer_auto = config is not None and config.priority == "auto"
    for source, delta, output in zip(original, patch, result, strict=True):
        changed = delta != UNCHANGED
        if prefer_auto:
            changed &= (source == 0) | (delta == 0)
        np.copyto(output, delta, where=changed, casting="unsafe")
    image = sitk.GetImageFromArray(result)
    # SimpleITK's generated stub does not type CopyInformation.
    image.CopyInformation(auto.image)  # type: ignore[no-untyped-call]
    return LabelMap(image, {**auto.names, **edits.names})
