"""Read CT volumes and project label maps with their geometry."""

from pathlib import Path

import numpy as np
import SimpleITK as sitk

from ct3d.core.config import StructuresConfig
from ct3d.core.grid import Grid
from ct3d.core.models import LabelMap, Volume
from ct3d.core.preparation import resample_labels


class NiftiReadError(ValueError):
    """The input is not a supported NIfTI image."""


def load_nifti_volume(path: str | Path) -> Volume:
    """Read a scalar 3D int16 HU NIfTI with physical geometry in LPS mm.

    Raises NiftiReadError for unreadable files, invalid geometry, and
    unsupported voxel types.
    """
    if not str(path).lower().endswith((".nii", ".nii.gz")):
        raise NiftiReadError("Expected a .nii or .nii.gz file")
    try:
        volume = Volume(sitk.ReadImage(str(path), imageIO="NiftiImageIO"))
        _ = volume.grid
    except (RuntimeError, ValueError):
        raise NiftiReadError("Expected a readable 3D NIfTI with int16 HU") from None
    return volume


def _label_ids(image: sitk.Image) -> set[int]:
    # Limit temporary arrays to one (y, x) plane of the (z, y, x) image.
    ids = {
        int(value)
        for plane in sitk.GetArrayViewFromImage(image)
        for value in np.unique(plane)
    }
    return ids - {0}


def load_nifti_labels(
    path: str | Path, structures: StructuresConfig, *, reference_grid: Grid
) -> LabelMap:
    """Load project labels onto the reference CT grid in LPS mm.

    Labels must be scalar 3D uint8 or int16, with 0 for background. The names
    contain only present structures. Nearest-neighbor resampling preserves
    the label IDs. Raises NiftiReadError for invalid data or if a structure
    has no voxels on the reference grid.
    """
    if not str(path).lower().endswith((".nii", ".nii.gz")):
        raise NiftiReadError("Выберите маску NIfTI (.nii или .nii.gz).")
    try:
        labels = LabelMap(sitk.ReadImage(str(path), imageIO="NiftiImageIO"), {})
        source_grid = labels.grid
    except (RuntimeError, ValueError):
        raise NiftiReadError(
            "Ожидается скалярная 3D-маска NIfTI (uint8 или int16)."
        ) from None

    names = {
        structure.label_id: name for name, structure in structures.structures.items()
    }
    ids = _label_ids(labels.image)
    if unknown := ids - names.keys():
        raise NiftiReadError(
            f"Метки отсутствуют в справочнике структур: {sorted(unknown)}."
        )
    if not ids:
        raise NiftiReadError("Маска не содержит ни одной структуры.")
    labels.names = {label_id: names[label_id] for label_id in sorted(ids)}
    if source_grid == reference_grid:
        return labels

    aligned = resample_labels(labels, reference_grid)
    if missing := ids - _label_ids(aligned.image):
        raise NiftiReadError(
            f"На сетке выбранной КТ нет вокселей для меток {sorted(missing)}."
        )
    return aligned
