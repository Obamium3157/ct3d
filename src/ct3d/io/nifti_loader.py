"""Read a prepared CT volume with its geometry."""

from pathlib import Path

import SimpleITK as sitk

from ct3d.core.models import Volume


class NiftiReadError(ValueError):
    """The input is not a readable prepared CT volume."""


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
