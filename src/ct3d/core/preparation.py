"""Prepare CT and label maps on grids in LPS millimetres."""

from dataclasses import dataclass
from math import ceil, isfinite

import SimpleITK as sitk

from ct3d.core.grid import Grid
from ct3d.core.models import LabelMap, Volume


@dataclass(frozen=True)
class Roi:
    """A box on the uncropped working grid, in voxel indices (z, y, x).

    Offset is inclusive. Size counts voxels along each axis.
    Raises ValueError for invalid offsets or sizes.
    """

    offset: tuple[int, int, int]
    size: tuple[int, int, int]

    def __post_init__(self) -> None:
        if len(self.offset) != 3 or any(
            type(index) is not int or index < 0 for index in self.offset
        ):
            raise ValueError("ROI offset must contain three nonnegative integers")
        if len(self.size) != 3 or any(
            type(length) is not int or length <= 0 for length in self.size
        ):
            raise ValueError("ROI size must contain three positive integers")


def _resample(
    image: sitk.Image, target: Grid, interpolator: int, outside: int, pixel_type: int
) -> sitk.Image:
    # SimpleITK expects size and spacing in (x, y, z).
    return sitk.Resample(
        image,
        target.size[::-1],
        interpolator=interpolator,
        outputOrigin=target.origin,
        outputSpacing=target.spacing[::-1],
        outputDirection=tuple(target.direction.ravel()),
        defaultPixelValue=outside,
        outputPixelType=pixel_type,
    )


def prepare_volume(
    volume: Volume, *, spacing_mm: float, roi: Roi | None = None
) -> Volume:
    """Linearly resample int16 CT in LPS mm to an isotropic grid or its ROI.

    The full grid keeps the source origin and direction. Along each axis its
    last centre reaches or passes the last source centre. Samples outside the
    source use -1024 HU. Values are rounded for int16 storage.

    Raises ValueError for invalid spacing or an ROI outside the working grid.
    """
    if not isfinite(spacing_mm) or spacing_mm <= 0:
        raise ValueError("working spacing must be positive and finite in mm")
    source = volume.grid
    z, y, x = (
        ceil((length - 1) * step / spacing_mm) + 1
        for length, step in zip(source.size, source.spacing, strict=True)
    )
    full_grid = Grid((z, y, x), (spacing_mm,) * 3, source.origin, source.direction)
    target = full_grid
    if roi is not None:
        bounds = zip(roi.offset, roi.size, full_grid.size, strict=True)
        if any(start + length > limit for start, length, limit in bounds):
            raise ValueError("ROI extends outside the working grid")
        target = Grid(
            roi.size,
            full_grid.spacing,
            full_grid.index_to_physical(roi.offset),
            full_grid.direction,
        )

    # SimpleITK's Round and Cast wrappers have no type annotations.
    rounded = sitk.Round(  # type: ignore[no-untyped-call]
        _resample(volume.image, target, sitk.sitkLinear, -1024, sitk.sitkFloat32)
    )
    image = sitk.Cast(rounded, sitk.sitkInt16)  # type: ignore[no-untyped-call]
    return Volume(image, volume.metadata)


def resample_labels(labels: LabelMap, target: Grid) -> LabelMap:
    """Map label IDs to a target grid in LPS mm using nearest neighbor.

    Samples outside the input grid are background (0). Pass the original CT
    grid as the target to place ROI labels back on the original voxel grid.
    """
    image = _resample(
        labels.image, target, sitk.sitkNearestNeighbor, 0, sitk.sitkUnknown
    )
    return LabelMap(image, labels.names.copy())
