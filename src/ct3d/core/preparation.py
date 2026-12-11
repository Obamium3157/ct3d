"""Prepare CT and label maps on grids in LPS millimetres."""

from dataclasses import dataclass
from math import ceil, isfinite, prod
from threading import Event

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray

# SciPy does not ship type annotations for ndimage.
from scipy.ndimage import map_coordinates  # type: ignore[import-untyped]

from ct3d.core.cancellation import check_cancelled
from ct3d.core.grid import Grid
from ct3d.core.models import LabelMap, Volume

_RAM_BUDGET_BYTES = 10_000_000_000  # D-49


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


def _source_axis_coordinates(
    offset: int, length: int, working_step: float, source_step: float, source_size: int
) -> NDArray[np.float64]:
    # Full and cropped grids share the source axes. Their global indices
    # therefore map directly to continuous source indices along each axis.
    coordinates = np.arange(length, dtype=np.float64)
    coordinates += float(offset)
    coordinates *= working_step
    coordinates /= source_step
    # The source support ends half a voxel beyond the last centre (exclusive).
    return coordinates[: coordinates.searchsorted(source_size - 0.5)]


def _resample_ct(
    image: sitk.Image,
    source: Grid,
    target: Grid,
    offset: tuple[int, int, int],
    cancelled: Event | None,
) -> sitk.Image:
    # Account for the source, NumPy result and its SimpleITK copy, three
    # per-axis coordinate arrays, and one plane of float64 indices and samples.
    int16_bytes = np.dtype(np.int16).itemsize
    float64_bytes = np.dtype(np.float64).itemsize
    output_voxels = prod(target.size)
    plane_voxels = prod(target.size[1:])
    estimated_bytes = (prod(source.size) + 2 * output_voxels) * int16_bytes + (
        sum(target.size) + 4 * plane_voxels
    ) * float64_bytes
    if estimated_bytes >= _RAM_BUDGET_BYTES:
        raise ValueError(
            "Estimated working volume buffers reach the 10 GB RAM budget. "
            "Use a smaller ROI or a coarser spacing."
        )

    z, y, x = (
        _source_axis_coordinates(start, length, working_step, source_step, source_size)
        for start, length, working_step, source_step, source_size in zip(
            offset,
            target.size,
            target.spacing,
            source.spacing,
            source.size,
            strict=True,
        )
    )
    # SimpleITK's NumPy view and SciPy coordinates both use (z, y, x).
    pixels = sitk.GetArrayViewFromImage(image)
    output = np.full(target.size, -1024, dtype=np.int16)
    if z.size and y.size and x.size:
        coordinates = np.empty((3, y.size, x.size), dtype=np.float64)
        coordinates[1] = y[:, None]
        coordinates[2] = x[None, :]
        samples = np.empty((y.size, x.size), dtype=np.float64)
        for plane, source_z in enumerate(z):
            check_cancelled(cancelled)
            coordinates[0].fill(source_z)
            map_coordinates(
                pixels,
                coordinates,
                output=samples,
                order=1,
                mode="nearest",
                prefilter=False,
            )
            samples += 0.5
            np.floor(samples, out=samples)
            output[plane, : y.size, : x.size] = samples

    check_cancelled(cancelled)
    result = sitk.GetImageFromArray(output)
    # SimpleITK stores spacing in (x, y, z). Its setters lack annotations.
    result.SetSpacing(target.spacing[::-1])  # type: ignore[no-untyped-call]
    result.SetOrigin(target.origin)  # type: ignore[no-untyped-call]
    result.SetDirection(tuple(target.direction.ravel()))  # type: ignore[no-untyped-call]
    return result


def prepare_volume(
    volume: Volume,
    *,
    spacing_mm: float,
    roi: Roi | None = None,
    cancelled: Event | None = None,
) -> Volume:
    """Linearly resample int16 CT in LPS mm to an isotropic grid or its ROI.

    The full grid keeps the source origin and direction. Along each axis its
    last centre reaches or passes the last source centre. Samples outside the
    source use -1024 HU. Values are rounded for int16 storage.

    Raises ValueError for invalid spacing, an ROI outside the working grid or
    a target whose estimated buffer usage reaches the RAM budget. Raises
    CancelledError on cancellation.
    """
    check_cancelled(cancelled)
    if not isfinite(spacing_mm) or spacing_mm <= 0:
        raise ValueError("working spacing must be positive and finite in mm")
    source = volume.grid
    try:
        z, y, x = (
            ceil((length - 1) * step / spacing_mm) + 1
            for length, step in zip(source.size, source.spacing, strict=True)
        )
    except OverflowError as exc:
        raise ValueError("working spacing is too small for the source grid") from exc
    full_grid = Grid((z, y, x), (spacing_mm,) * 3, source.origin, source.direction)
    target = full_grid
    offset = (0, 0, 0)
    if roi is not None:
        bounds = zip(roi.offset, roi.size, full_grid.size, strict=True)
        if any(start + length > limit for start, length, limit in bounds):
            raise ValueError("ROI extends outside the working grid")
        offset = roi.offset
        target = Grid(
            roi.size,
            full_grid.spacing,
            full_grid.index_to_physical(offset),
            full_grid.direction,
        )

    image = _resample_ct(volume.image, source, target, offset, cancelled)
    check_cancelled(cancelled)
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
