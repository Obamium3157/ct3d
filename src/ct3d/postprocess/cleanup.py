"""Connected components, hole filling and conservative morphological smoothing."""

from math import floor, prod

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from scipy import ndimage  # type: ignore[import-untyped]  # SciPy ships no stubs.

from ct3d.core.config import ConnectedComponentsConfig, PostprocessConfig
from ct3d.core.models import LabelMap

_Labels = NDArray[np.int16] | NDArray[np.uint8]
_Mask = NDArray[np.bool_]
_Box = tuple[slice, ...]
_Spacing = tuple[float, float, float]
_CONNECTIVITY_RANK = {6: 1, 18: 2, 26: 3}


def _bounding_box(data: _Labels, label: int) -> _Box | None:
    box: _Box | None = ndimage.find_objects(data == label, max_label=1)[0]
    return box


def _filter_components(
    mask: _Mask, voxel_volume: float, settings: ConnectedComponentsConfig
) -> _Mask:
    adjacency = ndimage.generate_binary_structure(
        3, _CONNECTIVITY_RANK[settings.connectivity]
    )
    components: NDArray[np.int32]
    components, _ = ndimage.label(mask, structure=adjacency)
    sizes = np.bincount(components.ravel())
    keep = sizes * voxel_volume >= settings.min_volume_mm3
    keep[0] = False
    if settings.keep_largest:
        # Component IDs are assigned in scan order, including for tied sizes.
        largest = 1 + np.argmax(sizes[1:])
        qualified = keep[largest]
        keep.fill(False)
        keep[largest] = qualified
    result: _Mask = keep[components]
    return result


def _fill_holes(
    region: _Labels, label: int, voxel_volume: float, maximum: float | None
) -> _Mask:
    foreground = region == label
    cavities, count = ndimage.label(~foreground)
    if maximum is None:
        fill = np.ones(count + 1, dtype=bool)
    else:
        fill = np.bincount(cavities.ravel()) * voxel_volume <= maximum
    fill[0] = False
    # A cavity touching the bounding box faces is open to the exterior.
    for axis in range(3):
        faces = np.moveaxis(cavities, axis, 0)
        fill[faces[0]] = False
        fill[faces[-1]] = False
    # Leave an entire cavity intact when it contains another structure.
    fill[cavities[(region != 0) & ~foreground]] = False
    additions: _Mask = fill[cavities]
    return additions


def _smooth(
    data: _Labels, box: _Box, label: int, spacing: _Spacing, radius: float
) -> _Mask:
    # Include the dilation and one layer of exterior background where available.
    # Clamp the halo before dividing, even for radii larger than the image.
    padded_box = []
    inner_box = []
    for bound, size, step in zip(box, data.shape, spacing, strict=True):
        halo = 1 + floor(min(radius, size * step) / step)
        start = max(0, bound.start - halo)
        padded_box.append(slice(start, min(size, bound.stop + halo)))
        inner_box.append(slice(bound.start - start, bound.stop - start))
    padded = data[tuple(padded_box)] == label
    dilated = ndimage.distance_transform_edt(~padded, sampling=spacing) <= radius
    if dilated.all():
        closed = dilated
    else:
        closed = ndimage.distance_transform_edt(dilated, sampling=spacing) > radius
    # Keep growth inside the existing bounding box, including at the scan edge.
    # Restrict it to background reachable through face-connected additions.
    region = data[box]
    foreground = region == label
    allowed = foreground | (closed[tuple(inner_box)] & (region == 0))
    grown: _Mask = ndimage.binary_propagation(foreground, mask=allowed)
    additions: _Mask = grown & ~foreground
    return additions


def postprocess_labels(labels: LabelMap, config: PostprocessConfig) -> LabelMap:
    """Return a processed copy on the original LPS grid with the original IDs.

    Apply component filtering, hole filling and closing in that order. Distances
    are in mm and volumes in mm³. Raises ValueError if closing is requested
    with a nonorthonormal direction matrix.
    """
    components = config.connected_components
    holes = config.fill_holes
    smoothing = config.smoothing
    filter_components = components.enabled and (
        components.keep_largest or components.min_volume_mm3 > 0
    )
    fill_holes = holes.enabled and holes.max_volume_mm3 != 0
    grid = labels.grid
    smooth = smoothing.enabled and smoothing.radius_mm >= min(grid.spacing)
    if not (filter_components or fill_holes or smooth):
        # SimpleITK's SWIG constructor has no type signature.
        image = sitk.Image(labels.image)  # type: ignore[no-untyped-call]
        return LabelMap(image, labels.names.copy())

    orthonormal = np.allclose(grid.direction.T @ grid.direction, np.eye(3), atol=1e-6)
    if smooth and not orthonormal:
        raise ValueError("Mask smoothing requires an orthonormal image direction")
    voxel_volume = prod(grid.spacing)
    if not orthonormal:
        voxel_volume *= abs(np.linalg.det(grid.direction))

    # SimpleITK exposes pixels in NumPy (z, y, x), matching Grid.spacing.
    data: _Labels = sitk.GetArrayFromImage(labels.image)
    ids = [int(value) for value in np.unique(data) if value != 0]
    if filter_components:
        for label in ids:
            box = _bounding_box(data, label)
            if box is not None:
                region = data[box]
                mask = region == label
                keep = _filter_components(mask, voxel_volume, components)
                region[mask & ~keep] = 0

    boxes = {}
    if fill_holes or smooth:
        for label in ids:
            box = _bounding_box(data, label)
            if box is not None:
                boxes[label] = box

    # Closing can seal a cavity after the fill step has run. Both steps only
    # add foreground to existing components, so they reach a fixed point and
    # component filtering would retain the same foreground on a second call.
    changed = fill_holes or smooth
    while changed:
        changed = False
        if fill_holes:
            for label, box in boxes.items():
                region = data[box]
                additions = _fill_holes(
                    region, label, voxel_volume, holes.max_volume_mm3
                )
                region[additions] = label
                changed |= bool(additions.any())
        if smooth:
            for label, box in boxes.items():
                additions = _smooth(data, box, label, grid.spacing, smoothing.radius_mm)
                region = data[box]
                region[additions] = label
                changed |= bool(additions.any())

    image = sitk.GetImageFromArray(data)
    # SimpleITK's SWIG geometry copy has no type signature.
    image.CopyInformation(labels.image)  # type: ignore[no-untyped-call]
    return LabelMap(image, labels.names.copy())
