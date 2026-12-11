"""Extract triangulated surfaces from 3D binary masks."""

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from skimage.measure import marching_cubes

from ct3d.core.grid import Grid


@dataclass(frozen=True, eq=False)
class SurfaceMesh:
    """Vertices (N, 3) in LPS (x, y, z) mm and triangles (M, 3) indexing them.

    Triangle winding gives outward normals with the right-hand rule in LPS.
    """

    vertices_lps_mm: NDArray[np.float64]
    faces: NDArray[np.int32]


def mask_to_mesh(mask: sitk.Image) -> SurfaceMesh:
    """Extract the level-0.5 surface of a one-component 3D mask in LPS mm.

    Voxels outside the image are background. An all-background mask returns
    arrays of shape (0, 3). Raises ValueError for invalid geometry or pixels
    other than integers 0 (background) and 1 (foreground).
    """
    grid = Grid.from_image(mask)
    # SimpleITK returns the NumPy view in (z, y, x) order.
    pixels = sitk.GetArrayViewFromImage(mask)
    if pixels.ndim != 3 or pixels.dtype.kind not in "iu":
        raise ValueError("mask must be a one-component 3D image with integer pixels")
    maximum = pixels.max()
    if pixels.min() < 0 or maximum > 1:
        raise ValueError("mask must contain only values 0 and 1")
    if maximum == 0:
        return SurfaceMesh(np.empty((0, 3), np.float64), np.empty((0, 3), np.int32))

    # Crop before allocating the marching cubes buffer. A zero border closes
    # the surface even where the foreground touches an image boundary.
    z = np.flatnonzero(pixels.any(axis=(1, 2)))
    y = np.flatnonzero(pixels.any(axis=(0, 2)))
    x = np.flatnonzero(pixels.any(axis=(0, 1)))
    region = pixels[z[0] : z[-1] + 1, y[0] : y[-1] + 1, x[0] : x[-1] + 1]
    volume = np.zeros(tuple(length + 2 for length in region.shape), dtype=np.float32)
    volume[1:-1, 1:-1, 1:-1] = region

    # scikit-image's marching_cubes has no type annotations.
    vertices, faces, _, _ = marching_cubes(  # type: ignore[no-untyped-call]
        volume, level=0.5, allow_degenerate=False
    )
    indices_zyx = np.asarray(vertices, dtype=np.float64)
    indices_zyx += (z[0] - 1, y[0] - 1, x[0] - 1)
    vertices_lps_mm = grid.indices_to_physical(indices_zyx)

    # Marching cubes' default winding is outward after reordering from zyx
    # to xyz. A direction matrix with negative determinant adds a reflection.
    if np.linalg.slogdet(grid.direction)[0] < 0:
        faces = faces[:, ::-1]
    return SurfaceMesh(vertices_lps_mm, np.ascontiguousarray(faces, dtype=np.int32))
