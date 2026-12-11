"""Coordinate conversions at application boundaries."""

import numpy as np
from numpy.typing import NDArray


def lps_ras_affine(affine: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert a 4×4 image-to-world affine between LPS and RAS in mm.

    The input maps (x, y, z) voxel indices to (x, y, z) physical coordinates.
    Changing the physical frame flips the first two output axes and leaves
    the voxel index order intact. Applying the conversion twice is identity.
    """
    converted: NDArray[np.float64] = affine.copy()
    converted[:2] *= -1
    return converted


def world_lps_ras(affine: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert both frames of a physical xyz mm transform between LPS and RAS."""
    converted = lps_ras_affine(affine)
    converted[:, :2] *= -1
    return converted
