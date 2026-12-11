"""Voxel geometry in the LPS coordinate system."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray


class _ImageGetters(Protocol):
    """Typed signatures for the SimpleITK image getters used by the models."""

    def GetSize(self) -> tuple[int, ...]: ...
    def GetSpacing(self) -> tuple[float, ...]: ...
    def GetOrigin(self) -> tuple[float, ...]: ...
    def GetDirection(self) -> tuple[float, ...]: ...
    def GetPixelID(self) -> int: ...


@dataclass(frozen=True)
class Grid:
    """Geometry of a 3D image in LPS millimetres.

    Size and spacing follow NumPy order (z, y, x). Origin is the LPS (x, y, z)
    position of the centre of voxel (0, 0, 0). The columns of direction give
    the image's x, y and z axis directions in LPS, as in SimpleITK.

    Raises ValueError for invalid sizes, nonfinite geometry, nonpositive
    spacing or a noninvertible direction matrix.
    """

    size: tuple[int, int, int]
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]
    direction: NDArray[np.float64] = field(hash=False)

    def __post_init__(self) -> None:
        if len(self.size) != 3 or any(
            type(length) is not int or length <= 0 for length in self.size
        ):
            raise ValueError("size must contain three positive integers in (z, y, x)")
        if (
            len(self.spacing) != 3
            or not np.isfinite(self.spacing).all()
            or min(self.spacing) <= 0
        ):
            raise ValueError("spacing must contain three positive finite values in mm")
        if len(self.origin) != 3 or not np.isfinite(self.origin).all():
            raise ValueError("origin must contain three finite LPS coordinates in mm")

        direction = np.asarray(self.direction, dtype=np.float64)
        if direction.shape != (3, 3) or not np.isfinite(direction).all():
            raise ValueError("direction must be a finite 3×3 matrix")
        if np.linalg.slogdet(direction)[0] == 0:
            raise ValueError("direction must be invertible")
        object.__setattr__(
            self,
            "direction",
            np.frombuffer(direction.tobytes(), dtype=np.float64).reshape(3, 3),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Grid):
            return NotImplemented
        return (
            self.size == other.size
            and self.spacing == other.spacing
            and self.origin == other.origin
            and np.array_equal(self.direction, other.direction)
        )

    def is_close(
        self, other: "Grid", *, position_atol_mm: float, direction_atol: float
    ) -> bool:
        """Compare grids in LPS mm, allowing absolute serialization rounding.

        Sizes must match in (z, y, x) order. The position tolerance applies
        to spacing and origin in mm. Direction entries are dimensionless.
        """
        return (
            self.size == other.size
            and np.allclose(self.spacing, other.spacing, rtol=0, atol=position_atol_mm)
            and np.allclose(self.origin, other.origin, rtol=0, atol=position_atol_mm)
            and np.allclose(
                self.direction, other.direction, rtol=0, atol=direction_atol
            )
        )

    @classmethod
    def from_image(cls, image: sitk.Image | _ImageGetters) -> "Grid":
        """Read a 3D SimpleITK image's LPS geometry in mm.

        Reorder size and spacing from SimpleITK's (x, y, z) to NumPy's
        (z, y, x). Preserve the SimpleITK axis order for origin and direction.

        Also accepts an image header reader after it has read the header.
        Raises ValueError if the image is not 3D or its geometry is invalid.
        """
        getters: _ImageGetters = image
        size_xyz = getters.GetSize()
        if len(size_xyz) != 3:
            raise ValueError("Grid requires a 3D SimpleITK image")
        size_x, size_y, size_z = size_xyz
        spacing_x, spacing_y, spacing_z = getters.GetSpacing()
        origin_x, origin_y, origin_z = getters.GetOrigin()
        direction = getters.GetDirection()
        return cls(
            size=(size_z, size_y, size_x),
            spacing=(spacing_z, spacing_y, spacing_x),
            origin=(origin_x, origin_y, origin_z),
            direction=np.asarray(direction, dtype=np.float64).reshape(3, 3),
        )

    def index_to_physical(
        self, idx: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        """Map a continuous voxel index (z, y, x) to an LPS point (x, y, z) in mm.

        Scale the index by spacing, arrange the offsets in (x, y, z) order,
        apply direction, and add origin.

        The affine mapping also applies outside the image bounds. Raises
        ValueError if the index does not have three components.
        """
        z, y, x = idx
        points = self.indices_to_physical(np.array([[z, y, x]], dtype=np.float64))
        x, y, z = points[0]
        return float(x), float(y), float(z)

    def indices_to_physical(
        self, indices_zyx: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Map an (N, 3) array of continuous (z, y, x) indices to LPS (x, y, z) mm.

        Indices may lie outside the image. Raises ValueError for an invalid shape.
        """
        if indices_zyx.ndim != 2 or indices_zyx.shape[1] != 3:
            raise ValueError("indices must have shape (N, 3) in (z, y, x) order")
        offsets_xyz = np.multiply(indices_zyx[:, ::-1], self.spacing[::-1])
        points_lps_mm: NDArray[np.float64] = np.matmul(offsets_xyz, self.direction.T)
        points_lps_mm += self.origin
        return points_lps_mm

    def physical_to_index(
        self, pt: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        """Map an LPS point (x, y, z) in mm to a continuous index (z, y, x).

        Returns fractional indices without rounding or clipping to the image.
        Raises ValueError if the point does not have three components.
        """
        x, y, z = pt
        displacement_lps = np.subtract((x, y, z), self.origin)
        offset_xyz = np.linalg.solve(self.direction, displacement_lps)
        z, y, x = offset_xyz[::-1] / self.spacing
        return float(z), float(y), float(x)
