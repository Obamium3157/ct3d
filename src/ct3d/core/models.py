"""Data models shared by the core modules."""

from dataclasses import dataclass, field

import SimpleITK as sitk

from ct3d.core.grid import Grid, _ImageGetters

__all__ = ["Grid", "LabelMap", "Volume", "VolumeMetadata"]


@dataclass(frozen=True)
class VolumeMetadata:
    """Metadata for an anonymized CT volume.

    The case ID is a pseudonym. The contrast phase may be unknown.
    """

    case_id: str | None = None
    contrast_phase: str | None = None


@dataclass
class Volume:
    """An anonymized CT volume in HU with LPS geometry in mm.

    Raises ValueError unless the image is nonempty, 3D and scalar int16.
    """

    image: sitk.Image
    metadata: VolumeMetadata = field(default_factory=VolumeMetadata)

    def __post_init__(self) -> None:
        getters: _ImageGetters = self.image
        size = getters.GetSize()
        if len(size) != 3 or not all(size):
            raise ValueError("Volume requires a nonempty 3D image")
        if getters.GetPixelID() != sitk.sitkInt16:
            raise ValueError("Volume requires scalar int16 pixels in HU")

    @property
    def grid(self) -> Grid:
        """Return the image's current grid in LPS mm, with (z, y, x) voxel axes."""
        return Grid.from_image(self.image)


@dataclass
class LabelMap:
    """A 3D multilabel image in LPS mm and its structure names by project ID.

    Label 0 is background. Raises ValueError unless the image is nonempty, 3D
    and scalar int16 or uint8.
    """

    image: sitk.Image
    names: dict[int, str]

    def __post_init__(self) -> None:
        getters: _ImageGetters = self.image
        size = getters.GetSize()
        if len(size) != 3 or not all(size):
            raise ValueError("LabelMap requires a nonempty 3D image")
        pixel_id = getters.GetPixelID()
        if pixel_id not in (sitk.sitkInt16, sitk.sitkUInt8):
            raise ValueError("LabelMap requires scalar int16 or uint8 labels")

    @property
    def grid(self) -> Grid:
        """Return the image's current grid in LPS mm, with (z, y, x) voxel axes."""
        return Grid.from_image(self.image)
