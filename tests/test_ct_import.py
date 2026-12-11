from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from ct3d.core.coords import lps_ras_affine
from ct3d.io.nifti_loader import NiftiReadError, load_nifti_volume


def test_lps_ras_affine_maps_output_axes_and_round_trips() -> None:
    affine = np.array(
        [[0, 0, -2.5, 13], [0.6, 0, 0, 20], [0, -0.8, 0, -40], [0, 0, 0, 1]]
    )
    ras = lps_ras_affine(affine)
    np.testing.assert_allclose(ras @ [3, 1, 2, 1], [-8, -21.8, -40.8, 1])
    np.testing.assert_array_equal(lps_ras_affine(ras), affine)
    np.testing.assert_array_equal(affine[:3, 3], [13, 20, -40])


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
def test_nifti_preserves_prepared_ct(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"ct{suffix}"
    pixels = np.arange(60, dtype=np.int16).reshape((3, 4, 5))
    image = sitk.GetImageFromArray(pixels)
    image.SetSpacing((0.5, 1.25, 2.5))
    image.SetOrigin((13, 20, -40))
    image.SetDirection((0.6, 0.8, 0, 0.8, -0.6, 0, 0, 0, 1))
    sitk.WriteImage(image, str(path))

    volume = load_nifti_volume(path)

    np.testing.assert_array_equal(sitk.GetArrayFromImage(volume.image), pixels)
    assert volume.grid.size == (3, 4, 5)
    assert volume.grid.index_to_physical((2, 1, 3)) == pytest.approx((14.9, 20.45, -35))


@pytest.mark.parametrize(
    ("size", "pixel_type"),
    [([3, 4], sitk.sitkInt16), ([3, 4, 5], sitk.sitkFloat32)],
)
def test_rejects_nifti_outside_prepared_ct_contract(
    tmp_path: Path, size: list[int], pixel_type: int
) -> None:
    path = tmp_path / "invalid.nii"
    sitk.WriteImage(sitk.Image(size, pixel_type), str(path))
    with pytest.raises(NiftiReadError, match="readable 3D NIfTI with int16 HU"):
        load_nifti_volume(path)
