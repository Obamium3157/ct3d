from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from ct3d.core.config import load_structures_config
from ct3d.core.grid import Grid
from ct3d.io.nifti_loader import NiftiReadError, load_nifti_labels

_STRUCTURES = load_structures_config(
    Path(__file__).resolve().parents[1] / "configs" / "structures.yaml"
)


def _image(pixels: np.ndarray) -> sitk.Image:
    image = sitk.GetImageFromArray(pixels)
    image.SetSpacing((0.5, 1.25, 2.5))
    image.SetOrigin((13, 20, -40))
    image.SetDirection((0.6, 0.8, 0, 0.8, -0.6, 0, 0, 0, 1))
    return image


@pytest.mark.parametrize("cropped", [False, True])
def test_load_nifti_labels_preserves_ids_and_ct_geometry(tmp_path, cropped):
    pixels = np.zeros((3, 5, 7), dtype=np.int16)
    pixels[1:, 1:4, 2:4] = 1
    pixels[1:, 1:4, 4:6] = 20
    ct = _image(pixels)
    # SimpleITK's ROI size and offset are (x, y, z).
    mask = sitk.RegionOfInterest(ct, (4, 3, 2), (2, 1, 1)) if cropped else ct
    path = tmp_path / "auto_labels.nii.gz"
    sitk.WriteImage(mask, str(path))

    reference = Grid.from_image(ct)
    labels = load_nifti_labels(path, _STRUCTURES, reference_grid=reference)

    assert labels.grid == reference
    assert labels.names == {1: "aorta", 20: "small_bowel"}
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(labels.image), pixels)


@pytest.mark.parametrize(
    ("value", "dtype", "message"),
    [
        (99, np.uint8, r"99"),
        (-1, np.int16, r"-1"),
        (1, np.float32, "uint8"),
        (0, np.uint8, "ни одной"),
    ],
)
def test_load_nifti_labels_rejects_invalid_values(tmp_path, value, dtype, message):
    mask = _image(np.full((3, 4, 5), value, dtype=dtype))
    path = tmp_path / "invalid.nii"
    sitk.WriteImage(mask, str(path))

    with pytest.raises(NiftiReadError, match=message):
        load_nifti_labels(path, _STRUCTURES, reference_grid=Grid.from_image(mask))


def test_load_nifti_labels_reports_structure_outside_reference(tmp_path):
    pixels = np.ones((3, 4, 5), dtype=np.uint8)
    pixels[2, 3, 4] = 20
    mask = _image(pixels)
    path = tmp_path / "labels.nii"
    sitk.WriteImage(mask, str(path))
    reference = Grid.from_image(sitk.RegionOfInterest(mask, (4, 3, 2), (0, 0, 0)))

    with pytest.raises(NiftiReadError, match=r"КТ.*20"):
        load_nifti_labels(path, _STRUCTURES, reference_grid=reference)
