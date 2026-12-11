import pytest
import SimpleITK as sitk

from ct3d.core.models import LabelMap, Volume, VolumeMetadata


def test_volume_preserves_image_and_metadata() -> None:
    image = sitk.Image((9, 7, 5), sitk.sitkInt16)
    image[2, 3, 4] = -1000
    image.SetOrigin((10.0, -20.0, 30.0))
    image.SetSpacing((0.5, 1.25, 2.5))
    metadata = VolumeMetadata(case_id="phantom", contrast_phase="native")
    volume = Volume(image, metadata)

    assert volume.image is image
    assert volume.image[2, 3, 4] == -1000
    assert volume.metadata == metadata
    assert volume.grid.size == (5, 7, 9)
    assert volume.grid.origin == (10.0, -20.0, 30.0)
    assert volume.grid.spacing == (2.5, 1.25, 0.5)
    assert Volume(image).metadata == VolumeMetadata()


@pytest.mark.parametrize("pixel_type", [sitk.sitkInt16, sitk.sitkUInt8])
def test_label_map_preserves_image_and_names(pixel_type: int) -> None:
    image = sitk.Image((9, 7, 5), pixel_type)
    image[2, 3, 4] = 7
    labels = LabelMap(image, {7: "phantom"})

    assert labels.image is image
    assert labels.image[2, 3, 4] == 7
    assert labels.names == {7: "phantom"}
    assert labels.grid.size == (5, 7, 9)


def test_models_reject_incompatible_images() -> None:
    with pytest.raises(ValueError, match="3D"):
        Volume(sitk.Image((5, 5), sitk.sitkInt16))
    with pytest.raises(ValueError, match="int16"):
        Volume(sitk.Image((5, 5, 5), sitk.sitkUInt8))
    with pytest.raises(ValueError, match="3D"):
        LabelMap(sitk.Image((5, 5), sitk.sitkInt16), {})
    with pytest.raises(ValueError, match="uint8"):
        LabelMap(sitk.Image((5, 5, 5), sitk.sitkFloat32), {})
