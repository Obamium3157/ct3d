from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from ct3d.core.case import CaseDirectory
from ct3d.core.config import PipelineConfig, load_pipeline_config
from ct3d.core.models import LabelMap, Volume
from ct3d.core.preparation import Roi, prepare_volume, resample_labels
from ct3d.pipeline import prepare_working_volume


@pytest.fixture
def volume() -> Volume:
    # A ramp in NumPy (z, y, x), with distinct coefficients for each axis.
    z, y, x = np.indices((6, 9, 13))
    image = sitk.GetImageFromArray((60 * z + 12 * y + 3 * x).astype(np.int16))
    image.SetSpacing((0.75, 1.0, 3.0))
    image.SetOrigin((10.0, -20.0, 30.0))
    image.SetDirection((1.0, 0.0, 0.0, 0.0, 0.6, -0.8, 0.0, 0.8, 0.6))
    return Volume(image)


def test_linear_ct_crop_preserves_geometry_and_source(volume: Volume) -> None:
    original_grid = volume.grid
    original_pixels = sitk.GetArrayFromImage(volume.image)
    full = prepare_volume(volume, spacing_mm=1.5)
    cropped = prepare_volume(volume, spacing_mm=1.5, roi=Roi((2, 1, 3), (3, 2, 2)))

    assert full.grid.size == (11, 7, 7)
    assert cropped.grid.size == (3, 2, 2)
    assert cropped.grid.spacing == (1.5, 1.5, 1.5)
    assert cropped.grid.origin == pytest.approx((14.5, -21.5, 33.0))
    np.testing.assert_array_equal(cropped.grid.direction, original_grid.direction)
    assert cropped.grid.physical_to_index(
        original_grid.index_to_physical((1, 1.5, 6))
    ) == pytest.approx((0, 0, 0))
    pixels = sitk.GetArrayFromImage(cropped.image)
    assert pixels.dtype == np.int16
    assert pixels[0, 0, 0] == 96
    np.testing.assert_array_equal(
        pixels, sitk.GetArrayFromImage(full.image)[2:5, 1:3, 3:5]
    )
    assert volume.grid == original_grid
    np.testing.assert_array_equal(sitk.GetArrayFromImage(volume.image), original_pixels)


def test_labels_resample_to_roi_and_back_to_source_grid(volume: Volume) -> None:
    cropped = prepare_volume(volume, spacing_mm=1.5, roi=Roi((2, 2, 3), (3, 2, 2)))
    pixels = np.zeros(volume.grid.size, dtype=np.uint8)
    pixels[1, 3, 6] = 17
    pixels[2, 3, 8] = 233
    source = sitk.GetImageFromArray(pixels)
    source.CopyInformation(volume.image)
    labels = LabelMap(source, {17: "first", 233: "second"})

    working = resample_labels(labels, cropped.grid)
    restored = resample_labels(working, volume.grid)

    assert working.grid == cropped.grid
    assert restored.grid == volume.grid
    assert restored.names == labels.names
    result = sitk.GetArrayFromImage(restored.image)
    assert result.dtype == np.uint8
    assert set(np.unique(result)) == {0, 17, 233}
    assert result[1, 3, 6] == 17
    assert result[2, 3, 8] == 233
    assert result[0, 3, 6] == 0
    assert result[1, 3, 4] == 0
    np.testing.assert_array_equal(sitk.GetArrayFromImage(source), pixels)


def test_full_grid_handles_singleton_axes_and_padding() -> None:
    image = sitk.GetImageFromArray(np.array([[[-900, -600, -300]]], dtype=np.int16))
    image.SetSpacing((1.0, 0.8, 2.5))
    working = prepare_volume(Volume(image), spacing_mm=1.5)

    assert working.grid.size == (1, 1, 3)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(working.image), [[[-900, -450, -1024]]]
    )


@pytest.mark.parametrize(
    ("offset", "size"),
    [((-1, 0, 0), (1, 1, 1)), ((0, 0, 0), (1, 0, 1)), ((10, 0, 0), (2, 1, 1))],
)
def test_rejects_invalid_roi(
    volume: Volume, offset: tuple[int, int, int], size: tuple[int, int, int]
) -> None:
    with pytest.raises(ValueError, match="ROI"):
        prepare_volume(volume, spacing_mm=1.5, roi=Roi(offset, size))


def test_case_preparation_publishes_and_caches_roi(
    tmp_path: Path, volume: Volume
) -> None:
    case = CaseDirectory(root=tmp_path)

    def write_volume(directory: Path) -> None:
        sitk.WriteImage(volume.image, str(directory / "volume.nii.gz"))

    source_run = case.run_stage(
        "00_input", write_volume, version="1", inputs={}, parameters={}
    )
    source = source_run / "volume.nii.gz"
    original_bytes = source.read_bytes()
    roi = Roi((2, 2, 3), (3, 2, 2))
    run = prepare_working_volume(case, roi)
    reopened = CaseDirectory(case.path.name, root=tmp_path)
    assert prepare_working_volume(reopened, roi) == run
    small_roi = Roi((1, 1, 1), (2, 2, 2))
    assert prepare_working_volume(reopened, small_roi) != run
    debug = prepare_working_volume(reopened, small_roi, profile="debug")
    assert sitk.ReadImage(str(debug / "volume.nii.gz")).GetSpacing() == (3.0,) * 3
    assert prepare_working_volume(reopened, roi) == run

    manifest = reopened.read_manifest()
    published = manifest.stages["00_preparation"]
    assert published.current == run.name
    assert published.runs[0].version == "2"
    assert published.runs[0].profile == "standard"
    assert published.runs[0].parameters == {
        "source_run_id": source_run.name,
        "spacing_mm": 1.5,
        "roi_offset_zyx": [2, 2, 3],
        "roi_size_zyx": [3, 2, 2],
    }
    assert manifest.stages["00_input"].current == source_run.name
    assert source.read_bytes() == original_bytes
    result = Volume(sitk.ReadImage(str(run / "volume.nii.gz")))
    expected = prepare_volume(volume, spacing_mm=1.5, roi=roi)
    assert result.grid.size == expected.grid.size
    assert result.grid.spacing == expected.grid.spacing
    assert result.grid.origin == pytest.approx(expected.grid.origin, abs=1e-5)
    np.testing.assert_allclose(
        result.grid.direction, expected.grid.direction, atol=1e-6
    )


def test_case_roi_matches_full_volume_on_oblique_input_boundary(
    tmp_path: Path,
) -> None:
    case = CaseDirectory(root=tmp_path)
    image = sitk.GetImageFromArray(np.full((4, 10, 2), 100, dtype=np.int16))
    image.SetSpacing((1.0, 1.0, 3.0))
    image.SetOrigin((10.0, -20.0, 30.0))
    image.SetDirection((0.8, -0.6, 0.0, 0.6, 0.8, 0.0, 0.0, 0.0, 1.0))

    def write_volume(directory: Path) -> None:
        sitk.WriteImage(image, str(directory / "volume.nii.gz"))

    case.run_stage("00_input", write_volume, version="1", inputs={}, parameters={})
    full = prepare_working_volume(case)
    crop = prepare_working_volume(case, Roi((0, 3, 0), (2, 1, 2)))
    full_pixels = sitk.GetArrayFromImage(sitk.ReadImage(str(full / "volume.nii.gz")))
    crop_pixels = sitk.GetArrayFromImage(sitk.ReadImage(str(crop / "volume.nii.gz")))

    # The second working sample is at source index 1.5, the excluded upper edge.
    np.testing.assert_array_equal(crop_pixels, [[[100, -1024]], [[100, -1024]]])
    np.testing.assert_array_equal(crop_pixels, full_pixels[:2, 3:4, :2])


def test_case_rejects_oversized_working_grid_but_allows_small_roi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = CaseDirectory(root=tmp_path)
    image = sitk.Image([256, 256, 256], sitk.sitkInt16)

    def write_volume(directory: Path) -> None:
        sitk.WriteImage(image, str(directory / "volume.nii.gz"))

    case.run_stage("00_input", write_volume, version="1", inputs={}, parameters={})
    settings = load_pipeline_config().model_dump()
    settings["profiles"]["standard"]["spacing_mm"] = 0.1
    config = PipelineConfig.model_validate(settings)

    def unexpected_resample(*args: object, **kwargs: object) -> None:
        pytest.fail("oversized grid reached the resampling code")

    with monkeypatch.context() as patch:
        patch.setattr(sitk, "Resample", unexpected_resample)
        patch.setattr(sitk, "GetArrayViewFromImage", unexpected_resample)
        with pytest.raises(ValueError, match="10 GB RAM.*ROI"):
            prepare_working_volume(case, config=config)
    assert "00_preparation" not in case.read_manifest().stages

    crop = prepare_working_volume(case, Roi((0, 0, 0), (2, 3, 4)), config=config)
    assert sitk.ReadImage(str(crop / "volume.nii.gz")).GetSize() == (4, 3, 2)
