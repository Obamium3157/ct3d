from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from numpy.typing import NDArray

from ct3d.core.case import CaseDirectory
from ct3d.core.config import PostprocessConfig, load_pipeline_config
from ct3d.core.models import LabelMap
from ct3d.pipeline import postprocess_case
from ct3d.postprocess import postprocess_labels


@pytest.fixture
def settings() -> PostprocessConfig:
    return load_pipeline_config().postprocess


def _labels(data: NDArray[np.int16] | NDArray[np.uint8]) -> LabelMap:
    # NumPy is (z, y, x), SimpleITK spacing is (x, y, z).
    image = sitk.GetImageFromArray(data)
    image.SetSpacing((0.5, 1.0, 3.0))
    image.SetOrigin((10.0, -20.0, 30.0))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    return LabelMap(image, {1: "first", 2: "second"})


def _pixels(labels: LabelMap) -> NDArray[np.int16]:
    return sitk.GetArrayFromImage(labels.image)


@pytest.mark.parametrize(("connectivity", "kept"), [(6, False), (18, True), (26, True)])
def test_component_connectivity_and_physical_threshold(
    settings: PostprocessConfig, connectivity: int, kept: bool
) -> None:
    data = np.zeros((5, 5, 5), dtype=np.int16)
    data[1, 1, 1] = data[1, 2, 2] = 1  # edge adjacency, 3 mm³ together
    data[4, 4, 4] = 1
    settings.connected_components.enabled = True
    settings.connected_components.connectivity = connectivity
    settings.connected_components.min_volume_mm3 = 3.0
    result = postprocess_labels(_labels(data), settings)
    assert (_pixels(result)[1, 1, 1] == 1) == kept
    assert np.count_nonzero(_pixels(result)) == (2 if kept else 0)
    np.testing.assert_array_equal(
        _pixels(postprocess_labels(result, settings)), _pixels(result)
    )


def test_largest_component_ties_are_resolved_in_scan_order_per_label(
    settings: PostprocessConfig,
) -> None:
    data = np.zeros((5, 5, 5), dtype=np.int16)
    data[1, 1, 1] = data[1, 1, 3] = 1
    data[1, 2, 3] = 2
    settings.connected_components.enabled = True
    settings.connected_components.keep_largest = True
    expected = data.copy()
    expected[1, 1, 3] = 0
    np.testing.assert_array_equal(
        _pixels(postprocess_labels(_labels(data), settings)), expected
    )


def test_fill_only_enclosed_empty_cavities_within_volume_limit(
    settings: PostprocessConfig,
) -> None:
    data = np.zeros((8, 8, 11), dtype=np.int16)
    data[1:7, 1:7, 1:10] = 1
    data[3, 3, 3] = 0
    data[3, 3, 6:8] = 0
    data[3, 5, 1:4] = 0
    data[5, 3, 4:6] = [2, 0]
    settings.fill_holes.enabled = True
    settings.fill_holes.max_volume_mm3 = 1.5
    expected = data.copy()
    expected[3, 3, 3] = 1
    result = postprocess_labels(_labels(data), settings)
    np.testing.assert_array_equal(_pixels(result), expected)
    np.testing.assert_array_equal(
        _pixels(postprocess_labels(result, settings)), expected
    )
    settings.fill_holes.max_volume_mm3 = None
    expected[3, 3, 6:8] = 1
    np.testing.assert_array_equal(
        _pixels(postprocess_labels(_labels(data), settings)), expected
    )


def test_components_are_filtered_before_filling_holes(
    settings: PostprocessConfig,
) -> None:
    data = np.ones((5, 5, 5), dtype=np.int16)
    data[2, 2, 2] = 2
    settings.connected_components.enabled = True
    settings.connected_components.min_volume_mm3 = 3.0
    settings.fill_holes.enabled = True
    result = postprocess_labels(_labels(data), settings)
    np.testing.assert_array_equal(_pixels(result), np.ones_like(data))


def test_closing_uses_spacing_and_preserves_a_thin_branch_and_island(
    settings: PostprocessConfig,
) -> None:
    data = np.zeros((9, 9, 13), dtype=np.uint8)
    data[1:6, 2:7, 2:10] = 1
    data[1:6, 2, 5] = 0  # notch 0.5 mm wide along x
    data[3, 6, 4:8] = 0  # notch 3 mm wide along z
    data[2, 4, 10:12] = 1
    data[7, 7, 11] = 1
    data[2, 2, 5] = 2
    source = _labels(data)
    settings.smoothing.enabled = True
    settings.smoothing.radius_mm = 0.5
    result = postprocess_labels(source, settings)
    expected = data.copy()
    expected[[1, 3, 4, 5], 2, 5] = 1
    np.testing.assert_array_equal(_pixels(result), expected)
    np.testing.assert_array_equal(
        _pixels(postprocess_labels(result, settings)), expected
    )
    np.testing.assert_array_equal(_pixels(source), data)
    assert result.grid == source.grid
    assert result.names == source.names
    assert _pixels(result).dtype == np.uint8


def test_postprocessing_reaches_fixed_point_after_smoothing_seals_a_cavity(
    settings: PostprocessConfig,
) -> None:
    data = np.zeros((7, 9, 12), dtype=np.int16)
    data[1:6, 1:8, 1:9] = 1
    data[2:5, 2:7, 2:8] = 0
    data[3, 1, 4] = 0  # narrow opening that the closing seals
    data[3, 4, 11] = 1
    settings.connected_components.enabled = True
    settings.connected_components.min_volume_mm3 = 3.0
    settings.fill_holes.enabled = True
    settings.smoothing.enabled = True
    settings.smoothing.radius_mm = 0.5
    result = postprocess_labels(_labels(data), settings)
    expected = np.zeros_like(data)
    expected[1:6, 1:8, 1:9] = 1
    np.testing.assert_array_equal(_pixels(result), expected)
    np.testing.assert_array_equal(
        _pixels(postprocess_labels(result, settings)), expected
    )


def test_case_postprocessing_uses_yaml_and_preserves_source(tmp_path: Path) -> None:
    data = np.zeros((5, 5, 5), dtype=np.int16)
    data[1, 1, 1:3] = 1
    data[3, 3, 3] = 1
    source = _labels(data)
    case = CaseDirectory(root=tmp_path)

    def write_labels(directory: Path) -> None:
        sitk.WriteImage(source.image, str(directory / "auto_labels.nii.gz"))
        (directory / "labels.json").write_text(
            '{"schema_version": 1, "names": {"1": "first"}}', encoding="utf-8"
        )

    auto = case.run_stage(
        "01_segmentation", write_labels, version="1", inputs={}, parameters={}
    )
    before = {path.name: path.read_bytes() for path in auto.iterdir()}
    config_path = tmp_path / "pipeline.yaml"
    original_config = Path("configs/pipeline.yaml").read_text(encoding="utf-8")
    config_path.write_text(
        original_config.replace("enabled: false", "enabled: true", 1).replace(
            "min_volume_mm3: 0.0", "min_volume_mm3: 3.0"
        ),
        encoding="utf-8",
    )
    unchanged = postprocess_case(case)
    config = load_pipeline_config(config_path)
    effective = postprocess_case(case, config=config)
    assert effective != unchanged
    assert postprocess_case(case, config=config) == effective
    actual = LabelMap(sitk.ReadImage(str(effective / "labels.nii.gz")), source.names)
    assert actual.grid == source.grid
    expected = data.copy()
    expected[3, 3, 3] = 0
    np.testing.assert_array_equal(_pixels(actual), expected)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(sitk.ReadImage(str(unchanged / "labels.nii.gz"))), data
    )
    assert (effective / "labels.json").read_bytes() == before["labels.json"]
    assert {path.name: path.read_bytes() for path in auto.iterdir()} == before
