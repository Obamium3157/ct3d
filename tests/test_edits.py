import json
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from ct3d.core.case import CaseDirectory
from ct3d.core.config import ComposeConfig, load_pipeline_config
from ct3d.core.models import LabelMap
from ct3d.pipeline import build_case_meshes, postprocess_case, restore_edits, save_edits
from ct3d.postprocess import compose


def _image(values: list[int], dtype: type = np.int16) -> sitk.Image:
    # NumPy indexes (z, y, x), SimpleITK geometry uses (x, y, z).
    image = sitk.GetImageFromArray(np.array([[values]], dtype=dtype))
    image.SetSpacing((0.7, 1.2, 2.5))
    image.SetOrigin((10.0, -20.0, 30.0))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    return image


def _values(image: sitk.Image) -> list[int]:
    return sitk.GetArrayFromImage(image).ravel().tolist()


def test_compose_uses_priority_and_preserves_input_geometry_and_pixels() -> None:
    auto = LabelMap(_image([1, 1, 1, 0], np.uint8), {1: "first"})
    edits = LabelMap(_image([-1, 0, 256, 256]), {256: "manual"})
    result = compose(auto, edits)
    assert _values(result.image) == [1, 0, 256, 256]
    assert _values(compose(result, edits).image) == [1, 0, 256, 256]
    assert result.grid == auto.grid
    assert result.names == {1: "first", 256: "manual"}
    assert result.image.GetPixelID() == sitk.sitkInt16
    automatic = compose(auto, edits, ComposeConfig(priority="auto"))
    assert _values(automatic.image) == [1, 1, 1, 256]
    assert _values(auto.image) == [1, 1, 1, 0]
    assert _values(edits.image) == [-1, 0, 256, 256]
    assert auto.names == {1: "first"}
    assert edits.names == {256: "manual"}


def test_compose_rejects_misaligned_grid_and_invalid_value() -> None:
    auto = LabelMap(_image([1, 1]), {1: "first"})
    edits = LabelMap(_image([-1, 0]), {})
    edits.image.SetOrigin((11.0, -20.0, 30.0))
    with pytest.raises(ValueError, match="same LPS grid"):
        compose(auto, edits)
    with pytest.raises(ValueError, match="below -1"):
        compose(auto, LabelMap(_image([-2, 0]), {}))


def _publish_auto(case: CaseDirectory, values: list[int]) -> Path:
    def write(directory: Path) -> None:
        sitk.WriteImage(_image(values), str(directory / "auto_labels.nii.gz"))
        (directory / "labels.json").write_text(
            '{"schema_version": 1, "names": {"1": "first"}}', encoding="utf-8"
        )

    return case.run_stage(
        "01_segmentation", write, version="1", inputs={}, parameters={}, force=True
    )


def test_edit_versions_roll_back_and_replay_on_new_auto(tmp_path: Path) -> None:
    case = CaseDirectory(root=tmp_path)
    first_auto = _publish_auto(case, [1, 1, 0, 0])
    first_auto_file = first_auto / "auto_labels.nii.gz"
    originals = {first_auto_file: first_auto_file.read_bytes()}
    baseline = postprocess_case(case)
    first = save_edits(case, LabelMap(_image([0, -1, 2, -1]), {2: "manual"}))
    first_edits_file = first / "edits.nrrd"
    originals[first_edits_file] = first_edits_file.read_bytes()
    first_effective = postprocess_case(case)
    second = save_edits(case, LabelMap(_image([-1, 0, -1, -1]), {}))
    second_effective = postprocess_case(case)
    assert _values(sitk.ReadImage(str(second_effective / "labels.nii.gz"))) == [
        1,
        0,
        0,
        0,
    ]
    assert len({baseline, first_effective, second_effective}) == 3

    case = CaseDirectory(case.path.name, root=tmp_path)
    restore_edits(case, first.name)
    assert postprocess_case(case) == first_effective
    with pytest.raises(ValueError, match="unknown"):
        restore_edits(case, "missing")

    second_auto = _publish_auto(case, [1, 0, 1, 1])
    for path in (second_auto / "auto_labels.nii.gz", second / "edits.nrrd"):
        originals[path] = path.read_bytes()
    effective = postprocess_case(case)
    assert _values(sitk.ReadImage(str(effective / "labels.nii.gz"))) == [0, 0, 2, 1]
    assert json.loads((effective / "labels.json").read_text(encoding="utf-8")) == {
        "schema_version": 1,
        "names": {"1": "first", "2": "manual"},
    }
    config = load_pipeline_config()
    config.postprocess.compose.priority = "auto"
    preferred_auto = postprocess_case(case, config=config)
    assert preferred_auto != effective
    assert _values(sitk.ReadImage(str(preferred_auto / "labels.nii.gz"))) == [
        1,
        0,
        1,
        1,
    ]
    assert {path: path.read_bytes() for path in originals} == originals

    _publish_auto(case, [1, 0, 1])
    with pytest.raises(ValueError, match="same LPS grid"):
        postprocess_case(case)
    assert case.read_manifest().stages["03_effective"].current == preferred_auto.name
    restore_edits(case, second.name)
    assert case.read_manifest().stages["02_edits"].current == second.name


def test_empty_edit_version_restores_automatic_labels(tmp_path: Path) -> None:
    case = CaseDirectory(root=tmp_path)
    _publish_auto(case, [1, 0])
    edited = save_edits(case, LabelMap(_image([0, 1]), {1: "first"}))
    with pytest.raises(ValueError, match="require names"):
        save_edits(case, LabelMap(_image([0, 1]), {}))
    assert case.read_manifest().stages["02_edits"].current == edited.name
    save_edits(case, LabelMap(_image([-1, -1]), {}))
    effective = postprocess_case(case)
    assert _values(sitk.ReadImage(str(effective / "labels.nii.gz"))) == [1, 0]


def test_meshes_follow_effective_labels_after_edit_and_restore(tmp_path: Path) -> None:
    case = CaseDirectory(root=tmp_path)
    _publish_auto(case, [1, 0])
    baseline = save_edits(case, LabelMap(_image([-1, -1]), {}))
    postprocess_case(case)
    original_meshes = build_case_meshes(case)
    assert {path.name for path in original_meshes.glob("*.vtp")} == {"label_1.vtp"}

    save_edits(case, LabelMap(_image([0, 2]), {2: "manual"}))
    postprocess_case(case)
    edited_meshes = build_case_meshes(case)
    assert edited_meshes != original_meshes
    assert {path.name for path in edited_meshes.glob("*.vtp")} == {"label_2.vtp"}

    restore_edits(case, baseline.name)
    postprocess_case(case)
    assert build_case_meshes(case) == original_meshes
