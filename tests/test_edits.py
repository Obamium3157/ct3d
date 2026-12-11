"""Round-trip case edits using a synthetic oblique, anisotropic grid."""

import json
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event

import numpy as np
import pytest
import SimpleITK as sitk

from ct3d.core.case import CaseDirectory
from ct3d.core.config import ComposeConfig, load_pipeline_config, load_structures_config
from ct3d.core.grid import Grid
from ct3d.core.models import LabelMap
from ct3d.pipeline import (
    build_case_meshes,
    edit_versions,
    load_case_edits,
    postprocess_case,
    restore_edits,
    save_case_edits,
    save_edits,
)
from ct3d.postprocess import compose


def test_versioned_nrrd_edits(tmp_path: Path) -> None:
    case = CaseDirectory(root=tmp_path)
    source = case.path / "01_segmentation" / "auto_labels.nii.gz"
    pixels = np.array([[[1, 0, 20, 1], [0, 0, 0, 0]]] * 2, dtype=np.int16)
    image = sitk.GetImageFromArray(pixels)
    image.SetSpacing((0.6, 0.8, 2.5))
    image.SetOrigin((13.0, 20.0, -40.0))
    image.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    sitk.WriteImage(image, str(source))
    auto_bytes = source.read_bytes()
    grid = Grid.from_image(image)
    structures = load_structures_config()
    manual = ComposeConfig(priority="edits")

    updated = pixels.copy()
    updated[0, 0] = (0, 1, 1, 1)
    first = save_case_edits(source, updated, grid, structures)
    empty = np.zeros_like(pixels)
    second = save_case_edits(source, empty, grid, structures)
    assert edit_versions(source) == (first, second)
    assert first.match("02_edits/*/edits.nrrd")
    assert first.read_bytes().startswith(b"NRRD")
    delta = sitk.ReadImage(str(first))
    assert Grid.from_image(delta) == grid
    np.testing.assert_array_equal(sitk.GetArrayFromImage(delta)[0, 0], [0, 1, 1, -1])

    restored = load_case_edits(source, grid, structures, manual, first)
    assert restored.grid == grid
    assert set(restored.names) == {1, 20}
    np.testing.assert_array_equal(sitk.GetArrayFromImage(restored.image), updated)
    erased = load_case_edits(source, grid, structures, manual, second)
    assert erased.names == {}
    np.testing.assert_array_equal(sitk.GetArrayFromImage(erased.image), empty)

    new_run = source.parent / "new"
    new_run.mkdir()
    new_auto = new_run / source.name
    replacement = pixels.copy()
    replacement[0, 0, 3] = 20
    new_image = sitk.GetImageFromArray(replacement)
    new_image.CopyInformation(image)
    sitk.WriteImage(new_image, str(new_auto))
    reapplied = load_case_edits(new_auto, grid, structures, manual, first)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(reapplied.image)[0, 0], [0, 1, 1, 20]
    )
    automatic = ComposeConfig(priority="auto")
    prioritized = load_case_edits(new_auto, grid, structures, automatic, first)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(prioritized.image)[0, 0], [0, 1, 20, 20]
    )
    assert source.read_bytes() == auto_bytes

    shifted = Grid(grid.size, grid.spacing, (13.1, 20, -40), grid.direction)
    with pytest.raises(ValueError, match="Сетка правок отличается"):
        load_case_edits(source, shifted, structures, manual, first)
    with pytest.raises(ValueError, match="опубликованную версию"):
        load_case_edits(source, grid, structures, manual, tmp_path / "other.nrrd")
    changed = updated.copy()
    changed[0, 0, 0] = 32767
    with pytest.raises(ValueError, match="неизвестные метки"):
        save_case_edits(source, changed, grid, structures)
    cancelled = Event()
    cancelled.set()
    with pytest.raises(CancelledError):
        save_case_edits(source, updated, grid, structures, cancelled=cancelled)
    assert edit_versions(source) == (first, second)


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
    assert _values(automatic.image) == [1, 0, 1, 256]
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


def _publish_auto(
    case: CaseDirectory, values: list[int], *, name: str = "first"
) -> Path:
    def write(directory: Path) -> None:
        sitk.WriteImage(_image(values), str(directory / "auto_labels.nii.gz"))
        (directory / "labels.json").write_text(
            json.dumps({"schema_version": 1, "names": {"1": name}}), encoding="utf-8"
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
        0,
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


def test_postprocess_reads_current_and_legacy_slicer_edits(tmp_path: Path) -> None:
    case = CaseDirectory(root=tmp_path)
    structures = load_structures_config()
    names = {style.label_id: name for name, style in structures.structures.items()}
    source = _publish_auto(case, [1, 0], name=names[1])
    auto = source / "auto_labels.nii.gz"
    grid = Grid.from_image(sitk.ReadImage(str(auto)))

    def write_legacy(directory: Path) -> None:
        sitk.WriteImage(_image([0, 20]), str(directory / "edits.nrrd"))

    legacy = case.run_stage(
        "02_edits",
        write_legacy,
        version="1",
        inputs={"auto_labels": auto},
        parameters={},
        force=True,
    )
    current = save_case_edits(
        auto, np.array([[[1, 20]]], dtype=np.int16), grid, structures
    )
    assert (current.parent / "labels.json").is_file()
    effective = postprocess_case(case)
    assert _values(sitk.ReadImage(str(effective / "labels.nii.gz"))) == [1, 20]
    assert json.loads((effective / "labels.json").read_text(encoding="utf-8"))[
        "names"
    ] == {"1": names[1], "20": names[20]}
    meshes = build_case_meshes(case)
    assert {path.name for path in meshes.glob("*.vtp")} == {
        "label_1.vtp",
        "label_20.vtp",
    }

    restore_edits(case, legacy.name)
    assert edit_versions(auto) == (legacy / "edits.nrrd", current)
    effective = postprocess_case(case)
    assert _values(sitk.ReadImage(str(effective / "labels.nii.gz"))) == [0, 20]
    assert json.loads((effective / "labels.json").read_text(encoding="utf-8"))[
        "names"
    ] == {"1": names[1], "20": names[20]}
    meshes = build_case_meshes(case)
    assert {path.name for path in meshes.glob("*.vtp")} == {"label_20.vtp"}


@pytest.mark.parametrize("priority", ["auto", "edits"])
def test_slicer_and_postprocess_keep_fine_grid_edits(tmp_path: Path, priority) -> None:
    case = CaseDirectory(root=tmp_path)
    structures = load_structures_config()
    source = _publish_auto(case, [1, 1, 1, 0], name="aorta") / "auto_labels.nii.gz"
    original = Grid.from_image(sitk.ReadImage(str(source)))
    grid = Grid(
        (1, 1, 7), (*original.spacing[:2], 0.35), original.origin, original.direction
    )
    modified = np.array([[[1, 0, 1, 1, 1, 20, 0]]], dtype=np.int16)
    version = save_case_edits(source, modified, grid, structures)
    config = load_pipeline_config()
    config.postprocess.compose.priority = priority

    slicer_labels = load_case_edits(
        source, grid, structures, config.postprocess.compose, version
    )
    effective = postprocess_case(case, config=config)
    published = sitk.ReadImage(str(effective / "labels.nii.gz"))
    assert Grid.from_image(published).is_close(
        grid, position_atol_mm=1e-6, direction_atol=1e-8
    )
    assert _values(published) == _values(slicer_labels.image)
    assert _values(published)[1] == 0
    assert _values(published)[5] == 20


def test_meshes_follow_effective_labels_after_edit_and_restore(tmp_path: Path) -> None:
    case = CaseDirectory(root=tmp_path)
    _publish_auto(case, [1, 0])
    baseline = save_edits(case, LabelMap(_image([-1, -1]), {}))
    postprocess_case(case)
    original_meshes = build_case_meshes(case)
    assert {path.name for path in original_meshes.glob("*.vtp")} == {"label_1.vtp"}

    save_edits(case, LabelMap(_image([0, 2]), {2: "manual"}))
    with pytest.raises(ValueError, match="stale effective labels"):
        build_case_meshes(case)
    postprocess_case(case)
    edited_meshes = build_case_meshes(case)
    assert edited_meshes != original_meshes
    assert {path.name for path in edited_meshes.glob("*.vtp")} == {"label_2.vtp"}

    restore_edits(case, baseline.name)
    with pytest.raises(ValueError, match="stale effective labels"):
        build_case_meshes(case)
    postprocess_case(case)
    assert build_case_meshes(case) == original_meshes

    _publish_auto(case, [0, 1])
    with pytest.raises(ValueError, match="stale effective labels"):
        build_case_meshes(case)
    postprocess_case(case)
    assert build_case_meshes(case) != original_meshes
