from pathlib import Path
from unittest.mock import Mock
from xml.etree import ElementTree

import numpy as np
import pytest
import SimpleITK as sitk

from ct3d import pipeline
from ct3d.core.case import CaseDirectory
from ct3d.core.config import load_pipeline_config
from ct3d.meshing import MeshDecimationError, SurfaceMesh, mask_to_mesh
from ct3d.pipeline import build_case_meshes


def _read_vtp(path: Path) -> SurfaceMesh:
    polydata = ElementTree.parse(path).find("./PolyData")
    assert polydata is not None
    space = polydata.find("./FieldData/Array[@Name='SPACE']")
    assert space is not None and space.text is not None
    assert space.attrib["type"] == "String"
    assert space.attrib["NumberOfTuples"] == "1"
    assert bytes(map(int, space.text.split())) == b"LPS\0"
    piece = polydata.find("Piece")
    assert piece is not None
    points = piece.findtext("./Points/DataArray")
    connectivity = piece.findtext("./Polys/DataArray[@Name='connectivity']")
    offsets = piece.findtext("./Polys/DataArray[@Name='offsets']")
    assert points is not None and connectivity is not None and offsets is not None
    vertices = np.fromstring(points, sep=" ").reshape(-1, 3)
    faces = np.fromstring(connectivity, dtype=np.int32, sep=" ").reshape(-1, 3)
    assert len(vertices) == int(piece.attrib["NumberOfPoints"])
    assert len(faces) == int(piece.attrib["NumberOfPolys"])
    np.testing.assert_array_equal(
        np.fromstring(offsets, dtype=np.int64, sep=" "),
        np.arange(1, len(faces) + 1) * 3,
    )
    return SurfaceMesh(vertices, faces)


def test_mesh_smoothing_publishes_separate_vtp_and_preserves_mask(
    tmp_path: Path,
) -> None:
    case = CaseDirectory(root=tmp_path)
    pixels = np.zeros((6, 8, 10), dtype=np.int16)
    pixels[2, 4, 6] = 7
    pixels[3:5, 1:4, 1:4] = 12
    image = sitk.GetImageFromArray(pixels)
    image.SetSpacing((0.5, 1.25, 2.5))
    image.SetOrigin((10.0, -20.0, 30.0))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))

    def write_labels(workspace: Path) -> None:
        sitk.WriteImage(image, str(workspace / "labels.nii.gz"))

    labels_run = case.run_stage(
        "03_effective", write_labels, version="1", inputs={}, parameters={}
    )
    source = labels_run / "labels.nii.gz"
    source_bytes = source.read_bytes()
    mask = sitk.GetImageFromArray((pixels == 7).astype(np.uint8))
    mask.CopyInformation(image)
    expected = mask_to_mesh(mask)

    raw_run = build_case_meshes(case)
    assert {path.name for path in raw_run.iterdir()} == {"label_7.vtp", "label_12.vtp"}

    yaml = (Path(__file__).resolve().parents[1] / "configs/pipeline.yaml").read_text(
        encoding="utf-8"
    )
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        yaml.replace(
            "mesh_smoothing:\n  enabled: false", "mesh_smoothing:\n  enabled: true"
        )
        .replace("iterations: 5", "iterations: 2")
        .replace("relaxation: 0.3", "relaxation: 0.4"),
        encoding="utf-8",
    )
    config = load_pipeline_config(path)
    smooth_run = build_case_meshes(case, config=config)
    assert smooth_run.parent == case.path / "04_meshes"
    assert smooth_run != raw_run
    assert build_case_meshes(case, config=config) == smooth_run
    assert (smooth_run / "label_12_smoothed.vtp").is_file()
    assert (smooth_run / "label_7.vtp").read_bytes() == (
        raw_run / "label_7.vtp"
    ).read_bytes()

    raw = _read_vtp(smooth_run / "label_7.vtp")
    other = _read_vtp(raw_run / "label_12.vtp")
    smoothed = _read_vtp(smooth_run / "label_7_smoothed.vtp")
    center = image.TransformIndexToPhysicalPoint((6, 4, 2))
    np.testing.assert_allclose(raw.vertices_lps_mm, expected.vertices_lps_mm)
    np.testing.assert_array_equal(
        raw.vertices_lps_mm.min(axis=0), [4.375, -17.25, 33.75]
    )
    np.testing.assert_array_equal(
        raw.vertices_lps_mm.max(axis=0), [5.625, -16.75, 36.25]
    )
    np.testing.assert_array_equal(
        other.vertices_lps_mm.min(axis=0), [5.625, -19.75, 36.25]
    )
    np.testing.assert_array_equal(
        other.vertices_lps_mm.max(axis=0), [9.375, -18.25, 41.25]
    )
    # For a single voxel, the neighbors of each vertex average to the center.
    np.testing.assert_allclose(
        smoothed.vertices_lps_mm - center, 0.36 * (expected.vertices_lps_mm - center)
    )
    np.testing.assert_array_equal(smoothed.faces, expected.faces)
    np.testing.assert_array_equal(raw.faces, expected.faces)
    assert source.read_bytes() == source_bytes

    smooth_yaml = path.read_text(encoding="utf-8")
    limited_yaml = smooth_yaml.replace("max_triangles: null", "max_triangles: 30")
    path.write_text(limited_yaml, encoding="utf-8")
    capped_config = load_pipeline_config(path)
    capped_run = build_case_meshes(case, config=capped_config)
    assert capped_run != smooth_run
    assert build_case_meshes(case, config=capped_config) == capped_run
    assert len(_read_vtp(smooth_run / "label_12.vtp").faces) > 30
    capped = _read_vtp(capped_run / "label_12.vtp")
    assert len(capped.faces) == 30
    np.testing.assert_array_equal(
        _read_vtp(capped_run / "label_12_smoothed.vtp").faces, capped.faces
    )
    assert (capped_run / "label_7.vtp").read_bytes() == (
        raw_run / "label_7.vtp"
    ).read_bytes()

    path.write_text(
        limited_yaml.replace("max_surface_error_mm: 1.0", "max_surface_error_mm: 0.0"),
        encoding="utf-8",
    )
    with pytest.raises(MeshDecimationError, match=r"label 12: .*target 30.*0 mm"):
        build_case_meshes(case, config=load_pipeline_config(path))
    stage = case.read_manifest().stages["04_meshes"]
    assert stage.current == capped_run.name
    assert {directory.name for directory in capped_run.parent.iterdir()} == {
        raw_run.name,
        smooth_run.name,
        capped_run.name,
    }

    original_smoothed = smooth_run / "label_7_smoothed.vtp"
    original_bytes = original_smoothed.read_bytes()
    for update in ({"iterations": 3}, {"relaxation": 0.3}):
        adjusted = config.model_copy(
            update={"mesh_smoothing": config.mesh_smoothing.model_copy(update=update)}
        )
        adjusted_run = build_case_meshes(case, config=adjusted)
        assert adjusted_run != smooth_run
        assert (adjusted_run / original_smoothed.name).read_bytes() != original_bytes
    assert build_case_meshes(case, config=config) == smooth_run
    assert original_smoothed.read_bytes() == original_bytes


def test_mesh_cache_reuses_published_vtp_and_rebuilds_on_stage_version_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = CaseDirectory("mesh-cache", root=tmp_path)
    pixels = np.zeros((3, 3, 3), dtype=np.int16)
    pixels[1, 1, 1] = 7
    image = sitk.GetImageFromArray(pixels)

    def write_labels(workspace: Path) -> None:
        sitk.WriteImage(image, str(workspace / "labels.nii.gz"))

    case.run_stage("03_effective", write_labels, version="1", inputs={}, parameters={})
    config = load_pipeline_config()
    build_surface = Mock(wraps=mask_to_mesh)
    monkeypatch.setattr(pipeline, "mask_to_mesh", build_surface)

    first = build_case_meshes(case, config=config)
    build_surface.assert_called_once()
    original = first / "label_7.vtp"
    original_bytes = original.read_bytes()
    original_mtime = original.stat().st_mtime_ns
    build_surface.reset_mock()

    reopened = CaseDirectory(case.path.name, root=tmp_path)
    assert build_case_meshes(reopened, config=config) == first
    build_surface.assert_not_called()

    next_version = f"{pipeline._MESH_STAGE_VERSION}-test"
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "_MESH_STAGE_VERSION", next_version)
        rebuilt = build_case_meshes(reopened, config=config)
        assert rebuilt != first
        build_surface.assert_called_once()
        history = reopened.read_manifest().stages["04_meshes"]
        assert history.current == rebuilt.name
        assert history.runs[-1].version == next_version
        assert (rebuilt / original.name).read_bytes() == original_bytes

    build_surface.reset_mock()
    assert build_case_meshes(reopened, config=config) == first
    build_surface.assert_not_called()
    history = reopened.read_manifest().stages["04_meshes"]
    assert history.current == first.name
    assert [run.run_id for run in history.runs] == [first.name, rebuilt.name]
    assert original.read_bytes() == original_bytes
    assert original.stat().st_mtime_ns == original_mtime
