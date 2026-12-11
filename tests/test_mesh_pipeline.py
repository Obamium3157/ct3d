from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import SimpleITK as sitk

from ct3d.core.case import CaseDirectory
from ct3d.core.config import load_pipeline_config
from ct3d.meshing import SurfaceMesh, mask_to_mesh
from ct3d.pipeline import build_case_meshes


def _read_vtp(path: Path) -> SurfaceMesh:
    piece = ElementTree.parse(path).find("./PolyData/Piece")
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
    smoothed = _read_vtp(smooth_run / "label_7_smoothed.vtp")
    center = image.TransformIndexToPhysicalPoint((6, 4, 2))
    np.testing.assert_allclose(raw.vertices_lps_mm, expected.vertices_lps_mm)
    # For a single voxel, the neighbors of each vertex average to the center.
    np.testing.assert_allclose(
        smoothed.vertices_lps_mm - center, 0.36 * (expected.vertices_lps_mm - center)
    )
    np.testing.assert_array_equal(smoothed.faces, expected.faces)
    np.testing.assert_array_equal(raw.faces, expected.faces)
    assert source.read_bytes() == source_bytes
