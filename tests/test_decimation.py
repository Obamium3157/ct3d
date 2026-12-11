import numpy as np
import pytest
import SimpleITK as sitk
from scipy.spatial import cKDTree

from ct3d.core.config import MeshDecimationConfig
from ct3d.meshing import MeshDecimationError, SurfaceMesh, decimate_mesh, mask_to_mesh


def _volume_mm3(mesh: SurfaceMesh) -> float:
    triangles = mesh.vertices_lps_mm[mesh.faces] - mesh.vertices_lps_mm.mean(axis=0)
    return float(
        np.sum(triangles[:, 0] * np.cross(triangles[:, 1], triangles[:, 2])) / 6
    )


def _sampled_surface_error_mm(source: SurfaceMesh, target: SurfaceMesh) -> float:
    triangles = source.vertices_lps_mm[source.faces]
    samples = np.vstack((source.vertices_lps_mm, triangles.mean(axis=1)))
    # Subdivide each target triangle in barycentric coordinates. Nearest
    # sampled points upper-bound the true distance from each source sample.
    divisions = 5
    weights = (
        np.array(
            [
                (i, j, divisions - i - j)
                for i in range(divisions + 1)
                for j in range(divisions + 1 - i)
            ]
        )
        / divisions
    )
    target_samples = (weights @ target.vertices_lps_mm[target.faces]).reshape(-1, 3)
    return float(cKDTree(target_samples).query(samples)[0].max())


@pytest.mark.parametrize("shape", ["ellipsoid", "box"])
def test_decimates_closed_phantom_with_limited_distortion(shape: str) -> None:
    z, y, x = np.ogrid[-8:9, -12:13, -16:17]
    if shape == "ellipsoid":
        pixels = (z / 6) ** 2 + (y / 9) ** 2 + (x / 13) ** 2 <= 1
    else:
        pixels = (abs(z) <= 6) & (abs(y) <= 9) & (abs(x) <= 13)
    mask = sitk.GetImageFromArray(pixels.astype(np.uint8))
    mask.SetSpacing((0.55, 0.8, 1.4))
    mask.SetOrigin((100.0, -50.0, 25.0))
    mask.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    mesh = mask_to_mesh(mask)
    limit = len(mesh.faces) // 2 + 1
    tolerance_mm = 1.0
    reduced = decimate_mesh(
        mesh,
        MeshDecimationConfig(max_triangles=limit, max_surface_error_mm=tolerance_mm),
    )
    assert limit - 1 <= len(reduced.faces) <= limit < len(mesh.faces)
    assert _sampled_surface_error_mm(mesh, reduced) <= tolerance_mm
    assert _sampled_surface_error_mm(reduced, mesh) <= tolerance_mm
    assert _volume_mm3(reduced) == pytest.approx(_volume_mm3(mesh), rel=0.03)
    edges = np.sort(reduced.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2)


def test_quality_limit_and_already_small_mesh() -> None:
    mesh = mask_to_mesh(sitk.GetImageFromArray(np.ones((1, 1, 1), dtype=np.uint8)))
    assert decimate_mesh(mesh, MeshDecimationConfig()) is mesh
    assert decimate_mesh(mesh, MeshDecimationConfig(max_triangles=8)) is mesh
    with pytest.raises(MeshDecimationError, match=r"target 4.*0\.001 mm"):
        decimate_mesh(
            mesh,
            MeshDecimationConfig(max_triangles=4, max_surface_error_mm=0.001),
        )


def test_does_not_remove_disconnected_components_to_meet_limit() -> None:
    pixels = np.array([[[1, 0, 0, 1]]], dtype=np.uint8)
    mesh = mask_to_mesh(sitk.GetImageFromArray(pixels))
    settings = MeshDecimationConfig(max_triangles=8)
    assert len(decimate_mesh(mesh, settings).faces) == 8
    with pytest.raises(MeshDecimationError, match="target 7"):
        decimate_mesh(mesh, MeshDecimationConfig(max_triangles=7))
