import numpy as np
import pytest
import SimpleITK as sitk

from ct3d.meshing import mask_to_mesh


@pytest.mark.parametrize("x_direction", [1.0, -1.0])
def test_single_voxel_surface_in_lps(x_direction: float) -> None:
    mask = np.zeros((6, 8, 10), dtype=np.uint8)
    mask[2, 4, 6] = 1
    image = sitk.GetImageFromArray(mask)
    image.SetSpacing((0.5, 1.25, 2.5))
    image.SetOrigin((10.0, -20.0, 30.0))
    image.SetDirection((x_direction, 0.0, 0.0, 0.0, 0.6, -0.8, 0.0, 0.8, 0.6))

    mesh = mask_to_mesh(image)

    # SimpleITK takes (x, y, z) continuous indices. Marching cubes meets each
    # of the six foreground-to-background edges at its midpoint.
    expected = [
        image.TransformContinuousIndexToPhysicalPoint(index)
        for index in [
            (5.5, 4, 2),
            (6.5, 4, 2),
            (6, 3.5, 2),
            (6, 4.5, 2),
            (6, 4, 1.5),
            (6, 4, 2.5),
        ]
    ]
    assert np.asarray(sorted(map(tuple, mesh.vertices_lps_mm))) == pytest.approx(
        np.asarray(sorted(expected))
    )
    assert mesh.faces.shape == (8, 3)
    assert mesh.faces.min() >= 0
    assert mesh.faces.max() < len(mesh.vertices_lps_mm)
    center = image.TransformIndexToPhysicalPoint((6, 4, 2))
    triangles = mesh.vertices_lps_mm[mesh.faces] - center
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    assert np.all(np.einsum("ij,ij->i", normals, triangles[:, 0]) > 0)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), mask)


def test_full_mask_has_closed_surface_at_volume_boundary() -> None:
    image = sitk.GetImageFromArray(np.ones((1, 3, 5), dtype=np.int16))

    mesh = mask_to_mesh(image)

    assert mesh.vertices_lps_mm.min(axis=0) == pytest.approx((-0.5, -0.5, -0.5))
    assert mesh.vertices_lps_mm.max(axis=0) == pytest.approx((4.5, 2.5, 0.5))
    edges = mesh.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, counts = np.unique(np.sort(edges, axis=1), return_counts=True, axis=0)
    assert np.all(counts == 2)


def test_surface_vertices_match_mask_transitions() -> None:
    mask = np.zeros((8, 8, 8), dtype=np.uint8)
    mask[:2, 1:4, 1:5] = 1
    mask[4:7, 5:7, 4:6] = 1

    mesh = mask_to_mesh(sitk.GetImageFromArray(mask))

    padded = np.pad(mask, 1)
    expected_zyx = []
    for axis in range(3):
        transitions = np.argwhere(np.diff(padded, axis=axis) != 0).astype(float)
        transitions -= 1
        transitions[:, axis] += 0.5
        expected_zyx.extend(transitions)
    expected_xyz = sorted(tuple(index[::-1]) for index in expected_zyx)
    assert sorted(map(tuple, mesh.vertices_lps_mm)) == expected_xyz


def test_background_only_mask_gives_empty_mesh() -> None:
    mesh = mask_to_mesh(sitk.Image((2, 3, 4), sitk.sitkUInt8))

    assert mesh.vertices_lps_mm.shape == (0, 3)
    assert mesh.faces.shape == (0, 3)


@pytest.mark.parametrize("value", [-1, 2])
def test_nonbinary_mask_is_rejected(value: int) -> None:
    mask = np.array([[[0, 1, value]]], dtype=np.int16)

    with pytest.raises(ValueError, match="0 and 1"):
        mask_to_mesh(sitk.GetImageFromArray(mask))
