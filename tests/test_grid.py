from dataclasses import replace

import numpy as np
import pytest
import SimpleITK as sitk

from ct3d.core.models import Grid

COORDINATE_TOLERANCE = 1e-12


def test_world_transform_round_trip() -> None:
    from ct3d.core.coords import world_lps_ras

    affine = np.array(
        [
            [0.0, 0.0, 1.0, 3.0],
            [0.0, 1.0, 0.0, 4.0],
            [-1.0, 0.0, 0.0, 5.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    converted = world_lps_ras(affine)
    np.testing.assert_array_equal(converted @ [-2, -3, 7, 1], [-10, -7, 3, 1])
    np.testing.assert_array_equal(world_lps_ras(converted), affine)


@pytest.fixture
def image() -> sitk.Image:
    image = sitk.Image((9, 7, 5), sitk.sitkInt16)
    image.SetSpacing((0.5, 1.25, 2.5))
    image.SetOrigin((10.0, -20.0, 30.0))
    image.SetDirection((1.0, 0.0, 0.0, 0.0, 0.6, -0.8, 0.0, 0.8, 0.6))
    return image


def test_grid_from_image_and_known_point(image: sitk.Image) -> None:
    grid = Grid.from_image(image)

    assert grid.size == (5, 7, 9)
    assert grid.spacing == (2.5, 1.25, 0.5)
    assert grid.origin == (10.0, -20.0, 30.0)
    assert grid.index_to_physical((0, 0, 0)) == grid.origin
    expected = (13.0, -21.0, 37.0)
    expected_point = pytest.approx(expected, rel=0, abs=COORDINATE_TOLERANCE)
    assert image.TransformIndexToPhysicalPoint((6, 4, 2)) == expected_point
    assert grid.index_to_physical((2, 4, 6)) == expected_point
    assert grid.physical_to_index(expected) == pytest.approx(
        (2, 4, 6), rel=0, abs=COORDINATE_TOLERANCE
    )


@pytest.mark.parametrize("index", [(2.25, 3.5, 5.75), (-0.5, 8.0, 10.25)])
def test_grid_index_round_trip(
    image: sitk.Image, index: tuple[float, float, float]
) -> None:
    grid = Grid.from_image(image)

    point = grid.index_to_physical(index)
    expected = image.TransformContinuousIndexToPhysicalPoint(index[::-1])
    assert point == pytest.approx(expected, rel=0, abs=COORDINATE_TOLERANCE)
    assert grid.physical_to_index(point) == pytest.approx(
        index, rel=0, abs=COORDINATE_TOLERANCE
    )


def test_grid_physical_round_trip(image: sitk.Image) -> None:
    grid = Grid.from_image(image)
    point = (12.125, -17.25, 34.375)

    index = grid.physical_to_index(point)
    expected = image.TransformPhysicalPointToContinuousIndex(point)[::-1]
    assert index == pytest.approx(expected, rel=0, abs=COORDINATE_TOLERANCE)
    assert grid.index_to_physical(index) == pytest.approx(
        point, rel=0, abs=COORDINATE_TOLERANCE
    )


def test_grid_with_nonorthogonal_direction() -> None:
    direction = np.array([[1.0, 0.0, 0.6], [0.0, 1.0, 0.0], [0.0, 0.0, 0.8]])
    grid = Grid((3, 4, 5), (2.5, 1.25, 0.5), (10.0, -20.0, 30.0), direction)

    point = (15.0, -20.0, 34.0)
    assert grid.index_to_physical((2, 0, 4)) == pytest.approx(
        point, rel=0, abs=COORDINATE_TOLERANCE
    )
    assert grid.physical_to_index(point) == pytest.approx(
        (2, 0, 4), rel=0, abs=COORDINATE_TOLERANCE
    )


def test_grid_comparison_tolerates_only_small_geometry_differences(
    image: sitk.Image,
) -> None:
    grid = Grid.from_image(image)

    def matches(other: Grid) -> bool:
        return grid.is_close(other, position_atol_mm=1e-3, direction_atol=1e-5)

    assert matches(replace(grid, spacing=(2.500001, 1.25, 0.5)))
    assert not matches(replace(grid, size=(5, 7, 8)))
    assert not matches(replace(grid, spacing=(2.5, 0.5, 1.25)))
    assert not matches(replace(grid, origin=(10.0, -20.0, 30.01)))
    assert not matches(replace(grid, direction=np.eye(3)))


def test_grid_keeps_read_only_direction_snapshot() -> None:
    direction = np.eye(3)
    grid = Grid((3, 4, 5), (2.5, 1.25, 0.5), (10.0, -20.0, 30.0), direction)
    direction[0, 0] = -1

    assert np.array_equal(grid.direction, np.eye(3))
    assert not grid.direction.flags.writeable
    assert grid == Grid(grid.size, grid.spacing, grid.origin, np.eye(3))
    assert grid != Grid(grid.size, grid.spacing, grid.origin, direction)


def test_grid_rejects_singular_direction() -> None:
    with pytest.raises(ValueError, match="direction"):
        Grid((3, 4, 5), (2.5, 1.25, 0.5), (10.0, -20.0, 30.0), np.zeros((3, 3)))


def test_grid_rejects_zero_spacing() -> None:
    with pytest.raises(ValueError, match="spacing"):
        Grid((3, 4, 5), (2.5, 0.0, 0.5), (10.0, -20.0, 30.0), np.eye(3))
