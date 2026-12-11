"""Round-trip case edits using a synthetic oblique, anisotropic grid."""

from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event

import numpy as np
import pytest
import SimpleITK as sitk

from ct3d.core.case import CaseDirectory
from ct3d.core.config import ComposeConfig, load_structures_config
from ct3d.core.grid import Grid
from ct3d.pipeline import edit_versions, load_case_edits, save_case_edits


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
