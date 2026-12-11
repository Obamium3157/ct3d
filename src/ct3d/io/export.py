"""Publish complete result exports and write label maps with physical geometry."""

import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from uuid import uuid4

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray

from ct3d.core.cancellation import check_cancelled
from ct3d.core.grid import Grid


def publish_export(
    directory: Path, writer: Callable[[Path], None], *, cancelled: Event
) -> Path:
    """Write into a private workspace and publish a new export directory.

    Writer and filesystem errors propagate. Cancellation before publication
    raises CancelledError and removes the workspace.
    """
    check_cancelled(cancelled)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pending-", dir=directory) as temporary:
        workspace = Path(temporary)
        writer(workspace)
        check_cancelled(cancelled)
        return workspace.rename(directory / f"export-{uuid4().hex}")


def write_label_export(
    directory: Path,
    pixels: NDArray[np.int16],
    grid: Grid,
    names: dict[int, str],
    *,
    cancelled: Event,
) -> None:
    """Write a (z, y, x) int16 NIfTI and label dictionary on an LPS mm grid.

    Raises ValueError if the array or geometry cannot be represented, and
    CancelledError if cancellation is requested between writes.
    """
    if pixels.shape != grid.size or pixels.dtype != np.int16:
        raise ValueError("Ожидается карта меток int16 на сетке выбранной КТ.")
    if not np.allclose(grid.direction.T @ grid.direction, np.eye(3), atol=1e-6):
        raise ValueError("NIfTI: оси сетки должны быть ортогональны.")
    present: set[int] = set()
    for plane in pixels:
        check_cancelled(cancelled)
        present.update(map(int, np.unique(plane)))

    # SimpleITK accepts the (z, y, x) array, but its spacing is (x, y, z).
    image = sitk.GetImageFromArray(pixels)
    # SimpleITK's generated geometry setters have no type annotations.
    image.SetSpacing(grid.spacing[::-1])  # type: ignore[no-untyped-call]
    image.SetOrigin(grid.origin)  # type: ignore[no-untyped-call]
    image.SetDirection(tuple(grid.direction.ravel()))  # type: ignore[no-untyped-call]
    sitk.WriteImage(image, str(directory / "labels.nii.gz"), True)
    check_cancelled(cancelled)
    (directory / "labels.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "names": {i: names[i] for i in sorted(present - {0})},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
