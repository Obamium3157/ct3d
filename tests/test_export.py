from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from ct3d.core.grid import Grid
from ct3d.io.export import publish_export, write_label_export


def test_cancelled_export_leaves_previously_published_results(tmp_path: Path) -> None:
    cancelled = Event()

    def write(workspace: Path) -> None:
        (workspace / "result").write_bytes(b"finished")

    previous = publish_export(tmp_path, write, cancelled=cancelled)

    def stop_after_write(workspace: Path) -> None:
        write(workspace)
        cancelled.set()

    with pytest.raises(CancelledError):
        publish_export(tmp_path, stop_after_write, cancelled=cancelled)

    assert list(tmp_path.iterdir()) == [previous]
    assert (previous / "result").read_bytes() == b"finished"


def test_label_export_rejects_shear_before_writing(tmp_path: Path) -> None:
    grid = Grid(
        (2, 3, 4),
        (2.5, 0.8, 0.6),
        (5.0, 10.0, -20.0),
        np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    )
    with pytest.raises(ValueError, match="ортогональны"):
        write_label_export(
            tmp_path, np.zeros(grid.size, dtype=np.int16), grid, {}, cancelled=Event()
        )
    assert not list(tmp_path.iterdir())
