"""Atomic import of manually assigned CT phases into one case."""

from collections.abc import Mapping
from pathlib import Path
from threading import Event

from ct3d.core.cache import hash_inputs
from ct3d.core.cancellation import check_cancelled
from ct3d.core.case import CaseDirectory
from ct3d.core.grid import Grid
from ct3d.io.dicom_loader import (
    DicomSeriesError,
    _list_files,
    _load_dicom_files,
    _read_headers,
    _sort_slices,
    _Study,
    _write_nifti,
)

PHASES = ("noncontrast", "arterial", "venous", "delayed")


def import_study(
    case: CaseDirectory,
    phases: Mapping[str, Path],
    *,
    reference: str | None = None,
    cancelled: Event | None = None,
) -> Path:
    """Publish native LPS CTs in mm, retaining volume.nii.gz for the reference.

    Each directory supplies one series. Raises DicomSeriesError on ambiguous
    assignments, mixed studies, repeated instances or invalid series. Reuse
    the same case for cache hits. Existing single-series cases are protected.
    """
    check_cancelled(cancelled)
    if not phases or set(phases).difference(PHASES):
        raise DicomSeriesError("Select at least one known phase")
    if reference is None:
        reference = "venous" if "venous" in phases else next(iter(phases))
    if reference not in phases:
        raise DicomSeriesError("Reference phase is missing")
    history = case.read_manifest().stages.get("00_input")
    if history and any(run.version != "study-1" for run in history.runs):
        raise DicomSeriesError("Use a new case for multiphase import")

    study = _Study()
    files: dict[str, list[Path]] = {}
    for phase in sorted(phases):
        source = phases[phase].resolve()
        if source.name.lower().startswith("case_") or case.path.is_relative_to(source):
            raise DicomSeriesError("Keep case directories separate from CT series")
        slices = _read_headers(_list_files(source), cancelled, study)
        _sort_slices(slices)
        files[phase] = [item.path for item in slices]

    def write(workspace: Path) -> Grid:
        # A previous case may only be extended through a shared source slice.
        # Do not persist a patient or study identifier to enforce continuity.
        if history:
            previous = next(r for r in history.runs if r.run_id == history.current)
            known = set(previous.input_hashes.values())
            if not any(
                hash_inputs({"first": paths[0]}, cancelled=cancelled)["first"] in known
                for paths in files.values()
            ):
                raise DicomSeriesError("No common source slice. Create a new case.")
        grids: dict[str, Grid] = {}
        checked = _Study()
        for phase, paths in files.items():
            _read_headers(paths, cancelled, checked)
            name = "volume" if phase == reference else phase
            grids[phase] = _write_nifti(
                _load_dicom_files(paths, cancelled), workspace / f"{name}.nii.gz"
            )
        return grids[reference]

    return case.run_stage(
        "00_input",
        write,
        version="study-1",
        inputs={
            f"{phase}_{i}": path
            for phase, paths in files.items()
            for i, path in enumerate(paths)
        },
        parameters={"reference": reference, "phases": [p for p in sorted(files)]},
        cancelled=cancelled,
        required_current={"00_input": history.current if history else None},
    )
