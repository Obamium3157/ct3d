"""File-based processing of case artifacts."""

import logging
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Literal

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from pydantic import JsonValue

from ct3d.core.cancellation import check_cancelled
from ct3d.core.case import CaseDirectory
from ct3d.core.config import (
    ComposeConfig,
    PipelineConfig,
    SegmentationProfile,
    StructuresConfig,
    load_pipeline_config,
)
from ct3d.core.grid import Grid
from ct3d.core.models import LabelMap, Volume, VolumeMetadata
from ct3d.core.preparation import Roi, prepare_volume
from ct3d.io.dicom_loader import DicomSeriesError, import_dicom_series
from ct3d.io.nifti_loader import NiftiReadError, load_nifti_labels, load_nifti_volume
from ct3d.postprocess.merge import UNCHANGED, compose
from ct3d.segmentation import SegmentationError, TotalSegmentator

_VOLUME_FILE = "volume.nii.gz"
_EDITS_FILE = "edits.nrrd"
_EDITS_VERSION = "1"


@dataclass(frozen=True)
class PipelineMessage:
    """A warning or error safe to display in the processing interface."""

    level: Literal["warning", "error"]
    text: str


def run_pipeline(
    source: Path,
    *,
    dicom: bool,
    root: Path,
    config: PipelineConfig,
    structures: StructuresConfig,
    profile: Literal["debug", "standard", "cpu"],
    cancelled: Event,
    progress: Callable[[str], None],
    message: Callable[[PipelineMessage], None] | None = None,
) -> Path:
    """Import CT, prepare the LPS grid in mm and publish automatic segmentation.

    The result is the published auto_labels.nii.gz in a new case under root.
    Stage and message callbacks run on the calling thread. Diagnostics are
    written to logs/pipeline.log in the case. Raises CancelledError on
    cancellation. Completed stages remain available if a later stage fails.
    Input, configuration, segmentation and filesystem errors propagate.
    """
    check_cancelled(cancelled)
    case = CaseDirectory(root=root)
    log_path = case.path / "logs" / "pipeline.log"
    stage = "00_input"
    logger = logging.Logger(__name__)

    def begin(name: str) -> None:
        nonlocal stage
        check_cancelled(cancelled)
        stage = name
        logger.info("%s started", stage)
        progress(stage)

    def warn(text: str) -> None:
        logger.warning("%s: %s", stage, text)
        if message is not None:
            message(PipelineMessage("warning", text))

    def write_input(workspace: Path) -> Grid:
        volume = load_nifti_volume(source)
        check_cancelled(cancelled)
        # Strip source metadata before publishing the CT voxels and grid.
        # SimpleITK's generated metadata methods have no annotations.
        for key in volume.image.GetMetaDataKeys():  # type: ignore[no-untyped-call]
            volume.image.EraseMetaData(key)  # type: ignore[no-untyped-call]
        sitk.WriteImage(volume.image, str(workspace / _VOLUME_FILE))
        return volume.grid

    with log_path.open("a", encoding="utf-8") as log:
        handler = logging.StreamHandler(log)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        try:
            begin("00_input")
            if dicom:
                import_dicom_series(
                    source, case=case, profile=profile, cancelled=cancelled
                )
            else:
                case.run_stage(
                    "00_input",
                    write_input,
                    version="1",
                    inputs={"volume": source},
                    parameters={"format": "nifti"},
                    profile=profile,
                    cancelled=cancelled,
                )
            begin("00_preparation")
            prepare_working_volume(
                case, config=config, profile=profile, cancelled=cancelled
            )

            begin("01_segmentation")
            segmenter = TotalSegmentator(
                case,
                config=config,
                ontology=structures,
                profile=profile,
                cancelled=cancelled,
                warning=warn,
            )
            names = [
                name
                for name, item in structures.structures.items()
                if segmenter.name in item.sources
            ]
            result = segmenter.segment_case(names) / "auto_labels.nii.gz"
        except CancelledError:
            logger.info("%s cancelled", stage)
            raise
        except Exception as error:
            # Library and filesystem exceptions can contain identifying input paths.
            detail = type(error).__name__
            if isinstance(error, (DicomSeriesError, NiftiReadError, SegmentationError)):
                detail = str(error)
            elif isinstance(error, OSError):
                detail = f"{detail} (errno={error.errno})"
            logger.error("%s: %s", stage, detail)
            if message is not None:
                message(PipelineMessage("error", f"{detail}\n{log_path}"))
            raise
        logger.info("Pipeline completed")
        return result


def prepare_working_volume(
    case: CaseDirectory,
    roi: Roi | None = None,
    *,
    config: PipelineConfig | None = None,
    profile: Literal["debug", "standard", "cpu"] | None = None,
    force: bool = False,
    cancelled: Event | None = None,
) -> Path:
    """Publish the current input CT on the selected working grid in LPS mm.

    ROI bounds are voxel indices (z, y, x) on the uncropped working grid.
    Returns the cached or newly published run directory. Raises ValueError
    for a missing import, invalid ROI or a working grid over the RAM budget.
    Raises CancelledError on cancellation. Image and filesystem errors propagate.
    """
    check_cancelled(cancelled)
    history = case.read_manifest().stages.get("00_input")
    if history is None:
        raise ValueError("import the source CT before preparing a working volume")
    source = case.path / "00_input" / history.current / _VOLUME_FILE
    if config is None:
        config = load_pipeline_config()
    if profile is None:
        profile = config.default_profile
    settings: SegmentationProfile = getattr(config.profiles, profile)
    spacing_mm = settings.spacing_mm

    parameters: dict[str, JsonValue] = {
        "source_run_id": history.current,
        "spacing_mm": spacing_mm,
        "roi_offset_zyx": list(roi.offset) if roi is not None else [0, 0, 0],
        "roi_size_zyx": list(roi.size) if roi is not None else None,
    }

    def write_volume(workspace: Path) -> None:
        volume = Volume(
            sitk.ReadImage(str(source)), VolumeMetadata(case_id=case.path.name)
        )
        working = prepare_volume(
            volume, spacing_mm=spacing_mm, roi=roi, cancelled=cancelled
        )
        check_cancelled(cancelled)
        sitk.WriteImage(working.image, str(workspace / _VOLUME_FILE))

    return case.run_stage(
        "00_preparation",
        write_volume,
        version="2",
        inputs={"volume": source},
        parameters=parameters,
        profile=profile,
        force=force,
        cancelled=cancelled,
    )


def segmentation_case_path(auto_path: Path) -> Path | None:
    """Find the existing case containing an automatic label map, if any."""
    path = auto_path.resolve()
    if path.name != "auto_labels.nii.gz":
        return None
    for folder in path.parents[:2]:
        if (
            folder.name == "01_segmentation"
            and (folder.parent / "manifest.json").is_file()
        ):
            return folder.parent
    return None


def _edit_case(auto_path: Path) -> CaseDirectory:
    directory = segmentation_case_path(auto_path)
    if directory is None:
        raise ValueError("Откройте auto_labels.nii.gz из 01_segmentation кейса CT3D.")
    return CaseDirectory(directory.name, root=directory.parent)


def edit_versions(auto_path: Path) -> tuple[Path, ...]:
    """Return the case's published NRRD edit versions in save order."""
    case = _edit_case(auto_path)
    history = case.read_manifest().stages.get("02_edits")
    if history is None:
        return ()
    return tuple(
        case.path / "02_edits" / run.run_id / _EDITS_FILE
        for run in history.runs
        if run.version == _EDITS_VERSION and _EDITS_FILE in run.outputs
    )


def save_case_edits(
    auto_path: Path,
    modified: NDArray[np.int16],
    grid: Grid,
    structures: StructuresConfig,
    *,
    cancelled: Event | None = None,
) -> Path:
    """Save a new NRRD edit layer for a CT grid in LPS mm, indexed (z, y, x).

    The input is the full edited map with project IDs and background 0.
    Raises ValueError for invalid inputs and CancelledError on cancellation.
    """
    case = _edit_case(auto_path)
    names = {structure.label_id for structure in structures.structures.values()}
    if modified.shape != grid.size or modified.dtype != np.int16:
        raise ValueError("Ожидается карта меток int16 на сетке выбранной КТ.")

    def write_edits(workspace: Path) -> Grid:
        auto = load_nifti_labels(auto_path, structures, reference_grid=grid)
        check_cancelled(cancelled)
        changes = np.empty_like(modified)
        # SimpleITK's NumPy view and the edited map both use (z, y, x).
        for source, target, delta in zip(
            sitk.GetArrayViewFromImage(auto.image), modified, changes, strict=True
        ):
            check_cancelled(cancelled)
            if set(np.unique(target)) - names - {0}:
                raise ValueError("Правки содержат неизвестные метки.")
            delta.fill(UNCHANGED)
            np.copyto(delta, target, where=source != target)
        image = sitk.GetImageFromArray(changes)
        # SimpleITK's generated CopyInformation binding has no type annotations.
        image.CopyInformation(auto.image)  # type: ignore[no-untyped-call]
        sitk.WriteImage(
            image, str(workspace / _EDITS_FILE), True, imageIO="NrrdImageIO"
        )
        return auto.grid

    return (
        case.run_stage(
            "02_edits",
            write_edits,
            version=_EDITS_VERSION,
            inputs={"auto_labels": auto_path},
            parameters={},
            force=True,
            cancelled=cancelled,
        )
        / _EDITS_FILE
    )


def load_case_edits(
    auto_path: Path,
    grid: Grid,
    structures: StructuresConfig,
    config: ComposeConfig,
    version: Path,
) -> LabelMap:
    """Apply a published NRRD version to automatic labels on the CT grid in LPS mm.

    Raises ValueError for invalid data or a version outside this case.
    """
    if version not in edit_versions(auto_path):
        raise ValueError("Выберите опубликованную версию правок этого кейса.")
    try:
        image = sitk.ReadImage(str(version), imageIO="NrrdImageIO")
        names = {style.label_id: name for name, style in structures.structures.items()}
        edits = LabelMap(image, names)
        if sitk.GetArrayViewFromImage(image).dtype != np.int16:
            raise ValueError("Ожидается NRRD правок с метками int16.")
    except RuntimeError:
        raise ValueError("Не удалось прочитать NRRD правок.") from None
    auto = load_nifti_labels(auto_path, structures, reference_grid=grid)
    return compose(auto, edits, config)
