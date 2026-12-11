"""File-based processing of case artifacts."""

import logging
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from threading import Event
from typing import Annotated, Literal

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from ct3d.core.cancellation import check_cancelled
from ct3d.core.case import CaseDirectory
from ct3d.core.config import (
    ComposeConfig,
    PipelineConfig,
    SegmentationProfile,
    StructuresConfig,
    load_pipeline_config,
    load_structures_config,
)
from ct3d.core.grid import Grid
from ct3d.core.manifest import Stage, StageHistory
from ct3d.core.models import LabelMap, Volume, VolumeMetadata
from ct3d.core.preparation import Roi, prepare_volume, resample_labels
from ct3d.io.dicom_loader import DicomSeriesError, import_dicom_series
from ct3d.io.nifti_loader import NiftiReadError, load_nifti_labels, load_nifti_volume
from ct3d.meshing import MeshDecimationError, decimate_mesh, mask_to_mesh, smooth_mesh
from ct3d.meshing.vtp import write_vtp
from ct3d.postprocess import compose, postprocess_labels
from ct3d.postprocess.compose import UNCHANGED
from ct3d.segmentation import (
    CaseSegmenterFactory,
    SegmentationError,
    default_case_segmenter,
)

_VOLUME_FILE = "volume.nii.gz"
_LABELS_FILE = "labels.nii.gz"
_EDITS_FILE = "edits.nrrd"
_NAMES_FILE = "labels.json"
_EDITS_VERSION = "1"
_MESH_STAGE_VERSION = "4"


def _selected_run(stages: dict[Stage, StageHistory], stage: Stage) -> str | None:
    history = stages.get(stage)
    return history.current if history is not None else None


class _LabelNames(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Annotated[int, Field(ge=1, le=1)]
    names: dict[Annotated[int, Field(ge=1, le=32767)], str]

    @classmethod
    def read(cls, path: Path) -> "_LabelNames":
        try:
            return cls.model_validate_json(path.read_bytes())
        except ValidationError:
            raise ValueError(f"{path.name} has an invalid label dictionary") from None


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
    roi: Roi | None = None,
    segmenter_factory: CaseSegmenterFactory = default_case_segmenter,
) -> Path:
    """Import CT, prepare the LPS grid in mm and publish automatic segmentation.

    The result is the published auto_labels.nii.gz in a new case under root.
    Stage and message callbacks run on the calling thread. Diagnostics are
    written to logs/pipeline.log in the case. Raises CancelledError on
    cancellation. Completed stages remain available if a later stage fails.
    Input, configuration, segmentation and filesystem errors propagate.
    ROI indices are (z, y, x) on the uncropped working grid. An omitted ROI
    uses the whole input with a diagnostic about unverified anatomical coverage.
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
            if roi is None:
                warn("Анатомический охват КТ не проверен. ROI не задана.")
            prepare_working_volume(
                case, roi, config=config, profile=profile, cancelled=cancelled
            )

            begin("01_segmentation")
            segmenter = segmenter_factory(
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
        required_current={"00_input": history.current},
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
    names = {
        structure.label_id: name for name, structure in structures.structures.items()
    }
    if modified.shape != grid.size or modified.dtype != np.int16:
        raise ValueError("Ожидается карта меток int16 на сетке выбранной КТ.")

    def write_edits(workspace: Path) -> Grid:
        auto = load_nifti_labels(auto_path, structures, reference_grid=grid)
        check_cancelled(cancelled)
        changes = np.empty_like(modified)
        assigned: set[int] = set()
        for source, target, delta in zip(
            sitk.GetArrayViewFromImage(auto.image), modified, changes, strict=True
        ):
            check_cancelled(cancelled)
            if set(np.unique(target)) - names.keys() - {0}:
                raise ValueError("Правки содержат неизвестные метки.")
            delta.fill(UNCHANGED)
            np.copyto(delta, target, where=source != target)
            assigned.update(int(value) for value in np.unique(delta) if value > 0)
        image = sitk.GetImageFromArray(changes)
        # SimpleITK's generated CopyInformation binding has no type annotations.
        image.CopyInformation(auto.image)  # type: ignore[no-untyped-call]
        sitk.WriteImage(
            image, str(workspace / _EDITS_FILE), True, imageIO="NrrdImageIO"
        )
        dictionary = _LabelNames(
            schema_version=1, names={label: names[label] for label in sorted(assigned)}
        )
        (workspace / _NAMES_FILE).write_text(
            dictionary.model_dump_json(), encoding="utf-8"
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
    if not edits.grid.is_close(grid, position_atol_mm=1e-6, direction_atol=1e-8):
        raise ValueError(
            "Сетка правок отличается от сетки КТ, на которой их сохранили."
        )
    if _present_labels(edits.image) - names.keys() - {UNCHANGED}:
        raise ValueError("NRRD правок содержит неизвестные метки.")
    auto = load_nifti_labels(auto_path, structures, reference_grid=edits.grid)
    result = compose(auto, edits, config)
    result.names = {
        label: names[label] for label in sorted(_present_labels(result.image))
    }
    return result


def _present_labels(image: sitk.Image) -> set[int]:
    return {
        int(value)
        for plane in sitk.GetArrayViewFromImage(image)
        for value in np.unique(plane)
        if value != 0
    }


def save_edits(case: CaseDirectory, edits: LabelMap) -> Path:
    """Publish and select a complete edit layer in LPS mm under 02_edits.

    Use scalar int16: -1 leaves a voxel unchanged, 0 erases it, and positive
    project IDs assign structures. Every used ID must have a name. Save a
    layer filled with -1 to return to automatic labels while retaining history.
    Raises ValueError for invalid pixels or a missing name.
    """
    # SimpleITK exposes the voxel buffer in NumPy (z, y, x) order.
    pixels = sitk.GetArrayViewFromImage(edits.image)
    if pixels.dtype != np.int16:
        raise ValueError("manual edits require scalar int16 pixels")
    if pixels.min() < -1:
        raise ValueError("manual edits cannot contain values below -1")
    ids = {int(label) for label in np.unique(pixels) if label > 0}
    if ids - edits.names.keys():
        raise ValueError("manual edits require names for all assigned project IDs")
    names = _LabelNames(
        schema_version=1, names={label: edits.names[label] for label in sorted(ids)}
    )
    grid = edits.grid

    def write_edits(workspace: Path) -> Grid:
        # Preserve geometry and omit arbitrary metadata from the source image.
        image = sitk.GetImageFromArray(pixels)
        # SimpleITK's generated stub does not type CopyInformation.
        image.CopyInformation(edits.image)  # type: ignore[no-untyped-call]
        sitk.WriteImage(image, str(workspace / _EDITS_FILE), useCompression=True)
        (workspace / _NAMES_FILE).write_text(names.model_dump_json(), encoding="utf-8")
        return grid

    return case.run_stage(
        "02_edits",
        write_edits,
        version=_EDITS_VERSION,
        inputs={},
        parameters={},
        force=True,
    )


def restore_edits(case: CaseDirectory, run_id: str) -> Path:
    """Select a saved edit version for the next postprocess_case call.

    Raises ValueError for an unknown ID or FileNotFoundError for missing files.
    """
    return case.select_stage_run("02_edits", run_id)


def postprocess_case(
    case: CaseDirectory,
    *,
    config: PipelineConfig | None = None,
    structures: StructuresConfig | None = None,
    force: bool = False,
) -> Path:
    """Compose the current edits and publish effective labels in LPS mm.

    Returns the cached or newly published effective run directory. Raises
    ValueError for missing segmentation or incompatible edits. Image and
    filesystem errors propagate. For older Slicer layers without a label
    dictionary, uses the supplied or default structures configuration.
    """
    stages = case.read_manifest().stages
    history = stages.get("01_segmentation")
    if history is None:
        raise ValueError("segment the working volume before postprocessing")
    run = next(run for run in history.runs if run.run_id == history.current)
    source = case.path / "01_segmentation" / run.run_id
    labels_path, names_path = source / "auto_labels.nii.gz", source / _NAMES_FILE
    inputs = {"auto_labels": labels_path, "labels": names_path}
    settings = (config or load_pipeline_config()).postprocess.model_copy(deep=True)
    parameters: dict[str, JsonValue] = {
        "postprocess": settings.model_dump(mode="json"),
        "auto_run_id": run.run_id,
    }
    edit_history = stages.get("02_edits")
    edits_path = None
    edit_names_path = None
    legacy_names: dict[int, str] = {}
    editor_grid = False
    if edit_history is not None:
        edit_run = next(
            run for run in edit_history.runs if run.run_id == edit_history.current
        )
        if edit_run.version != _EDITS_VERSION:
            raise ValueError("unsupported manual edit layer version")
        edit_source = case.path / "02_edits" / edit_run.run_id
        editor_grid = "auto_labels" in edit_run.input_hashes
        edits_path = inputs["edits"] = edit_source / _EDITS_FILE
        if _NAMES_FILE in edit_run.outputs:
            edit_names_path = inputs["edit_names"] = edit_source / _NAMES_FILE
        else:
            ontology = (
                structures if structures is not None else load_structures_config()
            )
            legacy_names = {
                structure.label_id: name
                for name, structure in ontology.structures.items()
            }
            names_parameter: dict[str, JsonValue] = {
                str(label): name for label, name in legacy_names.items()
            }
            parameters["legacy_edit_names"] = names_parameter
        parameters["edit_run_id"] = edit_run.run_id

    def write_labels(workspace: Path) -> Grid:
        labels = LabelMap(sitk.ReadImage(str(labels_path)), {})
        if edits_path is not None:
            labels.names = _LabelNames.read(names_path).names
            edits = sitk.ReadImage(str(edits_path))
            if edit_names_path is not None:
                edit_names = _LabelNames.read(edit_names_path).names
            else:
                assigned = _present_labels(edits) - {UNCHANGED}
                if assigned - legacy_names.keys():
                    raise ValueError("manual edits contain unknown project IDs")
                edit_names = {label: legacy_names[label] for label in sorted(assigned)}
            edit_layer = LabelMap(edits, edit_names)
            if editor_grid and labels.grid != edit_layer.grid:
                labels = resample_labels(labels, edit_layer.grid)
            if _present_labels(edits) - edit_names.keys() - {UNCHANGED}:
                raise ValueError("manual edits contain unknown project IDs")
            labels = compose(labels, edit_layer, settings.compose)
        result = postprocess_labels(labels, settings)
        sitk.WriteImage(result.image, str(workspace / _LABELS_FILE))
        if edits_path is None:
            copyfile(names_path, workspace / _NAMES_FILE)
        else:
            names = _LabelNames(schema_version=1, names=result.names)
            (workspace / _NAMES_FILE).write_text(
                names.model_dump_json(), encoding="utf-8"
            )
        return result.grid

    return case.run_stage(
        "03_effective",
        write_labels,
        version="3",
        inputs=inputs,
        parameters=parameters,
        profile=run.profile,
        force=force,
        required_current={
            "01_segmentation": run.run_id,
            "02_edits": _selected_run(stages, "02_edits"),
        },
    )


def build_case_meshes(
    case: CaseDirectory,
    *,
    config: PipelineConfig | None = None,
    force: bool = False,
) -> Path:
    """Publish VTPs in LPS (x, y, z) mm from the current effective label map.

    Returns the cached or newly published run directory. The cache key includes
    the effective label run and file hash, both mesh settings and the stage version.
    Each foreground label yields a mesh subject to the configured triangle cap
    and, when enabled, a separate smoothed mesh. Raises MeshDecimationError if
    the cap cannot be met.
    Raises ValueError for missing or invalid effective labels or no foreground.
    Image and filesystem errors propagate.
    """
    stages = case.read_manifest().stages
    history = stages.get("03_effective")
    if history is None:
        raise ValueError("publish effective labels before building meshes")
    effective = next(run for run in history.runs if run.run_id == history.current)
    auto_id = _selected_run(stages, "01_segmentation")
    edit_id = _selected_run(stages, "02_edits")
    if (
        effective.parameters.get("auto_run_id") != auto_id
        or effective.parameters.get("edit_run_id") != edit_id
    ):
        raise ValueError("stale effective labels: run postprocess_case before meshing")
    source = case.path / "03_effective" / effective.run_id / _LABELS_FILE
    if config is None:
        config = load_pipeline_config()
    smoothing = config.mesh_smoothing
    decimation = config.mesh_decimation

    def write_meshes(workspace: Path) -> None:
        labels = LabelMap(sitk.ReadImage(str(source)), {}).image
        # Inspect one (y, x) plane at a time to bound the sorting buffer.
        pixels = sitk.GetArrayViewFromImage(labels)
        label_ids = {int(value) for plane in pixels for value in np.unique(plane)}
        label_ids.discard(0)
        if not label_ids or min(label_ids) < 0:
            raise ValueError(
                "effective labels must contain positive IDs and no negatives"
            )
        for label_id in sorted(label_ids):
            # SimpleITK's Equal function has no annotations.
            mesh = mask_to_mesh(
                sitk.Equal(labels, label_id)  # type: ignore[no-untyped-call]
            )
            try:
                mesh = decimate_mesh(mesh, decimation)
            except MeshDecimationError as error:
                raise MeshDecimationError(f"label {label_id}: {error}") from error
            write_vtp(mesh, workspace / f"label_{label_id}.vtp")
            if smoothing.enabled:
                write_vtp(
                    smooth_mesh(mesh, smoothing),
                    workspace / f"label_{label_id}_smoothed.vtp",
                )

    return case.run_stage(
        "04_meshes",
        write_meshes,
        version=_MESH_STAGE_VERSION,
        inputs={"labels": source},
        parameters={
            "source_run_id": history.current,
            "mesh_smoothing": smoothing.model_dump(mode="json"),
            "mesh_decimation": decimation.model_dump(mode="json"),
        },
        force=force,
        required_current={
            "01_segmentation": auto_id,
            "02_edits": edit_id,
            "03_effective": effective.run_id,
        },
    )
