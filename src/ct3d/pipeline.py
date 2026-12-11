"""File-based processing of case artifacts."""

from pathlib import Path
from shutil import copyfile
from typing import Annotated, Literal

import numpy as np
import SimpleITK as sitk
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from ct3d.core.case import CaseDirectory
from ct3d.core.config import PipelineConfig, SegmentationProfile, load_pipeline_config
from ct3d.core.models import Grid, LabelMap, Volume, VolumeMetadata
from ct3d.core.preparation import Roi, prepare_volume
from ct3d.meshing import MeshDecimationError, decimate_mesh, mask_to_mesh, smooth_mesh
from ct3d.meshing.vtp import write_vtp
from ct3d.postprocess import compose, postprocess_labels

_VOLUME_FILE = "volume.nii.gz"
_LABELS_FILE = "labels.nii.gz"
_EDITS_FILE = "edits.nrrd"
_NAMES_FILE = "labels.json"
_EDITS_VERSION = "1"
# Bump when mesh generation or VTP output changes.
_MESH_STAGE_VERSION = "3"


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


def prepare_working_volume(
    case: CaseDirectory,
    roi: Roi | None = None,
    *,
    config: PipelineConfig | None = None,
    profile: Literal["debug", "standard", "cpu"] | None = None,
    force: bool = False,
) -> Path:
    """Publish the current input CT on the selected working grid in LPS mm.

    ROI bounds are voxel indices (z, y, x) on the uncropped working grid.
    Returns the cached or newly published run directory. Raises ValueError
    for a missing import, invalid ROI or a working grid over the RAM budget.
    Image and filesystem errors propagate.
    """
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
        working = prepare_volume(volume, spacing_mm=spacing_mm, roi=roi)
        sitk.WriteImage(working.image, str(workspace / _VOLUME_FILE))

    return case.run_stage(
        "00_preparation",
        write_volume,
        version="2",
        inputs={"volume": source},
        parameters=parameters,
        profile=profile,
        force=force,
    )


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
    force: bool = False,
) -> Path:
    """Compose the current edits and publish effective labels in LPS mm.

    Returns the cached or newly published effective run directory. Raises
    ValueError for missing segmentation or incompatible edits. Image and
    filesystem errors propagate.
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
    }
    edit_history = stages.get("02_edits")
    edit_source = None
    if edit_history is not None:
        edit_run = next(
            run for run in edit_history.runs if run.run_id == edit_history.current
        )
        if edit_run.version != _EDITS_VERSION:
            raise ValueError("unsupported manual edit layer version")
        edit_source = case.path / "02_edits" / edit_run.run_id
        inputs.update(
            edits=edit_source / _EDITS_FILE, edit_names=edit_source / _NAMES_FILE
        )
        parameters["edit_run_id"] = edit_run.run_id

    def write_labels(workspace: Path) -> Grid:
        labels = LabelMap(sitk.ReadImage(str(labels_path)), {})
        if edit_source is not None:
            labels.names = _LabelNames.read(names_path).names
            labels = compose(
                labels,
                LabelMap(
                    sitk.ReadImage(str(edit_source / _EDITS_FILE)),
                    _LabelNames.read(edit_source / _NAMES_FILE).names,
                ),
                settings.compose,
            )
        result = postprocess_labels(labels, settings)
        sitk.WriteImage(result.image, str(workspace / _LABELS_FILE))
        if edit_source is None:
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
        version="2",
        inputs=inputs,
        parameters=parameters,
        profile=run.profile,
        force=force,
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
    history = case.read_manifest().stages.get("03_effective")
    if history is None:
        raise ValueError("publish effective labels before building meshes")
    source = case.path / "03_effective" / history.current / _LABELS_FILE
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
    )
