"""File-based preparation and postprocessing of case artifacts."""

from pathlib import Path
from shutil import copyfile
from typing import Literal

import SimpleITK as sitk
from pydantic import JsonValue

from ct3d.core.case import CaseDirectory
from ct3d.core.config import PipelineConfig, SegmentationProfile, load_pipeline_config
from ct3d.core.models import Grid, LabelMap, Volume, VolumeMetadata
from ct3d.core.preparation import Roi, prepare_volume
from ct3d.postprocess import postprocess_labels

_VOLUME_FILE = "volume.nii.gz"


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
    for a missing import or invalid ROI. Image and filesystem errors propagate.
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
        version="1",
        inputs={"volume": source},
        parameters=parameters,
        profile=profile,
        force=force,
    )


def postprocess_case(
    case: CaseDirectory,
    *,
    config: PipelineConfig | None = None,
    force: bool = False,
) -> Path:
    """Publish postprocessed automatic labels on their existing LPS grid in mm.

    Returns the cached or newly published effective run directory. Raises
    ValueError for missing segmentation. Image and filesystem errors propagate.
    """
    history = case.read_manifest().stages.get("01_segmentation")
    if history is None:
        raise ValueError("segment the working volume before postprocessing")
    run = next(run for run in history.runs if run.run_id == history.current)
    source = case.path / "01_segmentation" / run.run_id
    labels_path, names_path = source / "auto_labels.nii.gz", source / "labels.json"
    settings = (config or load_pipeline_config()).postprocess.model_copy(deep=True)
    parameters: dict[str, JsonValue] = {
        "postprocess": settings.model_dump(mode="json", exclude={"compose"}),
    }

    def write_labels(workspace: Path) -> Grid:
        # Processing depends only on numeric IDs. Pass through the names sidecar.
        labels = LabelMap(sitk.ReadImage(str(labels_path)), {})
        result = postprocess_labels(labels, settings)
        sitk.WriteImage(result.image, str(workspace / "labels.nii.gz"))
        copyfile(names_path, workspace / "labels.json")
        return result.grid

    return case.run_stage(
        "03_effective",
        write_labels,
        version="1",
        inputs={"auto_labels": labels_path, "labels": names_path},
        parameters=parameters,
        profile=run.profile,
        force=force,
    )
