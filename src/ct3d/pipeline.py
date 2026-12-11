"""File-based processing of case artifacts."""

from pathlib import Path
from typing import Literal

import numpy as np
import SimpleITK as sitk
from pydantic import JsonValue

from ct3d.core.case import CaseDirectory
from ct3d.core.config import PipelineConfig, SegmentationProfile, load_pipeline_config
from ct3d.core.models import LabelMap, Volume, VolumeMetadata
from ct3d.core.preparation import Roi, prepare_volume
from ct3d.meshing import mask_to_mesh, smooth_mesh
from ct3d.meshing.vtp import write_vtp

_VOLUME_FILE = "volume.nii.gz"
_LABELS_FILE = "labels.nii.gz"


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


def build_case_meshes(
    case: CaseDirectory,
    *,
    config: PipelineConfig | None = None,
    force: bool = False,
) -> Path:
    """Publish VTPs in LPS (x, y, z) mm from the current effective label map.

    Returns the cached or newly published run directory. Each foreground label
    yields an original mesh and, when enabled, a separate smoothed mesh.
    Raises ValueError for missing or invalid effective labels or no foreground.
    Image and filesystem errors propagate.
    """
    history = case.read_manifest().stages.get("03_effective")
    if history is None:
        raise ValueError("publish effective labels before building meshes")
    source = case.path / "03_effective" / history.current / _LABELS_FILE
    if config is None:
        config = load_pipeline_config()
    settings = config.mesh_smoothing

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
            write_vtp(mesh, workspace / f"label_{label_id}.vtp")
            if settings.enabled:
                write_vtp(
                    smooth_mesh(mesh, settings),
                    workspace / f"label_{label_id}_smoothed.vtp",
                )

    return case.run_stage(
        "04_meshes",
        write_meshes,
        version="1",
        inputs={"labels": source},
        parameters={
            "source_run_id": history.current,
            "mesh_smoothing": settings.model_dump(mode="json"),
        },
        force=force,
    )
