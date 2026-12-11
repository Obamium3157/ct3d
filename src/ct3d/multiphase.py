"""File-based multiphase orchestration for exploratory review only."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Literal

import numpy as np
import SimpleITK as sitk
from pydantic import BaseModel, ConfigDict, field_validator

from ct3d.core.cancellation import check_cancelled
from ct3d.core.case import CaseDirectory
from ct3d.core.config import PipelineConfig, StructuresConfig
from ct3d.core.grid import Grid
from ct3d.core.registration import estimate_rigid, transfer_labels
from ct3d.io.study import import_study
from ct3d.pipeline import PipelineMessage, prepare_working_volume
from ct3d.segmentation import SegmentationError, TotalSegmentator
from ct3d.segmentation.avs import AVS


class Alignment(BaseModel):
    """Rigid affine from moving LPS xyz mm to reference LPS xyz mm."""

    model_config = ConfigDict(strict=True, allow_inf_nan=False, extra="forbid")
    schema_version: Literal[1]
    moving_to_reference_lps_mm: list[list[float]]
    validated: Literal[False]

    @field_validator("moving_to_reference_lps_mm")
    @classmethod
    def _rigid(cls, values: list[list[float]]) -> list[list[float]]:
        matrix = np.array(values)
        if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise ValueError("Invalid homogeneous matrix")
        rotation = matrix[:3, :3]
        if (
            not np.allclose(rotation.T @ rotation, np.eye(3))
            or np.linalg.det(rotation) < 0
        ):
            raise ValueError("Expected a proper rotation")
        return values


@dataclass(frozen=True)
class StudyResult:
    """Immutable case artifacts for display as separate native layers."""

    reference: str
    volumes: dict[str, Path]
    organs: Path | None
    vessels: dict[str, Path]
    alignments: dict[str, Alignment]


def align_phase(
    case: CaseDirectory, reference: Path, moving: Path, cancelled: Event
) -> Alignment:
    """Cache a review-only rigid transform and coverage on the reference LPS grid."""

    def write(workspace: Path) -> Grid:
        fixed = sitk.ReadImage(str(reference))
        source = sitk.ReadImage(str(moving))
        transform = estimate_rigid(fixed, source, cancelled)
        # SimpleITK's generated transform accessors are untyped.
        matrix = np.eye(4)
        matrix[:3, :3] = np.reshape(transform.GetMatrix(), (3, 3))  # type: ignore[no-untyped-call]
        matrix[:3, 3] = transform.TransformPoint((0.0, 0.0, 0.0))  # type: ignore[no-untyped-call]
        alignment = Alignment(
            schema_version=1,
            moving_to_reference_lps_mm=np.linalg.inv(matrix).tolist(),
            validated=False,
        )
        (workspace / "alignment.json").write_text(
            alignment.model_dump_json(), encoding="utf-8"
        )
        coverage = transfer_labels(source >= -32768, fixed, transform)
        if not np.any(sitk.GetArrayViewFromImage(coverage)):
            raise ValueError("No overlapping coverage")
        sitk.WriteImage(coverage, str(workspace / "coverage.nii.gz"))
        return Grid.from_image(fixed)

    path = case.run_stage(
        "reports",
        write,
        version="rigid-1",
        inputs={"fixed": reference, "moving": moving},
        parameters={"validated": False},
        cancelled=cancelled,
    )
    return Alignment.model_validate_json((path / "alignment.json").read_bytes())


def run_study(
    case: CaseDirectory,
    phases: dict[str, Path],
    reference: str,
    config: PipelineConfig,
    structures: StructuresConfig,
    profile: Literal["standard", "debug", "cpu"],
    cancelled: Event,
    progress: Callable[[str | PipelineMessage], None],
    variant: Literal["std", "skel"] | None = "std",
    *,
    require_veins: bool = False,
) -> StudyResult:
    """Import one study and compute independent masks. No unverified fusion.

    Venous organs require a venous reference. Errors in optional registrations
    leave the affected phases in native space. AVS failures are reported
    per phase. Organ model errors propagate.
    """

    def warn(text: str) -> None:
        progress(PipelineMessage("warning", text))

    progress("00_input")
    from ct3d.io.dicom_loader import DicomSeriesError

    try:
        folder = import_study(case, phases, reference=reference, cancelled=cancelled)
    except DicomSeriesError as exc:
        progress(PipelineMessage("error", str(exc)))
        raise
    volumes = {
        p: folder / ("volume.nii.gz" if p == reference else f"{p}.nii.gz")
        for p in phases
    }
    progress("00_preparation")
    alignments = {}
    for phase, path in volumes.items():
        if phase == reference:
            continue
        try:
            alignments[phase] = align_phase(case, volumes[reference], path, cancelled)
        except (ValueError, RuntimeError):
            warn(f"{phase}: совмещение не выполнено, оставлена исходная сетка.")
    progress("01_segmentation")
    organs = None
    if reference == "venous":
        prepare_working_volume(
            case, config=config, profile=profile, cancelled=cancelled
        )
        model = TotalSegmentator(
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
            if model.name in item.sources
        ]
        organs = model.segment_case(names) / "auto_labels.nii.gz"
    else:
        warn("Для расчёта органов выберите венозную серию опорной.")
    vessels = {}
    for phase in ("arterial", "venous"):
        if phase not in volumes:
            if not require_veins:
                warn(f"{phase}: нет фазы, расчёт сосудов пропущен.")
        elif variant is not None:
            avs = AVS(
                case,
                phase,
                structures,
                getattr(config.profiles, profile),
                profile,
                cancelled,
                variant,
            )
            try:
                vessels[phase] = avs.publish(volumes[phase]) / "labels.nii.gz"
            except SegmentationError as exc:
                warn(f"{phase}: {exc}")
    check_cancelled(cancelled)
    if require_veins and "venous" not in vessels:
        progress(
            PipelineMessage(
                "error",
                "Венозная маска не получена. Проверьте установку AVS и журнал кейса.",
            )
        )
        raise SegmentationError("Missing venous mask")
    if case.read_manifest().stages["00_input"].current != folder.name:
        raise ValueError("Study changed during processing")
    return StudyResult(reference, volumes, organs, vessels, alignments)
