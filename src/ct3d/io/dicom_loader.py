"""Read a classic single-frame CT series into a volume in LPS millimetres."""

import logging
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Protocol

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from pydicom import config, dcmread
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.pixels.utils import pixel_array
from pydicom.uid import (
    UID,
    CTImageStorage,
    EnhancedCTImageStorage,
    LegacyConvertedEnhancedCTImageStorage,
    MediaStorageDirectoryStorage,
)

from ct3d.core.case import CaseDirectory
from ct3d.core.models import Volume, VolumeMetadata
from ct3d.io.anonymize import CT_HEADER_TAGS, anonymize_ct_header

# Absolute tolerances for rounded DICOM decimal strings.
_POSITION_ATOL_MM = 1e-3
_DIRECTION_ATOL = 1e-5
_LOGGER = logging.getLogger(__name__)
_SUPPORTED_BODY_PARTS = {"ABDOMEN", "ABDOMENPELVIS", "PELVIS"}
_PHASE_CODES = {
    "PRE_CONTRAST": "noncontrast",
    "ARTERIAL": "arterial",
    "PORTAL_VENOUS": "portal_venous",
    "VENOUS": "venous",
    "DELAYED": "delayed",
    "POST_CONTRAST": "postcontrast",
    "CAPILLARY": "capillary",
    "DYNAMIC": "dynamic",
    "IMMEDIATE": "immediate",
    "STEADY_STATE": "steady_state",
}
_DESCRIPTION_PHASES = {
    "noncontrast": (
        r"\b(?:non ?contrast|pre ?contrast|without contrast|native|unenhanced)\b"
    ),
    "arterial": r"\barterial\b",
    "portal_venous": r"\bportal (?:venous|phase)\b|^portal$",
    "venous": r"(?<!portal )\bvenous\b",
    "delayed": r"\bdelayed\b",
}
# Pydicom's strict-reading setting is process-wide. Serialize our reads while
# it is active so invalid values raise instead of being logged verbatim.
_DICOM_READ_LOCK = RLock()
_READ_ERRORS = (
    AttributeError,
    EOFError,
    LookupError,
    OSError,
    TypeError,
    ValueError,
    zlib.error,
)


class DicomSeriesError(ValueError):
    """The input directory does not contain one supported CT series."""


class DicomGeometryError(DicomSeriesError):
    """Required geometry is invalid or the slices do not form a regular grid."""


class DicomReadError(DicomSeriesError):
    """A directory, DICOM header, or pixel payload could not be read."""


class _ImageGeometrySetters(Protocol):
    """Typed signatures for the SimpleITK setters used here."""

    def SetSpacing(self, spacing: tuple[float, ...]) -> None: ...
    def SetOrigin(self, origin: tuple[float, ...]) -> None: ...
    def SetDirection(self, direction: tuple[float, ...]) -> None: ...


@dataclass(frozen=True)
class _Slice:
    path: Path
    label: str
    position: NDArray[np.float64]
    orientation: NDArray[np.float64]
    spacing: NDArray[np.float64]
    shape: tuple[int, int]
    slope: float
    intercept: float
    declared_spacing_mm: float | None
    temporal_position: int | None
    body_part: str | None
    contrast_phase: str | None


@dataclass(frozen=True)
class _SeriesContext:
    body_part: str | None
    contrast_phase: str | None
    warnings: tuple[str, ...]


def _geometry_tag(
    ds: Dataset, name: str, length: int, label: str
) -> NDArray[np.float64]:
    try:
        values = np.asarray(getattr(ds, name), dtype=np.float64)
    except (AttributeError, TypeError, ValueError, OverflowError):
        raise DicomGeometryError(f"{label}: missing or invalid {name}") from None
    if values.shape != (length,) or not np.isfinite(values).all():
        raise DicomGeometryError(f"{label}: invalid {name}")
    return values


def _read_slice(
    path: Path, label: str, ds: Dataset, contrast_phase: str | None
) -> _Slice:
    sop_class = ds.get("SOPClassUID")
    if sop_class in (EnhancedCTImageStorage, LegacyConvertedEnhancedCTImageStorage):
        raise DicomSeriesError(f"{label}: Enhanced CT is unsupported; use classic CT")
    if sop_class != CTImageStorage or ds.get("Modality") != "CT":
        raise DicomSeriesError(f"{label}: expected a classic CT Image Storage slice")
    if ds.get("NumberOfFrames", 1) != 1:
        raise DicomSeriesError(f"{label}: multi-frame CT is unsupported")
    image_type = ds.get("ImageType") or ()
    if any(kind in image_type for kind in ("LOCALIZER", "SCOUT")):
        raise DicomSeriesError(f"{label}: localizer/scout images are unsupported")
    if ds.get("AnatomicalOrientationType", "BIPED") != "BIPED":
        raise DicomSeriesError(f"{label}: expected BIPED patient geometry in LPS")
    if ds.get("SamplesPerPixel") != 1 or ds.get("PhotometricInterpretation") not in (
        "MONOCHROME1",
        "MONOCHROME2",
    ):
        raise DicomSeriesError(f"{label}: expected scalar monochrome CT pixels")
    if (ds.get("NumberOfTemporalPositions") or 1) != 1:
        raise DicomSeriesError(
            f"{label}: multiple temporal positions are unsupported in CT"
        )
    if ds.get("BurnedInAnnotation") == "YES":
        raise DicomSeriesError(
            f"{label}: CT pixels are marked as containing annotations"
        )
    if ds.get("RescaleType", "HU") != "HU" or (
        ds.get("MultienergyCTAcquisition") == "YES" and "RescaleType" not in ds
    ):
        raise DicomSeriesError(f"{label}: expected CT intensities in HU")
    try:
        rows, columns = int(ds.Rows), int(ds.Columns)
        slope, intercept = float(ds.RescaleSlope), float(ds.RescaleIntercept)
    except (AttributeError, TypeError, ValueError, OverflowError):
        raise DicomReadError(
            f"{label}: invalid dimensions or HU rescale tags"
        ) from None
    if (
        min(rows, columns) <= 0
        or slope == 0
        or not np.isfinite([slope, intercept]).all()
    ):
        raise DicomReadError(f"{label}: invalid dimensions or HU rescale tags")

    spacing = _geometry_tag(ds, "PixelSpacing", 2, label)
    if np.any(spacing <= 0):
        raise DicomGeometryError(f"{label}: PixelSpacing must be positive")
    orientation = _geometry_tag(ds, "ImageOrientationPatient", 6, label).reshape(2, 3)
    if not np.allclose(
        orientation @ orientation.T, np.eye(2), rtol=0, atol=_DIRECTION_ATOL
    ):
        raise DicomGeometryError(f"{label}: invalid ImageOrientationPatient axes")
    position = _geometry_tag(ds, "ImagePositionPatient", 3, label)
    declared_spacing = ds.get("SpacingBetweenSlices")
    if declared_spacing not in (None, ""):
        try:
            declared_spacing = float(declared_spacing)
        except (TypeError, ValueError, OverflowError):
            raise DicomGeometryError(f"{label}: invalid SpacingBetweenSlices") from None
        if not np.isfinite(declared_spacing) or declared_spacing <= 0:
            raise DicomGeometryError(f"{label}: invalid SpacingBetweenSlices")
    else:
        declared_spacing = None
    body_part = str(ds.get("BodyPartExamined") or "").strip().upper()
    if body_part and body_part not in _SUPPORTED_BODY_PARTS:
        raise DicomSeriesError(
            f"{label}: unsupported BodyPartExamined; use abdominal or pelvic CT"
        )
    return _Slice(
        path,
        label,
        position,
        orientation,
        spacing,
        (rows, columns),
        slope,
        intercept,
        declared_spacing,
        ds.get("TemporalPositionIdentifier") or None,
        body_part or None,
        contrast_phase,
    )


def _list_files(directory: Path) -> list[Path]:
    try:
        return sorted(path for path in directory.iterdir() if path.is_file())
    except OSError:
        raise DicomReadError("Cannot list the DICOM directory") from None


def _read_contrast_phase(ds: Dataset, label: str) -> str | None:
    # Free text stays in the source dataset. Only recognized labels may leave it.
    code = str(ds.get("ContrastBolusAgentPhase") or "").strip().upper()
    description = re.sub(
        r"[\W_]+", " ", str(ds.get("SeriesDescription") or "").lower()
    ).strip()
    phases = {
        phase
        for phase, pattern in _DESCRIPTION_PHASES.items()
        if re.search(pattern, description)
    }
    if code in _PHASE_CODES:
        phase = _PHASE_CODES[code]
        # A generic post-contrast code can coexist with a more specific label.
        if phase != "postcontrast" or not phases or "noncontrast" in phases:
            phases.add(phase)
    if len(phases) > 1:
        raise DicomSeriesError(f"{label}: conflicting contrast phase metadata")
    return next(iter(phases), None)


def _read_headers(paths: list[Path]) -> list[_Slice]:
    slices: list[_Slice] = []
    uid_map: dict[UID, UID] = {}
    study_uid = series_uid = frame_uid = None
    instance_uids: set[UID] = set()
    for number, path in enumerate(paths, start=1):
        # A filename or UID can contain identifiers. Report an ordinal instead.
        label = f"DICOM directory file #{number}"
        try:
            with _DICOM_READ_LOCK, config.strict_reading(), path.open("rb") as stream:
                ds = dcmread(
                    stream,
                    stop_before_pixels=True,
                    specific_tags=[
                        *CT_HEADER_TAGS,
                        "ContrastBolusAgentPhase",
                        "SeriesDescription",
                    ],
                )
                if (
                    ds.file_meta.get("MediaStorageSOPClassUID")
                    == MediaStorageDirectoryStorage
                ):
                    continue
                header = anonymize_ct_header(ds, uid_map)
                contrast_phase = _read_contrast_phase(ds, label)
        except DicomSeriesError:
            raise
        except InvalidDicomError:
            if path.suffix.lower() in {".dcm", ".dicom"}:
                raise DicomReadError(f"{label}: invalid DICOM file") from None
            continue
        except _READ_ERRORS:
            raise DicomReadError(f"{label}: cannot read DICOM header") from None

        try:
            item = _read_slice(path, label, header, contrast_phase)
            uid = header.get("SeriesInstanceUID")
            study = header.get("StudyInstanceUID")
            frame = header.get("FrameOfReferenceUID")
            instance = header.get("SOPInstanceUID")
            if not uid:
                raise DicomSeriesError(f"{label}: missing or invalid SeriesInstanceUID")
            if not study or not instance:
                raise DicomSeriesError(
                    f"{label}: missing StudyInstanceUID or SOPInstanceUID"
                )
            if not frame:
                raise DicomGeometryError(f"{label}: missing FrameOfReferenceUID")
            if not slices:
                study_uid, series_uid, frame_uid = study, uid, frame
            if uid != series_uid:
                raise DicomSeriesError(f"{label}: multiple SeriesInstanceUIDs")
            if study != study_uid:
                raise DicomSeriesError(f"{label}: inconsistent StudyInstanceUID")
            if frame != frame_uid:
                raise DicomGeometryError(f"{label}: inconsistent FrameOfReferenceUID")
            if instance in instance_uids:
                raise DicomSeriesError(f"{label}: duplicate SOPInstanceUID")
            instance_uids.add(instance)
            slices.append(item)
        except DicomSeriesError:
            raise
        except _READ_ERRORS:
            raise DicomReadError(f"{label}: invalid DICOM header") from None
    if not slices:
        raise DicomSeriesError("No DICOM CT series found in the directory")
    return slices


def _check_context(
    slices: list[_Slice],
    expected_body_part: str | None,
    expected_contrast_phase: str | None,
) -> _SeriesContext:
    body_part = contrast_phase = temporal_position = None
    for item in slices:
        if item.body_part is not None:
            if body_part is not None and item.body_part != body_part:
                raise DicomSeriesError(f"{item.label}: inconsistent BodyPartExamined")
            body_part = item.body_part
        if item.contrast_phase is not None:
            if contrast_phase is not None and item.contrast_phase != contrast_phase:
                raise DicomSeriesError(f"{item.label}: inconsistent contrast phase")
            contrast_phase = item.contrast_phase
        if item.temporal_position is not None:
            if (
                temporal_position is not None
                and item.temporal_position != temporal_position
            ):
                raise DicomSeriesError(
                    f"{item.label}: inconsistent TemporalPositionIdentifier"
                )
            temporal_position = item.temporal_position
    if expected_body_part is not None and expected_body_part != body_part:
        raise DicomSeriesError(
            "BodyPartExamined does not confirm the requested study region"
        )
    if (
        expected_contrast_phase is not None
        and expected_contrast_phase != contrast_phase
    ):
        raise DicomSeriesError(
            "DICOM metadata does not confirm the requested contrast phase"
        )
    warnings = []
    if body_part is None:
        warnings.append("Study region is unknown; BodyPartExamined is missing")
    if contrast_phase is None:
        warnings.append("Contrast phase is unknown; verify the acquisition protocol")
    elif contrast_phase == "noncontrast":
        warnings.append("Noncontrast CT; vessel delineation may be limited")
    elif contrast_phase not in ("arterial", "portal_venous"):
        warnings.append("Preferred vessel phases are arterial and portal venous")
    return _SeriesContext(body_part, contrast_phase, tuple(warnings))


def _sort_slices(slices: list[_Slice]) -> NDArray[np.float64]:
    if len(slices) < 2:
        raise DicomGeometryError(
            "At least two slices are required to determine slice spacing"
        )
    first = slices[0]
    for item in slices[1:]:
        if item.shape != first.shape:
            raise DicomGeometryError(f"{item.label}: inconsistent slice dimensions")
        if not np.allclose(item.spacing, first.spacing, rtol=0, atol=_POSITION_ATOL_MM):
            raise DicomGeometryError(f"{item.label}: inconsistent PixelSpacing")
        if not np.allclose(
            item.orientation, first.orientation, rtol=0, atol=_DIRECTION_ATOL
        ):
            raise DicomGeometryError(
                f"{item.label}: inconsistent ImageOrientationPatient"
            )

    normal = np.cross(*first.orientation)
    normal /= np.linalg.norm(normal)
    slices.sort(key=lambda item: float(item.position @ normal))
    origin = slices[0].position
    step = (slices[-1].position - origin) / (len(slices) - 1)
    for item in slices:
        if item.declared_spacing_mm is not None and not np.isclose(
            item.declared_spacing_mm, step @ normal, rtol=0, atol=_POSITION_ATOL_MM
        ):
            raise DicomGeometryError(
                f"{item.label}: measured spacing differs from SpacingBetweenSlices; "
                "check for missing slices or incorrect geometry"
            )
    for index, (previous, current) in enumerate(
        zip(slices[:-1], slices[1:], strict=True), 1
    ):
        if (current.position - previous.position) @ normal <= _POSITION_ATOL_MM:
            raise DicomGeometryError(f"{current.label}: duplicate slice plane")
        if not np.allclose(
            current.position - origin, index * step, rtol=0, atol=_POSITION_ATOL_MM
        ):
            raise DicomGeometryError(
                f"{current.label}: irregular slice positions or spacing; "
                "check for missing slices or incorrect geometry"
            )
    return step


def _read_pixels(item: _Slice) -> NDArray[np.float64]:
    try:
        with _DICOM_READ_LOCK, config.strict_reading(), item.path.open("rb") as stream:
            stored = pixel_array(stream)
    except (
        *_READ_ERRORS,
        InvalidDicomError,
        RuntimeError,
        ImportError,
    ):
        raise DicomReadError(
            f"{item.label}: cannot decode pixels; check the file and transfer syntax"
        ) from None
    if stored.shape != item.shape:
        raise DicomReadError(f"{item.label}: expected one scalar pixel plane")
    with np.errstate(over="ignore", invalid="ignore"):
        hu = np.rint(stored.astype(np.float64) * item.slope + item.intercept)
    limits = np.iinfo(np.int16)
    if not np.isfinite(hu).all() or hu.min() < limits.min or hu.max() > limits.max:
        raise DicomReadError(f"{item.label}: intensities cannot be stored as int16 HU")
    return hu


def load_dicom_series(
    directory: str | Path,
    *,
    expected_body_part: str | None = None,
    expected_contrast_phase: str | None = None,
) -> Volume:
    """Load one classic single-frame CT series from files in a directory.

    Returns a Volume with a scalar 3D SimpleITK image and its Grid in LPS mm.
    Slices are sorted by position. Rescaled HU are rounded to the nearest
    integer for int16 storage. Only the normalized phase is returned as metadata.
    If supplied, the expected region code and normalized phase must match the
    available DICOM evidence.

    Raises DicomGeometryError for invalid geometry, DicomReadError for I/O
    or decoding failures, and DicomSeriesError for unsupported series.
    """
    slices = _read_headers(_list_files(Path(directory)))
    context = _check_context(slices, expected_body_part, expected_contrast_phase)
    volume = _build_volume(slices, context.contrast_phase)
    for warning in context.warnings:
        _LOGGER.warning(warning)
    return volume


def _build_volume(slices: list[_Slice], contrast_phase: str | None) -> Volume:
    step = _sort_slices(slices)
    first = slices[0]
    # NumPy stores the volume as (z, y, x), SimpleITK geometry uses (x, y, z).
    voxels = np.empty((len(slices), *first.shape), dtype=np.int16)
    for index, item in enumerate(slices):
        voxels[index] = _read_pixels(item)
    image = sitk.GetImageFromArray(voxels)
    geometry: _ImageGeometrySetters = image
    spacing_z = float(np.linalg.norm(step))
    geometry.SetSpacing((*first.spacing[::-1], spacing_z))
    geometry.SetOrigin(tuple(first.position))
    geometry.SetDirection(
        tuple(np.column_stack((*first.orientation, step / spacing_z)).ravel())
    )
    return Volume(image, VolumeMetadata(contrast_phase=contrast_phase))


def import_dicom_series(
    directory: str | Path,
    *,
    root: str | Path = "cases",
    expected_body_part: str | None = None,
    expected_contrast_phase: str | None = None,
) -> CaseDirectory:
    """Create a pseudonymous case and publish its scalar int16 CT in LPS mm.

    The manifest records the validated region, phase and warnings. Optional
    expected values have the same meaning as in load_dicom_series.
    Sources are read only.
    Raises DicomSeriesError for invalid or unsupported input, including a
    grid whose direction the NIfTI writer would change. I/O errors propagate.
    """
    paths = _list_files(Path(directory))
    slices = _read_headers(paths)
    context = _check_context(slices, expected_body_part, expected_contrast_phase)
    case = CaseDirectory(root=root)

    def write_volume(workspace: Path) -> None:
        volume = _build_volume(slices, context.contrast_phase)
        direction = volume.grid.direction
        if not np.allclose(
            direction.T @ direction, np.eye(3), rtol=0, atol=_DIRECTION_ATOL
        ):
            raise DicomGeometryError(
                "The NIfTI writer cannot preserve the non-orthogonal CT grid"
            )
        sitk.WriteImage(volume.image, str(workspace / "volume.nii.gz"))

    case.run_stage(
        "00_input",
        write_volume,
        version="2",
        inputs={f"file_{index}": path for index, path in enumerate(paths, start=1)},
        parameters={
            "body_part": context.body_part,
            "contrast_phase": context.contrast_phase,
            "warnings": list(context.warnings),
        },
    )
    return case
