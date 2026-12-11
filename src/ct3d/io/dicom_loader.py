"""Read a classic single-frame CT series into a volume in LPS millimetres."""

import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.pixels.utils import pixel_array
from pydicom.uid import CTImageStorage, MediaStorageDirectoryStorage

from ct3d.core.models import Volume

# Absolute tolerances for rounded DICOM decimal strings.
_POSITION_ATOL_MM = 1e-3
_DIRECTION_ATOL = 1e-5
_HEADER_TAGS = [
    "SOPClassUID",
    "SeriesInstanceUID",
    "FrameOfReferenceUID",
    "Modality",
    "ImageType",
    "NumberOfFrames",
    "BurnedInAnnotation",
    "Rows",
    "Columns",
    "PixelSpacing",
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "AnatomicalOrientationType",
    "RescaleSlope",
    "RescaleIntercept",
    "RescaleType",
    "MultienergyCTAcquisition",
]
_READ_ERRORS = (
    AttributeError,
    EOFError,
    IndexError,
    KeyError,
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


def _read_slice(path: Path, label: str, ds: Dataset) -> _Slice:
    if (
        ds.get("SOPClassUID") != CTImageStorage
        or ds.get("Modality") != "CT"
        or ds.get("NumberOfFrames", 1) != 1
        or ds.get("AnatomicalOrientationType", "BIPED") != "BIPED"
        or "LOCALIZER" in (ds.get("ImageType") or ())
    ):
        raise DicomSeriesError(f"{label}: expected a single-frame CT slice in LPS")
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
    return _Slice(
        path, label, position, orientation, spacing, (rows, columns), slope, intercept
    )


def _read_headers(directory: Path) -> list[_Slice]:
    try:
        paths = sorted(path for path in directory.iterdir() if path.is_file())
    except OSError:
        raise DicomReadError("Cannot list the DICOM directory") from None

    slices: list[_Slice] = []
    series_uid = frame_uid = None
    for number, path in enumerate(paths, start=1):
        # A filename or UID can contain identifiers. Report an ordinal instead.
        label = f"DICOM directory file #{number}"
        try:
            ds = dcmread(path, stop_before_pixels=True, specific_tags=_HEADER_TAGS)
        except InvalidDicomError:
            if path.suffix.lower() in {".dcm", ".dicom"}:
                raise DicomReadError(f"{label}: invalid DICOM file") from None
            continue
        except _READ_ERRORS:
            raise DicomReadError(f"{label}: cannot read DICOM header") from None

        try:
            if (
                ds.file_meta.get("MediaStorageSOPClassUID")
                == MediaStorageDirectoryStorage
            ):
                continue
            uid = ds.get("SeriesInstanceUID")
            frame = ds.get("FrameOfReferenceUID")
            if not uid or not uid.is_valid:
                raise DicomSeriesError(f"{label}: missing or invalid SeriesInstanceUID")
            if not slices:
                series_uid, frame_uid = uid, frame
            if uid != series_uid:
                raise DicomSeriesError(f"{label}: multiple SeriesInstanceUIDs")
            if frame != frame_uid:
                raise DicomGeometryError(f"{label}: inconsistent FrameOfReferenceUID")
            slices.append(_read_slice(path, label, ds))
        except DicomSeriesError:
            raise
        except _READ_ERRORS:
            raise DicomReadError(f"{label}: invalid DICOM header") from None
    if not slices:
        raise DicomSeriesError("No DICOM CT series found in the directory")
    return slices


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
    slices.sort(key=lambda item: float(item.position @ normal))
    origin = slices[0].position
    step = (slices[-1].position - origin) / (len(slices) - 1)
    for index, (previous, current) in enumerate(
        zip(slices[:-1], slices[1:], strict=True), 1
    ):
        if (current.position - previous.position) @ normal <= _POSITION_ATOL_MM:
            raise DicomGeometryError(f"{current.label}: duplicate slice plane")
        if not np.allclose(
            current.position - origin, index * step, rtol=0, atol=_POSITION_ATOL_MM
        ):
            raise DicomGeometryError(
                f"{current.label}: irregular slice positions or spacing"
            )
    return step


def _read_pixels(item: _Slice) -> NDArray[np.float64]:
    try:
        stored = pixel_array(item.path)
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


def load_dicom_series(directory: str | Path) -> Volume:
    """Load one classic single-frame CT series from files in a directory.

    Returns a Volume with a scalar 3D SimpleITK image and its Grid in LPS mm.
    Slices are sorted by position. Rescaled HU are rounded to the nearest
    integer for int16 storage. Source tags and UIDs are omitted from the result.

    Raises DicomGeometryError for invalid geometry, DicomReadError for I/O
    or decoding failures, and DicomSeriesError for unsupported series.
    """
    slices = _read_headers(Path(directory))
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
    return Volume(image)
