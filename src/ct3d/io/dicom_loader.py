"""Read a classic single-frame CT series into a volume in LPS millimetres."""

import os
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Protocol

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from pydicom import config, dcmread
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.pixels.utils import pixel_array
from pydicom.uid import UID, CTImageStorage, MediaStorageDirectoryStorage

from ct3d.core.case import CaseDirectory
from ct3d.core.grid import _ImageGetters
from ct3d.core.models import Volume
from ct3d.io.anonymize import CT_HEADER_TAGS, anonymize_ct_header

# Absolute tolerances for rounded DICOM decimal strings.
_POSITION_ATOL_MM = 1e-3
_DIRECTION_ATOL = 1e-5
_VOLUME_FILENAME = "volume.nii.gz"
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


class _ImageHeaderReader(_ImageGetters, Protocol):
    """Typed signatures for reading SimpleITK image information."""

    def SetFileName(self, filename: str) -> None: ...
    def ReadImageInformation(self) -> None: ...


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


def _list_files(directory: Path) -> list[Path]:
    try:
        return sorted(path for path in directory.iterdir() if path.is_file())
    except OSError:
        raise DicomReadError("Cannot list the DICOM directory") from None


def _read_headers(paths: list[Path]) -> list[_Slice]:
    slices: list[_Slice] = []
    uid_map: dict[UID, UID] = {}
    series_uid = frame_uid = None
    for number, path in enumerate(paths, start=1):
        # A filename or UID can contain identifiers. Report an ordinal instead.
        label = f"DICOM directory file #{number}"
        try:
            with _DICOM_READ_LOCK, config.strict_reading(), path.open("rb") as stream:
                ds = dcmread(
                    stream, stop_before_pixels=True, specific_tags=list(CT_HEADER_TAGS)
                )
                if (
                    ds.file_meta.get("MediaStorageSOPClassUID")
                    == MediaStorageDirectoryStorage
                ):
                    continue
                header = anonymize_ct_header(ds, uid_map)
        except InvalidDicomError:
            if path.suffix.lower() in {".dcm", ".dicom"}:
                raise DicomReadError(f"{label}: invalid DICOM file") from None
            continue
        except _READ_ERRORS:
            raise DicomReadError(f"{label}: cannot read DICOM header") from None

        try:
            uid = header.get("SeriesInstanceUID")
            frame = header.get("FrameOfReferenceUID")
            if not uid:
                raise DicomSeriesError(f"{label}: missing or invalid SeriesInstanceUID")
            if not slices:
                series_uid, frame_uid = uid, frame
            if uid != series_uid:
                raise DicomSeriesError(f"{label}: multiple SeriesInstanceUIDs")
            if frame != frame_uid:
                raise DicomGeometryError(f"{label}: inconsistent FrameOfReferenceUID")
            slices.append(_read_slice(path, label, header))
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


def load_dicom_series(directory: str | Path) -> Volume:
    """Load one classic single-frame CT series from files in a directory.

    Returns a Volume with a scalar 3D SimpleITK image and its Grid in LPS mm.
    Slices are sorted by position. Rescaled HU are rounded to the nearest
    integer for int16 storage. Source tags and UIDs are omitted from the result.

    Raises DicomGeometryError for invalid geometry, DicomReadError for I/O
    or decoding failures, and DicomSeriesError for unsupported series.
    """
    return _load_dicom_files(_list_files(Path(directory)))


def _load_dicom_files(paths: list[Path]) -> Volume:
    slices = _read_headers(paths)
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


def _write_nifti(volume: Volume, path: Path) -> None:
    """Write int16 HU and verify the NIfTI header in LPS mm."""
    direction = volume.grid.direction
    if not np.allclose(
        direction.T @ direction, np.eye(3), rtol=0, atol=_DIRECTION_ATOL
    ):
        raise DicomGeometryError(
            "The NIfTI writer cannot preserve the non-orthogonal CT grid"
        )
    reader_factory: Callable[[], _ImageHeaderReader] = sitk.ImageFileReader
    reader = reader_factory()
    try:
        sitk.WriteImage(volume.image, str(path))
        reader.SetFileName(str(path))
        reader.ReadImageInformation()
    except RuntimeError as error:
        raise DicomReadError(
            "Cannot write or read back 00_input/volume.nii.gz"
        ) from error
    # Inspect the saved header without allocating a second full CT volume.
    source: _ImageGetters = volume.image
    if reader.GetPixelID() != sitk.sitkInt16:
        raise DicomReadError("The saved NIfTI volume is not scalar int16 HU")
    if (
        reader.GetSize() != source.GetSize()
        or not np.allclose(
            reader.GetOrigin(), source.GetOrigin(), rtol=0, atol=_POSITION_ATOL_MM
        )
        or not np.allclose(
            reader.GetSpacing(), source.GetSpacing(), rtol=0, atol=_POSITION_ATOL_MM
        )
        or not np.allclose(
            reader.GetDirection(), source.GetDirection(), rtol=0, atol=_DIRECTION_ATOL
        )
    ):
        raise DicomGeometryError("The saved NIfTI volume changes the CT grid")


def import_dicom_series(
    directory: str | Path, *, root: str | Path = "cases"
) -> CaseDirectory:
    """Create a pseudonymous case and publish its scalar int16 CT in LPS mm.

    The manifest identifies the published NIfTI run. A copy of the imported
    volume is also available at 00_input/volume.nii.gz. Sources are read only.
    Raises DicomSeriesError for invalid or unsupported input, including a
    grid whose direction the NIfTI writer would change. I/O errors propagate.
    """
    paths = _list_files(Path(directory))
    case = CaseDirectory(root=root)

    def write_volume(workspace: Path) -> None:
        _write_nifti(_load_dicom_files(paths), workspace / _VOLUME_FILENAME)

    run_directory = case.run_stage(
        "00_input",
        write_volume,
        version="2",
        inputs={f"file_{index}": path for index, path in enumerate(paths, start=1)},
        parameters={},
    )
    input_directory = run_directory.parent
    # Install the copy in the fresh case only after it has been fully written.
    with TemporaryDirectory(prefix=".volume-", dir=input_directory) as temporary:
        temporary_volume = Path(temporary) / _VOLUME_FILENAME
        with (
            (run_directory / _VOLUME_FILENAME).open("rb") as source,
            temporary_volume.open("wb") as destination,
        ):
            copyfileobj(source, destination)
            destination.flush()
            os.fsync(destination.fileno())
        temporary_volume.rename(input_directory / _VOLUME_FILENAME)
    return case
