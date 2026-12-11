"""Read a classic single-frame CT series into a volume in LPS millimetres."""

import os
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, RLock
from typing import Protocol

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from pydicom import config, dcmread
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.pixels.utils import pixel_array
from pydicom.uid import UID, CTImageStorage, MediaStorageDirectoryStorage

from ct3d.core.cancellation import check_cancelled
from ct3d.core.case import CaseDirectory
from ct3d.core.grid import Grid, _ImageGetters
from ct3d.core.models import Volume, VolumeMetadata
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


@dataclass(repr=False)
class _Study:
    replacements: dict[UID, UID] = field(default_factory=dict)
    study: UID | None = None
    series: set[UID] = field(default_factory=set)
    instances: set[UID] = field(default_factory=set)

    def accept(self, header: Dataset, first: bool, label: str) -> None:
        study = header.get("StudyInstanceUID")
        if not study or (self.study is not None and study != self.study):
            raise DicomSeriesError(f"{label}: missing or mixed StudyInstanceUID")
        self.study = study
        if first:
            if header.SeriesInstanceUID in self.series:
                raise DicomSeriesError(f"{label}: repeated SeriesInstanceUID")
            self.series.add(header.SeriesInstanceUID)
        instance = header.get("SOPInstanceUID")
        if not instance or instance in self.instances:
            raise DicomSeriesError(f"{label}: missing or duplicate SOPInstanceUID")
        self.instances.add(instance)


def _read_headers(
    paths: list[Path], cancelled: Event | None, study: _Study | None = None
) -> list[_Slice]:
    slices: list[_Slice] = []
    uid_map: dict[UID, UID] = {} if study is None else study.replacements
    series_uid = frame_uid = None
    for number, path in enumerate(paths, start=1):
        check_cancelled(cancelled)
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
            if study is not None:
                study.accept(header, not slices, label)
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


def load_dicom_series(
    directory: str | Path, *, cancelled: Event | None = None
) -> Volume:
    """Load one classic single-frame CT series from files in a directory.

    Returns a Volume with a scalar 3D SimpleITK image and its Grid in LPS mm.
    Slices are sorted by position. Rescaled HU are rounded to the nearest
    integer for int16 storage. Source tags and UIDs are omitted from the result.

    Raises DicomGeometryError for invalid geometry, DicomReadError for I/O
    or decoding failures, DicomSeriesError for unsupported series and
    CancelledError on cancellation.
    """
    check_cancelled(cancelled)
    return _load_dicom_files(_list_files(Path(directory)), cancelled)


def _load_dicom_files(paths: list[Path], cancelled: Event | None) -> Volume:
    slices = _read_headers(paths, cancelled)
    check_cancelled(cancelled)
    step = _sort_slices(slices)
    first = slices[0]
    # NumPy stores the volume as (z, y, x), SimpleITK geometry uses (x, y, z).
    voxels = np.empty((len(slices), *first.shape), dtype=np.int16)
    for index, item in enumerate(slices):
        check_cancelled(cancelled)
        voxels[index] = _read_pixels(item)
    check_cancelled(cancelled)
    image = sitk.GetImageFromArray(voxels)
    geometry: _ImageGeometrySetters = image
    spacing_z = float(np.linalg.norm(step))
    geometry.SetSpacing((*first.spacing[::-1], spacing_z))
    geometry.SetOrigin(tuple(first.position))
    geometry.SetDirection(
        tuple(np.column_stack((*first.orientation, step / spacing_z)).ravel())
    )
    return Volume(image)


def _check_nifti_grid(
    source: Grid, image: _ImageGetters, *, error_message: str
) -> None:
    try:
        saved = Grid.from_image(image)
    except ValueError:
        raise DicomGeometryError(error_message) from None
    if not source.is_close(
        saved, position_atol_mm=_POSITION_ATOL_MM, direction_atol=_DIRECTION_ATOL
    ):
        raise DicomGeometryError(error_message)


def _write_nifti(volume: Volume, path: Path) -> Grid:
    """Write int16 HU, verify the NIfTI header and return the source grid in LPS mm."""
    grid = volume.grid
    direction = grid.direction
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
    if reader.GetPixelID() != sitk.sitkInt16:
        raise DicomReadError("The saved NIfTI volume is not scalar int16 HU")
    _check_nifti_grid(
        grid, reader, error_message="The saved NIfTI volume changes the CT grid"
    )
    return grid


def import_dicom_series(
    directory: str | Path,
    *,
    root: str | Path = "cases",
    profile: str | None = None,
    case: CaseDirectory | None = None,
    cancelled: Event | None = None,
) -> CaseDirectory:
    """Publish scalar int16 CT in LPS mm in a new or preinitialized empty case.

    The manifest identifies the published NIfTI run. A copy of the imported
    volume is also available at 00_input/volume.nii.gz. Sources are read only.
    The optional processing profile is recorded as provenance for this run.
    When `case` is absent, a new pseudonymous case is created under `root`.
    Raises DicomSeriesError for invalid or unsupported input, including a
    grid whose direction the NIfTI writer would change, and ValueError for
    a case that already has published stages. I/O errors propagate.
    Raises CancelledError on cancellation. A run already published in
    the manifest remains available if cancellation interrupts the copy.
    """
    check_cancelled(cancelled)
    paths = _list_files(Path(directory))
    if case is None:
        case = CaseDirectory(root=root)
    elif case.read_manifest().stages:
        raise ValueError("DICOM import requires a case without published stages")

    def write_volume(workspace: Path) -> Grid:
        volume = _load_dicom_files(paths, cancelled)
        check_cancelled(cancelled)
        return _write_nifti(volume, workspace / _VOLUME_FILENAME)

    run_directory = case.run_stage(
        "00_input",
        write_volume,
        version="3",
        inputs={f"file_{index}": path for index, path in enumerate(paths, start=1)},
        parameters={},
        profile=profile,
        cancelled=cancelled,
    )
    input_directory = run_directory.parent
    check_cancelled(cancelled)
    # Install the copy in the fresh case only after it has been fully written.
    with TemporaryDirectory(prefix=".volume-", dir=input_directory) as temporary:
        temporary_volume = Path(temporary) / _VOLUME_FILENAME
        with (
            (run_directory / _VOLUME_FILENAME).open("rb") as source,
            temporary_volume.open("wb") as destination,
        ):
            while block := source.read(1024 * 1024):
                check_cancelled(cancelled)
                destination.write(block)
            destination.flush()
            os.fsync(destination.fileno())
        check_cancelled(cancelled)
        temporary_volume.rename(input_directory / _VOLUME_FILENAME)
    return case


def load_case_volume(case: CaseDirectory) -> Volume:
    """Reload the current imported CT volume, with geometry in LPS mm.

    Check the NIfTI against the manifest and restore the original precision.
    Legacy imported runs use the NIfTI geometry. Raises DicomReadError for
    missing or invalid CT data and DicomGeometryError for invalid geometry
    or a mismatch. Manifest errors propagate.
    """
    manifest = case.read_manifest()
    history = manifest.stages.get("00_input")
    if history is None:
        raise DicomReadError("The case has no published CT volume")
    run = next(run for run in history.runs if run.run_id == history.current)
    if _VOLUME_FILENAME not in run.outputs:
        raise DicomReadError("The current input run has no published CT volume")
    path = case.path / "00_input" / run.run_id / _VOLUME_FILENAME
    try:
        image = sitk.ReadImage(str(path))
        volume = Volume(image, VolumeMetadata(case_id=manifest.case_id))
    except (RuntimeError, ValueError):
        raise DicomReadError("Cannot load the published int16 CT volume") from None

    if run.geometry is None:
        try:
            Grid.from_image(image)
        except ValueError:
            raise DicomGeometryError("The saved NIfTI grid is invalid") from None
    else:
        grid = run.geometry.to_grid()
        _check_nifti_grid(
            grid, image, error_message="The saved NIfTI grid differs from the manifest"
        )
        geometry: _ImageGeometrySetters = image
        # SimpleITK spacing is in (x, y, z) order, unlike Grid.spacing.
        geometry.SetSpacing(grid.spacing[::-1])
        geometry.SetOrigin(grid.origin)
        geometry.SetDirection(tuple(grid.direction.ravel()))
    return volume
