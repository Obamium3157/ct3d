from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from pydicom import dcmread
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from ct3d.io.dicom_loader import (
    DicomGeometryError,
    DicomReadError,
    DicomSeriesError,
    load_dicom_series,
)


@pytest.fixture
def series(tmp_path: Path) -> Path:
    series_uid, frame_uid = generate_uid(), generate_uid()
    # File names and InstanceNumber run backwards relative to physical order.
    for z, filename in enumerate(("z.dcm", "m.dcm", "a.dcm")):
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(tmp_path / filename, {}, file_meta=meta)
        ds.SOPClassUID = meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = frame_uid
        ds.Modality = "CT"
        ds.PatientName = "TEST"
        ds.PatientID = "TEST"
        ds.PatientBirthDate = ""
        ds.ImageOrientationPatient = [0, 1, 0, 0, 0, -1]
        ds.ImagePositionPatient = [13 - z * 2.5, 20, -40]
        ds.PixelSpacing = [0.8, 0.6]
        ds.SliceThickness = 2.0
        ds.InstanceNumber = 3 - z
        ds.Rows, ds.Columns = 2, 4
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.RescaleIntercept = -1024
        ds.RescaleSlope = z + 1
        ds.PixelData = (np.arange(8, dtype="<u2") + z * 100).tobytes()
        ds.save_as(tmp_path / filename, enforce_file_format=True)
    return tmp_path


def test_load_dicom_series_preserves_geometry_and_hu(series: Path) -> None:
    (series / "notes.txt").write_text("synthetic CT", encoding="utf-8")
    (series / "z.dcm").rename(series / "slice")
    volume = load_dicom_series(series)
    image = volume.image

    assert isinstance(image, sitk.Image)
    assert image.GetSize() == (4, 2, 3)
    assert image.GetSpacing() == pytest.approx((0.6, 0.8, 2.5))
    assert image.GetOrigin() == (13, 20, -40)
    assert image.GetDirection() == (0, 0, -1, 1, 0, 0, 0, -1, 0)
    assert volume.grid.spacing == pytest.approx((2.5, 0.8, 0.6))
    assert volume.grid.index_to_physical((2, 1, 3)) == pytest.approx((8, 21.8, -40.8))
    # SimpleITK returns the pixels in NumPy (z, y, x) order.
    voxels = sitk.GetArrayFromImage(image)
    assert voxels.dtype == np.int16
    expected = [
        (np.arange(8).reshape((2, 4)) + z * 100) * (z + 1) - 1024 for z in range(3)
    ]
    np.testing.assert_array_equal(voxels, expected)
    assert image.GetMetaDataKeys() == ()


def test_load_dicom_series_preserves_regular_slice_offset(series: Path) -> None:
    for index, name in enumerate(("z.dcm", "m.dcm", "a.dcm")):
        path = series / name
        ds = dcmread(path)
        ds.ImagePositionPatient[1] = 20 + 0.25 * index
        ds.save_as(path)
    volume = load_dicom_series(series)
    assert volume.grid.index_to_physical((2, 0, 0)) == pytest.approx((8, 20.5, -40))


@pytest.mark.parametrize(
    "tag", ["PixelSpacing", "ImageOrientationPatient", "ImagePositionPatient"]
)
def test_missing_geometry_tag(series: Path, tag: str) -> None:
    path = series / "m.dcm"
    ds = dcmread(path)
    delattr(ds, tag)
    ds.save_as(path)

    with pytest.raises(DicomGeometryError, match=tag):
        load_dicom_series(series)


@pytest.mark.parametrize(
    ("tag", "value", "message"),
    [
        ("PixelSpacing", [0.8, 0.7], "inconsistent PixelSpacing"),
        (
            "ImageOrientationPatient",
            [0, 1, 0, 0, 0, 1],
            "inconsistent ImageOrientation",
        ),
        ("ImagePositionPatient", [13, 20, -40], "duplicate slice"),
        ("ImagePositionPatient", [10, 20, -40], "irregular slice positions"),
    ],
)
def test_inconsistent_geometry(
    series: Path, tag: str, value: list[float], message: str
) -> None:
    path = series / "m.dcm"
    ds = dcmread(path)
    setattr(ds, tag, value)
    ds.save_as(path)

    with pytest.raises(DicomGeometryError, match=message):
        load_dicom_series(series)


def test_load_rejects_mixed_series(series: Path) -> None:
    path = series / "m.dcm"
    ds = dcmread(path)
    ds.SeriesInstanceUID = generate_uid()
    ds.save_as(path)

    with pytest.raises(DicomSeriesError, match="multiple SeriesInstanceUIDs"):
        load_dicom_series(series)


def test_failed_pixel_decode_reports_ordinal_without_path(series: Path) -> None:
    path = series / "m.dcm"
    ds = dcmread(path)
    del ds.PixelData
    ds.save_as(path)

    with pytest.raises(DicomReadError, match="file #2: cannot decode pixels") as error:
        load_dicom_series(series)
    assert str(path) not in str(error.value)


def test_empty_and_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(DicomSeriesError, match="No DICOM CT series"):
        load_dicom_series(tmp_path)
    with pytest.raises(DicomReadError, match="Cannot list"):
        load_dicom_series(tmp_path / "missing")


def test_one_slice_has_no_measured_slice_spacing(series: Path) -> None:
    (series / "a.dcm").unlink()
    (series / "m.dcm").unlink()

    with pytest.raises(DicomGeometryError, match="At least two slices"):
        load_dicom_series(series)


def test_load_rejects_burned_in_annotations(series: Path) -> None:
    path = series / "m.dcm"
    ds = dcmread(path)
    ds.BurnedInAnnotation = "YES"
    ds.save_as(path)

    with pytest.raises(DicomSeriesError, match="containing annotations"):
        load_dicom_series(series)
