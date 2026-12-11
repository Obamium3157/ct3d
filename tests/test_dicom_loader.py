import json
from hashlib import sha256
from logging import DEBUG
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from pydicom import dcmread
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from ct3d.core.case import CaseDirectory
from ct3d.core.models import Volume
from ct3d.io.anonymize import anonymize_ct_header
from ct3d.io.dicom_loader import (
    DicomGeometryError,
    DicomReadError,
    DicomSeriesError,
    import_dicom_series,
    load_case_volume,
    load_dicom_series,
)


@pytest.fixture
def series(tmp_path: Path) -> Path:
    directory = tmp_path / "source"
    directory.mkdir()
    study_uid, series_uid, frame_uid = (generate_uid() for _ in range(3))
    # File names and InstanceNumber run backwards relative to physical order.
    for z, filename in enumerate(("z.dcm", "m.dcm", "a.dcm")):
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(directory / filename, {}, file_meta=meta)
        ds.SOPClassUID = meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = study_uid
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
        ds.save_as(directory / filename, enforce_file_format=True)
    return directory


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


def test_anonymize_header_filters_phi_and_remaps_uids(series: Path) -> None:
    first, second = (dcmread(series / filename) for filename in ("z.dcm", "m.dcm"))
    first.PatientBirthDate = "19000101"
    first.AccessionNumber = "PHI_MARKER"
    first.InstitutionName = "PHI_MARKER"
    first.StudyDescription = "PHI_MARKER"
    first.add_new((0x0011, 0x0010), "LO", "TEST")
    first.add_new((0x0011, 0x1010), "LO", "PHI_MARKER")
    nested = Dataset()
    nested.PatientID = "PHI_MARKER"
    first.RequestAttributesSequence = [nested]

    uid_map = {}
    clean = anonymize_ct_header(first, uid_map)
    other = anonymize_ct_header(second, uid_map)
    assert not hasattr(clean, "file_meta")
    assert not any(element.tag.is_private or element.VR == "SQ" for element in clean)
    for tag in (
        "PatientName",
        "PatientID",
        "PatientBirthDate",
        "AccessionNumber",
        "InstitutionName",
        "StudyDescription",
        "PixelData",
    ):
        assert tag not in clean
        assert tag in first
    for tag in ("StudyInstanceUID", "SeriesInstanceUID", "FrameOfReferenceUID"):
        assert clean[tag].value.is_valid
        assert clean[tag].value != first[tag].value
        assert clean[tag].value == other[tag].value
        assert clean[tag].value != anonymize_ct_header(first, {})[tag].value
    assert clean.SOPInstanceUID.is_valid
    assert clean.SOPInstanceUID not in (first.SOPInstanceUID, other.SOPInstanceUID)
    assert clean.SOPClassUID == CTImageStorage
    assert clean.ImagePositionPatient == first.ImagePositionPatient


def test_import_publishes_only_anonymized_volume(
    series: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    filename = series / "PHI_MARKER.dcm"
    (series / "z.dcm").rename(filename)
    ds = dcmread(filename)
    ds.PatientID = "PHI_MARKER"
    ds.save_as(filename)
    (series / "notes.txt").write_text("PHI_MARKER", encoding="utf-8")
    originals = {path: path.read_bytes() for path in series.iterdir()}

    root = tmp_path / "cases"
    with caplog.at_level(DEBUG, logger="pydicom"):
        case = import_dicom_series(series, root=root, profile="debug")
    assert "PHI_MARKER" not in caplog.text
    manifest = case.read_manifest()
    assert manifest.case_id == case.path.name
    assert manifest.case_id.startswith("case_")
    assert import_dicom_series(series, root=root).path != case.path
    assert {path: path.read_bytes() for path in series.iterdir()} == originals

    stage = manifest.stages["00_input"]
    run = stage.runs[0]
    assert stage.current == run.run_id
    assert run.outputs == ["volume.nii.gz"]
    assert run.profile == "debug"
    assert run.input_hashes == {
        f"file_{index}": sha256(originals[path]).hexdigest()
        for index, path in enumerate(sorted(originals), start=1)
    }
    assert "PHI_MARKER" not in manifest.model_dump_json()
    assert ds.SeriesInstanceUID not in manifest.model_dump_json()
    volume_path = case.path / "00_input" / run.run_id / "volume.nii.gz"
    fixed_path = case.path / "00_input" / "volume.nii.gz"
    assert fixed_path.read_bytes() == volume_path.read_bytes()
    assert {path for path in case.path.rglob("*") if path.is_file()} == {
        case.path / "manifest.json",
        case.path / ".manifest.lock",
        volume_path,
        fixed_path,
    }

    image = sitk.ReadImage(str(volume_path))
    expected = load_dicom_series(series).image
    assert image.GetOrigin() == pytest.approx(expected.GetOrigin())
    assert image.GetSpacing() == pytest.approx(expected.GetSpacing())
    assert image.GetDirection() == pytest.approx(expected.GetDirection())
    assert image.GetPixelID() == sitk.sitkInt16
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(image), sitk.GetArrayFromImage(expected)
    )
    metadata = " ".join(image.GetMetaData(key) for key in image.GetMetaDataKeys())
    assert "PHI_MARKER" not in metadata
    assert ds.SeriesInstanceUID not in metadata


def test_case_reload_restores_exact_lps_grid(series: Path, tmp_path: Path) -> None:
    expected = load_dicom_series(series)
    root = tmp_path / "cases"
    case = import_dicom_series(series, root=root, profile="standard")
    reopened = CaseDirectory(case.path.name, root=root)
    run = reopened.read_manifest().stages["00_input"].runs[0]
    assert run.geometry is not None
    assert run.geometry.to_grid() == expected.grid
    assert run.profile == "standard"

    volume = load_case_volume(reopened)
    assert volume.grid == expected.grid
    assert volume.metadata.case_id == case.path.name
    assert volume.grid.index_to_physical((2, 1, 3)) == pytest.approx((8, 21.8, -40.8))
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(volume.image), sitk.GetArrayFromImage(expected.image)
    )


def test_case_reload_migrates_v1_manifest(series: Path, tmp_path: Path) -> None:
    root = tmp_path / "cases"
    case = import_dicom_series(series, root=root, profile="cpu")
    manifest_path = case.path / "manifest.json"
    legacy = json.loads(manifest_path.read_bytes())
    legacy["schema_version"] = 1
    record = legacy["stages"]["00_input"]["runs"][0]
    del record["geometry"]
    legacy_json = json.dumps(legacy).encode()
    manifest_path.write_bytes(legacy_json)

    reopened = CaseDirectory(case.path.name, root=root)
    migrated = reopened.read_manifest()
    assert migrated.schema_version == 2
    run = migrated.stages["00_input"].runs[0]
    assert run.geometry is None
    assert run.profile == "cpu"
    assert run.input_hashes == record["input_hashes"]
    assert run.cache_key == record["cache_key"]
    assert manifest_path.read_bytes() == legacy_json
    assert load_case_volume(reopened).grid.index_to_physical(
        (2, 1, 3)
    ) == pytest.approx((8, 21.8, -40.8))


def test_case_reload_rejects_mismatched_geometry(
    series: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = import_dicom_series(series, root=tmp_path / "cases")
    read_image = sitk.ReadImage

    def read_shifted_volume(path: str) -> sitk.Image:
        image = read_image(path)
        image.SetOrigin((0, 0, 0))
        return image

    monkeypatch.setattr(sitk, "ReadImage", read_shifted_volume)
    with pytest.raises(DicomGeometryError, match="grid differs from the manifest"):
        load_case_volume(case)


def test_dicom_conversion_preserves_hu_and_grid_at_fixed_path(
    series: Path, tmp_path: Path
) -> None:
    case = import_dicom_series(series, root=tmp_path / "cases")
    image = sitk.ReadImage(str(case.path / "00_input" / "volume.nii.gz"))
    assert image.GetPixelID() == sitk.sitkInt16
    assert image.GetSize() == (4, 2, 3)
    assert image.GetDirection() == pytest.approx((0, 0, -1, 1, 0, 0, 0, -1, 0))
    grid = Volume(image).grid
    assert grid.spacing == pytest.approx((2.5, 0.8, 0.6))
    assert grid.index_to_physical((0, 0, 0)) == pytest.approx((13, 20, -40))
    assert grid.index_to_physical((2, 1, 3)) == pytest.approx((8, 21.8, -40.8))
    # SimpleITK returns the pixels in NumPy (z, y, x) order.
    expected_hu = np.array(
        [
            np.arange(8).reshape((2, 4)) - 1024,
            np.arange(8).reshape((2, 4)) * 2 - 824,
            np.arange(8).reshape((2, 4)) * 3 - 424,
        ],
        dtype=np.int16,
    )
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), expected_hu)


def test_dicom_conversion_rejects_changed_nifti_header(
    series: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_image = sitk.WriteImage

    def write_with_shifted_origin(image: sitk.Image, path: str) -> None:
        shifted = sitk.Image(image)
        shifted.SetOrigin((0, 0, 0))
        write_image(shifted, path)

    monkeypatch.setattr(sitk, "WriteImage", write_with_shifted_origin)
    root = tmp_path / "cases"
    with pytest.raises(
        DicomGeometryError, match="saved NIfTI volume changes the CT grid"
    ):
        import_dicom_series(series, root=root)
    assert not list(root.rglob("*.nii.gz"))


def test_import_does_not_publish_a_grid_changed_by_nifti(
    series: Path, tmp_path: Path
) -> None:
    for index, name in enumerate(("z.dcm", "m.dcm", "a.dcm")):
        path = series / name
        ds = dcmread(path)
        ds.ImagePositionPatient[1] = 20 + 0.25 * index
        ds.save_as(path)
    root = tmp_path / "cases"
    with pytest.raises(DicomGeometryError, match="cannot preserve"):
        import_dicom_series(series, root=root)
    assert not list(root.rglob("*.nii.gz"))


def test_invalid_uid_is_not_reported(
    series: Path, caplog: pytest.LogCaptureFixture, recwarn: pytest.WarningsRecorder
) -> None:
    path = series / "m.dcm"
    uid = dcmread(path).StudyInstanceUID.encode("ascii")
    marker = b"PHI_MARKER".ljust(len(uid), b"X")
    path.write_bytes(path.read_bytes().replace(uid, marker))
    with caplog.at_level(DEBUG, logger="pydicom"):
        with pytest.raises(DicomReadError, match="file #2") as exc:
            load_dicom_series(series)
    assert "PHI_MARKER" not in str(exc.value)
    assert "PHI_MARKER" not in caplog.text
    assert all("PHI_MARKER" not in str(warning.message) for warning in recwarn)


def test_study_phases(series: Path, tmp_path: Path) -> None:
    from ct3d.io.study import import_study

    phases = {"venous": series}
    for phase in ("arterial", "delayed", "noncontrast"):
        folder = tmp_path / phase
        folder.mkdir()
        phases[phase] = folder
        uid = generate_uid()
        for path in series.iterdir():
            ds = dcmread(path)
            ds.SeriesInstanceUID = uid
            ds.SOPInstanceUID = generate_uid()
            ds.save_as(folder / path.name, enforce_file_format=True)
    (series / "case_old").mkdir()
    (series / "case_old" / "bad.dcm").write_bytes(b"bad")
    case = CaseDirectory(root=tmp_path / "cases")
    folder = import_study(case, phases)
    assert load_case_volume(case).grid == load_dicom_series(series).grid
    assert len(list(folder.glob("*.nii.gz"))) == 4
    assert ds.StudyInstanceUID not in (case.path / "manifest.json").read_text()
    (series / "a.dcm").rename(series / "zz.dcm")
    assert import_study(case, phases) == folder
    assert len(case.read_manifest().stages["00_input"].runs) == 1
    with pytest.raises(DicomSeriesError, match="SeriesInstanceUID"):
        import_study(case, dict(phases, arterial=series))
    with pytest.raises(DicomSeriesError, match="phase"):
        import_study(case, {"unknown": series})
    path = phases["arterial"] / "m.dcm"
    ds = dcmread(path)
    ds.StudyInstanceUID = generate_uid()
    ds.save_as(path)
    with pytest.raises(DicomSeriesError, match="StudyInstanceUID"):
        import_study(case, phases)
    assert case.read_manifest().stages["00_input"].current == folder.name


def test_study_duplicate_and_gap(series: Path, tmp_path: Path) -> None:
    from ct3d.io.study import import_study

    case = CaseDirectory(root=tmp_path / "cases")
    ds = dcmread(series / "a.dcm")
    ds.ImagePositionPatient = [5.5, 20, -40]
    ds.save_as(series / "extra.dcm")
    with pytest.raises(DicomSeriesError, match="SOPInstanceUID"):
        import_study(case, {"arterial": series})
    ds.SOPInstanceUID = generate_uid()
    ds.save_as(series / "extra.dcm", enforce_file_format=True)
    (series / "m.dcm").unlink()
    with pytest.raises(DicomGeometryError, match="irregular"):
        import_study(case, {"arterial": series})
    assert not case.read_manifest().stages
