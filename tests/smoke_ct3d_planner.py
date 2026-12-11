"""Exercise the registered module in a fresh Slicer process with --testing."""

import traceback
from concurrent.futures import CancelledError
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import slicer
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
from qt import QApplication, Qt, QTimer
from vtk import (
    vtkMatrix4x4,
    vtkOBJReader,
    vtkPolyData,
    vtkSTLReader,
    vtkXMLPolyDataReader,
)
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy


def write_dicom_series(directory: Path, pixels: np.ndarray) -> None:
    """Write a synthetic CT series with filenames reversed from slice order."""
    directory.mkdir()
    series_uid = generate_uid()
    for z, plane in enumerate(pixels):
        path = directory / f"{len(pixels) - z}.dcm"
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(path, {}, file_meta=meta)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.SeriesInstanceUID = series_uid
        ds.Modality = "CT"
        ds.ImageOrientationPatient = [0, 1, 0, 0, 0, -1]
        ds.ImagePositionPatient = [13 - z * 2.5, 20, -40]
        ds.PixelSpacing = [0.8, 0.6]
        ds.Rows, ds.Columns = plane.shape
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleIntercept = 0
        ds.RescaleSlope = 1
        ds.PixelData = plane.astype("<i2").tobytes()
        ds.save_as(path, enforce_file_format=True)


def wait_for_import(widget) -> None:
    deadline = monotonic() + 10
    while not widget.dicom_button.enabled and monotonic() < deadline:
        slicer.app.processEvents()
        sleep(0.01)
    assert widget.dicom_button.enabled
    assert widget.nifti_button.enabled


def choose_edit_version(widget, version: str) -> None:
    def select() -> None:
        dialog = QApplication.activeModalWidget()
        dialog.setTextValue(version)
        dialog.accept()

    QTimer.singleShot(0, select)
    widget.load_edits_button.click()
    wait_for_import(widget)


def check_pipeline(widget, source: Path, root: Path) -> None:
    advance = Event()
    release = Event()
    mask = root / "case_example" / "01_segmentation" / "run" / "auto_labels.nii.gz"

    from ct3d.pipeline import PipelineMessage

    def run_pipeline(
        path, dicom, output, config, profile, cancelled, progress, message
    ):
        assert (path, dicom, output, profile) == (source, False, root, "cpu")
        assert config.profiles.cpu.device == "cpu"
        progress("00_input")
        assert advance.wait(5)
        progress("00_preparation")
        progress("01_segmentation")
        message(PipelineMessage("warning", "Synthetic warning"))
        assert release.wait(5)
        assert not cancelled.is_set()
        return mask

    def wait_for_stage(title: str) -> None:
        deadline = monotonic() + 4
        while title not in widget.pipeline_status.text and monotonic() < deadline:
            slicer.app.processEvents()
            sleep(0.01)
        assert title in widget.pipeline_status.text

    with patch.object(widget.logic, "run_pipeline", side_effect=run_pipeline):
        with patch("qt.QFileDialog") as dialog:
            dialog.getOpenFileName.return_value = str(source)
            dialog.getExistingDirectory.return_value = str(root)
            widget.pipeline_nifti_button.click()
            widget.pipeline_profile.setCurrentIndex(
                widget.pipeline_profile.findText("cpu")
            )
            assert widget.pipeline_button.enabled
            widget.pipeline_button.click()
        try:
            assert not widget.pipeline_button.enabled
            assert widget.cancel_import_button.visible
            assert widget.pipeline_progress.visible
            wait_for_stage("Импорт КТ")
            assert widget.pipeline_progress.value == 0
            advance.set()
            wait_for_stage("Автоматическая сегментация")
            assert widget.pipeline_progress.value == 2
            assert "Synthetic warning" in widget.pipeline_warnings.text
        finally:
            advance.set()
            release.set()
            wait_for_import(widget)
        assert widget.pipeline_button.enabled
        assert str(mask) in widget.pipeline_status.text
        assert widget.pipeline_progress.value == widget.pipeline_progress.maximum == 3
        assert widget.pipeline_warnings.visible

    released = Event()

    def cancelled_pipeline(
        path, dicom, output, config, profile, cancelled, progress, message
    ):
        progress("00_preparation")
        assert cancelled.wait(5)
        assert released.wait(5)
        raise CancelledError

    with (
        patch.object(widget.logic, "run_pipeline", side_effect=cancelled_pipeline),
        patch("qt.QFileDialog") as dialog,
    ):
        dialog.getExistingDirectory.return_value = str(root)
        widget.pipeline_button.click()
        try:
            wait_for_stage("Подготовка")
            QTimer.singleShot(0, widget.cancel_import_button.click)
            wait_for_stage("Отмена обработки")
            assert not widget.pipeline_button.enabled
        finally:
            released.set()
            wait_for_import(widget)
        assert widget.pipeline_status.text == "Обработка отменена."
        assert widget.pipeline_button.enabled

    with patch("qt.QFileDialog") as dialog:
        dialog.getOpenFileName.return_value = str(root / "missing.nii")
        dialog.getExistingDirectory.return_value = str(root)
        widget.pipeline_nifti_button.click()
        widget.pipeline_button.click()
        wait_for_import(widget)
    assert widget.pipeline_error.visible
    assert not widget.pipeline_warnings.visible
    assert widget.pipeline_progress.value == 0
    assert "Импорт КТ" in widget.pipeline_status.text
    log_path = Path(widget.pipeline_error.text.splitlines()[-1])
    assert "ERROR 00_input:" in log_path.read_text(encoding="utf-8")


def check_import(
    widget, path: Path, pixels: np.ndarray, affine, *, dicom: bool
) -> None:
    layout = slicer.app.layoutManager()
    layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpRedSliceView)
    before = widget.volume_selector.currentNode()
    with patch("qt.QFileDialog") as dialog:
        if dicom:
            dialog.getExistingDirectory.return_value = str(path)
            widget.dicom_button.click()
            dialog.getExistingDirectory.assert_called_once()
        else:
            dialog.getOpenFileName.return_value = str(path)
            widget.nifti_button.click()
            dialog.getOpenFileName.assert_called_once()
    assert not widget.dicom_button.enabled
    wait_for_import(widget)

    volume = widget.volume_selector.currentNode()
    assert volume is not None and volume != before, (
        widget._import_cancelled,
        widget.volume_selector.nodeCount(),
        widget.logic.getParameterNode().volume,
    )
    assert widget.logic.getParameterNode().volume == volume
    np.testing.assert_array_equal(slicer.util.arrayFromVolume(volume), pixels)
    matrix = vtkMatrix4x4()
    volume.GetIJKToRASMatrix(matrix)
    np.testing.assert_allclose(
        slicer.util.arrayFromVTKMatrix(matrix), affine, atol=1e-6
    )

    assert layout.layout == slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView
    for color, orientation in (
        ("Red", "Axial"),
        ("Yellow", "Sagittal"),
        ("Green", "Coronal"),
    ):
        view = layout.sliceWidget(color)
        assert view.isVisible()
        assert view.mrmlSliceNode().GetOrientation() == orientation
        assert view.mrmlSliceCompositeNode().GetBackgroundVolumeID() == volume.GetID()
        assert not view.mrmlSliceCompositeNode().GetLabelVolumeID()


def check_exports(widget, case, directory, pixels, node) -> None:
    directory.mkdir()
    before = case.read_manifest()
    translation_lps = np.array([-12.5, 0, 0])
    ct_matrix = vtkMatrix4x4()
    widget.volume_selector.currentNode().GetIJKToRASMatrix(ct_matrix)
    ijk_to_ras = slicer.util.arrayFromVTKMatrix(ct_matrix)

    def check_meshes(folder, extension, reader_type):
        paths = sorted(folder.glob(f"*.{extension}"))
        assert len(paths) == 2
        for label, path in zip((1, 20), paths, strict=True):
            assert path.stem.endswith(f"-label-{label}")
            reader = reader_type()
            reader.SetFileName(str(path))
            reader.Update()
            exported = reader.GetOutput()
            local = vtkPolyData()
            assert node.GetClosedSurfaceRepresentation(str(label), local)
            assert exported.GetNumberOfPolys() == local.GetNumberOfPolys() > 0
            expected = vtk_to_numpy(local.GetPoints().GetData()) * [-1, -1, 1]
            expected += translation_lps
            actual = vtk_to_numpy(exported.GetPoints().GetData())
            np.testing.assert_allclose(actual.min(0), expected.min(0), atol=1e-5)
            np.testing.assert_allclose(actual.max(0), expected.max(0), atol=1e-5)

    def check_mask(folder):
        mask = sitk.ReadImage(str(folder / "labels.nii.gz"))
        np.testing.assert_array_equal(sitk.GetArrayFromImage(mask), pixels)
        assert mask.GetPixelID() == sitk.sitkInt16
        for index in ((0, 0, 0), (3, 2, 1), (4, 3, 2)):
            expected = (ijk_to_ras @ [*index, 1])[:3] * [-1, -1, 1] + translation_lps
            np.testing.assert_allclose(
                mask.TransformIndexToPhysicalPoint(index), expected, atol=1e-5
            )
        assert (folder / "labels.json").is_file()

    with patch("qt.QFileDialog") as dialog, patch("slicer.util.errorDisplay") as error:
        dialog.getExistingDirectory.return_value = str(directory)
        for extension, reader in (
            ("STL", vtkSTLReader),
            ("OBJ", vtkOBJReader),
            ("VTP", vtkXMLPolyDataReader),
            ("NIfTI", None),
        ):
            previous = set(directory.iterdir())
            widget.export_format.setCurrentIndex(
                widget.export_format.findText(extension)
            )
            widget.export_button.click()
            wait_for_import(widget)
            error.assert_not_called()
            (folder,) = set(directory.iterdir()) - previous
            if reader is None:
                check_mask(folder)
            else:
                check_meshes(folder, extension.lower(), reader)
            assert str(folder) in widget.export_status.text

        assert widget.save_results_button.enabled
        for count in (1, 2):
            widget.save_results_button.click()
            wait_for_import(widget)
            error.assert_not_called()
            folders = list((case.path / "exports").iterdir())
            assert len(folders) == count
            folder = next(p for p in folders if str(p) in widget.export_status.text)
            check_mask(folder)
            check_meshes(folder, "vtp", vtkXMLPolyDataReader)
        segmentation = node.GetSegmentation()
        overlapping = segmentation.AddEmptySegment("overlapping", "small_bowel")
        try:
            slicer.util.updateSegmentBinaryLabelmapFromArray(
                (pixels == 1).astype(np.uint8),
                node,
                overlapping,
                widget.volume_selector.currentNode(),
            )
            widget.save_results_button.click()
            wait_for_import(widget)
            error.assert_called_once()
            assert "перекрытие" in error.call_args.args[0]
            assert set((case.path / "exports").iterdir()) == set(folders)
        finally:
            segmentation.RemoveSegment(overlapping)
    assert case.read_manifest() == before


def check_segmentation(widget, directory: Path, image: sitk.Image) -> None:
    from ct3d.core.case import CaseDirectory
    from ct3d.core.config import load_structures_config
    from ct3d.pipeline import edit_versions

    ct = widget.volume_selector.currentNode()
    scene = slicer.mrmlScene
    transform = scene.AddNewNodeByClass("vtkMRMLLinearTransformNode", "КТ RAS")
    translation = vtkMatrix4x4()
    translation.SetElement(0, 3, 12.5)
    transform.SetMatrixTransformToParent(translation)
    ct.SetAndObserveTransformNodeID(transform.GetID())
    pixels = np.zeros_like(sitk.GetArrayViewFromImage(image))
    pixels[1, 1:3, 1:3] = 1
    pixels[1, 1:3, 3:5] = 20
    mask = sitk.GetImageFromArray(pixels)
    mask.CopyInformation(image)
    # SimpleITK's ROI size and offset are (x, y, z).
    cropped = sitk.RegionOfInterest(mask, (4, 2, 1), (1, 1, 1))
    case = CaseDirectory(root=directory)
    path = case.path / "01_segmentation" / "auto_labels.nii.gz"
    sitk.WriteImage(cropped, str(path))
    layout = slicer.app.layoutManager()
    layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpRedSliceView)
    with patch("qt.QFileDialog") as dialog, patch("slicer.util.errorDisplay") as error:
        dialog.getOpenFileName.return_value = str(path)
        assert widget.segmentation_button.enabled
        widget.segmentation_button.click()
        dialog.getOpenFileName.assert_called_once()
        wait_for_import(widget)
        error.assert_not_called()

    node = widget.logic.getParameterNode().segmentation
    assert node is not None
    assert layout.threeDWidget(0).isVisible()
    display = node.GetDisplayNode()
    assert display.GetVisibility() and display.GetVisibility3D()
    assert display.GetDisplayRepresentationName3D() == "Closed surface"
    assert node.GetParentTransformNode() == transform
    assert node.GetNodeReference(node.GetReferenceImageGeometryReferenceRole()) == ct
    segmentation = node.GetSegmentation()
    assert segmentation.GetNumberOfSegments() == 2
    ct_matrix = vtkMatrix4x4()
    ct.GetIJKToRASMatrix(ct_matrix)
    ijk_to_ras = slicer.util.arrayFromVTKMatrix(ct_matrix)
    config = load_structures_config(
        Path(__file__).resolve().parents[1] / "configs" / "structures.yaml"
    )
    for label, name in ((1, "aorta"), (20, "small_bowel")):
        segment_id = str(label)
        segment = segmentation.GetSegment(segment_id)
        assert segment.GetName() == name
        assert segment.GetLabelValue() == label
        style = config.structures[name]
        if style.color is not None:
            np.testing.assert_allclose(segment.GetColor(), style.color)
        assert display.GetSegmentOpacity3D(segment_id) == (
            1.0 if style.opacity is None else style.opacity
        )
        assert display.GetSegmentVisibility(segment_id)
        assert display.GetSegmentVisibility3D(segment_id)
        mesh = vtkPolyData()
        assert node.GetClosedSurfaceRepresentation(segment_id, mesh)
        assert mesh.GetNumberOfPolys() > 0
        # Compare the surface center with the voxel center in local RAS mm.
        center_xyz = np.argwhere(pixels == label).mean(axis=0)[::-1]
        np.testing.assert_allclose(
            mesh.GetCenter(), (ijk_to_ras @ [*center_xyz, 1])[:3], atol=0.1
        )
        shared = segment.GetRepresentation(segmentation.GetSourceRepresentationName())
        matrix = vtkMatrix4x4()
        shared.GetImageToWorldMatrix(matrix)
        assert shared.GetExtent() == ct.GetImageData().GetExtent()
        np.testing.assert_allclose(
            slicer.util.arrayFromVTKMatrix(matrix),
            slicer.util.arrayFromVTKMatrix(ct_matrix),
            atol=1e-8,
        )
        np.testing.assert_array_equal(
            slicer.util.arrayFromSegmentBinaryLabelmap(node, str(label), ct),
            pixels == label,
        )

    table = widget.segments_table
    assert table.isVisible()
    assert set(table.displayedSegmentIDs()) == {"1", "20"}
    model = table.model()
    proxy = table.sortFilterProxyModel()
    bowel_opacity = display.GetSegmentOpacity3D("20")
    row = table.rowForSegmentID("1")
    opacity = proxy.index(row, model.opacityColumn)
    assert proxy.setData(opacity, "0.35", Qt.EditRole)
    assert display.GetSegmentOpacity3D("1") == 0.35
    assert display.GetSegmentOpacity3D("20") == bowel_opacity
    slicer.app.processEvents()
    eye = table.tableWidget().indexWidget(proxy.index(row, model.visibilityColumn))
    eye.click()
    assert not display.GetSegmentVisibility("1")
    assert display.GetSegmentVisibility("20")
    eye.click()
    assert display.GetSegmentVisibility("1")
    eye.click()

    other_ct = scene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "Другая КТ")
    widget.volume_selector.setCurrentNode(other_ct)
    assert not display.GetVisibility3D()
    assert not table.isVisible()
    widget.volume_selector.setCurrentNode(ct)
    scene.RemoveNode(other_ct)
    assert display.GetVisibility3D()
    assert not display.GetSegmentVisibility("1")

    cropped += 99
    sitk.WriteImage(cropped, str(path))
    with patch("qt.QFileDialog") as dialog, patch("slicer.util.errorDisplay") as error:
        dialog.getOpenFileName.return_value = str(path)
        widget.segmentation_button.click()
        wait_for_import(widget)
        error.assert_called_once()
    assert widget.logic.getParameterNode().segmentation == node
    assert node.GetDisplayNode().GetVisibility()

    scene_path = str(directory / "segmentation-scene.mrb")
    assert slicer.util.saveScene(scene_path)
    slicer.mrmlScene.Clear(0)
    assert slicer.util.loadScene(scene_path)
    restored = widget.logic.getParameterNode().segmentation
    assert restored is not None
    assert table.segmentationNode() == restored
    assert restored.GetDisplayNode().GetSegmentOpacity3D("1") == 0.35
    assert not restored.GetDisplayNode().GetSegmentVisibility("1")
    ct = widget.volume_selector.currentNode()
    assert (
        restored.GetNodeReference(restored.GetReferenceImageGeometryReferenceRole())
        == ct
    )
    for label in (1, 20):
        mesh = vtkPolyData()
        assert restored.GetClosedSurfaceRepresentation(str(label), mesh)
        assert mesh.GetNumberOfPolys() > 0
        np.testing.assert_array_equal(
            slicer.util.arrayFromSegmentBinaryLabelmap(restored, str(label), ct),
            pixels == label,
        )

    changed = np.zeros_like(pixels)
    changed[0, 1:3, 1:3] = 1
    replacement = sitk.GetImageFromArray(changed)
    replacement.CopyInformation(image)
    sitk.WriteImage(replacement, str(path))
    with patch("qt.QFileDialog") as dialog, patch("slicer.util.errorDisplay") as error:
        dialog.getOpenFileName.return_value = str(path)
        widget.segmentation_button.click()
        wait_for_import(widget)
        error.assert_not_called()
    updated = widget.logic.getParameterNode().segmentation
    assert updated != restored
    assert not restored.GetDisplayNode().GetVisibility()
    assert updated.GetDisplayNode().GetVisibility3D()
    assert table.segmentationNode() == updated
    assert set(table.displayedSegmentIDs()) == {"1"}
    mesh = vtkPolyData()
    assert updated.GetClosedSurfaceRepresentation("1", mesh)
    np.testing.assert_allclose(
        mesh.GetCenter(), (ijk_to_ras @ [1.5, 1.5, 0, 1])[:3], atol=0.1
    )
    # Replace the binary labelmap through the logic used by Segment Editor.
    edited = slicer.vtkOrientedImageData()
    edited.SetExtent(ct.GetImageData().GetExtent())
    edited.SetGeometryFromImageToWorldMatrix(ct_matrix)
    edited.GetPointData().SetScalars(
        numpy_to_vtk((pixels == 1).astype(np.uint8).ravel(), deep=True)
    )
    assert slicer.modules.segmentations.logic().SetBinaryLabelmapToSegment(
        edited, updated, "1"
    )
    assert updated.GetClosedSurfaceRepresentation("1", mesh)
    np.testing.assert_allclose(
        mesh.GetCenter(), (ijk_to_ras @ [1.5, 1.5, 1, 1])[:3], atol=0.1
    )

    auto_bytes = path.read_bytes()
    with patch("slicer.util.errorDisplay") as error:
        assert widget.save_edits_button.enabled
        added = updated.GetSegmentation().AddEmptySegment("extra", "small_bowel")
        slicer.util.updateSegmentBinaryLabelmapFromArray(
            (pixels == 1).astype(np.uint8), updated, added, ct
        )
        widget.save_edits_button.click()
        wait_for_import(widget)
        error.assert_called_once()
        assert "перекрытие" in error.call_args.args[0]
        assert not edit_versions(path)
        error.reset_mock()
        slicer.util.updateSegmentBinaryLabelmapFromArray(
            (pixels == 20).astype(np.uint8), updated, added, ct
        )
        widget.save_edits_button.click()
        wait_for_import(widget)
        error.assert_not_called()
        (first,) = edit_versions(path)
        assert first.match("02_edits/*/edits.nrrd")

        updated.GetSegmentation().RemoveSegment("1")
        updated.GetSegmentation().RemoveSegment(added)
        widget.save_edits_button.click()
        wait_for_import(widget)
        error.assert_not_called()
        assert len(edit_versions(path)) == 2
        with patch("qt.QFileDialog") as dialog:
            dialog.getOpenFileName.return_value = str(path)
            widget.segmentation_button.click()
            wait_for_import(widget)
        error.assert_not_called()
        reopened = widget.logic.getParameterNode().segmentation
        assert reopened != updated
        assert reopened.GetSegmentation().GetNumberOfSegments() == 1
        choose_edit_version(widget, "Версия 2")
        error.assert_not_called()
        empty = widget.logic.getParameterNode().segmentation
        assert empty.GetSegmentation().GetNumberOfSegments() == 0
        choose_edit_version(widget, "Версия 1")
        error.assert_not_called()
    restored_edits = widget.logic.getParameterNode().segmentation
    assert restored_edits != updated
    assert restored_edits.GetParentTransformNode() is not None
    for label in (1, 20):
        np.testing.assert_array_equal(
            slicer.util.arrayFromSegmentBinaryLabelmap(restored_edits, str(label), ct),
            pixels == label,
        )
    check_exports(widget, case, directory / "Экспорт", pixels, restored_edits)
    assert path.read_bytes() == auto_bytes


def check_venous_preview(widget, directory: Path, image: sitk.Image) -> None:
    """Exercise the one-series preview and save both layers without a GPU."""
    from ct3d.core.case import CaseDirectory
    from ct3d.multiphase import StudyResult

    volume = directory / "prepared.nii.gz"
    case = CaseDirectory(root=directory)
    organs = case.path / "01_segmentation" / "auto_labels.nii.gz"
    veins = directory / "veins.nii.gz"
    for path, label in ((organs, 21), (veins, 9)):
        pixels = np.zeros_like(sitk.GetArrayViewFromImage(image))
        pixels[1, 1:3, 1:3] = label
        mask = sitk.GetImageFromArray(pixels)
        mask.CopyInformation(image)
        sitk.WriteImage(mask, str(path))
    result = StudyResult("venous", {"venous": volume}, organs, {"venous": veins}, {})
    with (
        patch("ct3d.multiphase.run_study", return_value=result) as run_study,
        patch("ct3d.core.case.CaseDirectory", return_value=case),
        patch("qt.QFileDialog") as dialog,
        patch("slicer.util.errorDisplay") as error,
    ):
        dialog.getExistingDirectory.return_value = str(directory / "dicom")
        widget.veins_button.click()
        wait_for_import(widget)
        error.assert_not_called()
        assert run_study.call_args.args[1] == {"venous": directory / "dicom"}
        assert run_study.call_args.kwargs["require_veins"]
    layout = slicer.app.layoutManager()
    assert layout.layout == slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView
    layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUp3DView)
    widget.show_button.click()
    assert layout.layout == slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView
    scene_path = str(directory / "venous.mrb")
    assert slicer.util.saveScene(scene_path)
    slicer.mrmlScene.Clear(0)
    assert slicer.util.loadScene(scene_path)
    node = widget.logic.getParameterNode().segmentation
    layer = node.GetNodeReference("CT3D.VenousLayer")
    assert widget.vein_export.enabled
    widget.veins_view.click()
    assert not node.GetDisplayNode().GetSegmentVisibility("21")
    assert layer.GetDisplayNode().GetSegmentVisibility("9")
    widget.organs_view.click()
    assert node.GetDisplayNode().GetSegmentVisibility("21")


def run() -> None:
    """Check core imports, module activation, slice layers and MRML persistence."""
    from ct3d.core.config import load_pipeline_config
    from ct3d.pipeline import prepare_working_volume

    config_path = Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml"
    profile = load_pipeline_config(config_path).default_profile
    assert callable(prepare_working_volume)

    module = slicer.app.moduleManager().module("CT3DPlanner")
    assert module is not None
    assert module.title == "CT3D Planner"
    assert "CT3D" in module.categories
    slicer.util.selectModule("CT3DPlanner")
    widget = module.widgetRepresentation().self()
    assert widget.pipeline_profile.currentText == profile
    assert not widget.pipeline_button.enabled
    assert not widget.show_button.enabled

    scene = slicer.mrmlScene
    volume = scene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "Synthetic CT")
    labels = scene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "Synthetic labels")
    for node in (volume, labels):
        slicer.util.updateVolumeFromArray(node, np.zeros((3, 4, 5), dtype=np.int16))

    assert widget.volume_selector.nodeCount() == 1
    assert widget.label_selector.nodeCount() == 1
    widget.volume_selector.setCurrentNode(volume)
    widget.label_selector.setCurrentNode(labels)
    assert widget.show_button.enabled
    widget.show_button.click()
    red = slicer.app.layoutManager().sliceWidget("Red").mrmlSliceCompositeNode()
    assert red.GetBackgroundVolumeID() == volume.GetID()
    assert red.GetLabelVolumeID() == labels.GetID()
    assert widget.logic.getParameterNode().volume == volume
    assert widget.logic.getParameterNode().labels == labels

    with TemporaryDirectory() as output:
        scene_path = str(Path(output) / "scene.mrb")
        assert slicer.util.saveScene(scene_path)
        scene.Clear(0)
        assert widget.volume_selector.currentNode() is None
        assert widget.label_selector.currentNode() is None
        assert not widget.show_button.enabled
        assert slicer.util.loadScene(scene_path)

    assert widget.volume_selector.currentNode().GetName() == "Synthetic CT"
    assert widget.label_selector.currentNode().GetName() == "Synthetic labels"
    widget.label_selector.setCurrentNode(None)
    widget.show_button.click()
    assert not red.GetLabelVolumeID()
    scene.RemoveNode(widget.volume_selector.currentNode())
    assert widget.logic.getParameterNode().volume is None
    assert not widget.show_button.enabled

    pixels = np.arange(60, dtype=np.int16).reshape((3, 4, 5)) - 40
    with TemporaryDirectory() as output:
        directory = Path(output)
        write_dicom_series(directory / "dicom", pixels)
        check_import(
            widget,
            directory / "dicom",
            pixels,
            [[0, 0, 2.5, -13], [-0.6, 0, 0, -20], [0, -0.8, 0, -40], [0, 0, 0, 1]],
            dicom=True,
        )

        nifti = directory / "prepared.nii.gz"
        image = sitk.GetImageFromArray(pixels)
        image.SetSpacing((0.5, 1.25, 2.5))
        image.SetOrigin((13, 20, -40))
        image.SetDirection((0.6, 0.8, 0, 0.8, -0.6, 0, 0, 0, 1))
        sitk.WriteImage(image, str(nifti))
        check_import(
            widget,
            nifti,
            pixels,
            [[-0.3, -1, 0, -13], [-0.4, 0.75, 0, -20], [0, 0, 2.5, -40], [0, 0, 0, 1]],
            dicom=False,
        )
        check_segmentation(widget, directory, image)
        check_pipeline(widget, nifti, directory)

        previous = widget.volume_selector.currentNode()
        with patch("slicer.util.errorDisplay") as error_display:
            widget._start_import(str(directory / "missing.nii"), dicom=False)
            wait_for_import(widget)
            error_display.assert_called_once()
            widget._start_import(str(nifti), dicom=False)
            widget.cancel_import_button.click()
            wait_for_import(widget)
            error_display.assert_called_once()
        assert widget.volume_selector.currentNode() == previous
        check_venous_preview(widget, directory, image)


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        slicer.util.exit(0)
