"""Exercise the registered module in a fresh Slicer process with --testing."""

import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import slicer
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
from vtk import vtkMatrix4x4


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


def check_segmentation(widget, directory: Path, image: sitk.Image) -> None:
    ct = widget.volume_selector.currentNode()
    pixels = np.zeros_like(sitk.GetArrayViewFromImage(image))
    pixels[1, 1:3, 1:3] = 1
    pixels[1, 1:3, 3:5] = 20
    mask = sitk.GetImageFromArray(pixels)
    mask.CopyInformation(image)
    # SimpleITK's ROI size and offset are (x, y, z).
    cropped = sitk.RegionOfInterest(mask, (4, 2, 1), (1, 1, 1))
    path = directory / "auto_labels.nii.gz"
    sitk.WriteImage(cropped, str(path))
    with patch("qt.QFileDialog") as dialog, patch("slicer.util.errorDisplay") as error:
        dialog.getOpenFileName.return_value = str(path)
        assert widget.segmentation_button.enabled
        widget.segmentation_button.click()
        dialog.getOpenFileName.assert_called_once()
        wait_for_import(widget)
        error.assert_not_called()

    node = widget.logic.getParameterNode().segmentation
    assert node is not None
    assert node.GetDisplayNode().GetVisibility()
    assert node.GetNodeReference(node.GetReferenceImageGeometryReferenceRole()) == ct
    segmentation = node.GetSegmentation()
    assert segmentation.GetNumberOfSegments() == 2
    ct_matrix = vtkMatrix4x4()
    ct.GetIJKToRASMatrix(ct_matrix)
    for label, name in ((1, "aorta"), (20, "small_bowel")):
        segment = segmentation.GetSegment(str(label))
        assert segment.GetName() == name
        assert segment.GetLabelValue() == label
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
    ct = widget.volume_selector.currentNode()
    assert (
        restored.GetNodeReference(restored.GetReferenceImageGeometryReferenceRole())
        == ct
    )
    for label in (1, 20):
        np.testing.assert_array_equal(
            slicer.util.arrayFromSegmentBinaryLabelmap(restored, str(label), ct),
            pixels == label,
        )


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
    assert widget.profile_status.text.endswith(f": {profile}")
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


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        slicer.util.exit(0)
