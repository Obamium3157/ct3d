"""3D Slicer interface for the CT3D research toolkit."""

import logging
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from queue import Empty, SimpleQueue
from shutil import copyfileobj
from threading import Event
from typing import TYPE_CHECKING, Literal

import ctk
import qt
import slicer
from slicer.parameterNodeWrapper import parameterNodeWrapper
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleWidget,
)
from slicer.util import VTKObservationMixin
from vtk import vtkCommand, vtkMatrix4x4

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from ct3d.core.config import PipelineConfig
    from ct3d.core.grid import Grid
    from ct3d.core.models import Volume
    from ct3d.pipeline import PipelineMessage

_PIPELINE_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml"
_STRUCTURES_CONFIG = _PIPELINE_CONFIG.with_name("structures.yaml")
_DISCLAIMER = "Исследовательский и учебный инструмент. Не медицинское изделие."
_AUTO_SOURCE = "CT3D.AutoLabelsPath"
_VEINS = "CT3D.VenousLayer"
_EXPORT_FORMATS = ("STL", "OBJ", "VTP", "NIfTI")
_PHASE_NAMES = {
    "noncontrast": "Нативная",
    "arterial": "Артериальная",
    "venous": "Венозная",
    "delayed": "Отсроченная",
}
_PIPELINE_PHASES = {
    "00_input": (0, "Импорт КТ в кейс"),
    "00_preparation": (1, "Подготовка рабочего объёма"),
    "01_segmentation": (2, "Автоматическая сегментация"),
}


@dataclass
class _PreparedSegmentation:
    grid: "Grid"
    segmentation: slicer.vtkSegmentation
    opacities: dict[str, float]
    auto_source: Path | None


@dataclass
class _Phase:
    name: str
    volume: "Volume"
    transform: list[list[float]] | None
    masks: list[_PreparedSegmentation]
    reference: bool
    received: Event


_SegmentInfo = tuple[str, str, int]
_Layer = tuple[slicer.vtkOrientedImageData, list[_SegmentInfo]]


def _ijk_to_ras(grid: "Grid") -> vtkMatrix4x4:
    """Convert a voxel grid in LPS mm to Slicer's IJK-to-RAS matrix in mm."""
    import numpy as np

    from ct3d.core.coords import lps_ras_affine

    affine = np.eye(4)
    # Affine columns are in (x, y, z) order, unlike Grid.spacing.
    affine[:3, :3] = grid.direction * grid.spacing[::-1]
    affine[:3, 3] = grid.origin
    matrix = vtkMatrix4x4()
    matrix.DeepCopy(lps_ras_affine(affine).ravel())
    return matrix


class CT3DPlanner(ScriptedLoadableModule):
    """Register CT3D Planner in the Slicer module menu."""

    def __init__(self, parent: slicer.qSlicerScriptedLoadableModule) -> None:
        super().__init__(parent)
        parent.title = "CT3D Planner"
        parent.categories = ["CT3D"]
        parent.contributors = ["CT3D"]
        parent.helpText = _DISCLAIMER
        parent.acknowledgementText = ""


@parameterNodeWrapper
class CT3DPlannerParameters:
    """Store the input selection as references in the MRML scene."""

    volume: slicer.vtkMRMLScalarVolumeNode
    labels: slicer.vtkMRMLLabelMapVolumeNode
    segmentation: slicer.vtkMRMLSegmentationNode


class CT3DPlannerLogic(ScriptedLoadableModuleLogic):
    """Adapt CT volumes and parameter references to the Slicer scene."""

    def getParameterNode(self) -> CT3DPlannerParameters:
        """Return the scene singleton containing the module's node references."""
        return CT3DPlannerParameters(super().getParameterNode())

    @staticmethod
    def read_ct(path: str, *, dicom: bool, cancelled: Event | None = None) -> "Volume":
        """Read a CT on a worker thread without accessing the MRML scene."""
        from ct3d.core.cancellation import check_cancelled

        check_cancelled(cancelled)
        if dicom:
            from ct3d.io.dicom_loader import load_dicom_series

            return load_dicom_series(path, cancelled=cancelled)
        from ct3d.io.nifti_loader import load_nifti_volume

        volume = load_nifti_volume(path)
        check_cancelled(cancelled)
        return volume

    @staticmethod
    def run_pipeline(
        source: Path,
        dicom: bool,
        root: Path,
        config: "PipelineConfig",
        profile: Literal["debug", "standard", "cpu"],
        cancelled: Event,
        progress: Callable[[str], None],
        message: Callable[["PipelineMessage"], None],
    ) -> Path:
        """Run the case pipeline from a worker without touching the MRML scene."""
        from ct3d.core.config import load_structures_config
        from ct3d.pipeline import run_pipeline

        return run_pipeline(
            source,
            dicom=dicom,
            root=root,
            config=config,
            structures=load_structures_config(_STRUCTURES_CONFIG),
            profile=profile,
            cancelled=cancelled,
            progress=progress,
            message=message,
        )

    @staticmethod
    def add_ct_volume(volume: "Volume") -> slicer.vtkMRMLScalarVolumeNode:
        """Publish a CT in the scene with its voxel-to-RAS affine in mm."""
        import SimpleITK as sitk

        # Both SimpleITK's NumPy view and Slicer expect (z, y, x) voxel order.
        return slicer.util.addVolumeFromArray(
            sitk.GetArrayViewFromImage(volume.image),
            _ijk_to_ras(volume.grid),
            name="КТ",
        )

    @staticmethod
    def ct_grid(
        volume: slicer.vtkMRMLScalarVolumeNode, to_world: vtkMatrix4x4 | None = None
    ) -> "Grid":
        """Snapshot the CT grid in LPS mm, applying a supplied RAS transform."""
        import numpy as np

        from ct3d.core.coords import lps_ras_affine
        from ct3d.core.grid import Grid

        ijk_to_ras = vtkMatrix4x4()
        volume.GetIJKToRASMatrix(ijk_to_ras)
        if to_world is not None:
            vtkMatrix4x4.Multiply4x4(to_world, ijk_to_ras, ijk_to_ras)
        affine = lps_ras_affine(slicer.util.arrayFromVTKMatrix(ijk_to_ras))
        axes = affine[:3, :3]
        spacing = np.linalg.norm(axes, axis=0)
        if not np.all(np.isfinite(spacing) & (spacing > 0)):
            raise ValueError("У выбранной КТ некорректная геометрия.")
        # MRML dimensions and affine columns are (x, y, z).
        x, y, z = volume.GetImageData().GetDimensions()
        sx, sy, sz = map(float, spacing)
        ox, oy, oz = map(float, affine[:3, 3])
        return Grid((z, y, x), (sz, sy, sx), (ox, oy, oz), axes / spacing)

    @staticmethod
    def prepare_segmentation(
        path: str,
        grid: "Grid",
        version: Path | None = None,
        *,
        cancelled: Event | None = None,
    ) -> _PreparedSegmentation:
        """Build surfaces in local RAS mm on a worker without accessing MRML."""
        import SimpleITK as sitk
        from vtk.util.numpy_support import numpy_to_vtk

        from ct3d.core.cancellation import check_cancelled
        from ct3d.core.config import (
            ConfigError,
            load_pipeline_config,
            load_structures_config,
        )
        from ct3d.io.nifti_loader import load_nifti_labels
        from ct3d.pipeline import load_case_edits, segmentation_case_path

        check_cancelled(cancelled)
        try:
            structures = load_structures_config(_STRUCTURES_CONFIG)
        except ConfigError:
            raise ValueError("Проверьте справочник configs/structures.yaml.") from None
        source = Path(path).resolve()
        if version is None:
            labels = load_nifti_labels(source, structures, reference_grid=grid)
        else:
            config = load_pipeline_config(_PIPELINE_CONFIG)
            labels = load_case_edits(
                source, grid, structures, config.postprocess.compose, version
            )

        check_cancelled(cancelled)
        shared = slicer.vtkOrientedImageData()
        # VTK dimensions are (x, y, z). Flatten the (z, y, x) view with x fastest.
        shared.SetDimensions(*grid.size[::-1])
        shared.SetGeometryFromImageToWorldMatrix(_ijk_to_ras(grid))
        pixels = sitk.GetArrayViewFromImage(labels.image)
        shared.GetPointData().SetScalars(numpy_to_vtk(pixels.ravel(), deep=True))

        segmentation = slicer.vtkSegmentation()
        representation = (
            slicer.vtkSegmentationConverter.GetBinaryLabelmapRepresentationName()
        )
        segmentation.SetSourceRepresentationName(representation)
        opacities = {}
        for label_id, name in labels.names.items():
            check_cancelled(cancelled)
            style = structures.structures[name]
            segment_id = str(label_id)
            segment = slicer.vtkSegment()
            segment.SetName(name)
            segment.SetLabelValue(label_id)
            if style.color is not None:
                segment.SetColor(*style.color)
            if style.opacity is not None:
                opacities[segment_id] = style.opacity
            segment.AddRepresentation(representation, shared)
            if not segmentation.AddSegment(segment, segment_id):
                raise RuntimeError("Не удалось создать сегменты в 3D Slicer.")
        surface = slicer.vtkSegmentationConverter.GetClosedSurfaceRepresentationName()
        if labels.names and not segmentation.CreateRepresentation(surface):
            raise RuntimeError("Не удалось построить 3D-поверхности сегментов.")
        check_cancelled(cancelled)
        auto_source = source if segmentation_case_path(source) is not None else None
        return _PreparedSegmentation(grid, segmentation, opacities, auto_source)

    @staticmethod
    def snapshot_layers(
        segmentation: slicer.vtkSegmentation, *, copy_images: bool = True
    ) -> list[_Layer]:
        """Group segments by shared label layer, copying live images once."""
        representation = (
            slicer.vtkSegmentationConverter.GetBinaryLabelmapRepresentationName()
        )
        layers = {}
        for index in range(segmentation.GetNumberOfSegments()):
            segment_id = segmentation.GetNthSegmentID(index)
            segment = segmentation.GetSegment(segment_id)
            image = segment.GetRepresentation(representation)
            if image is None or image.GetPointData().GetScalars() is None:
                continue
            key = image.GetAddressAsString("")
            if key not in layers:
                if copy_images:
                    copy = slicer.vtkOrientedImageData()
                    copy.DeepCopy(image)
                    image = copy
                layers[key] = (image, [])
            layers[key][1].append(
                (segment_id, segment.GetName(), segment.GetLabelValue())
            )
        return list(layers.values())

    @staticmethod
    def save_edits(
        path: Path, grid: "Grid", layers: list[_Layer], cancelled: Event
    ) -> Path:
        """Project detached binary layers onto the local CT grid and save them."""
        from ct3d.core.config import load_structures_config
        from ct3d.pipeline import save_case_edits

        structures = load_structures_config(_STRUCTURES_CONFIG)
        names = {style.label_id: name for name, style in structures.structures.items()}
        modified = CT3DPlannerLogic._flatten_layers(grid, layers, names, cancelled)
        layers.clear()
        return save_case_edits(path, modified, grid, structures, cancelled=cancelled)

    @staticmethod
    def _flatten_layers(
        grid: "Grid", layers: list[_Layer], names: dict[int, str], cancelled: Event
    ) -> "NDArray[np.int16]":
        from vtk.util.numpy_support import vtk_to_numpy

        from ct3d.postprocess.merge import merge_edit_layers

        ids = {str(label): label for label in names}
        by_name = {name: label for label, name in names.items()}
        reference = slicer.vtkOrientedImageData()
        reference.SetDimensions(*grid.size[::-1])
        reference.SetGeometryFromImageToWorldMatrix(_ijk_to_ras(grid))
        resample = slicer.vtkOrientedImageDataResample

        def aligned_layers():
            for layer, segments in layers:
                if cancelled.is_set():
                    raise CancelledError
                image = slicer.vtkOrientedImageData()
                if not resample.ResampleOrientedImageToReferenceOrientedImage(
                    layer, reference, image, False, False
                ):
                    raise ValueError("Не удалось перенести правки на сетку КТ.")
                # VTK scalar order matches the flattened (z, y, x) label map.
                pixels = vtk_to_numpy(image.GetPointData().GetScalars()).reshape(
                    grid.size
                )
                yield (
                    pixels,
                    [
                        (ids.get(segment_id, by_name.get(name)), value)
                        for segment_id, name, value in segments
                    ],
                )

        return merge_edit_layers(grid, aligned_layers())

    @staticmethod
    def export_results(
        destination: Path,
        segmentation: slicer.vtkSegmentation,
        to_world: vtkMatrix4x4,
        grids: tuple["Grid", "Grid"] | None,
        mesh_format: str | None,
        cancelled: Event,
        *,
        save_in_case: bool,
    ) -> Path:
        """Export detached scene data in world LPS mm on the worker thread."""
        from ct3d.core.config import load_structures_config
        from ct3d.io.export import publish_export, write_label_export
        from ct3d.pipeline import segmentation_case_path

        if save_in_case:
            case = segmentation_case_path(destination)
            if case is None:
                raise ValueError("Исходный кейс CT3D недоступен.")
            destination = case / "exports"
        structures = load_structures_config(_STRUCTURES_CONFIG)
        names = {style.label_id: name for name, style in structures.structures.items()}

        def write_outputs(workspace: Path) -> None:
            if grids is not None:
                local_grid, world_grid = grids
                converter = slicer.vtkSegmentationConverter
                binary = converter.GetBinaryLabelmapRepresentationName()
                if (
                    segmentation.GetNumberOfSegments()
                    and not segmentation.CreateRepresentation(binary)
                ):
                    raise ValueError("Не удалось получить бинарные маски сегментов.")
                layers = CT3DPlannerLogic.snapshot_layers(
                    segmentation, copy_images=False
                )
                pixels = CT3DPlannerLogic._flatten_layers(
                    local_grid, layers, names, cancelled
                )
                write_label_export(
                    workspace, pixels, world_grid, names, cancelled=cancelled
                )
            if mesh_format is not None:
                count = CT3DPlannerLogic._write_meshes(
                    workspace, segmentation, to_world, mesh_format, names, cancelled
                )
                if count == 0 and grids is None:
                    raise ValueError("В сегментации нет непустых 3D-поверхностей.")

        return publish_export(destination, write_outputs, cancelled=cancelled)

    @staticmethod
    def _write_meshes(
        workspace: Path,
        segmentation: slicer.vtkSegmentation,
        to_world: vtkMatrix4x4,
        mesh_format: str,
        names: dict[int, str],
        cancelled: Event,
    ) -> int:
        from vtk import (
            vtkOBJWriter,
            vtkReverseSense,
            vtkSTLWriter,
            vtkStringArray,
            vtkTransform,
            vtkTransformPolyDataFilter,
            vtkXMLPolyDataWriter,
        )

        from ct3d.core.cancellation import check_cancelled
        from ct3d.core.coords import lps_ras_affine

        check_cancelled(cancelled)
        if not segmentation.GetNumberOfSegments():
            return 0
        representation = (
            slicer.vtkSegmentationConverter.GetClosedSurfaceRepresentationName()
        )
        if not segmentation.CreateRepresentation(representation):
            raise ValueError("Не удалось построить 3D-поверхности сегментов.")
        matrix = vtkMatrix4x4()
        matrix.DeepCopy(
            lps_ras_affine(slicer.util.arrayFromVTKMatrix(to_world)).ravel()
        )
        transform = vtkTransform()
        transform.SetMatrix(matrix)
        convert = vtkTransformPolyDataFilter()
        convert.SetTransform(transform)
        reverse = vtkReverseSense()
        reverse.SetInputConnection(convert.GetOutputPort())
        reverse.ReverseNormalsOff()
        output = reverse if matrix.Determinant() < 0 else convert
        ids = {str(label): label for label in names}
        by_name = {name: label for label, name in names.items()}
        count = 0
        for index in range(segmentation.GetNumberOfSegments()):
            check_cancelled(cancelled)
            segment = segmentation.GetNthSegment(index)
            surface = segment.GetRepresentation(representation)
            if surface is None or surface.GetNumberOfPolys() == 0:
                continue
            convert.SetInputData(surface)
            output.Update()
            mesh = output.GetOutput()
            space = vtkStringArray()
            space.SetName("SPACE")
            space.InsertNextValue("LPS")
            mesh.GetFieldData().AddArray(space)
            if mesh_format == "STL":
                writer = vtkSTLWriter()
                writer.SetFileTypeToBinary()
                writer.SetHeader("CT3D SPACE=LPS")
            elif mesh_format == "OBJ":
                writer = vtkOBJWriter()
            else:
                writer = vtkXMLPolyDataWriter()
            label = ids.get(
                segmentation.GetNthSegmentID(index), by_name.get(segment.GetName())
            )
            suffix = f"-label-{label}" if label is not None else ""
            path = workspace / f"segment-{index + 1:03d}{suffix}.{mesh_format.lower()}"
            raw_path = path.with_suffix(".tmp") if mesh_format == "OBJ" else path
            writer.SetFileName(str(raw_path))
            writer.SetInputData(mesh)
            if (
                not writer.Write()
                or writer.GetErrorCode()
                or not raw_path.stat().st_size
            ):
                raise OSError("Не удалось записать файл меша.")
            if raw_path != path:
                # vtkOBJWriter has no custom header API.
                with raw_path.open("rb") as source, path.open("wb") as target:
                    target.write(b"# CT3D SPACE=LPS\n")
                    copyfileobj(source, target)
                raw_path.unlink()
            count += 1
        return count

    @staticmethod
    def add_segmentation(
        prepared: _PreparedSegmentation, volume: slicer.vtkMRMLScalarVolumeNode
    ) -> slicer.vtkMRMLSegmentationNode:
        """Publish editable segments and their surfaces in the CT reference frame."""
        scene = slicer.mrmlScene
        node = scene.CreateNodeByClass("vtkMRMLSegmentationNode")
        node.SetName(scene.GenerateUniqueName("Сегментация КТ"))
        if prepared.auto_source is not None:
            node.SetAttribute(_AUTO_SOURCE, str(prepared.auto_source))
        node.SetAndObserveSegmentation(prepared.segmentation)
        scene.AddNode(node)
        node.SetAndObserveTransformNodeID(volume.GetTransformNodeID())
        node.SetReferenceImageGeometryParameterFromVolumeNode(volume)
        node.CreateDefaultDisplayNodes()
        display = node.GetDisplayNode()
        converter = slicer.vtkSegmentationConverter
        with slicer.util.NodeModify(display):
            display.SetPreferredDisplayRepresentationName3D(
                converter.GetClosedSurfaceRepresentationName()
            )
            display.SetPreferredDisplayRepresentationName2D(
                converter.GetBinaryLabelmapRepresentationName()
            )
            for segment_id, opacity in prepared.opacities.items():
                display.SetSegmentOpacity3D(segment_id, opacity)
        return node


class CT3DPlannerWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    """Bind the CT3D panel to the current MRML scene."""

    def __init__(
        self, parent: slicer.qSlicerScriptedLoadableModuleWidget | None = None
    ) -> None:
        VTKObservationMixin.__init__(self)
        self._parameters: CT3DPlannerParameters | None = None
        self._gui_tag: int | None = None
        self._parameter_observer: int | None = None
        self._import: (
            Future[Volume] | Future[_PreparedSegmentation] | Future[Path] | None
        ) = None
        self._reference_volume: slicer.vtkMRMLScalarVolumeNode | None = None
        self._job_cancel = Event()
        self._saving_edits = False
        self._exporting = False
        self._running_pipeline = False
        self._pipeline_events: SimpleQueue[str | PipelineMessage | _Phase] = (
            SimpleQueue()
        )
        self._study_nodes = []
        self._study_reference = None
        self._study_primary = None
        self._venous_preview = False
        self._study_veins = None
        self._pipeline_source: tuple[Path, bool] | None = None
        self._loading_edits = False
        self._import_cancelled = False
        self._closed = False
        super().__init__(parent)

    def setup(self) -> None:
        """Create the scene selectors, slice display action and core status."""
        super().setup()
        self.logic = CT3DPlannerLogic()
        form = qt.QFormLayout()
        self.layout.addLayout(form)

        self._import_executor = ThreadPoolExecutor(max_workers=1)
        self._import_timer = qt.QTimer(self.parent)
        self._import_timer.setInterval(50)
        self._import_timer.timeout.connect(self._finish_import)
        slicer.app.connect("aboutToQuit()", self.cleanup)

        self.veins_button = qt.QPushButton("Построить 3D · органы и вены…")
        self.veins_button.clicked.connect(self._choose_venous)
        form.addRow(self.veins_button)
        self.veins_view = qt.QPushButton("Только вены")
        self.organs_view = qt.QPushButton("Органы и вены")
        self.veins_view.clicked.connect(lambda: self._show_venous(False))
        self.organs_view.clicked.connect(lambda: self._show_venous(True))
        form.addRow(self.veins_view, self.organs_view)
        self.dicom_button = qt.QPushButton("Открыть папку DICOM…")
        self.dicom_button.clicked.connect(self._choose_dicom)
        self.nifti_button = qt.QPushButton("Открыть NIfTI…")
        self.nifti_button.clicked.connect(self._choose_nifti)
        self.segmentation_button = qt.QPushButton("Загрузить сегментацию…")
        self.segmentation_button.clicked.connect(self._choose_segmentation)
        form.addRow(self.dicom_button)
        form.addRow(self.nifti_button)
        form.addRow(self.segmentation_button)
        self.save_edits_button = qt.QPushButton("Сохранить правки")
        self.save_edits_button.clicked.connect(self._save_edits)
        self.load_edits_button = qt.QPushButton("Загрузить версию правок…")
        self.load_edits_button.clicked.connect(self._choose_edits)
        form.addRow(self.save_edits_button, self.load_edits_button)
        self._update_edits_buttons(None)
        self.export_format = qt.QComboBox()
        self.export_format.addItems(list(_EXPORT_FORMATS))
        form.addRow("Формат экспорта", self.export_format)
        self.export_button = qt.QPushButton("Экспортировать…")
        self.export_button.clicked.connect(self._choose_export)
        self.save_results_button = qt.QPushButton("Сохранить результаты кейса")
        self.save_results_button.clicked.connect(self._save_results)
        form.addRow(self.export_button, self.save_results_button)
        self.vein_export = qt.QPushButton("Экспортировать слой вен AVS…")
        self.vein_export.clicked.connect(lambda: self._choose_export(veins=True))
        form.addRow(self.vein_export)
        self.export_button.enabled = self.save_results_button.enabled = False
        self.export_status = qt.QLabel()
        self.export_status.wordWrap = True
        self.export_status.setTextFormat(qt.Qt.PlainText)
        self.export_status.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        form.addRow(self.export_status)

        self.pipeline_dicom_button = qt.QPushButton("Выбрать DICOM…")
        self.pipeline_nifti_button = qt.QPushButton("Выбрать NIfTI…")
        self.pipeline_dicom_button.clicked.connect(
            lambda: self._choose_pipeline_source(dicom=True)
        )
        self.pipeline_nifti_button.clicked.connect(
            lambda: self._choose_pipeline_source(dicom=False)
        )
        form.addRow(self.pipeline_dicom_button, self.pipeline_nifti_button)
        self.pipeline_source_label = qt.QLabel("Выберите исходную КТ.")
        self.pipeline_source_label.wordWrap = True
        self.pipeline_source_label.setTextFormat(qt.Qt.PlainText)
        form.addRow("Вход конвейера", self.pipeline_source_label)
        self.pipeline_profile = qt.QComboBox()
        form.addRow("Профиль сегментации", self.pipeline_profile)
        self.pipeline_button = qt.QPushButton("Запустить обработку…")
        self.pipeline_button.clicked.connect(self._start_pipeline)
        form.addRow(self.pipeline_button)
        self.study_panel = ctk.ctkCollapsibleButton()
        self.study_panel.text = "Несколько фаз КТ"
        self.study_panel.collapsed = True
        form.addRow(self.study_panel)
        study = qt.QFormLayout(self.study_panel)
        self.phase_paths = {}
        for key, title in _PHASE_NAMES.items():
            path = ctk.ctkPathLineEdit()
            path.filters = ctk.ctkPathLineEdit.Dirs
            self.phase_paths[key] = path
            study.addRow(title, path)
        self.study_reference = qt.QComboBox()
        self.study_reference.addItems(list(_PHASE_NAMES.values()))
        self.study_reference.setCurrentIndex(2)
        study.addRow("Опорная фаза", self.study_reference)
        self.study_variant = qt.QComboBox()
        self.study_variant.addItems(["nnU-Net", "SkeletonRecall", "Без AVS"])
        study.addRow("Сосуды AVS · fold 0", self.study_variant)
        self.study_button = qt.QPushButton("Собрать сцену…")
        self.study_button.clicked.connect(self._choose_study)
        study.addRow(self.study_button)
        self.pipeline_progress = qt.QProgressBar()
        self.pipeline_progress.setRange(0, len(_PIPELINE_PHASES))
        self.pipeline_progress.setAccessibleName("Прогресс обработки")
        self.pipeline_progress.setFormat("%v / %m")
        self.pipeline_progress.hide()
        form.addRow(self.pipeline_progress)
        self.pipeline_status = qt.QLabel()
        self.pipeline_status.wordWrap = True
        self.pipeline_status.setTextFormat(qt.Qt.PlainText)
        self.pipeline_status.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        form.addRow(self.pipeline_status)
        self.pipeline_warnings = qt.QLabel()
        self.pipeline_error = qt.QLabel()
        for label in (self.pipeline_warnings, self.pipeline_error):
            label.wordWrap = True
            label.setTextFormat(qt.Qt.PlainText)
            label.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
            label.hide()
            form.addRow(label)
        self._pipeline_config = self._load_pipeline_config()

        self.import_progress = qt.QProgressBar()
        self.import_progress.setRange(0, 0)
        self.import_progress.setAccessibleName("Импорт")
        self.import_progress.hide()
        self.cancel_import_button = qt.QPushButton("Отменить импорт")
        self.cancel_import_button.clicked.connect(self._cancel_import)
        self.cancel_import_button.hide()
        form.addRow(self.import_progress, self.cancel_import_button)

        self.volume_selector = self._node_selector("vtkMRMLScalarVolumeNode")
        self.label_selector = self._node_selector("vtkMRMLLabelMapVolumeNode")
        form.addRow("КТ", self.volume_selector)
        form.addRow("Карта меток", self.label_selector)

        self.show_button = qt.QPushButton("Показать на срезах")
        self.show_button.enabled = False
        self.show_button.clicked.connect(self._show_on_slices)
        self.volume_selector.connect(
            "currentNodeChanged(vtkMRMLNode*)", self._update_button
        )
        form.addRow(self.show_button)

        self.segments_table = slicer.qMRMLSegmentsTableView()
        self.segments_table.setMRMLScene(slicer.mrmlScene)
        self.segments_table.setOpacityColumnVisible(True)
        self.segments_table.setAccessibleName("Отображение структур")
        self.segments_table.hide()
        self.layout.addWidget(self.segments_table)

        self._update_pipeline_controls()
        disclaimer = qt.QLabel(_DISCLAIMER)
        disclaimer.wordWrap = True
        form.addRow(disclaimer)
        self.layout.addStretch(1)

        scene = slicer.mrmlScene
        self.addObserver(
            scene, scene.StartBatchProcessEvent, self._on_scene_update_start
        )
        self.addObserver(scene, scene.EndBatchProcessEvent, self._on_scene_update_end)

    def enter(self) -> None:
        """Restore the selections for the current scene."""
        if self._parameters is None:
            self._parameters = self.logic.getParameterNode()
            self._gui_tag = self._parameters.connectParametersToGui(
                {"volume": self.volume_selector, "labels": self.label_selector}
            )
            self._parameter_observer = self._parameters.AddObserver(
                vtkCommand.ModifiedEvent, self._update_segmentation_controls, -1.0
            )
        self._update_segmentation_controls()
        self._update_button()

    def exit(self) -> None:
        """Disconnect the selectors from the scene's parameter node."""
        if self._parameters is not None:
            self._parameters.RemoveObserver(self._parameter_observer)
            self._parameters.disconnectGui(self._gui_tag)
            self._parameters = None
            self._parameter_observer = None
            self._gui_tag = None
        self._update_segmentation_controls()
        self._update_button()

    def _update_segmentation_controls(self, *_event: object) -> None:
        parameters = self._parameters
        node = None
        if parameters is not None and parameters.segmentation is not None:
            segmentation = parameters.segmentation
            reference = segmentation.GetNodeReference(
                segmentation.GetReferenceImageGeometryReferenceRole()
            )
            matches = reference is not None and reference == parameters.volume
            display = segmentation.GetDisplayNode()
            if display is not None:
                display.SetVisibility3D(matches)
                if matches:
                    node = segmentation
        self.segments_table.setSegmentationNode(node)
        paired = node is not None and node.GetNodeReference(_VEINS) is not None
        self.veins_view.visible = self.organs_view.visible = paired
        self.vein_export.visible = paired
        self.vein_export.enabled = paired and self._import is None
        if parameters is not None and parameters.segmentation is not None:
            veins = parameters.segmentation.GetNodeReference(_VEINS)
            if veins is not None and veins.GetDisplayNode() is not None:
                veins.GetDisplayNode().SetVisibility(paired)
        self.segments_table.setVisible(node is not None)
        self._update_edits_buttons(node)
        self.export_button.enabled = self._import is None and node is not None
        self.save_results_button.enabled = self.save_edits_button.enabled

    def _update_edits_buttons(
        self, node: slicer.vtkMRMLSegmentationNode | None
    ) -> None:
        enabled = (
            self._import is None
            and node is not None
            and bool(node.GetAttribute(_AUTO_SOURCE))
        )
        self.save_edits_button.enabled = enabled
        self.load_edits_button.enabled = enabled

    def cleanup(self) -> None:
        """Release parameter bindings, import resources and scene observers."""
        if self._closed:
            return
        self._closed = True
        slicer.app.disconnect("aboutToQuit()", self.cleanup)
        self._import_timer.stop()
        self._job_cancel.set()
        self._import_executor.shutdown(wait=True, cancel_futures=True)
        self._import = None
        self._reference_volume = None
        self.exit()
        self.removeObservers()

    @staticmethod
    def _node_selector(node_type: str) -> slicer.qMRMLNodeComboBox:
        selector = slicer.qMRMLNodeComboBox()
        selector.nodeTypes = [node_type]
        selector.showChildNodeTypes = False
        selector.noneEnabled = True
        selector.addEnabled = False
        selector.removeEnabled = False
        selector.setMRMLScene(slicer.mrmlScene)
        return selector

    def _load_pipeline_config(self) -> "PipelineConfig | None":
        try:
            from ct3d.core.config import ConfigError, load_pipeline_config
        except ImportError:
            self.pipeline_status.text = (
                "Установите ct3d и его зависимости в Python 3D Slicer."
            )
            return None

        try:
            config = load_pipeline_config(_PIPELINE_CONFIG)
        except ConfigError:
            self.pipeline_status.text = "Проверьте configs/pipeline.yaml."
            return None
        self.pipeline_profile.addItems(list(config.profiles.model_dump()))
        self.pipeline_profile.setCurrentIndex(
            self.pipeline_profile.findText(config.default_profile)
        )
        return config

    def _update_pipeline_controls(self) -> None:
        ready = self._pipeline_config is not None and self._import is None
        self.pipeline_dicom_button.enabled = ready
        self.pipeline_nifti_button.enabled = ready
        self.pipeline_profile.enabled = ready
        self.study_panel.enabled = ready
        self.veins_button.enabled = ready
        self.pipeline_button.enabled = ready and self._pipeline_source is not None

    def _choose_pipeline_source(self, *, dicom: bool) -> None:
        if dicom:
            path = qt.QFileDialog.getExistingDirectory(self.parent, "Папка DICOM")
        else:
            path = qt.QFileDialog.getOpenFileName(
                self.parent, "Подготовленный КТ-объём", "", "NIfTI (*.nii *.nii.gz)"
            )
        if path:
            self._pipeline_source = (Path(path), dicom)
            self.pipeline_source_label.text = path
            self._update_pipeline_controls()

    def _choose_venous(self) -> None:
        directory = qt.QFileDialog.getExistingDirectory(
            self.parent, "Выберите одну венозную серию DICOM (03-venous)"
        )
        if directory and self._import is None:
            self._launch_study(
                {"venous": Path(directory)},
                "venous",
                Path.home() / "CT3D-results",
                "std",
                True,
            )

    def _show_venous(self, organs: bool) -> None:
        from ct3d.core.config import load_structures_config

        params = self._parameters or self.logic.getParameterNode()
        primary = params.segmentation
        if primary is None or primary.GetNodeReference(_VEINS) is None:
            return
        structures = load_structures_config(_STRUCTURES_CONFIG)
        for node in (primary, primary.GetNodeReference(_VEINS)):
            display = node.GetDisplayNode()
            display.SetVisibility(True)
            with slicer.util.NodeModify(display):
                for style in structures.structures.values():
                    sid = str(style.label_id)
                    if node.GetSegmentation().GetSegment(sid) is None:
                        continue
                    opacity = style.venous_opacity
                    visible = opacity != 0 and (organs or style.category == "vessel")
                    display.SetSegmentVisibility(sid, visible)
                    if opacity:
                        display.SetSegmentOpacity3D(sid, opacity)
        slicer.util.resetThreeDViews()

    def _choose_study(self) -> None:
        paths = {
            p: Path(w.currentPath) for p, w in self.phase_paths.items() if w.currentPath
        }
        ref = list(_PHASE_NAMES)[self.study_reference.currentIndex]
        if ref not in paths:
            slicer.util.errorDisplay("Укажите папку опорной серии.")
            return
        directory = qt.QFileDialog.getExistingDirectory(
            self.parent, "Отдельная папка результатов или прежний многофазный кейс"
        )
        if not directory or self._import is not None:
            return
        self._launch_study(
            paths,
            ref,
            Path(directory),
            ("std", "skel", None)[self.study_variant.currentIndex],
            False,
        )

    def _launch_study(
        self,
        paths: dict[str, Path],
        ref: str,
        directory: Path,
        variant: str | None,
        preview: bool,
    ) -> None:
        self._venous_preview = preview
        self._running_pipeline = True
        self._pipeline_events = SimpleQueue()
        self.pipeline_status.text = "Импорт фаз…"
        self.pipeline_progress.setValue(0)
        self.pipeline_progress.show()
        for label in (self.pipeline_warnings, self.pipeline_error):
            label.clear()
            label.hide()
        self._import = self._import_executor.submit(
            self._prepare_study,
            Path(directory),
            paths,
            ref,
            self.pipeline_profile.currentText,
            variant,
            self._job_cancel,
        )
        self._show_import_progress()

    def _prepare_study(
        self,
        directory: Path,
        paths: dict[str, Path],
        ref: str,
        profile: str,
        variant: str | None,
        cancelled: Event,
    ) -> Path:
        from ct3d.core.cancellation import check_cancelled
        from ct3d.core.case import CaseDirectory
        from ct3d.core.config import load_structures_config
        from ct3d.io.nifti_loader import load_nifti_volume
        from ct3d.multiphase import run_study

        if any(directory.resolve().is_relative_to(p.resolve()) for p in paths.values()):
            raise ValueError("Выберите папку вне исходных серий.")
        case = (
            CaseDirectory(directory.name, root=directory.parent)
            if (directory / "manifest.json").is_file()
            else CaseDirectory(root=directory)
        )
        result = run_study(
            case,
            paths,
            ref,
            self._pipeline_config,
            load_structures_config(_STRUCTURES_CONFIG),
            profile,
            cancelled,
            self._pipeline_events.put,
            variant,
            require_veins=self._venous_preview,
        )
        for phase, path in result.volumes.items():
            check_cancelled(cancelled)
            volume = load_nifti_volume(path)
            alignment = result.alignments.get(phase)
            sources = [
                result.organs if phase == ref else None,
                result.vessels.get(phase),
            ]
            masks = [
                self.logic.prepare_segmentation(
                    str(mask), volume.grid, cancelled=cancelled
                )
                for mask in sources
                if mask
            ]
            received = Event()
            self._pipeline_events.put(
                _Phase(
                    phase,
                    volume,
                    alignment.moving_to_reference_lps_mm if alignment else None,
                    masks,
                    phase == ref,
                    received,
                )
            )
            while not received.wait(0.1):
                check_cancelled(cancelled)
            del volume, masks
        return case.path

    def _add_phase(self, phase: _Phase) -> None:
        import numpy as np

        from ct3d.core.coords import world_lps_ras

        volume = self.logic.add_ct_volume(phase.volume)
        self._study_nodes.append(volume)
        title = _PHASE_NAMES[phase.name]
        volume.SetName(title)
        if phase.reference:
            self._study_reference = volume
        elif phase.transform is not None:
            node = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLLinearTransformNode", f"{title} · проверить совмещение"
            )
            self._study_nodes.append(node)
            node.SetMatrixTransformToParent(
                slicer.util.vtkMatrixFromArray(world_lps_ras(np.array(phase.transform)))
            )
            volume.SetAndObserveTransformNodeID(node.GetID())
        else:
            volume.SetName(f"{title} · без совмещения")
        for mask in phase.masks:
            node = self.logic.add_segmentation(mask, volume)
            self._study_nodes.append(node)
            node.GetDisplayNode().SetVisibility(False)
            if mask.auto_source:
                self._study_primary = node
            elif self._venous_preview:
                node.SetName("Вены · AVS")
                self._study_veins = node
            else:
                node.SetName(f"AVS · {title} · проверить")

    def _start_pipeline(self) -> None:
        if not self.pipeline_button.enabled:
            return
        directory = qt.QFileDialog.getExistingDirectory(
            self.parent, "Папка для нового кейса CT3D"
        )
        if not directory or self._import is not None:
            return
        source, dicom = self._pipeline_source
        self._running_pipeline = True
        self._pipeline_events = SimpleQueue()
        self.pipeline_status.text = "Запуск обработки…"
        self.pipeline_progress.setValue(0)
        self.pipeline_progress.show()
        for label in (self.pipeline_warnings, self.pipeline_error):
            label.clear()
            label.hide()
        self._import = self._import_executor.submit(
            self.logic.run_pipeline,
            source,
            dicom,
            Path(directory),
            self._pipeline_config,
            self.pipeline_profile.currentText,
            self._job_cancel,
            self._pipeline_events.put,
            self._pipeline_events.put,
        )
        self._show_import_progress()

    def _update_button(self, _node: slicer.vtkMRMLNode | None = None) -> None:
        volume = self.volume_selector.currentNode()
        self.show_button.enabled = self._parameters is not None and volume is not None
        self.segmentation_button.enabled = (
            self.show_button.enabled
            and volume.GetImageData() is not None
            and self._import is None
        )

    def _choose_dicom(self) -> None:
        directory = qt.QFileDialog.getExistingDirectory(self.parent, "Папка DICOM")
        if directory:
            self._start_import(directory, dicom=True)

    def _choose_nifti(self) -> None:
        path = qt.QFileDialog.getOpenFileName(
            self.parent, "Подготовленный КТ-объём", "", "NIfTI (*.nii *.nii.gz)"
        )
        if path:
            self._start_import(path, dicom=False)

    def _start_import(self, path: str, *, dicom: bool) -> None:
        if self._import is not None:
            return
        self._import = self._import_executor.submit(
            self.logic.read_ct, path, dicom=dicom, cancelled=self._job_cancel
        )
        self._show_import_progress()

    def _choose_segmentation(self) -> None:
        path = qt.QFileDialog.getOpenFileName(
            self.parent, "Мультилейбловая маска", "", "NIfTI (*.nii *.nii.gz)"
        )
        volume = self.volume_selector.currentNode()
        if not path or not self.segmentation_button.enabled or volume is None:
            return
        self._start_segmentation(path, volume)

    def _start_segmentation(
        self,
        path: str,
        volume: slicer.vtkMRMLScalarVolumeNode,
        version: Path | None = None,
    ) -> None:
        if self._import is not None:
            return
        try:
            grid = self.logic.ct_grid(volume)
        except ImportError:
            slicer.util.errorDisplay(
                "Установите ct3d и его зависимости в Python 3D Slicer."
            )
            return
        except ValueError:
            slicer.util.errorDisplay("У выбранной КТ некорректная геометрия.")
            return
        self._reference_volume = volume
        self._loading_edits = version is not None
        self._import = self._import_executor.submit(
            self.logic.prepare_segmentation,
            path,
            grid,
            version,
            cancelled=self._job_cancel,
        )
        self._show_import_progress()

    def _save_edits(self) -> None:
        if self._parameters is None or not self.save_edits_button.enabled:
            return
        node, volume = self._parameters.segmentation, self._parameters.volume
        if node.GetTransformNodeID() != volume.GetTransformNodeID():
            slicer.util.errorDisplay(
                "КТ и сегментация должны иметь общее преобразование."
            )
            return
        try:
            grid = self.logic.ct_grid(volume)
            layers = self.logic.snapshot_layers(node.GetSegmentation())
        except (ValueError, RuntimeError):
            slicer.util.errorDisplay(
                "Не удалось получить правки на сетке выбранной КТ."
            )
            return
        self._saving_edits = True
        self._import = self._import_executor.submit(
            self.logic.save_edits,
            Path(node.GetAttribute(_AUTO_SOURCE)),
            grid,
            layers,
            self._job_cancel,
        )
        self._show_import_progress()

    def _choose_export(self, *, veins: bool = False) -> None:
        if not self.export_button.enabled:
            return
        directory = qt.QFileDialog.getExistingDirectory(self.parent, "Папка экспорта")
        if directory and self.export_button.enabled:
            format_name = self.export_format.currentText
            self._start_export(
                Path(directory),
                None if format_name == "NIfTI" else format_name,
                save_in_case=False,
                veins=veins,
            )

    def _save_results(self) -> None:
        if self._parameters is not None and self.save_results_button.enabled:
            self._start_export(
                Path(self._parameters.segmentation.GetAttribute(_AUTO_SOURCE)),
                "VTP",
                save_in_case=True,
            )

    def _start_export(
        self,
        destination: Path,
        mesh_format: str | None,
        *,
        save_in_case: bool,
        veins: bool = False,
    ) -> None:
        if self._parameters is None:
            return
        node, volume = self._parameters.segmentation, self._parameters.volume
        if veins:
            node = node.GetNodeReference(_VEINS)
            if node is None:
                slicer.util.errorDisplay("Нет связанного слоя вен AVS.")
                return
        to_world = vtkMatrix4x4()
        transform = node.GetParentTransformNode()
        if transform is not None and not transform.GetMatrixTransformToWorld(to_world):
            slicer.util.errorDisplay(
                "Для экспорта требуется линейное преобразование сегментации."
            )
            return
        determinant = to_world.Determinant()
        if determinant == 0 or not isfinite(determinant):
            slicer.util.errorDisplay("Преобразование сегментации вырождено.")
            return
        try:
            grids = None
            if save_in_case or mesh_format is None:
                if volume is None or volume.GetImageData() is None:
                    raise ValueError("Для экспорта маски выберите КТ.")
                if node.GetTransformNodeID() != volume.GetTransformNodeID():
                    raise ValueError(
                        "КТ и сегментация должны иметь общее преобразование."
                    )
                grids = self.logic.ct_grid(volume), self.logic.ct_grid(volume, to_world)
            snapshot = slicer.vtkSegmentation()
            snapshot.DeepCopy(node.GetSegmentation())
        except (ValueError, RuntimeError) as exc:
            slicer.util.errorDisplay(str(exc))
            return
        self.export_status.text = "Запись результатов…"
        self._exporting = True
        self._import = self._import_executor.submit(
            self.logic.export_results,
            destination,
            snapshot,
            to_world,
            grids,
            mesh_format,
            self._job_cancel,
            save_in_case=save_in_case,
        )
        self._show_import_progress()

    def _choose_edits(self) -> None:
        if self._parameters is None or not self.load_edits_button.enabled:
            return
        from ct3d.pipeline import edit_versions

        node, volume = self._parameters.segmentation, self._parameters.volume
        source = node.GetAttribute(_AUTO_SOURCE)
        try:
            versions = edit_versions(Path(source))
        except (ValueError, OSError):
            slicer.util.errorDisplay("Не удалось прочитать историю правок кейса.")
            return
        if not versions:
            slicer.util.showStatusMessage("У кейса пока нет сохранённых правок.", 5000)
            return
        choices = [f"Версия {index}" for index in range(1, len(versions) + 1)]
        dialog = qt.QInputDialog(self.parent)
        dialog.setWindowTitle("Загрузить версию правок")
        dialog.setLabelText("Выберите версию. Текущие правки в сцене будут заменены.")
        dialog.setComboBoxItems(choices)
        dialog.setComboBoxEditable(False)
        dialog.setTextValue(choices[-1])
        if dialog.exec_():
            self._start_segmentation(
                source, volume, versions[choices.index(dialog.textValue())]
            )

    def _show_import_progress(self) -> None:
        self._import_cancelled = False
        self.dicom_button.enabled = self.nifti_button.enabled = False
        self._update_button()
        self._update_pipeline_controls()
        self._update_segmentation_controls()
        self.cancel_import_button.text = (
            "Отменить обработку"
            if self._running_pipeline
            else "Отменить сохранение"
            if self._saving_edits or self._exporting
            else "Отменить импорт"
        )
        if not self._running_pipeline:
            self.import_progress.show()
        self.cancel_import_button.show()
        self._import_timer.start()

    def _cancel_import(self) -> None:
        if self._import is not None:
            self._import_cancelled = True
            self._job_cancel.set()
            if self._running_pipeline:
                self.pipeline_status.text = "Отмена обработки…"
            else:
                slicer.util.showStatusMessage("Отмена операции…", 5000)
            self._import.cancel()
            self.cancel_import_button.hide()

    def _finish_import(self) -> None:
        future = self._import
        # If finished, all notifications are already available to drain.
        finished = future is not None and future.done()
        processing = self._running_pipeline
        if processing:
            while True:
                try:
                    event = self._pipeline_events.get_nowait()
                except Empty:
                    break
                if isinstance(event, _Phase):
                    try:
                        if not self._import_cancelled:
                            self._add_phase(event)
                    except (ValueError, TypeError, RuntimeError, AttributeError):
                        self.pipeline_error.text = "Не удалось добавить фазу в сцену."
                        self.pipeline_error.show()
                        self._cancel_import()
                    finally:
                        event.received.set()
                elif isinstance(event, str):
                    completed, title = _PIPELINE_PHASES[event]
                    self.pipeline_progress.setValue(completed)
                    if not self._import_cancelled:
                        self.pipeline_status.text = f"Этап {completed + 1}. {title}"
                elif event.level == "warning":
                    label = self.pipeline_warnings
                    warning = f"Предупреждение. {event.text}"
                    label.text = "\n".join(filter(None, (label.text, warning)))
                    label.show()
                else:
                    self.pipeline_error.text = f"Ошибка. {event.text}"
                    self.pipeline_error.show()
        if future is None or not finished:
            return
        self._import_timer.stop()
        self._import = None
        reference = self._reference_volume
        self._reference_volume = None
        saving = self._saving_edits
        exporting = self._exporting
        self._exporting = False
        self._job_cancel = Event()
        self._saving_edits = self._running_pipeline = False
        loading_edits = self._loading_edits
        self._loading_edits = False
        self.import_progress.hide()
        self.cancel_import_button.hide()
        self.dicom_button.enabled = self.nifti_button.enabled = True
        self._update_button()
        self._update_pipeline_controls()
        self._update_segmentation_controls()
        if processing:
            self._finish_pipeline(future)
            return
        if exporting:
            try:
                path = future.result()
            except CancelledError:
                self.export_status.text = "Запись отменена."
            except (ValueError, RuntimeError, OSError, ImportError) as exc:
                self.export_status.text = "Запись не завершена."
                message = (
                    str(exc)
                    if isinstance(exc, ValueError)
                    else ("Проверьте доступ на запись и зависимости CT3D.")
                )
                slicer.util.errorDisplay(f"Не удалось сохранить результаты. {message}")
            else:
                self.export_status.text = f"Результаты сохранены\n{path}"
            return
        if self._import_cancelled and not saving:
            slicer.util.showStatusMessage("Операция отменена.", 5000)
            return
        try:
            result = future.result()
            if isinstance(result, Path):
                slicer.util.showStatusMessage(
                    "Версия правок сохранена в 02_edits.", 5000
                )
                return
            if isinstance(result, _PreparedSegmentation):
                self._finish_segmentation(result, reference)
                return
            volume = self.logic.add_ct_volume(result)
        except CancelledError:
            slicer.util.showStatusMessage("Операция отменена.", 5000)
            return
        except ImportError:
            slicer.util.errorDisplay(
                "Установите ct3d и его зависимости в Python 3D Slicer."
            )
            return
        except (ValueError, RuntimeError, OSError) as exc:
            if saving or loading_edits:
                action = "сохранить" if saving else "загрузить"
                message = (
                    str(exc)
                    if isinstance(exc, ValueError)
                    else "Проверьте файлы кейса."
                )
                slicer.util.errorDisplay(f"Не удалось {action} правки. {message}")
                return
            if reference is not None:
                from ct3d.io.nifti_loader import NiftiReadError

                message = (
                    str(exc)
                    if isinstance(exc, NiftiReadError)
                    else "Проверьте маску и справочник configs/structures.yaml."
                )
                slicer.util.errorDisplay(f"Не удалось загрузить сегментацию. {message}")
                return
            slicer.util.errorDisplay(
                "Не удалось открыть КТ. Выберите папку с одной серией "
                "однокадровых КТ-срезов или подготовленный 3D NIfTI (int16 HU)."
            )
            return

        parameters = self._parameters or self.logic.getParameterNode()
        self._hide_segmentation(parameters.segmentation)
        parameters.segmentation = None
        parameters.volume = volume
        parameters.labels = None
        layout = slicer.app.layoutManager()
        layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
        for view, orientation in (
            ("Red", "Axial"),
            ("Yellow", "Sagittal"),
            ("Green", "Coronal"),
        ):
            layout.sliceWidget(view).mrmlSliceNode().SetOrientation(orientation)
        slicer.util.setSliceViewerLayers(
            background=volume, foreground=None, label=None, fit=True
        )

    def _finish_pipeline(self, future: Future) -> None:
        if self._study_nodes:
            if self._import_cancelled or future.cancelled() or future.exception():
                for node in reversed(self._study_nodes):
                    slicer.mrmlScene.RemoveNode(node)
            else:
                params = self._parameters or self.logic.getParameterNode()
                self._hide_segmentation(params.segmentation)
                params.volume = self._study_reference
                params.labels = None
                params.segmentation = self._study_primary
                if self._study_primary is not None:
                    self._study_primary.GetDisplayNode().SetVisibility(True)
                slicer.app.layoutManager().setLayout(
                    slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView
                )
                slicer.util.setSliceViewerLayers(
                    background=params.volume, foreground=None, label=None, fit=True
                )
                slicer.util.resetThreeDViews()
                if self._venous_preview:
                    self._study_primary.SetNodeReferenceID(
                        _VEINS, self._study_veins.GetID()
                    )
                    self._update_segmentation_controls()
                    self._show_venous(True)
                    self.pipeline_warnings.text += (
                        "\nВены выделены на венозной КТ. Ветви требуют проверки. "
                        "Сохраните оба слоя через Save → MRB. Не медицинское изделие."
                    )
                else:
                    self.pipeline_warnings.text += (
                        "\nСовмещение не подтверждено. Слои AVS скрыты. "
                        "Включайте их отдельно в Data. Не медицинское изделие."
                    )
                self.pipeline_warnings.show()
            self._study_nodes.clear()
            self._study_reference = self._study_primary = None
        self._study_veins = None
        self._venous_preview = False
        if self._import_cancelled:
            self.pipeline_status.text = "Обработка отменена."
            return
        try:
            path = future.result()
        except CancelledError:
            self.pipeline_status.text = "Обработка отменена."
        except Exception as exc:
            if self.pipeline_error.text:
                status = "Обработка не завершена."
                if not self._import_cancelled:
                    status = f"{self.pipeline_status.text}\n{status}"
                self.pipeline_status.text = status
            else:
                self.pipeline_status.text = "Обработка не запущена."
                # Failures before the case log opens are recorded by Slicer.
                logging.getLogger(__name__).error(
                    "CT3D pipeline setup failed (%s)", type(exc).__name__
                )
                self.pipeline_error.text = (
                    "Ошибка запуска. Проверьте настройки CT3D и доступ на запись "
                    "в папку кейсов. Подробности в журнале 3D Slicer."
                )
                self.pipeline_error.show()
        else:
            self.pipeline_progress.setValue(len(_PIPELINE_PHASES))
            self.pipeline_status.text = f"Результат сохранён\n{path}"

    def _finish_segmentation(
        self,
        prepared: _PreparedSegmentation,
        reference: slicer.vtkMRMLScalarVolumeNode | None,
    ) -> None:
        parameters = self._parameters or self.logic.getParameterNode()
        if (
            reference is None
            or reference.GetScene() != slicer.mrmlScene
            or reference != parameters.volume
            or reference.GetImageData() is None
            or prepared.grid != self.logic.ct_grid(reference)
        ):
            slicer.util.errorDisplay("Выбранная КТ изменилась. Повторите импорт маски.")
            return
        node = self.logic.add_segmentation(prepared, reference)
        previous = parameters.segmentation
        if (
            previous is not None
            and prepared.auto_source is not None
            and previous.GetAttribute(_AUTO_SOURCE) == str(prepared.auto_source)
            and previous.GetNodeReference(_VEINS) is not None
        ):
            node.SetNodeReferenceID(_VEINS, previous.GetNodeReferenceID(_VEINS))
        self._hide_segmentation(parameters.segmentation)
        parameters.segmentation = node
        parameters.labels = None
        slicer.util.setSliceViewerLayers(
            background=reference, foreground=None, label=None, fit=True
        )
        layout = slicer.app.layoutManager()
        if not any(
            layout.threeDWidget(i).isVisible() for i in range(layout.threeDViewCount)
        ):
            layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
        slicer.util.resetThreeDViews()

    @staticmethod
    def _hide_segmentation(node: slicer.vtkMRMLSegmentationNode | None) -> None:
        if node is not None and node.GetDisplayNode() is not None:
            node.GetDisplayNode().SetVisibility(False)
            veins = node.GetNodeReference(_VEINS)
            if veins is not None and veins.GetDisplayNode() is not None:
                veins.GetDisplayNode().SetVisibility(False)

    def _show_on_slices(self) -> None:
        volume = self.volume_selector.currentNode()
        if volume is not None:
            slicer.app.layoutManager().setLayout(
                slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView
            )
            labels = self.label_selector.currentNode()
            parameters = self._parameters or self.logic.getParameterNode()
            node = parameters.segmentation
            if node is not None and node.GetDisplayNode() is not None:
                reference = node.GetNodeReference(
                    node.GetReferenceImageGeometryReferenceRole()
                )
                node.GetDisplayNode().SetVisibility2D(
                    labels is None and volume == reference
                )
            slicer.util.setSliceViewerLayers(background=volume, label=labels, fit=True)

    def _on_scene_update_start(self, _scene: slicer.vtkMRMLScene, _event: str) -> None:
        # A scene import or close can temporarily leave references unresolved.
        self._cancel_import()
        self.exit()

    def _on_scene_update_end(self, _scene: slicer.vtkMRMLScene, _event: str) -> None:
        if self.parent.isEntered:
            self.enter()
