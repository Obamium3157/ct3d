"""3D Slicer interface for the CT3D research toolkit."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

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
    from ct3d.core.grid import Grid
    from ct3d.core.models import Volume

_PIPELINE_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml"
_STRUCTURES_CONFIG = _PIPELINE_CONFIG.with_name("structures.yaml")
_DISCLAIMER = "Исследовательский и учебный инструмент. Не медицинское изделие."


@dataclass
class _PreparedSegmentation:
    grid: "Grid"
    segmentation: slicer.vtkSegmentation
    opacities: dict[str, float]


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
    def read_ct(path: str, *, dicom: bool) -> "Volume":
        """Read a CT on a worker thread without accessing the MRML scene."""
        if dicom:
            from ct3d.io.dicom_loader import load_dicom_series

            return load_dicom_series(path)
        from ct3d.io.nifti_loader import load_nifti_volume

        return load_nifti_volume(path)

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
    def ct_grid(volume: slicer.vtkMRMLScalarVolumeNode) -> "Grid":
        """Snapshot the CT voxel grid in local LPS mm on the scene thread."""
        import numpy as np

        from ct3d.core.coords import lps_ras_affine
        from ct3d.core.grid import Grid

        ijk_to_ras = vtkMatrix4x4()
        volume.GetIJKToRASMatrix(ijk_to_ras)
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
    def prepare_segmentation(path: str, grid: "Grid") -> _PreparedSegmentation:
        """Build surfaces in local RAS mm on a worker without accessing MRML."""
        import SimpleITK as sitk
        from vtk.util.numpy_support import numpy_to_vtk

        from ct3d.core.config import ConfigError, load_structures_config
        from ct3d.io.nifti_loader import load_nifti_labels

        try:
            structures = load_structures_config(_STRUCTURES_CONFIG)
        except ConfigError:
            raise ValueError("Проверьте справочник configs/structures.yaml.") from None
        labels = load_nifti_labels(path, structures, reference_grid=grid)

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
        if not segmentation.CreateRepresentation(surface):
            raise RuntimeError("Не удалось построить 3D-поверхности сегментов.")
        return _PreparedSegmentation(grid, segmentation, opacities)

    @staticmethod
    def add_segmentation(
        prepared: _PreparedSegmentation, volume: slicer.vtkMRMLScalarVolumeNode
    ) -> slicer.vtkMRMLSegmentationNode:
        """Publish editable segments and their surfaces in the CT reference frame."""
        scene = slicer.mrmlScene
        node = scene.CreateNodeByClass("vtkMRMLSegmentationNode")
        node.SetName(scene.GenerateUniqueName("Сегментация КТ"))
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
        self._import: Future[Volume] | Future[_PreparedSegmentation] | None = None
        self._reference_volume: slicer.vtkMRMLScalarVolumeNode | None = None
        self._import_cancelled = False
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

        self.dicom_button = qt.QPushButton("Открыть папку DICOM…")
        self.dicom_button.clicked.connect(self._choose_dicom)
        self.nifti_button = qt.QPushButton("Открыть NIfTI…")
        self.nifti_button.clicked.connect(self._choose_nifti)
        self.segmentation_button = qt.QPushButton("Загрузить сегментацию…")
        self.segmentation_button.clicked.connect(self._choose_segmentation)
        form.addRow(self.dicom_button)
        form.addRow(self.nifti_button)
        form.addRow(self.segmentation_button)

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

        self.profile_status = qt.QLabel(self._core_status())
        self.profile_status.wordWrap = True
        form.addRow(self.profile_status)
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
        self.segments_table.setVisible(node is not None)

    def cleanup(self) -> None:
        """Release parameter bindings, import resources and scene observers."""
        self._import_timer.stop()
        self._import_executor.shutdown(wait=False, cancel_futures=True)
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

    @staticmethod
    def _core_status() -> str:
        try:
            from ct3d.core.config import ConfigError, load_pipeline_config
        except ImportError:
            return "Установите ct3d и его зависимости в Python 3D Slicer."

        try:
            config = load_pipeline_config(_PIPELINE_CONFIG)
        except ConfigError:
            return "Проверьте конфигурацию CT3D в configs/pipeline.yaml."
        return f"Профиль CT3D по умолчанию: {config.default_profile}"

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
            self.logic.read_ct, path, dicom=dicom
        )
        self._show_import_progress()

    def _choose_segmentation(self) -> None:
        path = qt.QFileDialog.getOpenFileName(
            self.parent, "Мультилейбловая маска", "", "NIfTI (*.nii *.nii.gz)"
        )
        volume = self.volume_selector.currentNode()
        if not path or not self.segmentation_button.enabled or volume is None:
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
        self._import = self._import_executor.submit(
            self.logic.prepare_segmentation, path, grid
        )
        self._show_import_progress()

    def _show_import_progress(self) -> None:
        self._import_cancelled = False
        self.dicom_button.enabled = self.nifti_button.enabled = False
        self._update_button()
        self.import_progress.show()
        self.cancel_import_button.show()
        self._import_timer.start()

    def _cancel_import(self) -> None:
        if self._import is not None:
            self._import_cancelled = True
            self._import.cancel()
            self.cancel_import_button.hide()

    def _finish_import(self) -> None:
        future = self._import
        if future is None or not future.done():
            return
        self._import_timer.stop()
        self._import = None
        reference = self._reference_volume
        self._reference_volume = None
        self.import_progress.hide()
        self.cancel_import_button.hide()
        self.dicom_button.enabled = self.nifti_button.enabled = True
        self._update_button()
        if self._import_cancelled:
            return
        try:
            result = future.result()
            if isinstance(result, _PreparedSegmentation):
                self._finish_segmentation(result, reference)
                return
            volume = self.logic.add_ct_volume(result)
        except ImportError:
            slicer.util.errorDisplay(
                "Установите ct3d и его зависимости в Python 3D Slicer."
            )
            return
        except (ValueError, RuntimeError, OSError) as exc:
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

    def _show_on_slices(self) -> None:
        volume = self.volume_selector.currentNode()
        if volume is not None:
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
