"""3D Slicer interface for the CT3D research toolkit."""

from concurrent.futures import Future, ThreadPoolExecutor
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

if TYPE_CHECKING:
    from ct3d.core.models import Volume

_PIPELINE_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml"
_DISCLAIMER = "Исследовательский и учебный инструмент. Не медицинское изделие."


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
        import numpy as np
        import SimpleITK as sitk
        from vtk import vtkMatrix4x4

        from ct3d.core.coords import lps_ras_affine

        grid = volume.grid
        ijk_to_lps = np.eye(4)
        # Affine columns are in (x, y, z) order, unlike Grid.spacing.
        ijk_to_lps[:3, :3] = grid.direction * grid.spacing[::-1]
        ijk_to_lps[:3, 3] = grid.origin
        ijk_to_ras = vtkMatrix4x4()
        ijk_to_ras.DeepCopy(lps_ras_affine(ijk_to_lps).ravel())
        # Both SimpleITK's NumPy view and Slicer expect (z, y, x) voxel order.
        return slicer.util.addVolumeFromArray(
            sitk.GetArrayViewFromImage(volume.image), ijk_to_ras, name="КТ"
        )


class CT3DPlannerWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    """Bind the CT3D panel to the current MRML scene."""

    def __init__(
        self, parent: slicer.qSlicerScriptedLoadableModuleWidget | None = None
    ) -> None:
        VTKObservationMixin.__init__(self)
        self._parameters: CT3DPlannerParameters | None = None
        self._gui_tag: int | None = None
        self._ct_import: Future[Volume] | None = None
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
        form.addRow(self.dicom_button)
        form.addRow(self.nifti_button)

        self.import_progress = qt.QProgressBar()
        self.import_progress.setRange(0, 0)
        self.import_progress.setAccessibleName("Чтение КТ")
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
        self._update_button()

    def exit(self) -> None:
        """Disconnect the selectors from the scene's parameter node."""
        if self._parameters is not None:
            self._parameters.disconnectGui(self._gui_tag)
            self._parameters = None
            self._gui_tag = None
        self._update_button()

    def cleanup(self) -> None:
        """Release parameter bindings, import resources and scene observers."""
        self._import_timer.stop()
        self._import_executor.shutdown(wait=False, cancel_futures=True)
        self._ct_import = None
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
        self.show_button.enabled = (
            self._parameters is not None
            and self.volume_selector.currentNode() is not None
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
        if self._ct_import is not None:
            return
        self._import_cancelled = False
        self._ct_import = self._import_executor.submit(
            self.logic.read_ct, path, dicom=dicom
        )
        self.dicom_button.enabled = self.nifti_button.enabled = False
        self.import_progress.show()
        self.cancel_import_button.show()
        self._import_timer.start()

    def _cancel_import(self) -> None:
        if self._ct_import is not None:
            self._import_cancelled = True
            self._ct_import.cancel()
            self.cancel_import_button.hide()

    def _finish_import(self) -> None:
        future = self._ct_import
        if future is None or not future.done():
            return
        self._import_timer.stop()
        self._ct_import = None
        self.import_progress.hide()
        self.cancel_import_button.hide()
        self.dicom_button.enabled = self.nifti_button.enabled = True
        if self._import_cancelled:
            return
        try:
            volume = self.logic.add_ct_volume(future.result())
        except ImportError:
            slicer.util.errorDisplay(
                "Установите ct3d и его зависимости в Python 3D Slicer."
            )
            return
        except (ValueError, RuntimeError, OSError):
            slicer.util.errorDisplay(
                "Не удалось открыть КТ. Выберите папку с одной серией "
                "однокадровых КТ-срезов или подготовленный 3D NIfTI (int16 HU)."
            )
            return

        parameters = self._parameters or self.logic.getParameterNode()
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

    def _show_on_slices(self) -> None:
        volume = self.volume_selector.currentNode()
        if volume is not None:
            slicer.util.setSliceViewerLayers(
                background=volume, label=self.label_selector.currentNode(), fit=True
            )

    def _on_scene_update_start(self, _scene: slicer.vtkMRMLScene, _event: str) -> None:
        # A scene import or close can temporarily leave references unresolved.
        self._cancel_import()
        self.exit()

    def _on_scene_update_end(self, _scene: slicer.vtkMRMLScene, _event: str) -> None:
        if self.parent.isEntered:
            self.enter()
