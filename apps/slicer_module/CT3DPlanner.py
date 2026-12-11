"""3D Slicer interface for the CT3D research toolkit."""

from pathlib import Path

import qt
import slicer
from slicer.parameterNodeWrapper import parameterNodeWrapper
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleWidget,
)
from slicer.util import VTKObservationMixin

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
    """Provide the module's scene parameter node."""

    def getParameterNode(self) -> CT3DPlannerParameters:
        """Return the scene singleton containing the module's node references."""
        return CT3DPlannerParameters(super().getParameterNode())


class CT3DPlannerWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    """Bind the CT3D panel to the current MRML scene."""

    def __init__(
        self, parent: slicer.qSlicerScriptedLoadableModuleWidget | None = None
    ) -> None:
        VTKObservationMixin.__init__(self)
        self._parameters: CT3DPlannerParameters | None = None
        self._gui_tag: int | None = None
        super().__init__(parent)

    def setup(self) -> None:
        """Create the scene selectors, slice display action and core status."""
        super().setup()
        self.logic = CT3DPlannerLogic()
        form = qt.QFormLayout()
        self.layout.addLayout(form)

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
        """Release parameter bindings and scene observers on unload."""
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

    def _show_on_slices(self) -> None:
        volume = self.volume_selector.currentNode()
        if volume is not None:
            slicer.util.setSliceViewerLayers(
                background=volume, label=self.label_selector.currentNode(), fit=True
            )

    def _on_scene_update_start(self, _scene: slicer.vtkMRMLScene, _event: str) -> None:
        # A scene import or close can temporarily leave references unresolved.
        self.exit()

    def _on_scene_update_end(self, _scene: slicer.vtkMRMLScene, _event: str) -> None:
        if self.parent.isEntered:
            self.enter()
