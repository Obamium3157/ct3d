"""Exercise the registered module in a fresh Slicer process with --testing."""

import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

import slicer


def run() -> None:
    """Check core imports, module activation, slice layers and MRML persistence."""
    import numpy as np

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


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        slicer.util.exit(0)
