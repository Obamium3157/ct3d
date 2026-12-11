import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ct3d.core.config import ConfigError

_ROOT = Path(__file__).resolve().parents[1]


def _model(source: Path) -> Mock:
    model = Mock()
    model.GetStorageNode.return_value.GetFullNameFromFileName.return_value = str(source)
    return model


def test_slicer_updates_display_styles_from_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh_run = tmp_path / "mesh-run"
    aorta = _model(mesh_run / "label_1.vtp")
    smoothed = _model(mesh_run / "label_1_smoothed.vtp")
    bowel = _model(mesh_run / "label_20.vtp")
    unknown = _model(mesh_run / "label_32767.vtp")
    other_run = _model(tmp_path / "other-run" / "label_1.vtp")
    without_storage = Mock()
    without_storage.GetStorageNode.return_value = None

    nodes = Mock(
        return_value=[aorta, smoothed, bowel, unknown, other_run, without_storage]
    )
    monkeypatch.setitem(
        sys.modules,
        "slicer",
        SimpleNamespace(util=SimpleNamespace(getNodesByClass=nodes)),
    )
    adapter = runpy.run_path(
        str(_ROOT / "apps/slicer_module/structure_display/__init__.py")
    )
    apply_styles = adapter["apply_structure_styles"]
    yaml = (_ROOT / "configs/structures.yaml").read_text(encoding="utf-8")
    palette = tmp_path / "structures.yaml"
    palette.write_text(yaml, encoding="utf-8")

    assert apply_styles(mesh_run, palette) == 3
    nodes.assert_called_once_with("vtkMRMLModelNode")
    for model in (aorta, smoothed):
        display = model.GetDisplayNode.return_value
        display.SetColor.assert_called_once_with(0.85, 0.1, 0.1)
        display.SetOpacity.assert_called_once_with(0.9)
        display.SetScalarVisibility.assert_called_once_with(False)
    bowel_display = bowel.GetDisplayNode.return_value
    bowel_display.SetColor.assert_called_once_with(0.95, 0.65, 0.33)
    bowel_display.SetOpacity.assert_called_once_with(0.65)
    for model in (unknown, other_run, without_storage):
        assert not model.GetDisplayNode.return_value.mock_calls

    bowel_display.reset_mock()
    palette.write_text(
        yaml.replace("opacity: 0.9", "opacity: 0")
        .replace("color: [0.85, 0.1, 0.1]", "color: [0, 0.5, 1]")
        .replace("    color: [0.95, 0.65, 0.33]\n", "")
        .replace("opacity: 0.65", "opacity: null"),
        encoding="utf-8",
    )
    assert apply_styles(mesh_run, palette) == 2
    for model in (aorta, smoothed):
        display = model.GetDisplayNode.return_value
        display.SetColor.assert_called_with(0, 0.5, 1)
        display.SetOpacity.assert_called_with(0)
    assert not bowel_display.mock_calls

    nodes.reset_mock()
    palette.write_text(yaml.replace("opacity: 0.9", "opacity: -0.1"), encoding="utf-8")
    with pytest.raises(ConfigError, match=r"structures\.aorta\.opacity"):
        apply_styles(mesh_run, palette)
    nodes.assert_not_called()
