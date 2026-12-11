"""Apply the CT3D structure palette to meshes already loaded in 3D Slicer."""

import re
from pathlib import Path

from ct3d.core.config import load_structures_config

_MESH_NAME = re.compile(r"label_([1-9][0-9]*)(?:_smoothed)?\.vtp")


def apply_structure_styles(
    mesh_directory: str | Path, structures_path: str | Path
) -> int:
    """Apply RGB and opacity to models from one mesh run and return the count.

    Run inside 3D Slicer after importing the VTP files as models. The label ID
    comes from the source filename, so renaming a node in the scene is fine.
    Raises ConfigError for invalid YAML before updating any scene nodes.
    """
    import slicer

    config = load_structures_config(structures_path)
    styles = {str(item.label_id): item for item in config.structures.values()}
    directory = Path(mesh_directory).resolve()
    styled = 0
    for model in slicer.util.getNodesByClass("vtkMRMLModelNode"):
        storage = model.GetStorageNode()
        filename = storage.GetFullNameFromFileName() if storage is not None else None
        if not filename:
            continue
        source = Path(filename)
        match = _MESH_NAME.fullmatch(source.name)
        if match is None or source.parent.resolve() != directory:
            continue
        style = styles.get(match[1])
        display = model.GetDisplayNode()
        if style is None or display is None:
            continue
        if style.color is not None:
            display.SetScalarVisibility(False)
            display.SetColor(*style.color)
        if style.opacity is not None:
            display.SetOpacity(style.opacity)
        if style.color is not None or style.opacity is not None:
            styled += 1
    return styled
