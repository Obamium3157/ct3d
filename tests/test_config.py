import json
from pathlib import Path

import pytest

from ct3d.core.config import (
    ConfigError,
    PipelineConfig,
    StructuresConfig,
    load_pipeline_config,
    load_structures_config,
)

_ROOT = Path(__file__).resolve().parents[1]
_STRUCTURES = _ROOT / "configs" / "structures.yaml"
_PIPELINE = _ROOT / "configs" / "pipeline.yaml"


def test_repository_configs_load() -> None:
    structures = load_structures_config(_STRUCTURES)
    pipeline = load_pipeline_config(_PIPELINE)

    assert structures.structures["aorta"].label_id == 1
    assert structures.structures["small_bowel"].label_id == 20
    assert structures.structures["ivc"].sources["totalseg"] == "inferior_vena_cava"
    assert structures.structures["ivc"].role == "forbidden"
    assert structures.structures["bladder"].sources["totalseg"] == "urinary_bladder"
    assert all(
        entry.color is not None and entry.opacity is not None
        for entry in structures.structures.values()
    )
    assert pipeline.default_profile == "standard"
    assert pipeline.profiles.debug.fast
    assert pipeline.profiles.cpu.device == "cpu"
    assert pipeline.postprocess.compose.priority == "edits"
    assert not pipeline.mesh_smoothing.enabled
    assert pipeline.mesh_decimation.max_triangles is None


def test_pipeline_config_without_mesh_smoothing_remains_valid(tmp_path: Path) -> None:
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        _PIPELINE.read_text(encoding="utf-8").split("\nmesh_smoothing:")[0],
        encoding="utf-8",
    )

    assert not load_pipeline_config(path).mesh_smoothing.enabled
    assert load_pipeline_config(path).mesh_decimation.max_triangles is None


def test_postprocessing_can_be_enabled_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "pipeline.yaml"
    contents = _PIPELINE.read_text(encoding="utf-8")
    contents = contents.replace("enabled: false", "enabled: true")
    contents = contents.replace("min_volume_mm3: 0.0", "min_volume_mm3: 12.5")
    contents = contents.replace("max_volume_mm3: null", "max_volume_mm3: 5.0")
    contents = contents.replace("radius_mm: 0.0", "radius_mm: 1.25")
    path.write_text(contents, encoding="utf-8")

    config = load_pipeline_config(path).postprocess

    assert config.connected_components.enabled
    assert config.connected_components.min_volume_mm3 == 12.5
    assert config.fill_holes.enabled
    assert config.fill_holes.max_volume_mm3 == 5.0
    assert config.smoothing.enabled
    assert config.smoothing.radius_mm == 1.25


@pytest.mark.parametrize(
    ("original", "replacement", "error"),
    [
        ("schema_version: 1", "schema_version: 2", "schema_version"),
        ("schema_version: 1", "schema_version: true", "schema_version"),
        ("schema_version: 1", "", "schema_version"),
        ("default_profile: standard", "default_profile: other", "default_profile"),
        ("priority: edits", "priorty: edits", r"compose\.priorty"),
        ("connectivity: 6", "connectivity: 8", r"connected_components\.connectivity"),
        ("radius_mm: 0.0", "radius_mm: -1", r"smoothing\.radius_mm"),
        ("radius_mm: 0.0", "radius_mm: .inf", r"smoothing\.radius_mm"),
        ("max_volume_mm3: null", "max_volume_mm3: '5'", r"fill_holes\.max_volume_mm3"),
        ("iterations: 5", "iterations: 0", r"mesh_smoothing\.iterations"),
        ("relaxation: 0.3", "relaxation: 0.6", r"mesh_smoothing\.relaxation"),
        ("max_triangles: null", "max_triangles: 0", r"mesh_decimation\.max_triangles"),
        (
            "max_surface_error_mm: 1.0",
            "max_surface_error_mm: -0.5",
            r"mesh_decimation\.max_surface_error_mm",
        ),
    ],
)
def test_pipeline_rejects_invalid_fields(
    tmp_path: Path, original: str, replacement: str, error: str
) -> None:
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        _PIPELINE.read_text(encoding="utf-8").replace(original, replacement),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match=rf"pipeline\.yaml:.*{error}"):
        load_pipeline_config(path)


@pytest.mark.parametrize(
    ("original", "replacement", "error"),
    [
        ("label_id: 1", "label_id: 0", r"structures\.aorta\.label_id"),
        (
            "label_id: 20",
            "label_id: 1",
            r"structures\.small_bowel\.label_id duplicates",
        ),
        ("totalseg: small_bowel", "totalseg: aorta", r"small_bowel\.sources\.totalseg"),
        ("avoid_weight: 5.0", "", "requires avoid_weight"),
        ("role: avoid", "role: penetrable", "requires traversal_cost"),
        ("opacity: 0.9", "opacity: 1.1", r"structures\.aorta\.opacity"),
        ("[0.85, 0.1, 0.1]", "[0.85, 0.1]", r"structures\.aorta\.color"),
        ("[0.85, 0.1, 0.1]", "[0.85, -0.1, 0.1]", r"structures\.aorta\.color\.1"),
        ("  aorta:", "  Aorta:", r"structures\.Aorta"),
    ],
)
def test_structures_reject_invalid_ontology(
    tmp_path: Path, original: str, replacement: str, error: str
) -> None:
    path = tmp_path / "structures.yaml"
    path.write_text(
        _STRUCTURES.read_text(encoding="utf-8").replace(original, replacement),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match=rf"structures\.yaml:.*{error}"):
        load_structures_config(path)


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("schema_version: 1\nschema_version: 2", r":2:1: duplicate mapping key"),
        ("? 1\n: value", r":1:3: mapping keys must be strings"),
        ("schema_version: [", "invalid YAML"),
        ("schema_version: !!int invalid", "invalid YAML"),
        ("schema_version: !!bool invalid", "invalid YAML"),
        ("schema_version: !!timestamp invalid", "invalid YAML"),
        ("!!python/object/apply:builtins.str ['value']", "invalid YAML"),
        ("", "<root>"),
    ],
)
def test_invalid_yaml_reports_file(tmp_path: Path, contents: str, message: str) -> None:
    path = tmp_path / "pipeline.yaml"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ConfigError, match=rf"pipeline\.yaml.*{message}"):
        load_pipeline_config(path)


def test_missing_config_reports_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"missing\.yaml: cannot read configuration"):
        load_pipeline_config(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    ("name", "model"), [("structures", StructuresConfig), ("pipeline", PipelineConfig)]
)
def test_exported_schema_matches_runtime_model(
    name: str, model: type[StructuresConfig] | type[PipelineConfig]
) -> None:
    path = _ROOT / "schemas" / f"{name}.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    assert schema == {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **model.model_json_schema(),
    }
