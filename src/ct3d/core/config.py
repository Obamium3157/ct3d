"""Versioned configuration for structure labels and pipeline parameters."""

from collections.abc import Hashable
from pathlib import Path
from typing import Annotated, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from yaml.error import MarkedYAMLError
from yaml.nodes import MappingNode

_IDENTIFIER_PATTERN = r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$"
_IDENTIFIER_KEYS = {"propertyNames": {"pattern": _IDENTIFIER_PATTERN}}
_Identifier = Annotated[str, Field(pattern=_IDENTIFIER_PATTERN)]
_SourceLabel = Annotated[str, Field(min_length=1)]
_NonNegative = Annotated[float, Field(ge=0)]
_Positive = Annotated[float, Field(gt=0)]
_Fraction = Annotated[float, Field(ge=0, le=1)]
_ProfileName = Literal["debug", "standard", "cpu"]


class ConfigError(ValueError):
    """A configuration file could not be read, parsed, or validated."""


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _VersionedConfig(_ConfigModel):
    schema_version: Annotated[int, Field(ge=1, le=1)]


class StructureConfig(_ConfigModel):
    """One project label and its source model mappings and display settings."""

    label_id: Annotated[int, Field(ge=1, le=32767)]
    sources: Annotated[
        dict[_Identifier, _SourceLabel],
        Field(min_length=1, json_schema_extra=_IDENTIFIER_KEYS),
    ]
    category: _Identifier
    venous_opacity: _Fraction | None = None
    role: Literal["target", "forbidden", "avoid", "penetrable", "neutral"]
    margin_mm: _NonNegative | None = None
    avoid_weight: _Positive | None = None
    traversal_cost: _NonNegative | None = None
    color: (
        Annotated[
            list[_Fraction],
            Field(
                min_length=3, max_length=3, description="Normalized RGB for display."
            ),
        ]
        | None
    ) = None
    opacity: (
        Annotated[
            _Fraction, Field(description="Display opacity: 0 transparent, 1 opaque.")
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def _validate_role_parameters(self) -> "StructureConfig":
        if self.role == "avoid" and self.avoid_weight is None:
            raise ValueError("role 'avoid' requires avoid_weight")
        if self.role == "penetrable" and self.traversal_cost is None:
            raise ValueError("role 'penetrable' requires traversal_cost")
        return self


class StructuresConfig(_VersionedConfig):
    """The project ontology. Label ID zero is reserved for background."""

    default_margin_mm: _NonNegative | None = None
    structures: Annotated[
        dict[_Identifier, StructureConfig],
        Field(min_length=1, json_schema_extra=_IDENTIFIER_KEYS),
    ]

    @model_validator(mode="after")
    def _validate_unique_labels(self) -> "StructuresConfig":
        labels: dict[int, str] = {}
        sources: dict[tuple[str, str], str] = {}
        for name, structure in self.structures.items():
            if structure.label_id in labels:
                previous = labels[structure.label_id]
                raise ValueError(
                    f"structures.{name}.label_id duplicates structures.{previous}"
                )
            labels[structure.label_id] = name
            for model, label in structure.sources.items():
                key = (model, label)
                if key in sources:
                    raise ValueError(
                        f"structures.{name}.sources.{model} duplicates "
                        f"structures.{sources[key]}.sources.{model}"
                    )
                sources[key] = name
        return self


class SegmentationProfile(_ConfigModel):
    """Settings for segmentation and the isotropic working grid in mm."""

    fast: bool
    spacing_mm: _Positive
    device: Literal["auto", "cpu", "gpu"]
    force_split: bool
    roi_subset: bool
    timeout_seconds: _Positive = 3600.0


class SegmentationProfiles(_ConfigModel):
    """The three supported segmentation profiles."""

    debug: SegmentationProfile
    standard: SegmentationProfile
    cpu: SegmentationProfile


class ComposeConfig(_ConfigModel):
    """Precedence where manual edits and automatic labels overlap."""

    priority: Literal["edits", "auto"]


class ConnectedComponentsConfig(_ConfigModel):
    """Component filtering by adjacency, rank, and minimum volume in mm³."""

    enabled: bool
    connectivity: Literal[6, 18, 26]
    keep_largest: bool
    min_volume_mm3: _NonNegative


class FillHolesConfig(_ConfigModel):
    """Hole filling with an optional maximum hole volume in mm³."""

    enabled: bool
    max_volume_mm3: _NonNegative | None


class SmoothingConfig(_ConfigModel):
    """Mask smoothing with a radius in mm."""

    enabled: bool
    radius_mm: _NonNegative


class PostprocessConfig(_ConfigModel):
    """Settings for composition, component filtering, hole filling, smoothing."""

    compose: ComposeConfig
    connected_components: ConnectedComponentsConfig
    fill_holes: FillHolesConfig
    smoothing: SmoothingConfig


class MeshSmoothingConfig(_ConfigModel):
    """Uniform Laplacian smoothing settings for mesh vertices."""

    enabled: bool = False
    iterations: Annotated[int, Field(ge=1)] = 5
    relaxation: Annotated[float, Field(gt=0, le=0.5)] = 0.3


class MeshDecimationConfig(_ConfigModel):
    """Triangle cap and surface deviation budget for a single mesh."""

    max_triangles: Annotated[int, Field(ge=1)] | None = None
    max_surface_error_mm: _NonNegative = 1.0


class PipelineConfig(_VersionedConfig):
    """Segmentation profiles and shared postprocessing and meshing parameters."""

    default_profile: _ProfileName
    profiles: SegmentationProfiles
    postprocess: PostprocessConfig
    mesh_smoothing: MeshSmoothingConfig = Field(default_factory=MeshSmoothingConfig)
    mesh_decimation: MeshDecimationConfig = Field(default_factory=MeshDecimationConfig)


class _MappingError(MarkedYAMLError):
    pass


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(
        self, node: MappingNode, deep: bool = False
    ) -> dict[Hashable, object]:
        if not isinstance(node, MappingNode):
            raise _MappingError(
                problem="expected a mapping", problem_mark=node.start_mark
            )
        mapping: dict[Hashable, object] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise _MappingError(
                    problem="mapping keys must be strings",
                    problem_mark=key_node.start_mark,
                )
            if key in mapping:
                raise _MappingError(
                    problem="duplicate mapping key", problem_mark=key_node.start_mark
                )
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


_Model = TypeVar("_Model", bound=_VersionedConfig)


def _load_config(path: str | Path, model: type[_Model]) -> _Model:
    path = Path(path)
    try:
        contents = path.read_text(encoding="utf-8-sig")
    except UnicodeError:
        raise ConfigError(f"{path}: expected a UTF-8 YAML file") from None
    except OSError as error:
        raise ConfigError(
            f"{path}: cannot read configuration ({error.strerror})"
        ) from None

    try:
        data = yaml.load(contents, Loader=_ConfigLoader)
    except MarkedYAMLError as error:
        mark = error.problem_mark
        location = f":{mark.line + 1}:{mark.column + 1}" if mark else ""
        problem = error.problem if isinstance(error, _MappingError) else "invalid YAML"
        raise ConfigError(f"{path}{location}: {problem}") from None
    except (
        yaml.YAMLError,
        RecursionError,
        ValueError,
        OverflowError,
        LookupError,
        AttributeError,
    ):
        # PyYAML's scalar constructors can raise built-ins for malformed explicit tags.
        raise ConfigError(f"{path}: invalid YAML") from None

    try:
        return model.model_validate(data)
    except ValidationError as error:
        messages = []
        for detail in error.errors(
            include_input=False, include_context=False, include_url=False
        ):
            field = ".".join(map(str, detail["loc"])) or "<root>"
            messages.append(f"{path}: {field}: {detail['msg']}")
        raise ConfigError("\n".join(messages)) from None


def load_structures_config(
    path: str | Path = "configs/structures.yaml",
) -> StructuresConfig:
    """Load the structure ontology from YAML, raising ConfigError on invalid input."""
    return _load_config(path, StructuresConfig)


def load_pipeline_config(path: str | Path = "configs/pipeline.yaml") -> PipelineConfig:
    """Load pipeline settings from YAML or raise ConfigError."""
    return _load_config(path, PipelineConfig)
