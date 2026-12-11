"""Versioned metadata for a case and its immutable stage runs."""

import re
from pathlib import PureWindowsPath
from typing import Annotated, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationInfo,
    field_validator,
    model_validator,
)

from .grid import Grid

CASE_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
Stage = Literal[
    "00_input",
    "00_preparation",
    "01_segmentation",
    "02_edits",
    "03_effective",
    "04_meshes",
    "05_planning",
    "reports",
]
MANIFEST_SCHEMA_VERSION = 2
_Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
_RunID = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
_CaseID = Annotated[str, Field(pattern=CASE_ID_PATTERN)]
_PositiveInt = Annotated[int, Field(gt=0)]
_PositiveFloat = Annotated[float, Field(gt=0)]
# A manifest-level migration receives decoded JSON arrays as Python lists.
# Allow tuple conversion for the containers while keeping their elements strict.
_Vector = Annotated[tuple[float, float, float], Field(strict=False)]


class ManifestError(ValueError):
    """The case manifest is unreadable or has invalid or unsupported metadata."""


class _ManifestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class GridMetadata(_ManifestModel):
    """LPS geometry in mm. Size and spacing use (z, y, x) order."""

    size: Annotated[
        tuple[_PositiveInt, _PositiveInt, _PositiveInt], Field(strict=False)
    ]
    spacing: Annotated[
        tuple[_PositiveFloat, _PositiveFloat, _PositiveFloat], Field(strict=False)
    ]
    origin: _Vector
    direction: Annotated[tuple[_Vector, _Vector, _Vector], Field(strict=False)]

    @model_validator(mode="after")
    def _validate_geometry(self) -> "GridMetadata":
        self.to_grid()
        return self

    @classmethod
    def from_grid(cls, grid: Grid) -> "GridMetadata":
        """Capture a grid in LPS mm, with direction stored as matrix rows."""
        first, second, third = (
            (float(row[0]), float(row[1]), float(row[2])) for row in grid.direction
        )
        return cls(
            size=grid.size,
            spacing=grid.spacing,
            origin=grid.origin,
            direction=(first, second, third),
        )

    def to_grid(self) -> Grid:
        """Recover the LPS grid in mm. Direction columns are image x, y, z."""
        return Grid(self.size, self.spacing, self.origin, np.array(self.direction))


class StageRun(_ManifestModel):
    """Provenance and relative output filenames for a published stage run."""

    run_id: _RunID
    version: Annotated[str, Field(min_length=1)]
    profile: str | None
    parameters: dict[str, JsonValue]
    input_hashes: dict[str, _Digest]
    cache_key: _Digest
    outputs: Annotated[list[str], Field(min_length=1)]
    geometry: GridMetadata | None = None

    @field_validator("outputs")
    @classmethod
    def _validate_outputs(cls, outputs: list[str]) -> list[str]:
        for output in outputs:
            for part in output.split("/"):
                if (
                    not part
                    or part.endswith((".", " "))
                    or re.search(r'[<>:"\\|?*\x00-\x1f]', part)
                    or PureWindowsPath(part).is_reserved()
                ):
                    raise ValueError("expected a portable relative output filename")
        return outputs


class StageHistory(_ManifestModel):
    """Published runs in publication order and the ID of the selected run."""

    current: _RunID
    runs: Annotated[list[StageRun], Field(min_length=1)]

    @field_validator("runs")
    @classmethod
    def _validate_runs(
        cls, runs: list[StageRun], info: ValidationInfo
    ) -> list[StageRun]:
        run_ids = {run.run_id for run in runs}
        if len(run_ids) != len(runs) or info.data.get("current") not in run_ids:
            raise ValueError("expected distinct run IDs including the current run")
        return runs


class CaseManifest(_ManifestModel):
    """Case manifest v2 with CT geometry and preparation run history."""

    schema_version: Annotated[
        int, Field(ge=MANIFEST_SCHEMA_VERSION, le=MANIFEST_SCHEMA_VERSION)
    ]
    case_id: _CaseID
    stages: dict[Stage, StageHistory]

    @model_validator(mode="before")
    @classmethod
    def _migrate_v1(cls, data: object) -> object:
        if (
            isinstance(data, dict)
            and type(data.get("schema_version")) is int
            and data["schema_version"] == 1
        ):
            stages = data.get("stages")
            if isinstance(stages, dict) and "00_preparation" in stages:
                raise ValueError("preparation runs require schema version 2")
            return {**data, "schema_version": MANIFEST_SCHEMA_VERSION}
        return data
