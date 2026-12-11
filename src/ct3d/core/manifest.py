"""Versioned metadata for a case and its immutable stage runs."""

import re
from pathlib import PureWindowsPath
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationInfo,
    field_validator,
    model_validator,
)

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


class ManifestError(ValueError):
    """The case manifest is unreadable or has invalid or unsupported metadata."""


class _ManifestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class StageRun(_ManifestModel):
    """Provenance and relative output filenames for a published stage run."""

    run_id: _RunID
    version: Annotated[str, Field(min_length=1)]
    profile: str | None
    parameters: dict[str, JsonValue]
    input_hashes: dict[str, _Digest]
    cache_key: _Digest
    outputs: Annotated[list[str], Field(min_length=1)]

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
    """Schema version two of the case manifest."""

    schema_version: Annotated[
        int, Field(ge=MANIFEST_SCHEMA_VERSION, le=MANIFEST_SCHEMA_VERSION)
    ]
    case_id: _CaseID
    stages: dict[Stage, StageHistory]

    @model_validator(mode="before")
    @classmethod
    def _migrate_v1(cls, data: object) -> object:
        if isinstance(data, dict):
            version = data.get("schema_version")
            if type(version) is int and version == 1:
                stages = data.get("stages")
                if isinstance(stages, dict) and "00_preparation" in stages:
                    raise ValueError("preparation runs require schema version 2")
                return {**data, "schema_version": MANIFEST_SCHEMA_VERSION}
        return data
