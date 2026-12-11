"""Segmentation contracts shared by model adapters and their callers."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Protocol

import SimpleITK as sitk
from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from ct3d.core.models import LabelMap


class Provenance(BaseModel):
    """Reproducibility metadata for a segmentation run.

    Record the SHA-256 of the input CT, the effective model parameters and
    the processing profile. Duration is wall-clock time in seconds.
    Peak memory is the maximum resident RAM of the model process in bytes.
    """

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    schema_version: Annotated[int, Field(ge=1, le=1)]
    model: Annotated[str, Field(min_length=1)]
    model_version: Annotated[str, Field(min_length=1)]
    weights_version: Annotated[str, Field(min_length=1)] | None = None
    parameters: dict[str, JsonValue]
    input_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    profile: Annotated[str, Field(min_length=1)]
    duration_seconds: Annotated[float, Field(ge=0)]
    peak_memory_bytes: Annotated[int, Field(ge=0)]

    @field_validator("parameters")
    @classmethod
    def _validate_parameters(
        cls, parameters: dict[str, JsonValue]
    ) -> dict[str, JsonValue]:
        json.dumps(parameters, allow_nan=False)
        return parameters


@dataclass
class SegmentationResult:
    """A multilabel mask in project IDs and the provenance of its run."""

    labels: LabelMap
    provenance: Provenance


class Segmenter(Protocol):
    """Structural interface implemented by segmentation backends."""

    name: str
    version: str

    def segment(self, volume: sitk.Image, structures: list[str]) -> SegmentationResult:
        """Segment project structure names from a scalar int16 3D CT in HU.

        The CT and the result mask use LPS geometry in mm. The returned
        mask uses project label IDs, with 0 reserved for background.
        """
        ...


class CaseSegmenter(Segmenter, Protocol):
    """A segmenter that publishes labels and provenance in a case run."""

    def segment_case(self, structures: list[str], *, force: bool = False) -> Path:
        """Publish the prepared case's segmentation and return its run directory."""
        ...
