"""Model-independent segmentation API."""

from collections.abc import Callable
from threading import Event
from typing import Literal, Protocol

from ct3d.core.case import CaseDirectory
from ct3d.core.config import PipelineConfig, StructuresConfig

from .base import CaseSegmenter, Provenance, SegmentationResult, Segmenter
from .totalseg import SegmentationError, TotalSegmentator

__all__ = [
    "CaseSegmenter",
    "CaseSegmenterFactory",
    "Provenance",
    "SegmentationError",
    "SegmentationResult",
    "Segmenter",
    "TotalSegmentator",
]


class CaseSegmenterFactory(Protocol):
    """Create a file-based segmentation backend for one pipeline run."""

    def __call__(
        self,
        case: CaseDirectory,
        *,
        config: PipelineConfig,
        ontology: StructuresConfig,
        profile: Literal["debug", "standard", "cpu"],
        cancelled: Event,
        warning: Callable[[str], None],
    ) -> CaseSegmenter: ...


default_case_segmenter: CaseSegmenterFactory = TotalSegmentator
