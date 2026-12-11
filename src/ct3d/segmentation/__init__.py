"""Model-independent segmentation API."""

from .base import Provenance, SegmentationResult, Segmenter
from .totalseg import SegmentationError, TotalSegmentator

__all__ = [
    "Provenance",
    "SegmentationError",
    "SegmentationResult",
    "Segmenter",
    "TotalSegmentator",
]
