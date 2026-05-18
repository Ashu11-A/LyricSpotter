"""Subtitle region delimiting pipeline."""

from src.delimiter.data import (
    SegmentResult,
    SubtitleEntry,
    SubtitleROITracker,
    TransitionDraft,
)
from src.delimiter.dedup import deduplicate_subtitle_entries
from src.delimiter.roi import (
    collect_primary_cluster_box,
    default_subtitle_roi,
    extract_default_subtitle_region,
    extract_roi_region,
    initialize_roi_tracker,
    recalibrate_roi_tracker,
)
from src.delimiter.sampling import extract_subtitle_timings, merge_calibration_history
from src.delimiter.sliding_window import SlidingWindowRegionDelimiter
from src.delimiter.transitions import (
    binary_search_transition_point,
    refine_transition_point,
)

__all__ = [
    "SlidingWindowRegionDelimiter",
    "SegmentResult",
    "SubtitleEntry",
    "SubtitleROITracker",
    "TransitionDraft",
    "binary_search_transition_point",
    "collect_primary_cluster_box",
    "deduplicate_subtitle_entries",
    "default_subtitle_roi",
    "extract_default_subtitle_region",
    "extract_roi_region",
    "extract_subtitle_timings",
    "initialize_roi_tracker",
    "merge_calibration_history",
    "recalibrate_roi_tracker",
    "refine_transition_point",
]
