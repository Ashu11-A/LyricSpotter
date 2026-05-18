"""Sliding-window subtitle region delimiter."""

from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.delimiter.roi import recalibrate_roi_tracker
from src.delimiter.data import SubtitleROITracker
from src.models.ocr import OCRController


class SlidingWindowRegionDelimiter:
    """Maintains the active subtitle ROI with burst-based sliding calibration.

    The delimiter keeps a rolling window of recently decoded frames. Whenever
    the tracker asks for recalibration, the window is passed through OCR-based
    cluster detection so the active region can expand to cover recent subtitle
    size and position changes without writing intermediate artifacts to disk.
    """

    def __init__(
        self,
        tracker: SubtitleROITracker,
        ocr_engine: OCRController,
        log_fn: Callable[[str], None] = print,
        label_prefix: str = "",
        debug_dir: Path | None = None,
    ) -> None:
        self.tracker = tracker
        self.ocr_engine = ocr_engine
        self.log_fn = log_fn
        self.label_prefix = label_prefix
        self.debug_dir = debug_dir
        self._frame_window: deque[tuple[int, np.ndarray]] = deque()

    @property
    def active_roi(self) -> tuple[int, int, int, int]:
        return self.tracker.working_roi

    @property
    def window_duration_ms(self) -> int:
        return self._window_duration_ms

    def observe(self, frame: np.ndarray, timestamp_ms: int) -> tuple[int, int, int, int]:
        """Add a frame to the sliding window and update ROI when due."""
        self._frame_window.append((timestamp_ms, frame))
        self._trim_frame_window(timestamp_ms)

        is_initial_calibration = self.tracker.last_calibration_ms < 0
        window_duration_ms = self._window_duration_ms
        window_ready = window_duration_ms >= self.tracker.min_sliding_window_ms
        should_calibrate = self.tracker.needs_calibration(timestamp_ms) and (
            not is_initial_calibration or window_ready
        )
        if should_calibrate:
            recalibrate_roi_tracker(
                self.tracker,
                [frame for _, frame in self._frame_window],
                self.ocr_engine,
                timestamp_ms,
                log_fn=self.log_fn,
                label_prefix=self.label_prefix,
                debug_dir=self.debug_dir,
            )

        return self.active_roi

    @property
    def _window_duration_ms(self) -> int:
        if len(self._frame_window) < 2:
            return 0
        return self._frame_window[-1][0] - self._frame_window[0][0]

    def _trim_frame_window(self, timestamp_ms: int) -> None:
        """Keep at least the configured minimum duration in the frame window."""
        max_window_ms = self.tracker.min_sliding_window_ms + self.tracker.base_interval_ms
        while (
            len(self._frame_window) > self.tracker.calibration_burst_size
            and timestamp_ms - self._frame_window[0][0] > max_window_ms
            and self._window_duration_ms > self.tracker.min_sliding_window_ms
        ):
            self._frame_window.popleft()
