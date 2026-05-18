"""Terminal UI and progress reporting utilities for parallel workers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Self

from rich import box
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text


@dataclass(frozen=True)
class ProcessingSummary:
    """Final extraction counters shown after the live display stops."""

    raw_subtitles: int | None = None
    final_subtitles: int | None = None
    removed_duplicates: int | None = None
    srt_path: str | None = None
    transcription_path: str | None = None
    debug_video_path: str | None = None
    debug_image_dir: str | None = None


@dataclass(frozen=True)
class ROIState:
    """Current ROI state for one sampling segment."""

    timestamp_ms: int
    frame_width: int
    frame_height: int
    search_roi: tuple[int, int, int, int]
    working_roi: tuple[int, int, int, int]
    history_size: int
    window_duration_ms: int
    next_calibration_ms: int
    last_calibration_ms: int


class ParallelProgressReporter:
    """Thread-safe Rich TUI for the extraction pipeline.

    Sampling workers, binary-search refinements, and debug-video generation all
    update this single live display so terminal output stays organized.
    """

    def __init__(self, total_duration_ms: int) -> None:
        self._total_ms = max(total_duration_ms, 1)
        self._per_segment_ms: dict[int, int] = {}
        self._phase = "Inicializando"
        self._status = "Preparando processamento"
        self._metadata: list[tuple[str, str]] = []
        self._segments: list[tuple[int, int, int]] = []
        self._roi_states: dict[int, ROIState] = {}
        self._logs: deque[str] = deque(maxlen=8)
        self._images_processed = 0
        self._binary_search_active = 0
        self._binary_search_total = 0
        self._binary_search_images = 0
        self._sampler_jobs_active = 0
        self._debug_frames_done = 0
        self._debug_frames_total: int | None = None
        self._summary = ProcessingSummary()
        self._started_at = time.monotonic()
        self._live: Live | None = None
        self._lock = threading.RLock()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.stop()

    def start(self) -> None:
        with self._lock:
            if self._live is not None:
                return
            self._live = Live(
                self._render(),
                refresh_per_second=6,
                transient=False,
            )
            self._live.start()

    def stop(self) -> None:
        with self._lock:
            if self._live is None:
                return
            self._refresh_locked()
            self._live.stop()
            self._live = None

    def set_metadata(self, items: list[tuple[str, str]]) -> None:
        with self._lock:
            self._metadata = items
            self._refresh_locked()

    def set_segments(self, segments: list[tuple[int, int]]) -> None:
        with self._lock:
            self._segments = [
                (index, segment_start_ms, segment_end_ms)
                for index, (segment_start_ms, segment_end_ms) in enumerate(segments)
            ]
            self._refresh_locked()

    def set_phase(self, phase: str, status: str | None = None) -> None:
        with self._lock:
            self._phase = phase
            if status is not None:
                self._status = status
            self._refresh_locked()

    def set_status(self, status: str) -> None:
        with self._lock:
            self._status = status
            self._refresh_locked()

    def update(self, segment_index: int, processed_ms: int) -> None:
        with self._lock:
            self._per_segment_ms[segment_index] = max(0, processed_ms)
            self._refresh_locked()

    def sampler_started(self) -> None:
        with self._lock:
            self._sampler_jobs_active += 1
            self._refresh_locked()

    def sampler_finished(self) -> None:
        with self._lock:
            self._sampler_jobs_active = max(0, self._sampler_jobs_active - 1)
            self._refresh_locked()

    def update_roi(
        self,
        segment_index: int,
        *,
        timestamp_ms: int,
        frame_width: int,
        frame_height: int,
        search_roi: tuple[int, int, int, int],
        working_roi: tuple[int, int, int, int],
        history_size: int,
        window_duration_ms: int,
        next_calibration_ms: int,
        last_calibration_ms: int,
    ) -> None:
        with self._lock:
            self._roi_states[segment_index] = ROIState(
                timestamp_ms=timestamp_ms,
                frame_width=frame_width,
                frame_height=frame_height,
                search_roi=search_roi,
                working_roi=working_roi,
                history_size=history_size,
                window_duration_ms=window_duration_ms,
                next_calibration_ms=next_calibration_ms,
                last_calibration_ms=last_calibration_ms,
            )
            self._refresh_locked()

    def image_processed(self, count: int = 1, *, binary_search: bool = False) -> None:
        with self._lock:
            self._images_processed += count
            if binary_search:
                self._binary_search_images += count
            self._refresh_locked()

    def binary_search_started(self) -> None:
        with self._lock:
            self._binary_search_active += 1
            self._binary_search_total += 1
            self._refresh_locked()

    def binary_search_finished(self) -> None:
        with self._lock:
            self._binary_search_active = max(0, self._binary_search_active - 1)
            self._refresh_locked()

    def update_debug_video(self, frames_done: int, frames_total: int) -> None:
        with self._lock:
            self._debug_frames_done = frames_done
            self._debug_frames_total = max(frames_total, 1)
            self._refresh_locked()

    def set_summary(self, summary: ProcessingSummary) -> None:
        with self._lock:
            self._summary = summary
            self._refresh_locked()

    def log(self, message: str) -> None:
        with self._lock:
            cleaned = " ".join(message.strip().split())
            if cleaned:
                self._logs.append(cleaned)
            self._refresh_locked()

    def _refresh_locked(self) -> None:
        if self._live is not None:
            self._live.update(self._render())

    def _render(self) -> Group:
        total_done = min(sum(self._per_segment_ms.values()), self._total_ms)
        progress_pct = min(total_done / self._total_ms * 100, 100)
        elapsed_s = max(0.0, time.monotonic() - self._started_at)

        header = Table.grid(expand=True)
        header.add_column(justify="left")
        header.add_column(justify="right")
        header.add_row(
            Text("LyricSpotter", style="bold cyan"),
            Text(f"{self._phase} | {elapsed_s:,.0f}s", style="bold"),
        )
        header.add_row(Text(self._status, style="white"), Text(f"{progress_pct:5.1f}%"))

        progress = Table.grid(expand=True)
        progress.add_column(ratio=1)
        progress.add_column(justify="right", width=24)
        progress.add_row(
            ProgressBar(total=100, completed=progress_pct, width=None),
            f"{total_done / 1000:.1f}s / {self._total_ms / 1000:.1f}s",
        )

        counters = Table(box=box.SIMPLE_HEAVY, expand=True, show_header=True)
        counters.add_column("Métrica", style="cyan")
        counters.add_column("Valor", justify="right", style="bold")
        counters.add_row("Jobs rodando", f"{self._active_jobs():,}")
        counters.add_row("Amostradores ativos", f"{self._sampler_jobs_active:,}")
        counters.add_row("Imagens processadas", f"{self._images_processed:,}")
        counters.add_row("Buscas binárias ativas", f"{self._binary_search_active:,}")
        counters.add_row("Buscas binárias iniciadas", f"{self._binary_search_total:,}")
        counters.add_row("Imagens em busca binária", f"{self._binary_search_images:,}")
        if self._debug_frames_total is not None:
            counters.add_row(
                "Frames do vídeo debug",
                f"{self._debug_frames_done:,}/{self._debug_frames_total:,}",
            )

        details = Table.grid(expand=True)
        details.add_column(ratio=1)
        details.add_column(ratio=1)
        details.add_row(self._metadata_table(), self._segments_table())

        renderables: list[object] = [
            Panel(Group(header, progress), title="Execução", border_style="cyan"),
            counters,
            details,
            self._roi_panel(),
        ]

        if self._logs:
            renderables.append(self._logs_panel())
        summary = self._summary_panel()
        if summary is not None:
            renderables.append(summary)

        return Group(*renderables)

    def _metadata_table(self) -> Panel:
        table = Table.grid(expand=True)
        table.add_column(style="cyan", width=14)
        table.add_column()
        for label, value in self._metadata:
            table.add_row(label, value)
        return Panel(table, title="Entrada", border_style="blue")

    def _segments_table(self) -> Panel:
        table = Table(box=None, expand=True, show_header=True)
        table.add_column("ROI", justify="right", width=4)
        table.add_column("Intervalo")
        table.add_column("Sliding window", ratio=2)
        table.add_column("%", justify="right", width=7)
        for index, start_ms, end_ms in self._segments:
            done_ms = min(self._per_segment_ms.get(index, 0), end_ms - start_ms)
            pct = done_ms / max(end_ms - start_ms, 1) * 100
            table.add_row(
                f"#{index}",
                f"{start_ms / 1000:.1f}s -> {end_ms / 1000:.1f}s",
                ProgressBar(total=100, completed=pct, width=None),
                f"{pct:5.1f}%",
            )
        if not self._segments:
            table.add_row("-", "Aguardando divisão", "", "-")
        return Panel(table, title="Instâncias ROI / Amostragem", border_style="green")

    def _roi_panel(self) -> Panel:
        table = Table(box=None, expand=True, show_header=True)
        table.add_column("Seg", justify="right", width=4)
        table.add_column("Janela ROI", ratio=2)
        table.add_column("Coordenadas", ratio=2)
        table.add_column("Calibração", ratio=1)

        for segment_index in sorted(self._roi_states):
            state = self._roi_states[segment_index]
            table.add_row(
                str(segment_index),
                self._roi_band(state),
                self._roi_coordinates(state),
                self._roi_calibration(state),
            )
        if not self._roi_states:
            table.add_row("-", "Aguardando amostras", "-", "-")

        caption = Text(
            "azul=área máxima de busca, verde=ROI ativa, linha=janela deslizante recente",
            style="dim",
        )
        return Panel(Group(table, caption), title="ROI Sliding Window", border_style="green")

    def _roi_band(self, state: ROIState, width: int = 42) -> Text:
        search_top, search_bottom, _, _ = state.search_roi
        work_top, work_bottom, _, _ = state.working_roi
        frame_height = max(state.frame_height, 1)

        chars: list[str] = []
        for index in range(width):
            y = int(index / max(width - 1, 1) * frame_height)
            if work_top <= y <= work_bottom:
                chars.append("[bold green]█[/bold green]")
            elif search_top <= y <= search_bottom:
                chars.append("[blue]▒[/blue]")
            else:
                chars.append("[dim]·[/dim]")
        return Text.from_markup("".join(chars))

    def _roi_coordinates(self, state: ROIState) -> str:
        top, bottom, left, right = state.working_roi
        height = max(0, bottom - top)
        width = max(0, right - left)
        x_pct = left / max(state.frame_width, 1) * 100
        y_pct = top / max(state.frame_height, 1) * 100
        return (
            f"t={top} b={bottom} l={left} r={right} | "
            f"{width}x{height}px @ x={x_pct:.0f}% y={y_pct:.0f}%"
        )

    def _roi_calibration(self, state: ROIState) -> str:
        if state.last_calibration_ms < 0:
            due = "inicial pendente"
        else:
            next_at_ms = state.last_calibration_ms + state.next_calibration_ms
            remaining_ms = max(0, next_at_ms - state.timestamp_ms)
            due = f"próx. {remaining_ms / 1000:.0f}s"
        return (
            f"{state.window_duration_ms / 1000:.1f}s janela | "
            f"{state.history_size} snapshots | {due}"
        )

    def _logs_panel(self) -> Panel:
        table = Table.grid(expand=True)
        table.add_column()
        for message in self._logs:
            table.add_row(Text(message, overflow="fold"))
        return Panel(table, title="Eventos recentes", border_style="yellow")

    def _summary_panel(self) -> Panel | None:
        summary = self._summary
        if summary.raw_subtitles is None and summary.final_subtitles is None:
            return None

        table = Table.grid(expand=True)
        table.add_column(style="cyan", width=20)
        table.add_column()
        if summary.raw_subtitles is not None:
            table.add_row("Legendas brutas", f"{summary.raw_subtitles:,}")
        if summary.final_subtitles is not None:
            table.add_row("Legendas finais", f"{summary.final_subtitles:,}")
        if summary.removed_duplicates is not None:
            table.add_row("Duplicatas removidas", f"{summary.removed_duplicates:,}")
        for label, value in (
            ("SRT", summary.srt_path),
            ("Transcrição", summary.transcription_path),
            ("Vídeo debug", summary.debug_video_path),
            ("Imagens debug", summary.debug_image_dir),
        ):
            if value:
                table.add_row(label, value)
        return Panel(table, title="Resultado", border_style="magenta")

    def _active_jobs(self) -> int:
        debug_active = (
            1
            if self._debug_frames_total is not None
            and self._debug_frames_done < self._debug_frames_total
            else 0
        )
        return self._sampler_jobs_active + self._binary_search_active + debug_active
