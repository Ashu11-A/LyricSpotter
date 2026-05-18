"""Debug visualization and crop saving utilities."""

from __future__ import annotations

from dataclasses import dataclass
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from src.models.quality import OCRQualityConfig, prepare_ocr_image
from src.utils.device import detect_compute_device
from src.utils.progress import ParallelProgressReporter
from src.video.ffmpeg import ffmpeg_stream_frames_range

if TYPE_CHECKING:
    from src.delimiter.data import SubtitleROITracker


@dataclass(frozen=True)
class DebugArtifacts:
    """Centralizes debug artifact paths and opt-in policy."""

    output_dir: Path
    save_images: bool = False
    save_video: bool = False

    @property
    def image_dir(self) -> Path | None:
        return self.output_dir / "debug" if self.save_images else None

    @property
    def video_path(self) -> Path:
        return self.output_dir / "video_debug.mp4"

    def prepare(self) -> None:
        if self.image_dir is not None:
            self.image_dir.mkdir(parents=True, exist_ok=True)


def create_debug_artifacts(
    output_dir: Path,
    save_images: bool = False,
    save_video: bool = False,
) -> DebugArtifacts:
    artifacts = DebugArtifacts(
        output_dir=output_dir,
        save_images=save_images,
        save_video=save_video,
    )
    artifacts.prepare()
    return artifacts


def save_ocr_debug(
    image: np.ndarray,
    debug_dir: Path,
    timestamp_ms: int,
    source: str,
    ocr_result: dict | None = None,
    filtered_text: str = "",
    quality_config: OCRQualityConfig | None = None,
) -> None:
    """Salva crops de debug antes e depois do tratamento de OCR.

    Mantém apenas PNGs essenciais para evitar custo alto de I/O durante o
    processamento. Metadados JSON por frame foram removidos porque eram
    volumosos e não usados pelo pipeline.
    source: 'amostras', 'busca_binaria', 'calibracao'
    """
    has_accepted = bool(filtered_text.strip())
    if not has_accepted:
        return

    source_dir = debug_dir / "ocr_input" / source
    source_dir.mkdir(parents=True, exist_ok=True)

    safe_label = (
        "".join(c if (c.isalnum() or c in " _-") else "_" for c in filtered_text[:40])
        .strip()
        .replace(" ", "_")
        or "vazio"
    )

    filename = f"{timestamp_ms:010d}ms_{safe_label}"
    image_path = source_dir / f"{filename}.png"
    cv2.imwrite(str(image_path), image)

    if quality_config is None:
        return

    treated_dir = debug_dir / "ocr_input_tratado" / source
    treated_dir.mkdir(parents=True, exist_ok=True)
    treated_image = prepare_ocr_image(image, quality_config)
    cv2.imwrite(str(treated_dir / f"{filename}.png"), treated_image)


def build_roi_heatmap(
    current_roi: np.ndarray,
    previous_roi: np.ndarray | None,
) -> np.ndarray:
    """Calcula overlay de heatmap com base na diferença absoluta entre ROIs consecutivas."""
    current_gray = cv2.cvtColor(current_roi, cv2.COLOR_BGR2GRAY)
    if previous_roi is not None:
        previous_gray = cv2.cvtColor(previous_roi, cv2.COLOR_BGR2GRAY)
        pixel_diff = cv2.absdiff(current_gray, previous_gray)
    else:
        pixel_diff = current_gray

    diff_normalized = cv2.normalize(pixel_diff, None, 0, 255, cv2.NORM_MINMAX)
    heatmap_colored = cv2.applyColorMap(diff_normalized.astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(current_roi, 0.55, heatmap_colored, 0.45, 0)


def generate_debug_video(
    video_path: Path,
    output_path: Path,
    roi_tracker: SubtitleROITracker,
    frame_width: int,
    frame_height: int,
    fps: float,
    total_frame_count: int,
    start_ms: int = 0,
    end_ms: int | None = None,
    reporter: ParallelProgressReporter | None = None,
) -> None:
    """
    Fase 2: Gera vídeo 720p H.264 com:
      - Área de busca (retângulo azul fino) — zona máxima monitorada
      - ROI de trabalho dinâmica (retângulo verde) — zona refinada ativa no timestamp
      - Heatmap de diferença de pixels sobre a ROI ativa
    O ROI exibido acompanha o histórico de calibrações combinado de todos os
    workers da Fase 1.
    """
    out_width, out_height = 1280, 720

    encoder = "h264_nvenc" if detect_compute_device() == "gpu" else "libx264"
    encoder_opts = ["-cq", "23"] if encoder == "h264_nvenc" else ["-crf", "23", "-preset", "fast"]

    ffmpeg_writer = subprocess.Popen(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{out_width}x{out_height}",
            "-r", str(fps),
            "-i", "pipe:0",
            "-c:v", encoder, *encoder_opts,
            "-pix_fmt", "yuv420p",
            str(output_path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    search_top, search_bottom, search_left, search_right = roi_tracker.search_roi
    previous_roi_frame: np.ndarray | None = None
    previous_active_roi: tuple[int, int, int, int] | None = None
    frames_written = 0
    total_duration_ms = int(total_frame_count / fps * 1_000)
    range_end_ms = min(total_duration_ms, end_ms or total_duration_ms)
    expected_frames = max(1, int((range_end_ms - start_ms) / 1000 * fps))

    if reporter is not None:
        reporter.set_phase("Fase 2", "Gerando vídeo de debug.")
        reporter.update_debug_video(0, expected_frames)
    else:
        print("\n[Fase 2] Gerando vídeo de debug...")

    try:
        frame_iter = ffmpeg_stream_frames_range(
            video_path, frame_width, frame_height, start_ms, range_end_ms, fps
        )
        for frame_timestamp_ms, frame in frame_iter:
            active_roi = roi_tracker.roi_at(frame_timestamp_ms)
            roi_top, roi_bottom, roi_left, roi_right = active_roi

            if active_roi != previous_active_roi:
                previous_roi_frame = None

            current_roi_frame = frame[roi_top:roi_bottom, roi_left:roi_right].copy()
            roi_with_heatmap = build_roi_heatmap(current_roi_frame, previous_roi_frame)

            debug_frame = frame.copy()
            debug_frame[roi_top:roi_bottom, roi_left:roi_right] = roi_with_heatmap
            cv2.rectangle(debug_frame, (search_left, search_top), (search_right, search_bottom), (255, 100, 0), 1)
            cv2.rectangle(debug_frame, (roi_left, roi_top), (roi_right, roi_bottom), (0, 255, 0), 2)

            debug_frame_720p = cv2.resize(debug_frame, (out_width, out_height))
            ffmpeg_writer.stdin.write(debug_frame_720p.tobytes())

            previous_roi_frame = current_roi_frame
            previous_active_roi = active_roi
            frames_written += 1

            if frames_written % 150 == 0:
                if reporter is not None:
                    reporter.update_debug_video(frames_written, expected_frames)
                else:
                    progress_pct = frames_written / expected_frames * 100
                    print(
                        f"\r  Progresso: {progress_pct:.1f}%"
                        f" ({frames_written}/{expected_frames} frames)",
                        end="",
                        flush=True,
                    )
    finally:
        ffmpeg_writer.stdin.close()
        stderr_data = ffmpeg_writer.stderr.read() if ffmpeg_writer.stderr else b""
        returncode = ffmpeg_writer.wait()

    if returncode != 0:
        error_text = stderr_data.decode("utf-8", errors="replace")
        if reporter is not None:
            reporter.log(f"[ERRO] ffmpeg falhou (código {returncode}): {error_text}")
        else:
            print(f"\n  [ERRO] ffmpeg falhou (código {returncode}):")
            print(error_text)
    else:
        if reporter is not None:
            reporter.update_debug_video(frames_written, expected_frames)
            reporter.log(f"Vídeo de debug salvo: {output_path}")
        else:
            print(f"\n  Vídeo de debug salvo: {output_path}")
