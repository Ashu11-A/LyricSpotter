"""FFmpeg-based video frame extraction utilities."""

import subprocess
from collections.abc import Generator
from pathlib import Path

import numpy as np


def ffmpeg_read_frame(
    video_path: Path,
    position_ms: int,
    frame_width: int,
    frame_height: int,
) -> np.ndarray | None:
    """Decodifica um único frame em position_ms via ffmpeg, escalado para frame_width×frame_height."""
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{position_ms / 1000:.3f}",
            "-i", str(video_path),
            "-vframes", "1",
            "-vf", f"scale={frame_width}:{frame_height}",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "pipe:1",
        ],
        capture_output=True,
    )
    expected = frame_width * frame_height * 3
    if len(result.stdout) < expected:
        return None
    return np.frombuffer(result.stdout[:expected], dtype=np.uint8).reshape(
        (frame_height, frame_width, 3)
    )


def ffmpeg_stream_frames(
    video_path: Path,
    frame_width: int,
    frame_height: int,
    sample_fps: float | None = None,
) -> Generator[np.ndarray, None, None]:
    """Generator que emite frames escalados para frame_width×frame_height.

    sample_fps=None emite todos os frames da fonte (sem filtro fps).
    sample_fps=N reamostrado para N quadros por segundo antes de escalar.
    """
    vf = (
        f"fps={sample_fps},scale={frame_width}:{frame_height}"
        if sample_fps is not None
        else f"scale={frame_width}:{frame_height}"
    )
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", str(video_path),
            "-vf", vf,
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    frame_size = frame_width * frame_height * 3
    try:
        while True:
            data = proc.stdout.read(frame_size)
            if len(data) < frame_size:
                break
            yield np.frombuffer(data, dtype=np.uint8).reshape((frame_height, frame_width, 3)).copy()
    finally:
        proc.stdout.close()
        stderr_data = proc.stderr.read() if proc.stderr else b""
        returncode = proc.wait()
        if returncode != 0:
            print(f"[ERRO] ffmpeg decoder falhou (código {returncode}):")
            print(stderr_data.decode("utf-8", errors="replace"))


def ffmpeg_stream_frames_range(
    video_path: Path,
    frame_width: int,
    frame_height: int,
    start_ms: int,
    end_ms: int,
    sample_fps: float,
) -> Generator[tuple[int, np.ndarray], None, None]:
    """Generator que emite (timestamp_ms, frame) cobrindo [start_ms, end_ms).

    Usa seek de entrada do ffmpeg (`-ss` antes de `-i`) para começar a decodificar
    diretamente no instante desejado — permite que múltiplos workers consumam
    segmentos disjuntos do mesmo arquivo simultaneamente, sem leitura redundante.
    """
    duration_s = max(0.001, (end_ms - start_ms) / 1000.0)
    sampling_interval_ms = int(round(1000.0 / sample_fps))
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start_ms / 1000:.3f}",
            "-i", str(video_path),
            "-t", f"{duration_s:.3f}",
            "-vf", f"fps={sample_fps},scale={frame_width}:{frame_height}",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    frame_size = frame_width * frame_height * 3
    frame_index = 0
    try:
        while True:
            data = proc.stdout.read(frame_size)
            if len(data) < frame_size:
                break
            timestamp_ms = start_ms + frame_index * sampling_interval_ms
            yield (
                timestamp_ms,
                np.frombuffer(data, dtype=np.uint8).reshape((frame_height, frame_width, 3)).copy(),
            )
            frame_index += 1
    finally:
        proc.stdout.close()
        stderr_data = proc.stderr.read() if proc.stderr else b""
        returncode = proc.wait()
        if returncode != 0:
            print(f"[ERRO] ffmpeg decoder falhou (código {returncode}):")
            print(stderr_data.decode("utf-8", errors="replace"))
