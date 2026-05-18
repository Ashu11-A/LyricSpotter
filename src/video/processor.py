"""Video processing orchestration."""

from pathlib import Path
from typing import cast

import cv2

from src.models.ocr import OCRController
from src.output.writers import write_srt_file, write_transcription_file
from src.delimiter.dedup import deduplicate_subtitle_entries
from src.delimiter.sampling import extract_subtitle_timings, merge_calibration_history
from src.utils.device import detect_compute_device
from src.utils.progress import ParallelProgressReporter, ProcessingSummary
from src.video.debug import create_debug_artifacts, generate_debug_video


DEFAULT_OCR_ENGINES = 16


def process_video(
    video_path: Path,
    output_dir: Path,
    ocr_name: str = "paddle",
    save_debug_images: bool = False,
    save_debug_video: bool = False,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> None:
    probe_capture = cv2.VideoCapture(str(video_path))
    if not probe_capture.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {video_path}")
    frame_width = int(probe_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(probe_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = probe_capture.get(cv2.CAP_PROP_FPS)
    total_frame_count = int(probe_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    probe_capture.release()

    compute_device = detect_compute_device()
    total_duration_ms = int(total_frame_count / fps * 1_000)
    range_start_ms = max(0, start_ms or 0)
    range_end_ms = min(total_duration_ms, end_ms or total_duration_ms)
    if range_start_ms >= range_end_ms:
        raise ValueError(
            "Intervalo inválido para este vídeo: "
            f"{range_start_ms / 1000:.3f}s → {range_end_ms / 1000:.3f}s"
        )

    # Normaliza para no máximo 1920×1080 — mantém os backends OCR dentro de
    # uma faixa de resolução estável independente da fonte.
    # Arredonda para múltiplo de 2 (requisito do libx264).
    proc_scale = min(1.0, 1920 / frame_width, 1080 / frame_height)
    proc_width = (int(frame_width * proc_scale) // 2) * 2
    proc_height = (int(frame_height * proc_scale) // 2) * 2

    reporter = ParallelProgressReporter(range_end_ms - range_start_ms)
    metadata = [
        ("Vídeo", video_path.name),
        ("Resolução", f"{frame_width}x{frame_height} @ {fps:.2f} fps"),
        ("Frames", f"{total_frame_count:,}"),
        ("Processamento", f"{proc_width}x{proc_height}"),
        ("Dispositivo", compute_device.upper()),
        ("OCR", ocr_name),
        (
            "Intervalo",
            f"{range_start_ms / 1000:.3f}s -> {range_end_ms / 1000:.3f}s",
        ),
    ]
    reporter.set_metadata([
        item for item in metadata
        if item[0] != "Processamento" or proc_width < frame_width
    ])

    debug_artifacts = create_debug_artifacts(
        output_dir,
        save_images=save_debug_images,
        save_video=save_debug_video,
    )

    ocr_engine: OCRController | None = None
    try:
        reporter.start()
        reporter.set_phase("Inicializando", "Carregando OCR e preparando artefatos.")
        ocr_engine = OCRController(
            engine=ocr_name,
            device=compute_device,
            num_engines=DEFAULT_OCR_ENGINES,
        )
        reporter.log(f"Engines OCR: {ocr_engine.num_engines} instância(s) paralela(s).")
        raw_entries, trackers = extract_subtitle_timings(
            video_path, cast(OCRController, ocr_engine),
            proc_width, proc_height, total_duration_ms,
            start_ms=range_start_ms,
            end_ms=range_end_ms,
            debug_dir=debug_artifacts.image_dir,
            orig_width=frame_width, orig_height=frame_height,
            reporter=reporter,
        )
        subtitle_entries = deduplicate_subtitle_entries(raw_entries)
        removed_count = len(raw_entries) - len(subtitle_entries)
        reporter.set_summary(ProcessingSummary(
            raw_subtitles=len(raw_entries),
            final_subtitles=len(subtitle_entries),
            removed_duplicates=removed_count,
        ))
        reporter.log(
            f"{len(subtitle_entries)} legenda(s) após deduplicação "
            f"({removed_count} entrada(s) removida(s))."
        )

        if debug_artifacts.save_video:
            combined_tracker = merge_calibration_history(trackers)
            generate_debug_video(
                video_path, debug_artifacts.video_path, combined_tracker,
                proc_width, proc_height, fps, total_frame_count,
                start_ms=range_start_ms,
                end_ms=range_end_ms,
                reporter=reporter,
            )

        srt_path = output_dir / "subtitles.srt"
        transcription_path = output_dir / "transcription.txt"
        write_srt_file(subtitle_entries, srt_path)
        write_transcription_file(subtitle_entries, transcription_path)

        reporter.set_phase("Concluído", "Arquivos gerados.")
        reporter.set_summary(ProcessingSummary(
            raw_subtitles=len(raw_entries),
            final_subtitles=len(subtitle_entries),
            removed_duplicates=removed_count,
            srt_path=str(srt_path),
            transcription_path=str(transcription_path),
            debug_video_path=str(debug_artifacts.video_path) if debug_artifacts.save_video else None,
            debug_image_dir=str(debug_artifacts.image_dir) if debug_artifacts.image_dir is not None else None,
        ))
    finally:
        reporter.stop()
        if ocr_engine is not None:
            ocr_engine.shutdown()
