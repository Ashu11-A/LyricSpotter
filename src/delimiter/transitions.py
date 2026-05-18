"""Binary search refinement for subtitle transition points."""

from pathlib import Path

import cv2
import numpy as np

from src.delimiter.data import TransitionDraft
from src.models.ocr import OCRController, run_ocr_on_region
from src.delimiter.roi import extract_roi_region
from src.utils.text import text_similarity
from src.video.debug import save_ocr_debug
from src.video.ffmpeg import ffmpeg_read_frame
from src.utils.progress import ParallelProgressReporter


def binary_search_transition_point(
    video_path: Path,
    frame_width: int,
    frame_height: int,
    ocr_engine: OCRController,
    roi: tuple[int, int, int, int],
    search_start_ms: int,
    search_end_ms: int,
    reference_text: str,
    precision_ms: int = 50,
    debug_dir: Path | None = None,
    orig_width: int | None = None,
    orig_height: int | None = None,
    reporter: ParallelProgressReporter | None = None,
) -> int:
    """
    Busca binária para encontrar o millisegundo exato em que o texto muda.
    Retorna o timestamp do ponto de transição com precisão de `precision_ms`.

    Se `orig_width`/`orig_height` forem fornecidos, lê o frame na resolução original
    para debug crops de alta resolução, mas roda OCR na resolução de processamento.
    """
    low_bound_ms = search_start_ms
    high_bound_ms = search_end_ms
    if reporter is not None:
        reporter.binary_search_started()

    # Resolução para OCR (processamento)
    ocr_width, ocr_height = frame_width, frame_height
    # Resolução para leitura de frame
    read_width = orig_width if orig_width is not None else frame_width
    read_height = orig_height if orig_height is not None else frame_height

    # Fator de escala da ROI se estivermos lendo em resolução diferente
    scale_x = read_width / frame_width if frame_width > 0 else 1.0
    scale_y = read_height / frame_height if frame_height > 0 else 1.0
    debug_snapshot: tuple[np.ndarray, int, str, dict] | None = None

    try:
        while (high_bound_ms - low_bound_ms) > precision_ms:
            midpoint_ms = (low_bound_ms + high_bound_ms) // 2
            # Lê frame na resolução original (ou de processamento se não houver original)
            midpoint_frame = ffmpeg_read_frame(video_path, midpoint_ms, read_width, read_height)
            if midpoint_frame is None:
                break

            # Se a resolução de leitura for diferente da de OCR, extrai ROI escalada
            # e redimensiona para a resolução de OCR antes do OCR
            if read_width != ocr_width or read_height != ocr_height:
                # Escala a ROI para a resolução de leitura
                roi_top, roi_bottom, roi_left, roi_right = roi
                scaled_roi = (
                    int(roi_top * scale_y),
                    int(roi_bottom * scale_y),
                    int(roi_left * scale_x),
                    int(roi_right * scale_x),
                )
                midpoint_roi_frame_orig = extract_roi_region(midpoint_frame, scaled_roi)
                # Redimensiona para a resolução de OCR
                midpoint_roi_frame = cv2.resize(midpoint_roi_frame_orig, (ocr_width, ocr_height))
            else:
                midpoint_roi_frame = extract_roi_region(midpoint_frame, roi)
                midpoint_roi_frame_orig = midpoint_roi_frame

            midpoint_text, ocr_result = run_ocr_on_region(ocr_engine, midpoint_roi_frame)
            if reporter is not None:
                reporter.image_processed(binary_search=True)
            if debug_dir is not None:
                debug_snapshot = (
                    midpoint_roi_frame_orig.copy(),
                    midpoint_ms,
                    midpoint_text,
                    ocr_result,
                )

            # Similaridade normalizada em vez de igualdade exata — tolerante a variações de OCR
            # entre frames do mesmo subtítulo
            if text_similarity(midpoint_text, reference_text) >= 0.85:
                low_bound_ms = midpoint_ms
            else:
                high_bound_ms = midpoint_ms
    finally:
        if reporter is not None:
            reporter.binary_search_finished()

    if debug_dir is not None and debug_snapshot is not None:
        debug_image, debug_timestamp_ms, debug_text, debug_ocr_result = debug_snapshot
        save_ocr_debug(
            debug_image, debug_dir, debug_timestamp_ms, "busca_binaria",
            ocr_result=debug_ocr_result, filtered_text=debug_text,
            quality_config=ocr_engine.quality_config,
        )

    return high_bound_ms


def refine_transition_point(
    video_path: Path,
    ocr_engine: OCRController,
    frame_width: int,
    frame_height: int,
    draft: TransitionDraft,
    debug_dir: Path | None,
    orig_width: int | None = None,
    orig_height: int | None = None,
    reporter: ParallelProgressReporter | None = None,
) -> int:
    """Aplica busca binária para um único draft. Função alvo do pool de refinamento."""
    bs_debug_dir = debug_dir / "busca_binaria" if debug_dir is not None else None
    return binary_search_transition_point(
        video_path, frame_width, frame_height, ocr_engine,
        draft.roi, draft.sample_before_ms, draft.sample_after_ms,
        draft.previous_text, debug_dir=bs_debug_dir,
        orig_width=orig_width, orig_height=orig_height, reporter=reporter,
    )
