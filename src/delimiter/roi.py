"""ROI tracking, calibration and text cluster detection."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.delimiter.data import SubtitleROITracker
from src.models.ocr import OCRController, run_ocr_on_region
from src.utils.text import cluster_y_positions
from src.video.debug import save_ocr_debug


@dataclass(frozen=True)
class TextClusterCandidate:
    """Text cluster candidate detected inside the subtitle search ROI."""

    box: tuple[float, float, float, float]
    text_area: float
    box_count: int
    frame_index: int

    @property
    def y_center(self) -> float:
        top, bottom, _, _ = self.box
        return (top + bottom) / 2.0


def initialize_roi_tracker(
    frame_height: int,
    frame_width: int,
    base_interval_ms: int = 30_000,
) -> SubtitleROITracker:
    # Área de busca: terço inferior do frame com largura total e altura mínima de 100px
    search_top = min(int(frame_height * 0.65), frame_height - 100)
    search_bottom = frame_height
    search_left = 0
    search_right = frame_width
    return SubtitleROITracker(
        search_top=search_top,
        search_bottom=search_bottom,
        search_left=search_left,
        search_right=search_right,
        working_top=search_top,
        working_bottom=search_bottom,
        working_left=search_left,
        working_right=search_right,
        base_interval_ms=base_interval_ms,
        next_interval_ms=base_interval_ms,
    )


def extract_roi_region(
    frame: np.ndarray,
    roi: tuple[int, int, int, int],
) -> np.ndarray:
    roi_top, roi_bottom, roi_left, roi_right = roi
    return frame[roi_top:roi_bottom, roi_left:roi_right]


def default_subtitle_roi(
    frame_height: int,
    frame_width: int,
) -> tuple[int, int, int, int]:
    """Return the broad lower-frame subtitle search ROI."""
    roi_top = int(frame_height * 0.65)
    return roi_top, frame_height, 0, frame_width


def extract_default_subtitle_region(frame: np.ndarray) -> np.ndarray:
    """Extract the broad subtitle ROI used before adaptive calibration."""
    frame_height, frame_width = frame.shape[:2]
    return extract_roi_region(frame, default_subtitle_roi(frame_height, frame_width))


def collect_primary_cluster_box(
    frame: np.ndarray,
    tracker: SubtitleROITracker,
    ocr_engine: OCRController,
    debug_dir: Path | None = None,
    timestamp_ms: int = 0,
    frame_index: int = 0,
) -> tuple[float, float, float, float] | None:
    """Detecta caixas de texto na área de busca e retorna a união do cluster inferior.

    Roda OCR sobre `tracker.search_roi` (não sobre a working ROI), filtra
    watermarks/HUDs e devolve `(top, bottom, left, right)` em coordenadas
    absolutas do frame envolvendo todas as caixas do cluster Y mais baixo —
    posição típica das legendas. Retorna None se nenhum candidato sobreviver
    aos filtros.
    """
    candidates, ocr_result, search_frame = collect_text_cluster_candidates(
        frame,
        tracker,
        ocr_engine,
        frame_index=frame_index,
    )

    if not ocr_result:
        if debug_dir is not None:
            save_ocr_debug(
                search_frame, debug_dir, timestamp_ms + frame_index, "calibracao",
                ocr_result={}, filtered_text="",
                quality_config=ocr_engine.quality_config,
            )
        return None

    if not candidates:
        return None

    result_box = max(candidates, key=lambda candidate: candidate.text_area).box

    if debug_dir is not None:
        # Reconstroi texto aceito para logging
        accepted_texts = [
            txt for txt, scr in zip(ocr_result.get("rec_texts", []), ocr_result.get("rec_scores", []))
            if scr > 0.55
        ]
        filtered_text = " ".join(accepted_texts).strip()
        save_ocr_debug(
            search_frame, debug_dir, timestamp_ms + frame_index, "calibracao",
            ocr_result=ocr_result, filtered_text=filtered_text,
            quality_config=ocr_engine.quality_config,
        )

    return result_box


def collect_text_cluster_candidates(
    frame: np.ndarray,
    tracker: SubtitleROITracker,
    ocr_engine: OCRController,
    frame_index: int,
) -> tuple[list[TextClusterCandidate], dict, np.ndarray]:
    """Return all viable text clusters found in the broad subtitle search ROI."""
    search_frame = extract_roi_region(frame, tracker.search_roi)
    _, ocr_result = run_ocr_on_region(ocr_engine, search_frame)
    if not ocr_result:
        return [], {}, search_frame

    rec_polys: list = ocr_result.get("rec_polys", [])
    rec_scores: list = ocr_result.get("rec_scores", [])

    search_area_height = tracker.search_bottom - tracker.search_top
    search_area_width = tracker.search_right - tracker.search_left

    candidate_boxes: list[tuple[float, float, float, float]] = []
    candidate_areas: list[float] = []
    for poly, score in zip(rec_polys, rec_scores):
        if score < 0.55:
            continue

        poly_coords = np.asarray(poly, dtype=np.float32)
        box_top_local = float(poly_coords[:, 1].min())
        box_bottom_local = float(poly_coords[:, 1].max())
        box_left_local = float(poly_coords[:, 0].min())
        box_right_local = float(poly_coords[:, 0].max())
        box_height_px = box_bottom_local - box_top_local
        box_width_px = box_right_local - box_left_local

        # PaddleOCR 3.x às vezes retorna coordenadas no espaço do pipeline interno
        # (não da search_frame); descarta valores fora dos limites reais.
        if (
            box_top_local < 0 or box_bottom_local > search_area_height
            or box_left_local < 0 or box_right_local > search_area_width
        ):
            continue

        abs_y_center = tracker.search_top + (box_top_local + box_bottom_local) / 2.0
        relative_y_in_search = (abs_y_center - tracker.search_top) / search_area_height

        # Descarta watermarks (muito pequenos) e UI/HUD (no topo da search area).
        if box_height_px < 12 or box_width_px < 16 or relative_y_in_search < 0.20:
            continue

        candidate_boxes.append((
            tracker.search_top + box_top_local,
            tracker.search_top + box_bottom_local,
            tracker.search_left + box_left_local,
            tracker.search_left + box_right_local,
        ))
        candidate_areas.append(max(1.0, box_height_px * box_width_px))

    if not candidate_boxes:
        return [], ocr_result, search_frame

    candidate_y_centers = [(top + bottom) / 2.0 for top, bottom, _, _ in candidate_boxes]
    y_clusters = cluster_y_positions(candidate_y_centers)
    cluster_candidates: list[TextClusterCandidate] = []
    for y_cluster in y_clusters:
        cluster_low = min(y_cluster) - 40.0
        cluster_high = max(y_cluster) + 40.0
        member_indexes = [
            index for index, y_center in enumerate(candidate_y_centers)
            if cluster_low <= y_center <= cluster_high
        ]
        if not member_indexes:
            continue

        member_boxes = [candidate_boxes[index] for index in member_indexes]
        cluster_candidates.append(TextClusterCandidate(
            box=(
                min(box[0] for box in member_boxes),
                max(box[1] for box in member_boxes),
                min(box[2] for box in member_boxes),
                max(box[3] for box in member_boxes),
            ),
            text_area=sum(candidate_areas[index] for index in member_indexes),
            box_count=len(member_indexes),
            frame_index=frame_index,
        ))

    return cluster_candidates, ocr_result, search_frame


def select_supported_text_clusters(
    candidates: list[TextClusterCandidate],
    total_frames: int,
) -> list[TextClusterCandidate]:
    """Discard low-text regions and keep candidates from the dominant lyric band."""
    if not candidates:
        return []

    y_centers = [candidate.y_center for candidate in candidates]
    y_clusters = cluster_y_positions(y_centers)
    if not y_clusters:
        return []

    grouped: list[list[TextClusterCandidate]] = []
    for y_cluster in y_clusters:
        cluster_low = min(y_cluster) - 45.0
        cluster_high = max(y_cluster) + 45.0
        group = [
            candidate for candidate in candidates
            if cluster_low <= candidate.y_center <= cluster_high
        ]
        if group:
            grouped.append(group)

    if not grouped:
        return []

    def group_score(group: list[TextClusterCandidate]) -> tuple[float, int, float]:
        frame_support = len({candidate.frame_index for candidate in group})
        text_area = sum(candidate.text_area for candidate in group)
        return text_area, frame_support, float(np.mean([candidate.y_center for candidate in group]))

    scored_groups = [(group_score(group), group) for group in grouped]
    best_score, best_group = max(scored_groups, key=lambda item: item[0])
    best_area, best_support, _ = best_score

    min_support = max(2, int(total_frames * 0.15))
    if best_support < min_support and total_frames >= 8:
        return []

    # Regiões com pouco texto comparadas à região dominante são tratadas como
    # ruído visual/HUD e não participam da ROI final.
    useful_groups = [
        group for (area, support, _), group in scored_groups
        if support >= max(1, min_support // 2) and area >= best_area * 0.45
    ]
    if best_group not in useful_groups:
        useful_groups.append(best_group)

    selected: list[TextClusterCandidate] = []
    for group in useful_groups:
        selected.extend(group)
    return selected


def recalibrate_roi_tracker(
    tracker: SubtitleROITracker,
    burst_frames: list[np.ndarray],
    ocr_engine: OCRController,
    current_time_ms: int,
    log_fn: Callable[[str], None] = print,
    label_prefix: str = "",
    debug_dir: Path | None = None,
) -> None:
    """
    Recalibra a ROI de trabalho a partir de uma RAJADA de frames consecutivos.

    Estratégia (resolve o problema do snapshot único produzir uma ROI apertada
    demais para acomodar legendas vizinhas):
      1. Para cada frame da rajada, computa a união do cluster inferior de
         textos detectados — isso captura, em uma única calibração, variações
         de tamanho e posição entre legendas consecutivas dos últimos segundos.
      2. Adiciona a união agregada da rajada como UMA snapshot no histórico
         (janela deslizante de `history_window_size` calibrações).
      3. Nova working_roi = ENVOLVENTE de TODAS as snapshots do histórico,
         expandida por um padding generoso proporcional à altura do texto.
         Diferente da abordagem anterior baseada em mediana, a envolvente
         nunca encolhe abaixo da maior legenda já vista, evitando que texto
         seja cortado.
      4. Crescimento é livre; contração é limitada (anti-jitter) após o
         histórico mínimo de 4 calibrações.
    """
    tracker.last_calibration_ms = current_time_ms

    # Coleta clusters candidatos ao longo da janela temporal. A escolha final
    # privilegia a faixa vertical com maior volume/suporte de texto, evitando
    # que uma legenda pequena, watermark ou HUD no rodapé controle a ROI.
    all_candidates: list[TextClusterCandidate] = []
    debug_frame_index = len(burst_frames) // 2
    for idx, frame in enumerate(burst_frames):
        candidates, ocr_result, search_frame = collect_text_cluster_candidates(
            frame, tracker, ocr_engine,
            frame_index=idx,
        )
        all_candidates.extend(candidates)
        if debug_dir is not None and idx == debug_frame_index:
            accepted_texts = [
                txt for txt, scr in zip(
                    ocr_result.get("rec_texts", []),
                    ocr_result.get("rec_scores", []),
                )
                if scr > 0.55
            ]
            save_ocr_debug(
                search_frame, debug_dir, current_time_ms + idx, "calibracao",
                ocr_result=ocr_result, filtered_text=" ".join(accepted_texts).strip(),
                quality_config=ocr_engine.quality_config,
            )

    selected_candidates = select_supported_text_clusters(all_candidates, len(burst_frames))
    if not selected_candidates:
        # Nenhum texto detectado em nenhum frame da rajada — preserva ROI atual
        # e alonga o intervalo (situação estável, sem candidatos).
        tracker.next_interval_ms = max(
            tracker.min_sliding_window_ms,
            min(tracker.next_interval_ms + 2_000, 60_000),
        )
        tracker.calibration_history.append((current_time_ms, tracker.working_roi))
        log_fn(
            f"  [ROI {label_prefix}@{current_time_ms // 1000}s] "
            f"Sem faixa de texto consistente em {len(burst_frames)} frame(s) — "
            f"ROI mantida | próxima em {tracker.next_interval_ms // 1000}s"
        )
        return

    # Une as snapshots da rajada em UMA snapshot agregada que entra no histórico.
    # Isso garante que cada calibração contribua com peso igual no histórico,
    # independente de quantos frames da rajada tinham texto detectável.
    selected_boxes = [candidate.box for candidate in selected_candidates]
    burst_aggregate = (
        min(snapshot[0] for snapshot in selected_boxes),
        max(snapshot[1] for snapshot in selected_boxes),
        min(snapshot[2] for snapshot in selected_boxes),
        max(snapshot[3] for snapshot in selected_boxes),
    )
    tracker.detection_history.append(burst_aggregate)
    while len(tracker.detection_history) > tracker.history_window_size:
        tracker.detection_history.pop(0)

    # Envolvente de todas as snapshots do histórico.
    envelope_top = min(snapshot[0] for snapshot in tracker.detection_history)
    envelope_bottom = max(snapshot[1] for snapshot in tracker.detection_history)
    envelope_left = min(snapshot[2] for snapshot in tracker.detection_history)
    envelope_right = max(snapshot[3] for snapshot in tracker.detection_history)

    # Padding proporcional à altura do texto: o horizontal é mais generoso
    # porque a largura varia muito mais que a altura entre legendas.
    text_height = max(1.0, envelope_bottom - envelope_top)
    vertical_padding = max(25, int(text_height * 0.50))
    horizontal_padding = max(50, int(text_height * 1.20))

    candidate_top = int(envelope_top - vertical_padding)
    candidate_bottom = int(envelope_bottom + vertical_padding)
    candidate_left = int(envelope_left - horizontal_padding)
    candidate_right = int(envelope_right + horizontal_padding)

    # Amortecimento assimétrico: crescimento livre, contração limitada por
    # calibração — uma calibração com snapshot estreito não colapsa a ROI.
    if len(tracker.detection_history) >= 4:
        max_shrink_px = 24
        candidate_top = min(candidate_top, tracker.working_top + max_shrink_px)
        candidate_bottom = max(candidate_bottom, tracker.working_bottom - max_shrink_px)
        candidate_left = min(candidate_left, tracker.working_left + max_shrink_px)
        candidate_right = max(candidate_right, tracker.working_right - max_shrink_px)

    tracker.working_top = max(tracker.search_top, candidate_top)
    tracker.working_bottom = min(tracker.search_bottom, candidate_bottom)
    tracker.working_left = max(tracker.search_left, candidate_left)
    tracker.working_right = min(tracker.search_right, candidate_right)

    tracker.calibration_history.append((current_time_ms, tracker.working_roi))

    # Intervalo adaptativo: instabilidade vertical (legendas saltando de posição)
    # encurta o intervalo; estabilidade alonga até 30s.
    y_centers_history = [
        (snapshot[0] + snapshot[1]) / 2.0 for snapshot in tracker.detection_history
    ]
    y_history_std = float(np.std(y_centers_history)) if len(y_centers_history) > 1 else 0.0
    simultaneous_clusters = max(1, len(cluster_y_positions(y_centers_history)))
    instability = max(0.0, simultaneous_clusters - 1) * 0.5 + min(y_history_std / 50.0, 1.0)
    if instability > 0.1:
        new_interval_ms = int(tracker.base_interval_ms / (1.0 + instability))
    else:
        new_interval_ms = min(tracker.next_interval_ms + 2_000, 60_000)
    tracker.next_interval_ms = max(tracker.min_sliding_window_ms, new_interval_ms)

    log_fn(
        f"  [ROI {label_prefix}@{current_time_ms // 1000}s] "
        f"{len(selected_candidates)}/{len(all_candidates)} cluster(s) úteis, "
        f"{len({candidate.frame_index for candidate in selected_candidates})}/"
        f"{len(burst_frames)} frame(s) com texto dominante, "
        f"{len(tracker.detection_history)} snapshot(s) no histórico | "
        f"topo={tracker.working_top} base={tracker.working_bottom} "
        f"esq={tracker.working_left} dir={tracker.working_right} | "
        f"próxima em {tracker.next_interval_ms // 1000}s"
    )
