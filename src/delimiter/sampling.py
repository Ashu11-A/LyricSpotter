"""Parallel segment sampling and subtitle timing extraction."""

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from src.delimiter.roi import extract_roi_region
from src.delimiter.sliding_window import SlidingWindowRegionDelimiter
from src.delimiter.transitions import refine_transition_point
from src.delimiter.data import SegmentResult, SubtitleEntry, SubtitleROITracker, TransitionDraft
from src.models.ocr import OCRController, run_ocr_on_region
from src.utils.device import get_gpu_memory_info
from src.utils.progress import ParallelProgressReporter, ProcessingSummary
from src.video.debug import save_ocr_debug
from src.video.ffmpeg import ffmpeg_stream_frames_range


def sample_segment(
    segment_index: int,
    video_path: Path,
    ocr_engine: OCRController,
    tracker: SubtitleROITracker,
    frame_width: int,
    frame_height: int,
    segment_start_ms: int,
    segment_end_ms: int,
    sampling_interval_ms: int,
    refine_executor: ThreadPoolExecutor,
    reporter: ParallelProgressReporter,
    debug_dir: Path | None,
    orig_width: int | None = None,
    orig_height: int | None = None,
) -> SegmentResult:
    """Worker de amostragem para um segmento. Submete buscas binárias ao pool em background."""
    sample_fps = 1000.0 / sampling_interval_ms
    label_prefix = f"seg{segment_index} "

    pending_refinements: list[tuple[TransitionDraft, Future[int]]] = []
    initial_text: str | None = None
    previous_text = ""
    previous_sample_ms = segment_start_ms
    first_sample_ms = -1
    last_sample_ms = -1

    region_delimiter = SlidingWindowRegionDelimiter(
        tracker,
        ocr_engine,
        log_fn=reporter.log,
        label_prefix=label_prefix,
        debug_dir=debug_dir,
    )

    reporter.sampler_started()
    try:
        for current_time_ms, current_frame in ffmpeg_stream_frames_range(
            video_path, frame_width, frame_height,
            segment_start_ms, segment_end_ms, sample_fps,
        ):
            active_roi = region_delimiter.observe(current_frame, current_time_ms)
            reporter.update_roi(
                segment_index,
                timestamp_ms=current_time_ms,
                frame_width=frame_width,
                frame_height=frame_height,
                search_roi=tracker.search_roi,
                working_roi=active_roi,
                history_size=len(tracker.detection_history),
                window_duration_ms=region_delimiter.window_duration_ms,
                next_calibration_ms=tracker.next_interval_ms,
                last_calibration_ms=tracker.last_calibration_ms,
            )
            roi_frame = extract_roi_region(current_frame, active_roi)
            current_text, ocr_result = run_ocr_on_region(ocr_engine, roi_frame)

            if first_sample_ms < 0:
                first_sample_ms = current_time_ms
                initial_text = current_text
                if debug_dir is not None:
                    save_ocr_debug(
                        roi_frame, debug_dir, current_time_ms, "amostras",
                        ocr_result=ocr_result, filtered_text=current_text,
                        quality_config=ocr_engine.quality_config,
                    )
            elif current_text.strip() != previous_text.strip():
                if debug_dir is not None:
                    save_ocr_debug(
                        roi_frame, debug_dir, current_time_ms, "amostras",
                        ocr_result=ocr_result, filtered_text=current_text,
                        quality_config=ocr_engine.quality_config,
                    )
                draft = TransitionDraft(
                    sample_before_ms=previous_sample_ms,
                    sample_after_ms=current_time_ms,
                    previous_text=previous_text,
                    roi=active_roi,
                )
                future = refine_executor.submit(
                    refine_transition_point,
                    video_path, ocr_engine, frame_width, frame_height, draft, debug_dir,
                    orig_width, orig_height, reporter,
                )
                pending_refinements.append((draft, future))

            previous_sample_ms = current_time_ms
            previous_text = current_text
            last_sample_ms = current_time_ms
            reporter.image_processed()
            reporter.update(segment_index, current_time_ms - segment_start_ms)
        reporter.update(segment_index, segment_end_ms - segment_start_ms)
    finally:
        reporter.sampler_finished()

    # Bloqueia até que todas as buscas binárias deste segmento estejam refinadas.
    # Os refinamentos rodaram em paralelo enquanto a amostragem continuava — aqui
    # apenas garantimos que todos terminaram antes de montar o resultado.
    refined_transitions: list[tuple[int, str]] = [
        (future.result(), draft.previous_text)
        for draft, future in pending_refinements
    ]

    return SegmentResult(
        segment_index=segment_index,
        start_ms=segment_start_ms,
        end_ms=segment_end_ms,
        first_sample_ms=first_sample_ms,
        last_sample_ms=last_sample_ms,
        initial_text=initial_text or "",
        final_text=previous_text,
        refined_transitions=refined_transitions,
        tracker=tracker,
    )


def build_entries_from_segment(segment: SegmentResult) -> list[SubtitleEntry]:
    """Monta SubtitleEntry sequencialmente a partir das transições refinadas do segmento.

    Cada `(transition_ms, text_ending)` em refined_transitions marca o fim da
    legenda anterior. A última legenda do segmento (`final_text`) se estende até
    `segment.end_ms`, que pode ter sido ajustado pelo refinamento de fronteira.
    """
    entries: list[SubtitleEntry] = []
    current_start_ms = segment.start_ms

    for transition_ms, text_ending_at_transition in segment.refined_transitions:
        if text_ending_at_transition.strip():
            entries.append(SubtitleEntry(
                index=0,
                start_ms=current_start_ms,
                end_ms=transition_ms,
                text=text_ending_at_transition.strip(),
            ))
        current_start_ms = transition_ms

    if segment.final_text.strip():
        entries.append(SubtitleEntry(
            index=0,
            start_ms=current_start_ms,
            end_ms=segment.end_ms,
            text=segment.final_text.strip(),
        ))

    return entries


def refine_segment_boundary_transitions(
    segment_results: list[SegmentResult],
    video_path: Path,
    ocr_engine: OCRController,
    frame_width: int,
    frame_height: int,
    refine_executor: ThreadPoolExecutor,
    reporter: ParallelProgressReporter,
    debug_dir: Path | None,
    orig_width: int | None = None,
    orig_height: int | None = None,
) -> None:
    """Refina via busca binária as transições que possam ter ocorrido entre o
    último sample de um segmento e o primeiro do segmento seguinte.

    Sem isso, transições nas fronteiras perderiam a precisão de 50ms da busca
    binária (ficando arredondadas ao intervalo de amostragem). Atualiza in-place
    `end_ms` do segmento atual e `start_ms` do próximo.
    """
    if len(segment_results) < 2:
        return

    pending: list[tuple[int, Future[int]]] = []
    for current_idx in range(len(segment_results) - 1):
        current = segment_results[current_idx]
        nxt = segment_results[current_idx + 1]
        if current.last_sample_ms < 0 or nxt.first_sample_ms < 0:
            continue
        if current.final_text.strip() == nxt.initial_text.strip():
            continue
        draft = TransitionDraft(
            sample_before_ms=current.last_sample_ms,
            sample_after_ms=nxt.first_sample_ms,
            previous_text=current.final_text,
            roi=current.tracker.working_roi,
        )
        future = refine_executor.submit(
            refine_transition_point,
            video_path, ocr_engine, frame_width, frame_height, draft, debug_dir,
            orig_width, orig_height, reporter,
        )
        pending.append((current_idx, future))

    if not pending:
        return

    reporter.log(
        f"  Refinando {len(pending)} transição(ões) nas fronteiras dos segmentos..."
    )
    for current_idx, future in pending:
        refined_ms = future.result()
        segment_results[current_idx].end_ms = refined_ms
        segment_results[current_idx + 1].start_ms = refined_ms


def merge_calibration_history(trackers: list[SubtitleROITracker]) -> SubtitleROITracker:
    """Combina o histórico de calibrações de múltiplos trackers para o vídeo de debug.

    O tracker resultante reúne todas as calibrações por timestamp e responde
    `roi_at(t)` consistentemente para qualquer instante do vídeo, independente
    de qual worker original cobriu aquele trecho.
    """
    reference = trackers[0]
    combined = SubtitleROITracker(
        search_top=reference.search_top,
        search_bottom=reference.search_bottom,
        search_left=reference.search_left,
        search_right=reference.search_right,
        working_top=reference.working_top,
        working_bottom=reference.working_bottom,
        working_left=reference.working_left,
        working_right=reference.working_right,
    )
    for tracker in trackers:
        combined.calibration_history.extend(tracker.calibration_history)
    combined.calibration_history.sort(key=lambda entry: entry[0])
    return combined


def extract_subtitle_timings(
    video_path: Path,
    ocr_engine: OCRController,
    frame_width: int,
    frame_height: int,
    total_duration_ms: int,
    start_ms: int = 0,
    end_ms: int | None = None,
    num_sampler_workers: int = 8,
    num_refine_workers: int = 24,
    sampling_interval_ms: int = 500,
    debug_dir: Path | None = None,
    orig_width: int | None = None,
    orig_height: int | None = None,
    reporter: ParallelProgressReporter | None = None,
) -> tuple[list[SubtitleEntry], list[SubtitleROITracker]]:
    """
    Fase 1 paralela:
      - `num_sampler_workers` segmentos do vídeo amostrados simultaneamente —
        cada worker mantém seu próprio SubtitleROITracker, calibrando o ROI
        independentemente para a região temporal que cobre.
      - `num_refine_workers` buscas binárias rodam em pool compartilhado, em
        paralelo com a amostragem — uma transição detectada não bloqueia o
        worker que a detectou, permitindo que múltiplos pontos de início/fim
        de texto sejam refinados simultaneamente.
      - Após a amostragem, transições nas fronteiras dos segmentos também são
        refinadas pelo pool antes de finalizar.
      - Chamadas ao OCR passam pelo OCRController; backends com pool executam
        concorrentemente sem lock, maximizando ocupação da GPU.
    """
    from src.delimiter.roi import initialize_roi_tracker

    range_start_ms = max(0, start_ms)
    range_end_ms = min(total_duration_ms, end_ms or total_duration_ms)
    if range_start_ms >= range_end_ms:
        return [], []

    num_sampler_workers = max(1, num_sampler_workers)
    active_duration_ms = range_end_ms - range_start_ms
    segment_boundaries = [
        range_start_ms + int(active_duration_ms * index / num_sampler_workers)
        for index in range(num_sampler_workers + 1)
    ]
    segments = list(zip(segment_boundaries, segment_boundaries[1:]))

    trackers = [
        initialize_roi_tracker(frame_height, frame_width)
        for _ in range(num_sampler_workers)
    ]

    owns_reporter = reporter is None
    if reporter is None:
        reporter = ParallelProgressReporter(active_duration_ms)
        reporter.start()
    reporter.set_phase(
        "Fase 1",
        f"Amostragem paralela: {num_sampler_workers} segmento(s) @ "
        f"{sampling_interval_ms}ms + {num_refine_workers} worker(s) de busca binária.",
    )
    reporter.set_segments(segments)
    mem_info = get_gpu_memory_info()
    if mem_info:
        reporter.log(
            f"  GPU: {mem_info['allocated_mb']:.0f}/{mem_info['total_mb']:.0f} MB alocados"
        )
    refine_executor = ThreadPoolExecutor(
        max_workers=num_refine_workers, thread_name_prefix="refine"
    )
    try:
        with ThreadPoolExecutor(
            max_workers=num_sampler_workers, thread_name_prefix="sampler"
        ) as sampler_executor:
            sampler_futures = [
                sampler_executor.submit(
                    sample_segment,
                    segment_index, video_path, ocr_engine, trackers[segment_index],
                    frame_width, frame_height,
                    segment_start_ms, segment_end_ms,
                    sampling_interval_ms, refine_executor, reporter, debug_dir,
                    orig_width, orig_height,
                )
                for segment_index, (segment_start_ms, segment_end_ms) in enumerate(segments)
            ]
            segment_results = [future.result() for future in sampler_futures]

        segment_results.sort(key=lambda result: result.start_ms)
        refine_segment_boundary_transitions(
            segment_results, video_path, ocr_engine,
            frame_width, frame_height, refine_executor, reporter, debug_dir,
            orig_width, orig_height,
        )
    finally:
        refine_executor.shutdown(wait=True)

    all_entries: list[SubtitleEntry] = []
    for segment in segment_results:
        all_entries.extend(build_entries_from_segment(segment))

    for new_index, entry in enumerate(all_entries, start=1):
        entry.index = new_index

    reporter.set_summary(ProcessingSummary(raw_subtitles=len(all_entries)))
    reporter.log(f"{len(all_entries)} legenda(s) encontrada(s) antes da deduplicação.")
    if owns_reporter:
        reporter.stop()
    return all_entries, trackers
