"""Pure data models for subtitle extraction pipeline."""

from dataclasses import dataclass, field


@dataclass
class SubtitleEntry:
    index: int
    start_ms: int
    end_ms: int
    text: str


@dataclass
class SubtitleROITracker:
    # Área máxima de busca — definida pela resolução do vídeo, nunca alterada
    search_top: int
    search_bottom: int
    search_left: int
    search_right: int

    # ROI de trabalho atual, progressivamente refinada pelas calibrações
    working_top: int
    working_bottom: int
    working_left: int
    working_right: int

    # Janela deslizante de bounding boxes detectadas em calibrações:
    # (top, bottom, left, right) em coordenadas absolutas do frame. A ROI de
    # trabalho é a ENVOLVENTE de todas essas snapshots, mais um padding
    # generoso — garante que variações de tamanho e posição entre legendas
    # consecutivas caibam dentro da janela sem cortar nenhuma delas.
    detection_history: list[tuple[float, float, float, float]] = field(default_factory=list)
    history_window_size: int = field(default=8)

    # Janela mínima, em tempo real de vídeo, inspecionada em cada calibração.
    min_sliding_window_ms: int = field(default=30_000)

    # Compatibilidade: número mínimo de frames antes da calibração inicial.
    calibration_burst_size: int = field(default=5)

    # Registro de (timestamp_ms, roi) gerado a cada calibração — usado no vídeo de debug
    calibration_history: list[tuple[int, tuple[int, int, int, int]]] = field(default_factory=list)

    last_calibration_ms: int = field(default=-1)
    base_interval_ms: int = field(default=30_000)
    next_interval_ms: int = field(default=30_000)

    @property
    def working_roi(self) -> tuple[int, int, int, int]:
        return self.working_top, self.working_bottom, self.working_left, self.working_right

    @property
    def search_roi(self) -> tuple[int, int, int, int]:
        return self.search_top, self.search_bottom, self.search_left, self.search_right

    def needs_calibration(self, current_time_ms: int) -> bool:
        return (
            self.last_calibration_ms < 0
            or (current_time_ms - self.last_calibration_ms) >= self.next_interval_ms
        )

    def roi_at(self, timestamp_ms: int) -> tuple[int, int, int, int]:
        """Retorna o ROI de trabalho vigente no timestamp dado, com base no histórico de calibrações."""
        active_roi = self.search_roi
        for calibration_ms, calibration_roi in self.calibration_history:
            if calibration_ms <= timestamp_ms:
                active_roi = calibration_roi
            else:
                break
        return active_roi


@dataclass
class TransitionDraft:
    """Transição detectada na amostragem, aguardando refinamento por busca binária.

    Capturada no instante em que dois samples consecutivos diferem; o ROI é
    congelado nesse instante para que a busca binária use exatamente a janela
    ativa quando a transição foi detectada (não a janela atual, que pode ter
    sido recalibrada depois).
    """
    sample_before_ms: int
    sample_after_ms: int
    previous_text: str
    roi: tuple[int, int, int, int]


@dataclass
class SegmentResult:
    """Resultado da amostragem paralela de um segmento do vídeo."""
    segment_index: int
    start_ms: int
    end_ms: int
    first_sample_ms: int
    last_sample_ms: int
    initial_text: str
    final_text: str
    refined_transitions: list[tuple[int, str]]
    tracker: SubtitleROITracker
