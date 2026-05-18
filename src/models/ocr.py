"""OCR engine abstractions and controller."""

from typing import Protocol

import numpy as np

from src.models.quality import OCRQualityConfig, coerce_quality_config


DEFAULT_CONFIDENCE_THRESHOLD = 0.5


class OCREngine(Protocol):
    """Minimal interface implemented by OCR backends."""

    name: str

    def predict(self, image: np.ndarray) -> list:
        """Run OCR on a single image and return normalized PaddleOCR-like output."""

    def predict_batch(self, images: list[np.ndarray]) -> list[list]:
        """Run OCR on multiple images."""

    def shutdown(self) -> None:
        """Release backend resources."""


class OCRController:
    """Single entry point for all OCR backends.

    The rest of the pipeline should depend on this class instead of importing
    PaddleOCR or Surya directly. Engines only need to implement ``OCREngine``.
    """

    def __init__(
        self,
        engine: str | OCREngine = "paddle",
        device: str | None = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        num_engines: int | None = None,
        quality_config: OCRQualityConfig | str | None = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.quality_config = coerce_quality_config(quality_config)
        self.engine = (
            self._build_engine(
                engine,
                device=device,
                num_engines=num_engines,
                quality_config=self.quality_config,
            )
            if isinstance(engine, str)
            else engine
        )

    @property
    def name(self) -> str:
        return self.engine.name

    @property
    def num_engines(self) -> int:
        return getattr(self.engine, "num_engines", 1)

    def _build_engine(
        self,
        engine_name: str,
        device: str | None,
        num_engines: int | None,
        quality_config: OCRQualityConfig,
    ) -> OCREngine:
        normalized_name = engine_name.strip().lower()
        if normalized_name in {"paddle", "paddleocr"}:
            from src.models.PaddleOCR import PaddleOCREnginePool

            return PaddleOCREnginePool(
                device=device or "cpu",
                num_engines=num_engines,
                quality_config=quality_config,
            )
        if normalized_name in {"surya", "suryaocr"}:
            from src.models.SuryaOCR import SuryaOCREngine

            surya_device = "cuda" if device == "gpu" else (device or "cuda")
            return SuryaOCREngine(device=surya_device, quality_config=quality_config)
        raise ValueError(f"OCR engine desconhecido: {engine_name}")

    def predict(self, image: np.ndarray) -> list:
        """Run OCR using the selected backend."""
        return self.engine.predict(image)

    def predict_batch(self, images: list[np.ndarray]) -> list[list]:
        """Run OCR on multiple images using the selected backend."""
        return self.engine.predict_batch(images)

    def recognize_region(self, roi_frame: np.ndarray) -> tuple[str, dict]:
        """Run OCR and return ``(filtered_text, raw_result)``."""
        predict_results = self.predict(roi_frame)
        if not predict_results:
            return "", {}
        result = predict_results[0]
        detected_lines = [
            text
            for text, score in zip(
                result.get("rec_texts", []),
                result.get("rec_scores", []),
            )
            if score > self.confidence_threshold
        ]
        return " ".join(detected_lines).strip(), result

    def shutdown(self) -> None:
        self.engine.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
        return False


def run_ocr_on_region(
    ocr_engine: OCRController | OCREngine, roi_frame: np.ndarray
) -> tuple[str, dict]:
    """Backward-compatible helper for OCR on a single region."""
    if isinstance(ocr_engine, OCRController):
        return ocr_engine.recognize_region(roi_frame)

    predict_results = ocr_engine.predict(roi_frame)
    if not predict_results:
        return "", {}
    result = predict_results[0]
    detected_lines = [
        text
        for text, score in zip(
            result.get("rec_texts", []),
            result.get("rec_scores", []),
        )
        if score > DEFAULT_CONFIDENCE_THRESHOLD
    ]
    return " ".join(detected_lines).strip(), result


def __getattr__(name: str):
    """Lazy backward-compatible aliases for older external imports."""
    if name == "GPUTaskManagerPool":
        from src.models.PaddleOCR import PaddleOCREnginePool

        return PaddleOCREnginePool
    if name == "SuryaOCR":
        from src.models.SuryaOCR import SuryaOCREngine

        return SuryaOCREngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
