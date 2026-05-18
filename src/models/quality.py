"""OCR quality controls shared by backend adapters."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class OCRQualityConfig:
    """Configuration for image conditioning and OCR inference thresholds."""

    preprocess: bool = True
    max_side_len: int = 1920
    denoise: bool = True
    clahe: bool = True
    sharpen: bool = True
    text_det_limit_side_len: int = 960
    text_det_limit_type: str = "max"
    text_det_thresh: float = 0.25
    text_det_box_thresh: float = 0.45
    text_det_unclip_ratio: float = 2.0
    text_rec_score_thresh: float = 0.0
    use_doc_orientation_classify: bool = False
    use_doc_unwarping: bool = False
    use_textline_orientation: bool = True
    ocr_version: str = "PP-OCRv5"

    @classmethod
    def balanced(cls) -> "OCRQualityConfig":
        """Default profile for small video subtitle/lyric ROIs."""
        return cls()

    @classmethod
    def fast(cls) -> "OCRQualityConfig":
        """Lower-latency profile when input frames are already clean."""
        return cls(
            preprocess=False,
            text_det_limit_side_len=736,
            text_det_limit_type="max",
            text_det_box_thresh=0.6,
        )

    @classmethod
    def high_recall(cls) -> "OCRQualityConfig":
        """More permissive profile for faint, compressed, or stylized text."""
        return cls(
            text_det_limit_side_len=1280,
            text_det_limit_type="max",
            text_det_thresh=0.2,
            text_det_box_thresh=0.35,
            text_det_unclip_ratio=2.2,
        )


def coerce_quality_config(
    quality_config: OCRQualityConfig | str | None,
) -> OCRQualityConfig:
    """Resolve a profile name or explicit config into an OCRQualityConfig."""
    if isinstance(quality_config, OCRQualityConfig):
        return quality_config
    if quality_config is None:
        return OCRQualityConfig.balanced()

    profiles = {
        "balanced": OCRQualityConfig.balanced,
        "default": OCRQualityConfig.balanced,
        "fast": OCRQualityConfig.fast,
        "high_recall": OCRQualityConfig.high_recall,
        "recall": OCRQualityConfig.high_recall,
    }
    normalized = quality_config.strip().lower().replace("-", "_")
    try:
        return profiles[normalized]()
    except KeyError as exc:
        valid = ", ".join(sorted(profiles))
        raise ValueError(f"Perfil OCR desconhecido: {quality_config}. Use: {valid}") from exc


def prepare_ocr_image(image: np.ndarray, config: OCRQualityConfig) -> np.ndarray:
    """Improve OCR readability while preserving BGR image shape conventions."""
    if not config.preprocess:
        return image
    if image.size == 0:
        return image

    prepared = _ensure_bgr_uint8(image)
    prepared = _resize_for_ocr(prepared, config)

    if config.denoise:
        prepared = cv2.fastNlMeansDenoisingColored(prepared, None, 5, 5, 7, 21)

    if config.clahe:
        lab = cv2.cvtColor(prepared, cv2.COLOR_BGR2LAB)
        lightness, channel_a, channel_b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lightness = clahe.apply(lightness)
        prepared = cv2.cvtColor(
            cv2.merge((lightness, channel_a, channel_b)),
            cv2.COLOR_LAB2BGR,
        )

    if config.sharpen:
        blurred = cv2.GaussianBlur(prepared, (0, 0), sigmaX=1.0)
        prepared = cv2.addWeighted(prepared, 1.4, blurred, -0.4, 0)

    return prepared


def _ensure_bgr_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _resize_for_ocr(image: np.ndarray, config: OCRQualityConfig) -> np.ndarray:
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        return image

    longest_side = max(height, width)
    if longest_side <= config.max_side_len:
        return image

    scale = config.max_side_len / longest_side

    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )
