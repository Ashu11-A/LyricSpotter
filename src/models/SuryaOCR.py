"""Surya OCR backend implementation."""

import os

import cv2
import numpy as np

from src.models.quality import OCRQualityConfig, prepare_ocr_image


class SuryaOCREngine:
    """Wrapper para Surya OCR que compatibiliza com a interface OCREngine.

    Surya é um modelo PyTorch de OCR de documentos que opera em imagens PIL.
    Converte frames OpenCV (BGR) para PIL (RGB) e normaliza saída para o
    mesmo formato de resultado que PaddleOCR.
    """

    name = "surya"
    num_engines = 1

    def __init__(
        self,
        device: str = "cuda",
        quality_config: OCRQualityConfig | None = None,
    ) -> None:
        from PIL import Image
        from surya.detection import DetectionPredictor
        from surya.foundation import FoundationPredictor
        from surya.recognition import RecognitionPredictor

        self.device = device if device == "cuda" else "cpu"
        self.quality_config = quality_config or OCRQualityConfig.balanced()
        # Limitar batch size para caber em 6GB VRAM
        os.environ.setdefault("RECOGNITION_BATCH_SIZE", "128")
        os.environ.setdefault("DETECTOR_BATCH_SIZE", "8")

        self.det_predictor = DetectionPredictor()
        self.foundation_predictor = FoundationPredictor()
        self.rec_predictor = RecognitionPredictor(self.foundation_predictor)
        self._pil = Image

    def predict(self, image: np.ndarray) -> list:
        """Executa OCR Surya em imagem numpy BGR e retorna no formato PaddleOCR."""
        image = prepare_ocr_image(image, self.quality_config)
        # Converter BGR (OpenCV) -> RGB (PIL)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = self._pil.fromarray(rgb_image)

        # Reconhecer texto (Surya faz detecção + reconhecimento internamente)
        rec_results = self.rec_predictor(
            [pil_image],
            det_predictor=self.det_predictor,
        )
        rec_result = rec_results[0]

        # Normalizar para formato compatível com PaddleOCR
        rec_texts = []
        rec_scores = []
        rec_polys = []

        for text_line in rec_result.text_lines:
            rec_texts.append(text_line.text)
            rec_scores.append(text_line.confidence)
            # Converter bbox para polygon (4 pontos)
            bbox = text_line.bbox
            x1, y1, x2, y2 = bbox
            polygon = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            rec_polys.append(polygon)

        return [{
            "rec_texts": rec_texts,
            "rec_scores": rec_scores,
            "rec_polys": rec_polys,
        }]

    def predict_batch(self, images: list[np.ndarray]) -> list[list]:
        """Processa múltiplas imagens (Surya já faz batching interno)."""
        return [self.predict(img) for img in images]

    def shutdown(self) -> None:
        """Libera recursos GPU."""
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
