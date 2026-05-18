"""PaddleOCR backend implementation."""

import os
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from paddleocr import PaddleOCR

from src.models.quality import OCRQualityConfig, prepare_ocr_image


class PaddleOCREnginePool:
    """Pool de múltiplas instâncias PaddleOCR para paralelismo real na GPU.

    Em vez de serializar chamadas com um lock global (que deixa a GPU ociosa
    75% do tempo com 4 workers), criamos N instâncias independentes. O driver
    CUDA agenda execução concorrente de kernels, maximizando ocupação da GPU.

    Cada thread adquire uma instância do pool, executa predict(), e devolve.
    O pool auto-detecta quantas instâncias cabem na VRAM disponível.
    """

    name = "paddle"

    def __init__(
        self,
        device: str,
        num_engines: int | None = None,
        quality_config: OCRQualityConfig | None = None,
    ) -> None:
        self.device = device
        self.quality_config = quality_config or OCRQualityConfig.balanced()
        self.num_engines = num_engines or self._detect_optimal_engines()
        self._engines: list[PaddleOCR] = []
        self._queue: queue.Queue[int] = queue.Queue()
        self._initialize()

    def _detect_optimal_engines(self) -> int:
        """Detecta número ótimo de engines baseado em VRAM disponível."""
        try:
            import paddle

            if not paddle.device.is_compiled_with_cuda():
                return 1
            gpu_count = paddle.device.cuda.device_count()
            if gpu_count == 0:
                return 1

            # Estimativa conservadora: ~1.5 GB por instância
            mem_info = paddle.device.cuda.memory_info(0)
            available_mb = mem_info[0] / (1024 * 1024)
            engines_per_gpu = max(1, int(available_mb / 1500))
            total = engines_per_gpu * gpu_count
            return min(total, 6)
        except Exception:
            return 2

    def _initialize(self) -> None:
        """Inicializa todas as instâncias do OCR."""
        import paddle

        for i in range(self.num_engines):
            engine_device = self.device
            if self.device == "gpu":
                gpu_id = i % max(1, paddle.device.cuda.device_count())
                engine_device = f"gpu:{gpu_id}"
                paddle.device.set_device(f"gpu:{gpu_id}")

            engine = PaddleOCR(
                use_doc_orientation_classify=(
                    self.quality_config.use_doc_orientation_classify
                ),
                use_doc_unwarping=self.quality_config.use_doc_unwarping,
                use_textline_orientation=self.quality_config.use_textline_orientation,
                text_det_limit_side_len=self.quality_config.text_det_limit_side_len,
                text_det_limit_type=self.quality_config.text_det_limit_type,
                text_det_thresh=self.quality_config.text_det_thresh,
                text_det_box_thresh=self.quality_config.text_det_box_thresh,
                text_det_unclip_ratio=self.quality_config.text_det_unclip_ratio,
                text_rec_score_thresh=self.quality_config.text_rec_score_thresh,
                ocr_version=self.quality_config.ocr_version,
                lang="en",
                device=engine_device,
            )
            self._engines.append(engine)
            self._queue.put(i)

    def predict(self, image: np.ndarray) -> list:
        """Adquire uma instância do pool e executa predict()."""
        idx = self._queue.get()
        try:
            prepared = prepare_ocr_image(image, self.quality_config)
            return list(self._engines[idx].predict(prepared))
        finally:
            self._queue.put(idx)

    def predict_batch(self, images: list[np.ndarray]) -> list[list]:
        """Processa múltiplas imagens em paralelo usando todas as engines disponíveis.

        Distribui as imagens entre as instâncias do pool e agrega resultados.
        Mais eficiente que chamadas individuais quando há muitos frames.
        """
        if not images:
            return []
        if len(images) == 1:
            return [self.predict(images[0])]

        results: list[list] = [[] for _ in images]

        def _predict_single(args):
            idx, image = args
            return idx, self.predict(image)

        with ThreadPoolExecutor(max_workers=self.num_engines) as executor:
            futures = {
                executor.submit(_predict_single, (i, img)): i
                for i, img in enumerate(images)
            }
            for future in as_completed(futures):
                idx, result = future.result()
                results[idx] = result

        return results

    def shutdown(self) -> None:
        """Libera toda a memória GPU."""
        self._engines.clear()
        try:
            import paddle

            paddle.device.cuda.empty_cache()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
        return False
