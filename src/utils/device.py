"""Device detection and GPU memory utilities."""


def detect_compute_device() -> str:
    """Retorna 'gpu' se uma GPU compatível com CUDA estiver disponível, caso contrário 'cpu'."""
    try:
        import paddle
        return "gpu" if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0 else "cpu"
    except Exception:
        return "cpu"


def get_gpu_memory_info() -> dict[str, float] | None:
    """Retorna informações de memória GPU em MB, ou None se indisponível."""
    try:
        import paddle
        if not paddle.device.is_compiled_with_cuda():
            return None
        mem_info = paddle.device.cuda.memory_info(0)
        return {
            "allocated_mb": mem_info[2] / (1024 * 1024),
            "available_mb": mem_info[0] / (1024 * 1024),
            "total_mb": (mem_info[0] + mem_info[2]) / (1024 * 1024),
        }
    except Exception:
        return None
