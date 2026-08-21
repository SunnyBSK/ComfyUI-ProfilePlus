import os
import psutil


_process = psutil.Process(os.getpid())


def _backend():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except (ImportError, RuntimeError):
        pass
    return None


_GPU_BACKEND = _backend()


def snapshot():
    ram = _process.memory_info().rss
    vram = 0
    backend = _GPU_BACKEND
    if backend == "cuda":
        import torch
        vram = torch.cuda.memory_allocated()
    elif backend == "mps":
        import torch
        vram = torch.mps.current_allocated_memory()
    return {"ram": ram, "vram": vram, "backend": backend}


def peak():
    current = snapshot()
    if current["backend"] == "cuda":
        import torch
        current["vram_peak"] = torch.cuda.max_memory_allocated()
    else:
        current["vram_peak"] = current["vram"]
    return current
