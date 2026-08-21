import torch


def summarize(value, depth=0):
    if depth > 2:
        return {"kind": type(value).__name__}
    if isinstance(value, torch.Tensor):
        return {
            "kind": "tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
            "numel": value.numel(),
            "bytes": value.numel() * value.element_size(),
        }
    if isinstance(value, dict):
        return {str(k): summarize(v, depth + 1) for k, v in list(value.items())[:32]}
    if isinstance(value, (list, tuple)):
        return [summarize(v, depth + 1) for v in value[:32]]
    return {"kind": type(value).__name__}
