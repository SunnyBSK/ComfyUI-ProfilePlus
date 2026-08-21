import math


_POINTWISE = ("add", "sub", "mul", "div", "relu", "silu", "gelu", "sigmoid", "tanh", "clamp")
_FUSION_ROOTS = ("mm", "matmul", "addmm", "bmm", "conv")


def _elements(shape):
    if not shape:
        return 0
    value = 1
    for dimension in shape:
        if not isinstance(dimension, int) or dimension < 0:
            return 0
        value *= dimension
    return value


def _output_elements(name, shapes):
    lowered = name.lower()
    tensor_shapes = [shape for shape in shapes if shape]
    if any(token in lowered for token in ("mm", "matmul", "addmm", "bmm")) and len(tensor_shapes) >= 2:
        left, right = tensor_shapes[0], tensor_shapes[1]
        if len(left) >= 2 and len(right) >= 2:
            batch = math.prod(left[:-2]) if len(left) > 2 else 1
            return batch * left[-2] * right[-1]
    return _elements(tensor_shapes[0]) if tensor_shapes else 0


def estimate_operator(operator, dtype_bytes, peak_tflops, bandwidth_gbps):
    shapes = operator.get("input_shapes") or []
    input_elements = sum(_elements(shape) for shape in shapes)
    output_elements = _output_elements(operator["name"], shapes)
    estimated_bytes = (input_elements + output_elements) * dtype_bytes * operator["calls"]
    flops = float(operator.get("flops") or 0)
    lowered = operator["name"].lower()
    if flops == 0 and output_elements:
        if any(token in lowered for token in ("softmax", "layer_norm", "group_norm")):
            flops = output_elements * 5 * operator["calls"]
        elif any(token in lowered for token in _POINTWISE):
            flops = output_elements * operator["calls"]
    device_us = operator.get("cuda_us", 0.0)
    elapsed_us = device_us if device_us > 0 else operator.get("cpu_us", 0.0)
    intensity = flops / estimated_bytes if flops > 0 and estimated_bytes > 0 else None
    achieved_tflops = flops / elapsed_us / 1_000_000 if flops > 0 and elapsed_us > 0 else None
    ridge_point = peak_tflops * 1000 / bandwidth_gbps if peak_tflops and bandwidth_gbps else None
    roofline_tflops = min(peak_tflops, intensity * bandwidth_gbps / 1000) if peak_tflops and bandwidth_gbps and intensity is not None else None
    roofline_percent = achieved_tflops / roofline_tflops if achieved_tflops is not None and roofline_tflops else None
    bound = "unknown"
    confidence = "low"
    if ridge_point is not None and intensity is not None:
        bound = "memory" if intensity < ridge_point else "compute"
        confidence = "medium"
    return {
        "flops": flops,
        "estimated_bytes": estimated_bytes,
        "arithmetic_intensity": intensity,
        "achieved_tflops": achieved_tflops,
        "ridge_point": ridge_point,
        "roofline_tflops": roofline_tflops,
        "roofline_percent": roofline_percent,
        "bound": bound,
        "confidence": confidence,
        "source": "torch_estimate",
    }


def _short_name(name):
    return name.rsplit("::", 1)[-1].lower()


def fusion_candidates(node_id, sequence, dtype_bytes):
    candidates = []
    filtered = [event for event in sequence if not event["name"].startswith("ProfilerStep")]
    for index, first in enumerate(filtered[:-1]):
        chain = [first]
        for event in filtered[index + 1:index + 4]:
            previous_end = chain[-1]["end_us"]
            if event["start_us"] - previous_end > 100_000:
                break
            chain.append(event)
            names = [_short_name(item["name"]) for item in chain]
            root = any(token in names[0] for token in _FUSION_ROOTS)
            pointwise_tail = all(any(token in name for token in _POINTWISE) for name in names[1:])
            output_elements = _output_elements(chain[0]["name"], chain[0].get("input_shapes") or [])
            compatible = all(not item.get("input_shapes") or _elements(item["input_shapes"][0]) == output_elements for item in chain[1:])
            locations = {item.get("source_location") for item in chain if item.get("source_location")}
            same_location = len(locations) <= 1
            if root and pointwise_tail and compatible and same_location:
                intermediate_bytes = output_elements * dtype_bytes
                candidates.append({
                    "node_id": node_id,
                    "operators": [item["name"] for item in chain],
                    "source_location": next((item.get("source_location") for item in chain if item.get("source_location")), None),
                    "estimated_intermediate_bytes": intermediate_bytes,
                    "launches_removed": len(chain) - 1,
                    "confidence": "medium" if chain[0].get("source_location") else "low",
                    "source": "torch_sequence",
                })
    unique = {}
    for candidate in candidates:
        key = tuple(candidate["operators"])
        unique.setdefault(key, candidate)
    values = list(unique.values())
    longest = [candidate for candidate in values if not any(len(other["operators"]) > len(candidate["operators"]) and other["operators"][:len(candidate["operators"])] == candidate["operators"] for other in values)]
    return longest[:5]


def analyze(run, config):
    evidence = []
    for node_id, operator in run.get("operators", []):
        estimate = estimate_operator(operator, config.dtype_bytes, config.peak_tflops, config.bandwidth_gbps)
        operator.update(estimate)
        evidence.append({"node_id": node_id, "operator": operator["name"], **estimate})
    candidates = []
    for node_id, sequence in run.get("operator_sequences", {}).items():
        candidates.extend(fusion_candidates(node_id, sequence, config.dtype_bytes))
    run["performance_evidence"] = evidence
    run["fusion_candidates"] = candidates
