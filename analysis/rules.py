def _operator_time(item):
    return item["cuda_us"] if item["cuda_us"] > 0 else item["cpu_us"]


def _operator_advice(node_id, operator, share):
    name = operator["name"].lower()
    shapes = operator.get("input_shapes") or []
    shape_text = str(shapes)
    if len(shape_text) > 80:
        shape_text = shape_text[:77] + "..."
    evidence = f"{operator['name']} is {share:.0%} of node operator time; shapes={shape_text}"
    if any(token in name for token in ("scaled_dot_product", "flash_attention", "efficient_attention", "attention")):
        message = f"{node_id}: attention is the hotspot; verify sequence/image-token length, head dimension, batch size and that ComfyUI selected an optimized attention backend."
    elif any(token in name for token in ("matmul", "addmm", "bmm", "aten::mm")):
        message = f"{node_id}: matrix multiplication is the hotspot; inspect batch and feature dimensions, compute dtype, quantization format and whether repeated small GEMMs can be batched."
    elif any(token in name for token in ("convolution", "conv2d", "conv3d")):
        message = f"{node_id}: convolution dominates; reduce spatial/temporal resolution or batch size first, then check dtype and channels-last policy."
    elif any(token in name for token in ("upsample", "interpolate", "grid_sampler")):
        message = f"{node_id}: resize/grid sampling dominates; avoid repeated resizes and reduce the processed resolution or frame count before this node."
    elif any(token in name for token in ("layer_norm", "group_norm", "softmax", "native_norm")):
        message = f"{node_id}: normalization/softmax is the hotspot; check for unnecessary fp32 casts, layout conversions and unfused repeated normalization."
    else:
        message = f"{node_id}: {operator['name']} is the main hotspot; inspect its input shape, dtype, call count and available fused or backend-optimized implementation."
    return evidence, message


def _node_advice(node, share):
    node_id = node["node_id"]
    node_type = node["node_type"]
    name = node_type.lower()
    evidence = f"{share:.0%} of executed-node time"
    if "ksampler" in name or "sampler" in name:
        message = f"{node_id} ({node_type}): sampling dominates; compare step count, latent resolution, batch size and the deep-profile attention/GEMM hotspots."
    elif "vae" in name and any(token in name for token in ("decode", "encode")):
        message = f"{node_id} ({node_type}): VAE work dominates; reduce image/frame resolution or batch size, and use the existing tiled VAE path when memory pressure forces paging."
    elif "clip" in name or "textencode" in name or "text_encode" in name:
        message = f"{node_id} ({node_type}): text encoding dominates; keep prompt inputs stable for cache reuse and avoid repeated encodes of identical conditioning."
    elif "load" in name:
        message = f"{node_id} ({node_type}): loading dominates; avoid switching model/checkpoint inputs between runs and inspect ComfyUI offload/VRAM policy."
    elif "save" in name or "preview" in name:
        message = f"{node_id} ({node_type}): output processing dominates; reduce preview frequency, output count or encoding resolution."
    else:
        message = f"{node_id} ({node_type}): this node dominates; compare its input shape, dtype and batch size, then run deep mode for this node only."
    return evidence, message


def recommendations(run):
    all_nodes = run.get("nodes", [])
    nodes = [node for node in all_nodes if not node.get("cache_hit") and node.get("end_ns")]
    hits = sum(node.get("cache_hit", False) for node in all_nodes)
    result = []
    if all_nodes and hits == len(all_nodes):
        return [{"rule_id": "all_cached", "severity": "info", "node_id": None, "confidence": "high", "evidence": f"{hits}/{len(all_nodes)} nodes are cache hits", "message": "Workflow outputs were fully reused; this run is not suitable for compute comparison."}]
    if all_nodes and hits:
        result.append({"rule_id": "partial_cache", "severity": "info", "node_id": None, "confidence": "high", "evidence": f"{hits}/{len(all_nodes)} nodes are cache hits", "message": "Only uncached nodes contributed compute time; compare runs using the executed-node subset."})
    total = sum(node["end_ns"] - node["start_ns"] for node in nodes)
    if not total:
        return result
    if all_nodes and hits == 0 and len(all_nodes) >= 3:
        result.append({"rule_id": "no_cache_hits", "severity": "medium", "node_id": None, "confidence": "medium", "evidence": f"0/{len(all_nodes)} nodes cached", "message": "No node outputs were reused; check whether unchanged inputs are invalidating the cache."})
    for node in sorted(nodes, key=lambda item: item["end_ns"] - item["start_ns"], reverse=True):
        duration = node["end_ns"] - node["start_ns"]
        share = duration / total
        if share >= 0.3:
            evidence, message = _node_advice(node, share)
            result.append({"rule_id": "dominant_node", "severity": "high", "node_id": node["node_id"], "confidence": "high", "evidence": evidence, "message": message})
        before = node.get("memory", {}).get("before", {}).get("vram", 0)
        after = node.get("memory", {}).get("after", {}).get("vram", 0)
        growth = after - before
        if growth >= 1024 ** 3:
            result.append({"rule_id": "large_vram_growth", "severity": "medium", "node_id": node["node_id"], "confidence": "medium", "evidence": f"allocated VRAM increased by {growth / 1024 ** 3:.2f} GiB", "message": f"{node['node_id']} ({node['node_type']}): reduce batch/resolution first and check whether this node causes a model load or retains large outputs in cache."})
        if len(result) >= 5:
            break
    operators = run.get("operators", [])
    if operators:
        if not any(item[1].get("ridge_point") is not None for item in operators):
            result.append({"rule_id": "roofline_unconfigured", "severity": "info", "node_id": None, "confidence": "high", "evidence": "PROFILEPLUS_PEAK_TFLOPS or PROFILEPLUS_BANDWIDTH_GBPS is missing", "message": "Set measured device peak TFLOP/s and memory bandwidth to enable roofline limits and compute-vs-memory bound classification."})
        by_node = {}
        for node_id, item in operators:
            by_node.setdefault(node_id, []).append(item)
        for node_id, node_ops in by_node.items():
            node_total = sum(_operator_time(item) for item in node_ops)
            top = max(node_ops, key=_operator_time)
            top_time = _operator_time(top)
            if node_total and top_time / node_total >= 0.3:
                evidence, message = _operator_advice(node_id, top, top_time / node_total)
                result.append({"rule_id": "dominant_operator", "severity": "high", "node_id": node_id, "confidence": "high", "evidence": evidence, "message": message})
            copy_ops = [item for item in node_ops if any(token in item["name"].lower() for token in ("copy_", "_to_copy", "aten::to", "contiguous"))]
            copy_time = sum(_operator_time(item) for item in copy_ops)
            if node_total and copy_time / node_total >= 0.2:
                result.append({"rule_id": "copy_bound", "severity": "medium", "node_id": node_id, "confidence": "medium", "evidence": f"copy/contiguous operators are {copy_time/node_total:.0%} of profiled time", "message": f"{node_id}: reduce device or dtype transitions and keep tensors contiguous at the node boundary."})
            calls = sum(item["calls"] for item in node_ops)
            if calls >= 500 and node_total / calls < 50:
                result.append({"rule_id": "launch_bound", "severity": "medium", "node_id": node_id, "confidence": "medium", "evidence": f"{calls} calls average {node_total/calls:.1f} us", "message": f"{node_id}: many short operators indicate dispatch/launch overhead; batch repeated work and prefer existing fused ComfyUI or torch operations."})
        cpu_us = sum(item[1]["cpu_us"] for item in operators)
        cuda_us = sum(item[1]["cuda_us"] for item in operators)
        if cpu_us > cuda_us * 2 and cpu_us > 10_000:
            result.append({"rule_id": "cpu_bound", "severity": "medium", "node_id": None, "confidence": "medium", "evidence": f"CPU self time {cpu_us/1000:.1f} ms vs CUDA {cuda_us/1000:.1f} ms", "message": "The selected deep profile appears CPU-bound; inspect preprocessing and Python dispatch."})
    for candidate in run.get("fusion_candidates", []):
        chain = " → ".join(candidate["operators"])
        saved = candidate["estimated_intermediate_bytes"] / 1024 ** 2
        location = candidate["source_location"] or "source location unavailable"
        result.append({"rule_id": "fusion_candidate", "severity": "medium", "node_id": candidate["node_id"], "confidence": candidate["confidence"], "evidence": f"{chain}; remove up to {candidate['launches_removed']} launches and ~{saved:.2f} MiB intermediate traffic; {location}", "message": f"{candidate['node_id']}: inspect the linear chain {chain} for an existing fused torch/ComfyUI backend operation."})
    for item in run.get("performance_evidence", []):
        if item.get("roofline_percent") and item["roofline_percent"] > 1.2:
            result.append({"rule_id": "roofline_estimate_mismatch", "severity": "info", "node_id": item["node_id"], "confidence": "high", "evidence": f"{item['operator']} reports {item['roofline_percent']:.0%} of estimated roofline", "message": "The configured peaks, dtype byte width, or estimated tensor traffic is inconsistent; validate with Nsight Compute counters before using this bound result."})
            break
    return result
