def _plain_table(title, rows, headers):
    print(f"\n== {title} ==")
    print(" | ".join(headers))
    print("-" * 80)
    for row in rows:
        print(" | ".join(str(value) for value in row))


def render(run, suggestions, config):
    nodes = [node for node in run.get("nodes", []) if node.get("end_ns")]
    nodes.sort(key=lambda item: item["end_ns"] - item["start_ns"], reverse=True)
    duration = (run.get("end_ns", run["start_ns"]) - run["start_ns"]) / 1_000_000
    hits = sum(node.get("cache_hit", False) for node in run.get("nodes", []))
    misses = len(run.get("nodes", [])) - hits
    try:
        if not config.rich:
            raise ImportError
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
        console = Console()
        executed_nodes = [node for node in nodes if not node.get("cache_hit")]
        cached_nodes = [node for node in nodes if node.get("cache_hit")]
        console.print(Panel(f"Mode: {config.mode}  Run: {run['run_id'][:12]}\nTotal: {duration:.2f} ms  Nodes: {len(nodes)}\nExecuted: {len(executed_nodes)}  Cached: {len(cached_nodes)}", title="ProfilePlus"))
        table = Table(title="Nodes · executed first, cache hits last")
        total_node_ns = sum(node["end_ns"] - node["start_ns"] for node in executed_nodes) or 1
        for header in ("Rank", "Node", "Type", "Duration", "Share", "Timeline", "Status"):
            table.add_column(header)
        displayed_nodes = executed_nodes[:config.max_nodes]
        for index, node in enumerate(displayed_nodes, 1):
            elapsed = node["end_ns"] - node["start_ns"]
            share = elapsed / total_node_ns
            table.add_row(str(index), node["node_id"], node["node_type"], f"{elapsed/1e6:.2f} ms", f"{share:.1%}", "█" * max(1, round(share * 20)), "EXECUTED")
        if cached_nodes:
            for index, node in enumerate(sorted(cached_nodes, key=lambda item: item["node_id"]), len(displayed_nodes) + 1):
                table.add_row(str(index), node["node_id"], node["node_type"], "", "", "", "CACHE")
        console.print(table)
        if run.get("operators"):
            _render_performance_evidence(console, run)
            _render_operator_groups(console, run, config)
        if suggestions:
            console.print(Panel("\n".join(f"{item['severity'].upper()} · {item['message']}\n  Evidence: {item['evidence']} · Confidence: {item['confidence']}" for item in suggestions), title="Bottleneck analysis"))
        traces = [node.get("trace_path") for node in nodes if node.get("trace_path")]
        if traces:
            console.print(Panel("\n".join(traces), title="Chrome traces"))
    except ImportError:
        _plain_table("ProfilePlus", [[f"{duration:.2f} ms", len(nodes), f"{hits}/{misses}"]], ["Total", "Nodes", "Cache hit/miss"])
        executed_nodes = [node for node in nodes if not node.get("cache_hit")]
        cached_nodes = [node for node in nodes if node.get("cache_hit")]
        displayed_nodes = executed_nodes[:config.max_nodes]
        rows = [[index, node["node_id"], node["node_type"], f"{(node['end_ns']-node['start_ns'])/1e6:.2f} ms", "EXECUTED"] for index, node in enumerate(displayed_nodes, 1)]
        rows.extend([[index, node["node_id"], node["node_type"], "", "CACHE"] for index, node in enumerate(sorted(cached_nodes, key=lambda item: item["node_id"]), len(displayed_nodes) + 1)])
        _plain_table("Nodes", rows, ["#", "Node", "Type", "Duration", "Status"])
        if run.get("operators"):
            _render_performance_evidence_plain(run)
            _render_operator_groups_plain(run, config)
        for item in suggestions:
            print(f"[ProfilePlus] {item['message']} ({item['evidence']})")


def _group_operators(run):
    groups = {}
    for node_id, item in run.get("operators", []):
        groups.setdefault(node_id, []).append(item)
    return groups


def _operator_time(item):
    return item["cuda_us"] if item["cuda_us"] > 0 else item["cpu_us"]


def _shape_text(item):
    shapes = item.get("input_shapes") or []
    text = str(shapes)
    return text if len(text) <= 42 else text[:39] + "..."


def _format_optional(value, suffix=""):
    return "-" if value is None else f"{value:.2f}{suffix}"


def _node_evidence(run):
    groups = _group_operators(run)
    rows = []
    for node_id, operators in groups.items():
        top = max(operators, key=_operator_time)
        rows.append((node_id, top))
    return sorted(rows, key=lambda row: _operator_time(row[1]), reverse=True)


def _render_performance_evidence(console, run):
    from rich.table import Table
    table = Table(title="Optimization evidence · estimates unless imported from hardware counters")
    for header in ("Node", "Top operator", "Bound", "AI FLOP/B", "Achieved", "Roofline", "% limit", "Confidence"):
        table.add_column(header)
    for node_id, item in _node_evidence(run):
        table.add_row(node_id, item["name"], item.get("bound", "unknown").upper(), _format_optional(item.get("arithmetic_intensity")), _format_optional(item.get("achieved_tflops"), " TF/s"), _format_optional(item.get("roofline_tflops"), " TF/s"), _format_optional(item.get("roofline_percent") * 100 if item.get("roofline_percent") is not None else None, "%"), item.get("confidence", "low"))
    console.print(table)
    candidates = run.get("fusion_candidates", [])
    if candidates:
        fusion = Table(title="Fusion candidates")
        for header in ("Node", "Operator chain", "Launches", "Intermediate", "Location", "Confidence"):
            fusion.add_column(header)
        for item in candidates:
            fusion.add_row(item["node_id"], " → ".join(item["operators"]), str(item["launches_removed"]), f"{item['estimated_intermediate_bytes']/1024**2:.2f} MiB", item["source_location"] or "-", item["confidence"])
        console.print(fusion)


def _render_performance_evidence_plain(run):
    rows = []
    for node_id, item in _node_evidence(run):
        rows.append([node_id, item["name"], item.get("bound", "unknown"), _format_optional(item.get("arithmetic_intensity")), _format_optional(item.get("roofline_percent") * 100 if item.get("roofline_percent") is not None else None, "%"), item.get("confidence", "low")])
    _plain_table("Optimization evidence", rows, ["Node", "Top operator", "Bound", "AI", "% limit", "Confidence"])


def _render_operator_groups(console, run, config):
    from rich.table import Table
    node_types = {node["node_id"]: node["node_type"] for node in run.get("nodes", [])}
    groups = _group_operators(run)
    for node_id, operators in sorted(groups.items(), key=lambda pair: sum(_operator_time(item) for item in pair[1]), reverse=True):
        table = Table(title=f"Operators · {node_id} ({node_types.get(node_id, 'unknown')})")
        for header in ("Rank", "Operator", "Input shapes", "Calls", "CPU self", "Device self", "Hotspot share"):
            table.add_column(header)
        operators.sort(key=_operator_time, reverse=True)
        total = sum(_operator_time(item) for item in operators) or 1
        for rank, item in enumerate(operators[:config.max_operators], 1):
            elapsed = _operator_time(item)
            table.add_row(str(rank), item["name"], _shape_text(item), str(item["calls"]), f"{item['cpu_us']/1000:.2f} ms", f"{item['cuda_us']/1000:.2f} ms", f"{elapsed/total:.1%}")
        console.print(table)


def _render_operator_groups_plain(run, config):
    node_types = {node["node_id"]: node["node_type"] for node in run.get("nodes", [])}
    for node_id, operators in sorted(_group_operators(run).items(), key=lambda pair: sum(_operator_time(item) for item in pair[1]), reverse=True):
        operators.sort(key=_operator_time, reverse=True)
        total = sum(_operator_time(item) for item in operators) or 1
        rows = []
        for rank, item in enumerate(operators[:config.max_operators], 1):
            rows.append([rank, item["name"], _shape_text(item), item["calls"], f"{item['cpu_us']/1000:.2f}", f"{item['cuda_us']/1000:.2f}", f"{_operator_time(item)/total:.1%}"])
        _plain_table(f"Operators · {node_id} ({node_types.get(node_id, 'unknown')})", rows, ["#", "Operator", "Input shapes", "Calls", "CPU ms", "Device ms", "Share"])
