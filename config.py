import os
import sys
from dataclasses import dataclass
from pathlib import Path


def _value(name, default=None):
    return os.environ.get(name, default)


def _argv_value(name):
    prefix = name + "="
    for index, item in enumerate(sys.argv[1:]):
        if item == name:
            position = index + 2
            if position < len(sys.argv) and not sys.argv[position].startswith("--"):
                return sys.argv[position]
            return "true"
        if item.startswith(prefix):
            return item[len(prefix):]
    return None


def _first(cli_name, env_name, default=None):
    value = _argv_value(cli_name)
    return value if value is not None else _value(env_name, default)


def _csv(value):
    if not value:
        return frozenset()
    return frozenset(part.strip() for part in value.split(",") if part.strip())


@dataclass(frozen=True)
class ProfileConfig:
    mode: str
    node_ids: frozenset
    node_types: frozenset
    trace_dir: Path
    database: Path
    rich: bool
    max_nodes: int
    max_operators: int
    dtype_bytes: int
    peak_tflops: float | None
    bandwidth_gbps: float | None

    def matches(self, node_id, node_type):
        return not self.node_ids and not self.node_types or node_id in self.node_ids or node_type in self.node_types


def load_config(package_dir):
    package_dir = Path(package_dir)
    mode = str(_first("--profileplus-mode", "PROFILEPLUS_MODE", "node")).lower()
    if mode not in {"off", "node", "deep"}:
        mode = "node"
    trace_dir = Path(_first("--profileplus-trace-dir", "PROFILEPLUS_TRACE_DIR", package_dir / "traces"))
    database = Path(_first("--profileplus-db", "PROFILEPLUS_DB", package_dir / "data" / "profileplus.sqlite3"))
    rich_value = str(_first("--profileplus-rich", "PROFILEPLUS_RICH", "true")).lower()
    peak_tflops = _first("--profileplus-peak-tflops", "PROFILEPLUS_PEAK_TFLOPS")
    bandwidth_gbps = _first("--profileplus-bandwidth-gbps", "PROFILEPLUS_BANDWIDTH_GBPS")
    return ProfileConfig(
        mode=mode,
        node_ids=_csv(_first("--profileplus-nodes", "PROFILEPLUS_NODES")),
        node_types=_csv(_first("--profileplus-node-types", "PROFILEPLUS_NODE_TYPES")),
        trace_dir=trace_dir,
        database=database,
        rich=rich_value not in {"0", "false", "no", "off"},
        max_nodes=int(_first("--profileplus-max-nodes", "PROFILEPLUS_MAX_NODES", "20")),
        max_operators=int(_first("--profileplus-max-operators", "PROFILEPLUS_MAX_OPERATORS", "20")),
        dtype_bytes=int(_first("--profileplus-dtype-bytes", "PROFILEPLUS_DTYPE_BYTES", "2")),
        peak_tflops=float(peak_tflops) if peak_tflops else None,
        bandwidth_gbps=float(bandwidth_gbps) if bandwidth_gbps else None,
    )
