# ComfyUI ProfilePlus

ProfilePlus provides low-overhead node timing by default and targeted PyTorch operator traces when requested. It is independent of ComfyUI-ProfilerX and stores all results locally.

## Modes

Use environment variables when launching ComfyUI:

```bash
PROFILEPLUS_MODE=node conda run -n fe python main.py
PROFILEPLUS_MODE=deep PROFILEPLUS_NODES=12,27 conda run -n fe python main.py
PROFILEPLUS_MODE=deep PROFILEPLUS_NODE_TYPES=KSampler,VAEEncode conda run -n fe python main.py
```

`PROFILEPLUS_MODE` accepts `off`, `node`, or `deep`. Deep mode without a node filter profiles every executed node and has substantial overhead.

Optional settings:

- `PROFILEPLUS_DB`: SQLite database path.
- `PROFILEPLUS_TRACE_DIR`: Chrome trace output directory.
- `PROFILEPLUS_RICH=false`: disable Rich terminal rendering.
- `PROFILEPLUS_MAX_NODES`: maximum nodes shown in the terminal.
- `PROFILEPLUS_MAX_OPERATORS`: maximum operators shown in the terminal.
- `PROFILEPLUS_DTYPE_BYTES`: byte width used for estimated tensor traffic; defaults to `2`.
- `PROFILEPLUS_PEAK_TFLOPS`: measured or vendor peak compute throughput for the active dtype.
- `PROFILEPLUS_BANDWIDTH_GBPS`: measured or vendor peak device-memory bandwidth.

Custom `--profileplus-*=value` arguments are parsed by the plugin, but stock ComfyUI rejects unknown command-line arguments before custom nodes load. Environment variables are therefore the supported launch interface unless the embedding launcher forwards unknown arguments.

## Output

Every completed workflow prints one node table with executed nodes first and cache hits last. Deep mode groups operators by node, sorts each group by device self time (CPU self time when no device time exists), records input shapes, and prints evidence-based bottleneck suggestions. It also writes Chrome trace JSON files under `traces/`. Aggregated runs, nodes, operators, shapes, and recommendations are stored in `data/profileplus.sqlite3` by default.

Deep mode estimates FLOPs, tensor traffic, arithmetic intensity, achieved throughput, roofline limits, bound type, and linear fusion candidates. Values derived from torch shapes are labeled `torch_estimate`; they are not hardware-counter measurements. Configure both peak values to enable roofline classification. High-confidence hardware validation still requires Nsight Compute counters.

```bash
PROFILEPLUS_MODE=deep \
PROFILEPLUS_NODES=24 \
PROFILEPLUS_DTYPE_BYTES=2 \
PROFILEPLUS_PEAK_TFLOPS=100 \
PROFILEPLUS_BANDWIDTH_GBPS=1000 \
conda run -n fe python main.py
```

CUDA deep sessions add an NVTX range named `ProfilePlus/Node/<node_id>`. Nsight Systems and Nsight Compute can use this range to associate kernels with the ComfyUI node without changing model code.
