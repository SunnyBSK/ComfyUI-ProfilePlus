from pathlib import Path
import torch


class OperatorSession:
    def __init__(self, enabled, trace_dir, run_id, node_id):
        self.enabled = enabled
        self.trace_dir = Path(trace_dir)
        self.run_id = run_id
        self.node_id = node_id
        self.profiler = None
        self.trace_path = None
        self.nvtx_range = None
        self.nvtx_pushed = False

    def start(self):
        if not self.enabled:
            return
        try:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(torch.profiler.ProfilerActivity.CUDA)
                self.nvtx_range = f"ProfilePlus/Node/{self.node_id}"
                torch.cuda.nvtx.range_push(self.nvtx_range)
                self.nvtx_pushed = True
            self.profiler = torch.profiler.profile(activities=activities, record_shapes=True, with_flops=True, with_stack=True, profile_memory=False)
            self.profiler.start()
        except RuntimeError:
            self._pop_nvtx()
            self.profiler = None

    def _pop_nvtx(self):
        if self.nvtx_pushed:
            torch.cuda.nvtx.range_pop()
            self.nvtx_pushed = False

    def stop(self):
        if self.profiler is None:
            return [], []
        try:
            self.profiler.stop()
        except RuntimeError:
            self._pop_nvtx()
            self.profiler = None
            return [], []
        self._pop_nvtx()
        try:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            self.trace_path = self.trace_dir / f"{self.run_id}_{self.node_id}.json"
            self.profiler.export_chrome_trace(str(self.trace_path))
            events = [event for event in self.profiler.key_averages(group_by_input_shape=True) if not event.key.startswith("ProfilerStep")]
            operators = [{
                "name": event.key,
                "calls": event.count,
                "cpu_us": float(event.self_cpu_time_total),
                "cuda_us": float(getattr(event, "self_device_time_total", 0.0)),
                "input_shapes": event.input_shapes,
                "flops": float(event.flops or 0),
            } for event in events]
            sequence = []
            for event in self.profiler.events():
                if event.device_type != torch.autograd.DeviceType.CPU or event.cpu_parent is not None:
                    continue
                sequence.append({
                    "name": event.name,
                    "start_us": float(event.time_range.start),
                    "end_us": float(event.time_range.end),
                    "input_shapes": event.input_shapes,
                    "source_location": event.stack[0] if event.stack else None,
                })
            return operators, sequence
        except (OSError, RuntimeError):
            self.trace_path = None
            return [], []

    def metadata(self):
        return {"trace_path": str(self.trace_path) if self.trace_path else None, "nvtx_range": self.nvtx_range}
