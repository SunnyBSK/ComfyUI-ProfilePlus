import logging
from comfy_execution.progress import ProgressHandler
from ..collectors.memory import peak, snapshot
from ..collectors.operator import OperatorSession
from ..collectors.summary import summarize
from ..runtime.context import current_run, new_run, now_ns


class ProgressAdapter(ProgressHandler):
    def __init__(self, config, store, render):
        super().__init__("profileplus")
        self.config = config
        self.store = store
        self.render = render
        self.registry = None
        self.run = None
        self.logger = logging.getLogger("ProfilePlus")
        self.sessions = {}

    def set_registry(self, registry):
        self.registry = registry

    def reset(self):
        if self.run:
            self.finish()
        self.registry = None
        self.run = None
        self.sessions.clear()

    def _node_info(self, node_id):
        node = self.registry.dynprompt.get_node(node_id) if self.registry else None
        node = node or {}
        dynprompt = self.registry.dynprompt if self.registry else None
        return {
            "node_type": node.get("class_type", "unknown"),
            "inputs": node.get("inputs", {}),
            "real_node_id": dynprompt.get_real_node_id(node_id) if dynprompt else node_id,
            "display_node_id": dynprompt.get_display_node_id(node_id) if dynprompt else node_id,
            "parent_node_id": dynprompt.get_parent_node_id(node_id) if dynprompt else None,
        }

    @staticmethod
    def _graph_path(info, node_id):
        parent = info["parent_node_id"]
        return f"{parent}/{node_id}" if parent else str(node_id)

    def start_handler(self, node_id, state, prompt_id):
        if self.config.mode == "off":
            return
        if self.run is None:
            self.run = new_run(prompt_id, {"mode": self.config.mode})
            current_run.set(self.run)
        info = self._node_info(node_id)
        node_type = info["node_type"]
        before = snapshot()
        node = {"node_id": node_id, "node_type": node_type, "real_node_id": info["real_node_id"], "display_node_id": info["display_node_id"], "parent_node_id": info["parent_node_id"], "graph_path": self._graph_path(info, node_id), "start_ns": now_ns(), "end_ns": None, "cache_hit": False, "memory": {"before": before}, "inputs": summarize(info["inputs"]), "outputs": {}}
        self.run["nodes"].append(node)
        deep = self.config.mode == "deep" and self.config.matches(node_id, node_type)
        session = OperatorSession(deep, self.config.trace_dir, self.run["run_id"], node_id)
        session.start()
        self.sessions[node_id] = session

    def finish_handler(self, node_id, state, prompt_id):
        if self.run is None:
            self.run = new_run(prompt_id, {"mode": self.config.mode})
            current_run.set(self.run)
        node = next((item for item in reversed(self.run["nodes"]) if item["node_id"] == node_id and item["end_ns"] is None), None)
        if node is None:
            timestamp = now_ns()
            info = self._node_info(node_id)
            node = {"node_id": node_id, "node_type": info["node_type"], "real_node_id": info["real_node_id"], "display_node_id": info["display_node_id"], "parent_node_id": info["parent_node_id"], "graph_path": self._graph_path(info, node_id), "start_ns": timestamp, "cache_hit": True, "memory": {"before": {}, "after": {}}, "inputs": {}, "outputs": {}}
            self.run["nodes"].append(node)
        else:
            node["cache_hit"] = False
        node["end_ns"] = now_ns()
        node["memory"]["after"] = peak()
        session = self.sessions.pop(node_id, None)
        if session:
            operators, sequence = session.stop()
            metadata = session.metadata()
            node["trace_path"] = metadata["trace_path"]
            node["nvtx_range"] = metadata["nvtx_range"]
            self.run["operators"].extend((node_id, operator) for operator in operators)
            self.run["operator_sequences"][node_id] = sequence

    async def collect_cached_nodes(self, caches):
        if self.run is None or self.registry is None:
            return
        prompt = self.registry.dynprompt.original_prompt
        recorded = {node["node_id"] for node in self.run["nodes"]}
        for node_id in prompt:
            if node_id in recorded:
                continue
            cached = await caches.outputs.get(node_id)
            if cached is None:
                continue
            timestamp = now_ns()
            info = self._node_info(node_id)
            self.run["nodes"].append({"node_id": node_id, "node_type": info["node_type"], "real_node_id": info["real_node_id"], "display_node_id": info["display_node_id"], "parent_node_id": info["parent_node_id"], "graph_path": self._graph_path(info, node_id), "start_ns": timestamp, "end_ns": timestamp, "cache_hit": True, "memory": {"before": {}, "after": {}}, "inputs": {}, "outputs": {}})

    def finish(self):
        if not self.run:
            return
        self.run["end_ns"] = now_ns()
        from ..analysis.performance import analyze
        from ..analysis.rules import recommendations
        try:
            analyze(self.run, self.config)
            suggestions = recommendations(self.run)
            self.run["recommendations"] = suggestions
            self.store.save_run(self.run)
            self.render(self.run, suggestions, self.config)
        except (OSError, RuntimeError, ValueError) as error:
            self.logger.warning("ProfilePlus could not finalize run: %s", error)
        finally:
            self.run = None
            current_run.set(None)
