import importlib.util
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


config_module = load("profileplus_config", "config.py")
rules_module = load("profileplus_rules", "analysis/rules.py")
performance_module = load("profileplus_performance", "analysis/performance.py")
store_module = load("profileplus_store", "storage/sqlite_store.py")


class PackageLayoutTests(unittest.TestCase):
    def test_integration_package_matches_root_imports(self):
        init_text = (ROOT / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("from .integration.bootstrap import", init_text)
        self.assertIn("from .integration.progress_adapter import", init_text)
        self.assertTrue((ROOT / "integration").is_dir())
        self.assertFalse((ROOT / "intergration").exists())
        self.assertTrue((ROOT / "integration" / "__init__.py").is_file())
        self.assertTrue((ROOT / "integration" / "bootstrap.py").is_file())
        self.assertTrue((ROOT / "integration" / "progress_adapter.py").is_file())


class ConfigTests(unittest.TestCase):
    def test_environment_config(self):
        old = os.environ.get("PROFILEPLUS_MODE")
        os.environ["PROFILEPLUS_MODE"] = "deep"
        try:
            config = config_module.load_config(ROOT)
            self.assertEqual(config.mode, "deep")
        finally:
            if old is None:
                os.environ.pop("PROFILEPLUS_MODE", None)
            else:
                os.environ["PROFILEPLUS_MODE"] = old


class RuleTests(unittest.TestCase):
    def test_dominant_node(self):
        run = {"nodes": [
            {"node_id": "1", "node_type": "Slow", "start_ns": 0, "end_ns": 90, "cache_hit": False},
            {"node_id": "2", "node_type": "Fast", "start_ns": 0, "end_ns": 10, "cache_hit": False},
        ], "operators": []}
        self.assertTrue(any(item["rule_id"] == "dominant_node" for item in rules_module.recommendations(run)))

    def test_cache_nodes_are_reported(self):
        run = {"nodes": [
            {"node_id": "cached", "node_type": "Load", "start_ns": 0, "end_ns": 1, "cache_hit": True},
        ], "operators": []}
        result = rules_module.recommendations(run)
        self.assertEqual(result[0]["rule_id"], "all_cached")

    def test_operator_bottleneck(self):
        run = {"nodes": [{"node_id": "1", "node_type": "Model", "start_ns": 0, "end_ns": 100, "cache_hit": False}], "operators": [
            ("1", {"name": "aten::mm", "calls": 1, "cpu_us": 900.0, "cuda_us": 100.0, "input_shapes": [[32, 32], [32, 32]]}),
            ("1", {"name": "aten::add", "calls": 2, "cpu_us": 50.0, "cuda_us": 10.0, "input_shapes": [[32, 32]]}),
        ]}
        result = rules_module.recommendations(run)
        self.assertTrue(any(item["rule_id"] == "dominant_operator" for item in result))


class PerformanceTests(unittest.TestCase):
    def test_matmul_roofline_estimate(self):
        operator = {"name": "aten::mm", "calls": 1, "cpu_us": 100.0, "cuda_us": 10.0, "input_shapes": [[16, 32], [32, 8]], "flops": 8192.0}
        result = performance_module.estimate_operator(operator, 2, 100.0, 1000.0)
        self.assertGreater(result["arithmetic_intensity"], 0)
        self.assertIn(result["bound"], {"memory", "compute"})

    def test_fusion_candidate(self):
        sequence = [
            {"name": "aten::matmul", "start_us": 0, "end_us": 10, "input_shapes": [[16, 32], [32, 8]], "source_location": "model.py:10"},
            {"name": "aten::add", "start_us": 11, "end_us": 12, "input_shapes": [[16, 8]], "source_location": "model.py:10"},
            {"name": "aten::silu", "start_us": 13, "end_us": 14, "input_shapes": [[16, 8]], "source_location": "model.py:10"},
        ]
        result = performance_module.fusion_candidates("1", sequence, 2)
        self.assertEqual(result[0]["launches_removed"], 2)


class StoreTests(unittest.TestCase):
    def test_save_run(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.sqlite3"
            store = store_module.SQLiteStore(path)
            run = {"run_id": "run", "prompt_id": "prompt", "start_ns": 1, "end_ns": 1001, "metadata": {}, "errors": [], "nodes": [], "operators": [], "recommendations": []}
            store.save_run(run)
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM runs").fetchone()[0], 1)

    def test_operator_shape_migration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.sqlite3"
            with sqlite3.connect(path) as db:
                db.execute("CREATE TABLE operators (run_id TEXT, node_id TEXT, name TEXT, calls INTEGER, cpu_us REAL, cuda_us REAL)")
            store_module.SQLiteStore(path)
            with sqlite3.connect(path) as db:
                columns = {row[1] for row in db.execute("PRAGMA table_info(operators)")}
            self.assertIn("input_shapes", columns)


if __name__ == "__main__":
    unittest.main()
