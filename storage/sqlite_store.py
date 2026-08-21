import json
import sqlite3
import threading


class SQLiteStore:
    def __init__(self, path):
        self.path = str(path)
        self.lock = threading.Lock()
        self._init()

    def _connect(self):
        connection = sqlite3.connect(self.path)
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def _init(self):
        import pathlib
        pathlib.Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY, prompt_id TEXT, started_ns INTEGER,
                    ended_ns INTEGER, duration_ms REAL, metadata TEXT, errors TEXT
                );
                CREATE TABLE IF NOT EXISTS nodes (
                    run_id TEXT, node_id TEXT, node_type TEXT, graph_path TEXT,
                    started_ns INTEGER, ended_ns INTEGER, duration_ms REAL,
                    cache_hit INTEGER, memory TEXT, input_summary TEXT,
                    output_summary TEXT, error TEXT
                );
                CREATE TABLE IF NOT EXISTS operators (
                    run_id TEXT, node_id TEXT, name TEXT, calls INTEGER,
                    cpu_us REAL, cuda_us REAL, input_shapes TEXT
                );
                CREATE TABLE IF NOT EXISTS recommendations (
                    run_id TEXT, node_id TEXT, rule_id TEXT, severity TEXT,
                    confidence TEXT, evidence TEXT, message TEXT
                );
                CREATE TABLE IF NOT EXISTS performance_evidence (
                    run_id TEXT, node_id TEXT, operator TEXT, source TEXT,
                    bound TEXT, confidence TEXT, flops REAL, estimated_bytes INTEGER,
                    arithmetic_intensity REAL, achieved_tflops REAL,
                    ridge_point REAL, roofline_tflops REAL, roofline_percent REAL
                );
                CREATE TABLE IF NOT EXISTS fusion_candidates (
                    run_id TEXT, node_id TEXT, operators TEXT, source_location TEXT,
                    estimated_intermediate_bytes INTEGER, launches_removed INTEGER,
                    confidence TEXT, source TEXT
                );
                CREATE INDEX IF NOT EXISTS nodes_run_idx ON nodes(run_id);
                CREATE INDEX IF NOT EXISTS operators_run_idx ON operators(run_id);
            """)
            operator_columns = {row[1] for row in db.execute("PRAGMA table_info(operators)")}
            if "input_shapes" not in operator_columns:
                db.execute("ALTER TABLE operators ADD COLUMN input_shapes TEXT")

    def save_run(self, run):
        ended_ns = run.get("end_ns") or run["start_ns"]
        duration_ms = (ended_ns - run["start_ns"]) / 1_000_000
        with self.lock, self._connect() as db:
            db.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?, ?)", (
                run["run_id"], run["prompt_id"], run["start_ns"], ended_ns,
                duration_ms, json.dumps(run.get("metadata", {})), json.dumps(run.get("errors", []))))
            for node in run.get("nodes", []):
                db.execute("INSERT INTO nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                    run["run_id"], node["node_id"], node["node_type"], node.get("graph_path", ""),
                    node["start_ns"], node["end_ns"], (node["end_ns"] - node["start_ns"]) / 1_000_000,
                    int(node.get("cache_hit", False)), json.dumps(node.get("memory", {})),
                    json.dumps(node.get("inputs", {})), json.dumps(node.get("outputs", {})), node.get("error")))
            for node_id, operator in run.get("operators", []):
                db.execute("INSERT INTO operators (run_id, node_id, name, calls, cpu_us, cuda_us, input_shapes) VALUES (?, ?, ?, ?, ?, ?, ?)", (
                    run["run_id"], node_id, operator["name"], operator["calls"], operator["cpu_us"], operator["cuda_us"], json.dumps(operator.get("input_shapes", []))))
            for item in run.get("recommendations", []):
                db.execute("INSERT INTO recommendations VALUES (?, ?, ?, ?, ?, ?, ?)", (
                    run["run_id"], item.get("node_id"), item["rule_id"], item["severity"],
                    item["confidence"], item["evidence"], item["message"]))
            for item in run.get("performance_evidence", []):
                db.execute("INSERT INTO performance_evidence VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                    run["run_id"], item["node_id"], item["operator"], item["source"], item["bound"], item["confidence"],
                    item["flops"], item["estimated_bytes"], item["arithmetic_intensity"], item["achieved_tflops"],
                    item["ridge_point"], item["roofline_tflops"], item["roofline_percent"]))
            for item in run.get("fusion_candidates", []):
                db.execute("INSERT INTO fusion_candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                    run["run_id"], item["node_id"], json.dumps(item["operators"]), item["source_location"],
                    item["estimated_intermediate_bytes"], item["launches_removed"], item["confidence"], item["source"]))

    def latest(self):
        with self._connect() as db:
            row = db.execute("SELECT run_id, prompt_id, duration_ms, metadata FROM runs ORDER BY ended_ns DESC LIMIT 1").fetchone()
        return row
