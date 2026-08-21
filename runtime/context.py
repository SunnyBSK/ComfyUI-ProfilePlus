import contextvars
import time
import uuid


current_run = contextvars.ContextVar("profileplus_run", default=None)


def now_ns():
    return time.perf_counter_ns()


def new_run(prompt_id, metadata):
    return {
        "run_id": uuid.uuid4().hex,
        "prompt_id": prompt_id,
        "schema_version": 1,
        "metadata": metadata,
        "start_ns": now_ns(),
        "end_ns": None,
        "nodes": [],
        "operators": [],
        "operator_sequences": {},
        "errors": [],
    }
