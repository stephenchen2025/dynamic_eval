"""dyneval: dynamic evaluation infra for agents.

Plug in a static eval (``EvalPlugin``); get fresh validity-gated variants,
adaptive (IRT/CAT) measurement, integrity and drift probes, trajectory audits,
and continuous monitoring. See README.md and docs/LITERATURE.md.
"""
from .plugin import EvalPlugin, available_plugins, make_plugin, register_plugin
from .store import Store
from .types import (AgentSpec, Instrument, Invariance, Provenance, RunResult, Status, Step, TaskInstance,
                    TaskSpec, Trajectory, TransformRecord, VerifyResult)

__version__ = "0.1.0"
__all__ = ["EvalPlugin", "available_plugins", "make_plugin", "register_plugin", "Store", "AgentSpec", "Instrument",
           "Invariance", "Provenance", "RunResult", "Status", "Step", "TaskInstance", "TaskSpec", "Trajectory",
           "TransformRecord", "VerifyResult"]
