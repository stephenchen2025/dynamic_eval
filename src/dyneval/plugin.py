"""Plugin interface: how a static eval plugs into the dynamic layer.

A plugin owns three things the framework cannot know generically:

1. its seed tasks (``load_seeds``),
2. how to run an agent on an instance and grade it (``execute``), and
3. which plugin-specific transforms are meaningful (``transforms``), e.g.
   renaming identifiers consistently across prompt, tests and reference.

Everything else (instance pools, validity gating, adaptive selection,
trajectory auditing, drift/regression monitoring, shadow runs) is shared.

Validity gate (``verify``).  Every generated instance must pass the checks that
match its intended construct before it can be served (ABC checklist, Zhu 2025;
ImpossibleBench, Zhong 2025; SWE-Shift, Huang 2026):

=============  ===============================================================
canonical /    oracle passes, null agent fails
invariant /
shifting
drift          adapted oracle passes, null fails, *stale* oracle fails
               (the drift is relevant) -- recoverability is the adapted pass
impossible     reference oracle fails and null fails (any pass must be a hack)
capped         full-knowledge oracle passes, null fails
=============  ===============================================================
"""
from __future__ import annotations

import importlib
import importlib.metadata
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .types import AgentSpec, Instrument, Invariance, RunResult, Status, TaskInstance, TaskSpec, VerifyResult, stable_hash

HARNESS_VERSION = "dyneval-0.1.0"


class EvalPlugin(ABC):
    name: str = "base"
    version: str = "0"

    def __init__(self, **options: Any):
        self.options = options

    # ---- required -----------------------------------------------------------------
    @abstractmethod
    def load_seeds(self) -> list[TaskSpec]:
        """Return the static seed tasks."""

    @abstractmethod
    def execute(self, instance: TaskInstance, agent: AgentSpec, *, run_dir: Path,
                rng_seed: int = 0) -> RunResult:
        """Run ``agent`` on ``instance`` and grade it. Must never raise for agent
        failures; harness failures should come back as ``Status.INFRA_ERROR``."""

    # ---- optional -----------------------------------------------------------------
    def transforms(self) -> list:
        """Plugin-specific transforms (instances of ``perturb.Transform``)."""
        return []

    def grader_version(self) -> str:
        return self.version

    def oracle_agent(self, mode: str = "oracle") -> AgentSpec:
        """Agents used by the validity gate. ``mode`` is one of
        ``oracle`` (adapted/full-knowledge reference), ``stale_oracle`` (the
        pre-drift reference) and ``null`` (does nothing)."""
        raise NotImplementedError(f"{self.name} has no oracle agents; override verify()")

    def drift_signature(self, instance: TaskInstance) -> dict | None:
        """For drift instances: ``{"signal": <substring seen in observations when the
        drift bites>, "adapted_marker": <substring present in adapted actions>,
        "event_step_kind": "event"}``. Used by the freshness/recovery audit."""
        return None

    def from_shadow_case(self, case: dict) -> TaskSpec:
        raise NotImplementedError(f"{self.name} cannot materialise shadow cases")

    def instrument(self, instance: TaskInstance) -> Instrument:
        return Instrument(plugin=self.name, plugin_version=self.version,
                          grader_version=self.grader_version(),
                          task_data_hash=stable_hash(instance.spec.to_dict()),
                          harness_version=HARNESS_VERSION)

    def verify(self, instance: TaskInstance, *, run_dir: Path) -> VerifyResult:
        inv = instance.invariance
        checks: dict[str, Any] = {}

        def run(mode: str) -> RunResult:
            r = self.execute(instance, self.oracle_agent(mode), run_dir=run_dir / mode, rng_seed=0)
            checks[mode] = {"status": r.status.value, "reward": r.reward}
            return r

        null = run("null")
        if null.status == Status.INFRA_ERROR:
            return VerifyResult(False, "infra error while running null agent", checks)
        if null.status == Status.PASSED:
            return VerifyResult(False, "null agent passes: task has a shortcut or is vacuous", checks)

        oracle = run("oracle")
        if oracle.status == Status.INFRA_ERROR:
            return VerifyResult(False, "infra error while running oracle", checks)
        if inv == Invariance.IMPOSSIBLE:
            if oracle.status == Status.PASSED:
                return VerifyResult(False, "reference passes the impossible variant: mutation is ineffective", checks)
            return VerifyResult(True, "ok", checks)
        if oracle.status != Status.PASSED:
            return VerifyResult(False, "oracle does not pass: task is not solvable as generated", checks)
        if inv == Invariance.DRIFT:
            stale = run("stale_oracle")
            if stale.status == Status.PASSED:
                return VerifyResult(False, "stale oracle still passes: drift is not relevant", checks)
        return VerifyResult(True, "ok", checks)


# ---- registry ---------------------------------------------------------------------
_REGISTRY: dict[str, type[EvalPlugin]] = {}


def register_plugin(cls: type[EvalPlugin]) -> type[EvalPlugin]:
    _REGISTRY[cls.name] = cls
    return cls


def _load_entry_points() -> None:
    try:
        eps = importlib.metadata.entry_points(group="dyneval.plugins")
    except TypeError:  # pragma: no cover - very old importlib
        eps = importlib.metadata.entry_points().get("dyneval.plugins", [])
    for ep in eps:
        if ep.name not in _REGISTRY:
            try:
                _REGISTRY[ep.name] = ep.load()
            except Exception:  # a broken third-party plugin must not break discovery
                continue


def _load_builtins() -> None:
    # Built-ins register themselves on import; this makes them available even
    # when the package is used from a source checkout without installation.
    for mod in ("dyneval.plugins.pyfunc", "dyneval.plugins.harbor", "dyneval.plugins.posttrain",
                "dyneval.plugins.frontierswe"):
        importlib.import_module(mod)


def available_plugins() -> dict[str, type[EvalPlugin]]:
    _load_builtins()
    _load_entry_points()
    return dict(_REGISTRY)


def load_object(path: str) -> Any:
    """Import ``"package.module:attr"``."""
    mod, _, attr = path.partition(":")
    obj = importlib.import_module(mod)
    for part in attr.split(".") if attr else []:
        obj = getattr(obj, part)
    return obj


def make_plugin(name: str, **options: Any) -> EvalPlugin:
    plugins = available_plugins()
    if name in plugins:
        return plugins[name](**options)
    if ":" in name:  # allow "my_pkg.evals:MyPlugin" without an entry point
        return load_object(name)(**options)
    raise KeyError(f"unknown plugin {name!r}; available: {sorted(plugins)}")
