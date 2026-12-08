"""Task generators for Harbor-format evals: new task content, not just reworded prompts.

A prompt transform can only change what the agent reads. Benchmarks such as
FrontierSWE v2 bake their hidden test data into the task image at build time
(``environment/tests`` is copied to ``/root/tests``), so a fresh instance needs
new build inputs: a different held-out split, new hidden workloads, a new
verifier seed. A :class:`HarborGenerator` describes one such change for one or
more tasks.

The design keeps the stored payload small and the result reproducible:

* ``sample(task_dir, rng)`` draws a small JSON-able parameter dict. Only these
  parameters are stored in the instance payload (and so in its id).
* ``render(task_dir, params)`` turns the parameters into concrete edits
  (:class:`GeneratedEdits`): replaced files, agent/verifier env vars, and
  whether the task image has to be rebuilt. It must be deterministic, because
  the plugin re-renders at materialisation time.
* ``check(task_dir, params)`` runs on the *materialised* task directory and
  returns a list of problems. It is the static half of the validity gate: it
  costs no containers, and an instance with problems is never served.

Generators are plugin-agnostic: any Harbor-format eval can register them
through :meth:`HarborPlugin.generators` or the ``generators`` plugin option
(``"pkg.module:Class"``).
"""
from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..perturb.base import NotApplicable, Transform
from ..types import Invariance, TaskSpec


@dataclass
class GeneratedEdits:
    files: dict[str, str] = field(default_factory=dict)        # task-relative path -> new text
    agent_env: dict[str, str] = field(default_factory=dict)    # merged into [environment.env]
    verifier_env: dict[str, str] = field(default_factory=dict)  # merged into [verifier.env]
    rebuild: bool = False   # True when edited files are baked into the image at build time


class HarborGenerator(ABC):
    """One way of producing new task content for specific Harbor tasks."""
    name: str = "generator"
    tasks: tuple[str, ...] = ()           # task directory names this applies to
    invariance: Invariance = Invariance.INVARIANT
    category: str = "fresh"
    expected_shift: float = 0.0
    # "new-content": items that did not exist anywhere before (defeats contamination);
    # "split-only": a re-partition of public data (defeats split-specific overfitting only).
    freshness: str = "new-content"

    def __init__(self, **options: Any):
        self.options = options

    def applies_to(self, task_id: str, task_dir: Path) -> bool:
        return task_id in self.tasks and task_dir.is_dir()

    @abstractmethod
    def sample(self, task_dir: Path, rng: random.Random) -> dict[str, Any]:
        """Draw generator parameters. Raise ``NotApplicable`` if no valid draw exists."""

    @abstractmethod
    def render(self, task_dir: Path, params: dict[str, Any]) -> GeneratedEdits:
        """Deterministically turn ``params`` into edits against the *original* task files."""

    def check(self, task_dir: Path, params: dict[str, Any]) -> list[str]:
        """Static validity checks on the materialised task directory. Empty list = ok."""
        return []


class HarborGeneratorTransform(Transform):
    """Adapter that lets the pool builder use a generator like any other transform."""

    def __init__(self, gen: HarborGenerator, plugin_names: tuple[str, ...]):
        self.gen = gen
        self.name = gen.name
        self.invariance = gen.invariance
        self.category = gen.category
        self.expected_shift = gen.expected_shift
        self.plugins = plugin_names

    def applies_to(self, spec: TaskSpec) -> bool:
        path = spec.payload.get("path")
        return super().applies_to(spec) and bool(path) and self.gen.applies_to(spec.task_id, Path(path))

    def apply(self, spec: TaskSpec, rng: random.Random):
        params = self.gen.sample(Path(spec.payload["path"]), rng)
        json.dumps(params)  # parameters must be JSON-able: they are the stored recipe
        p = json.loads(json.dumps(spec.payload))
        p["generated"] = p.get("generated", []) + [{"generator": self.gen.name, "params": params}]
        return spec.replace(payload=p), {"freshness": self.gen.freshness, **_summary(params)}


def _summary(params: dict[str, Any]) -> dict[str, Any]:
    """Keep lineage records short: scalars only."""
    return {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool)) or v is None}


__all__ = ["GeneratedEdits", "HarborGenerator", "HarborGeneratorTransform", "NotApplicable"]
