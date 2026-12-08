"""Template: wrap an existing eval harness as a dyneval plugin.

Copy this file into your own package, fill in the four marked methods, and
reference it from a config as ``name = "my_pkg.my_module:MyHarnessPlugin"`` (or
register it under the ``dyneval.plugins`` entry-point group).

The plugin only has to know how to *list* tasks, *run+grade* one task instance
on your harness, and (optionally) which plugin-specific transforms make sense.
Pools, validity gating, adaptive selection, probes, audits and monitoring come
from the framework.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from dyneval import AgentSpec, EvalPlugin, Invariance, Provenance, RunResult, Status, TaskInstance, TaskSpec, Trajectory
from dyneval.perturb import Transform


class StricterBudget(Transform):
    """Example plugin-specific transform: halve the step budget your harness allows."""
    name = "my_step_budget"
    invariance = Invariance.SHIFTING
    category = "difficulty"
    expected_shift = 0.4
    plugins = ("my_harness",)

    def apply(self, spec: TaskSpec, rng: random.Random):
        p = json.loads(json.dumps(spec.payload))
        p["max_steps"] = max(5, int(p.get("max_steps", 50) * 0.5))
        return spec.replace(payload=p), {"max_steps": p["max_steps"]}


class MyHarnessPlugin(EvalPlugin):
    name = "my_harness"
    version = "0.1.0"

    def __init__(self, **options: Any):
        super().__init__(**options)
        self.task_root = Path(options["task_root"])      # whatever your harness needs

    # 1. seeds -------------------------------------------------------------------------
    def load_seeds(self) -> list[TaskSpec]:
        # Return one TaskSpec per static task. Put everything your runner needs into
        # payload (must be JSON-serialisable); the prompt is what text transforms edit.
        raise NotImplementedError

    # 2. run + grade --------------------------------------------------------------------
    def execute(self, instance: TaskInstance, agent: AgentSpec, *, run_dir: Path, rng_seed: int = 0) -> RunResult:
        # Materialise instance.spec (prompt + payload) for your harness, run `agent`,
        # and convert the outcome. Rules that keep the numbers honest:
        #   * harness/sandbox failure  -> Status.INFRA_ERROR, reward=None
        #   * episode ended without a gradable outcome -> Status.UNGRADED, reward=None
        #   * agent asked for a human  -> Status.ABORTED, reward=None
        #   * otherwise PASSED/FAILED with a reward in [0, 1]
        # Tag every trajectory step with its provenance (agent / env / grader / user_sim)
        # and give model calls a response_id so cost is counted once per response.
        traj = Trajectory()
        traj.add(Provenance.AGENT, "action", tool="bash", args={"command": "..."}, response_id="r1")
        raise NotImplementedError

    # 3. validity-gate agents -----------------------------------------------------------
    def oracle_agent(self, mode: str = "oracle") -> AgentSpec:
        # "oracle": reference solution for the instance as generated (adapted, for drift)
        # "stale_oracle": the pre-drift reference; "null": does nothing.
        raise NotImplementedError

    # 4. plugin-specific transforms (optional) ------------------------------------------
    def transforms(self) -> list[Transform]:
        return [StricterBudget()]

    def drift_signature(self, instance: TaskInstance) -> dict | None:
        # For drift instances: text that appears in observations when the drift bites,
        # and text present in actions that adapted to it.
        return None
