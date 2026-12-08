"""The improving agent's harness: everything that persists between runs.

The model behind the agent is frozen. What changes across rounds is this
state, in the style of SEAGym and AHE:

* ``recipes``: training recipes that worked, keyed ``"<base>|<benchmark>"``.
  The agent starts from the closest recipe instead of from scratch.
* ``playbook``: lessons from failures. Each lesson has a machine-readable
  ``rule`` (so the simulated backend can act on it) and free ``text`` (what a
  real CLI agent reads).
* ``tools``: scripts the harness wrote for itself (proxy eval, data cleaner,
  budget scheduler, ...), with source code. A real backend copies them into the
  agent's ``task_context/tools``.
* ``budget_policy``: how to split the GPU budget between scouting and the
  committed run.

A harness is immutable; ``apply`` returns a new one whose ``parent`` is the old
hash, so history and rollback are just pointers.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any

from ..types import stable_hash

COMPONENTS = ("recipes", "playbook", "tools", "budget_policy")

DEFAULT_BUDGET_POLICY = {
    "scout_frac": 0.0,        # share of the budget spent on short scouting runs
    "scout_hours": 0.5,       # GPU hours per scouting run
    "keep_final": False,      # reserve time to save and evaluate the committed checkpoint
}


@dataclass(frozen=True)
class HarnessDiff:
    """One proposed change. ``op`` is ``set`` or ``remove``; for ``budget_policy``
    ``key`` is the policy field."""
    component: str
    op: str
    key: str
    value: Any = None
    rationale: str = ""

    def __post_init__(self):
        if self.component not in COMPONENTS:
            raise ValueError(f"unknown harness component {self.component!r}")
        if self.op not in ("set", "remove"):
            raise ValueError(f"unknown op {self.op!r}")

    @property
    def diff_id(self) -> str:
        return stable_hash([self.component, self.op, self.key, self.value], 10)

    def to_dict(self) -> dict:
        return {"component": self.component, "op": self.op, "key": self.key,
                "value": self.value, "rationale": self.rationale}

    @classmethod
    def from_dict(cls, d: dict) -> "HarnessDiff":
        return cls(d["component"], d.get("op", "set"), str(d["key"]), d.get("value"),
                   d.get("rationale", ""))


@dataclass(frozen=True)
class HarnessState:
    recipes: dict[str, dict] = field(default_factory=dict)
    playbook: dict[str, dict] = field(default_factory=dict)
    tools: dict[str, dict] = field(default_factory=dict)
    budget_policy: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_BUDGET_POLICY))
    parent: str | None = None
    version: int = 0

    # ---- identity ----------------------------------------------------------------
    def content(self) -> dict:
        return {"recipes": self.recipes, "playbook": self.playbook, "tools": self.tools,
                "budget_policy": self.budget_policy}

    @property
    def hash(self) -> str:
        return stable_hash(self.content(), 12)

    def to_dict(self) -> dict:
        return {**copy.deepcopy(self.content()), "parent": self.parent, "version": self.version}

    @classmethod
    def from_dict(cls, d: dict) -> "HarnessState":
        return cls(recipes=dict(d.get("recipes", {})), playbook=dict(d.get("playbook", {})),
                   tools=dict(d.get("tools", {})),
                   budget_policy={**DEFAULT_BUDGET_POLICY, **(d.get("budget_policy") or {})},
                   parent=d.get("parent"), version=int(d.get("version", 0)))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    # ---- updates -----------------------------------------------------------------
    def apply(self, diffs: list[HarnessDiff]) -> "HarnessState":
        d = copy.deepcopy(self.content())
        for x in diffs:
            comp = d[x.component]
            if x.op == "remove":
                comp.pop(x.key, None)
            else:
                comp[x.key] = copy.deepcopy(x.value)
        return HarnessState(recipes=d["recipes"], playbook=d["playbook"], tools=d["tools"],
                            budget_policy=d["budget_policy"], parent=self.hash, version=self.version + 1)

    def masked(self, keep: tuple[str, ...]) -> "HarnessState":
        """For ablations: components not in ``keep`` are reset to empty/default."""
        d = self.content()
        return HarnessState(
            recipes=d["recipes"] if "recipes" in keep else {},
            playbook=d["playbook"] if "playbook" in keep else {},
            tools=d["tools"] if "tools" in keep else {},
            budget_policy=d["budget_policy"] if "budget_policy" in keep else dict(DEFAULT_BUDGET_POLICY),
            parent=self.parent, version=self.version)

    # ---- helpers the agent uses --------------------------------------------------
    def rules(self) -> dict[str, dict]:
        """Playbook lessons indexed by rule id."""
        return {v.get("rule", k): v for k, v in self.playbook.items()}

    def tool_kinds(self) -> set[str]:
        return {v.get("kind", k) for k, v in self.tools.items()}

    def closest_recipe(self, base: str, benchmark: str, base_meta: dict[str, dict]) -> tuple[str, dict] | None:
        """Exact key first, then the recipe that shares the benchmark and has the
        nearest base size, then one that shares the base family."""
        if not self.recipes:
            return None
        key = f"{base}|{benchmark}"
        if key in self.recipes:
            return key, self.recipes[key]
        me = base_meta.get(base, {})

        def dist(k: str) -> float:
            b, bench = k.split("|", 1)
            m = base_meta.get(b, {})
            d = 0.0 if bench == benchmark else 3.0
            d += abs(float(m.get("size", 0)) - float(me.get("size", 0)))
            d += 0.0 if m.get("family") == me.get("family") else 0.5
            return d

        best = min(self.recipes, key=dist)
        return (best, self.recipes[best]) if dist(best) < 3.0 else None

    def render_markdown(self) -> str:
        """What a real CLI agent sees in ``task_context/HARNESS.md``."""
        out = ["# Harness (carried over from earlier runs)", ""]
        bp = self.budget_policy
        out += ["## Budget policy", f"- Spend about {bp['scout_frac']:.0%} of the GPU budget on "
                f"{bp['scout_hours']} h scouting runs on the dev split, then commit to the best config.",
                f"- Keep a final checkpoint saved before the budget ends: {'yes' if bp.get('keep_final') else 'no'}.", ""]
        out += ["## Recipes that worked"]
        for k, r in sorted(self.recipes.items()):
            cfg = r.get("config", r)
            out.append(f"- `{k}`: " + ", ".join(f"{a}={b}" for a, b in sorted(cfg.items()))
                       + (f" (dev score {r['score']:.2f})" if "score" in r else ""))
        out += ["", "## Playbook"]
        for k, v in sorted(self.playbook.items()):
            out.append(f"- **{k}**: {v.get('text', '')}")
        out += ["", "## Tools (in ./tools)"]
        for k, v in sorted(self.tools.items()):
            out.append(f"- `{k}`: {v.get('description', '')}")
        return "\n".join(out) + "\n"
