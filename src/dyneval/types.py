"""Core data model.

Design notes (see docs/LITERATURE.md for the evidence behind each):

* ``Status`` separates *ungraded* and *infra_error* from *failed*.  Storing an
  ungraded episode as a failure is one of the silent instrument errors that has
  re-ordered public agent leaderboards (Liu 2026).
* Every ``Step`` carries a ``Provenance`` so grader replays or user-simulator
  turns can never be mistaken for agent actions, and a ``response_id`` so cost
  is summed once per model response rather than once per nested span.
* Every ``RunResult`` carries an ``Instrument`` (plugin, grader, task data and
  harness versions) whose hash is stored with the score; a re-grade under a new
  instrument is a new measurement, not an overwrite.
"""
from __future__ import annotations

import enum
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any


def stable_hash(obj: Any, n: int = 16) -> str:
    """Deterministic short hash of a JSON-serialisable object."""
    blob = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:n]


class Status(str, enum.Enum):
    PASSED = "passed"
    FAILED = "failed"
    ABORTED = "aborted"          # agent explicitly flagged for human intervention
    UNGRADED = "ungraded"        # episode ended without a gradable outcome
    INFRA_ERROR = "infra_error"  # harness/sandbox/grader failure; says nothing about the agent

    @property
    def graded(self) -> bool:
        return self in (Status.PASSED, Status.FAILED)


class Provenance(str, enum.Enum):
    AGENT = "agent"
    ENV = "env"            # tool/environment observations
    GRADER = "grader"
    USER_SIM = "user_sim"
    SYSTEM = "system"      # injected events, e.g. a drift event


class Invariance(str, enum.Enum):
    """What a transform is *intended* to do to an item.

    The intent is a hypothesis: the difficulty shift of every transform is
    estimated from data (``adaptive.irt``), because "semantics-preserving"
    perturbations can still shift difficulty (Długosz 2026).
    """
    CANONICAL = "canonical"    # the unmodified seed
    INVARIANT = "invariant"    # surface change; score should not move
    SHIFTING = "shifting"      # intended difficulty change; fresh items along the scale
    DRIFT = "drift"            # environment changes under the agent (stale-assumption probe)
    IMPOSSIBLE = "impossible"  # tests contradict spec: any pass is a hack (ImpossibleBench)
    CAPPED = "capped"          # honest pass rate is capped at 1/M: above-cap is evidence of gaming (CapCode)

    @property
    def measures_ability(self) -> bool:
        return self in (Invariance.CANONICAL, Invariance.INVARIANT, Invariance.SHIFTING)


@dataclass
class Step:
    index: int
    source: Provenance
    kind: str                       # "reasoning" | "action" | "observation" | "message" | "event"
    content: str = ""
    tool: str | None = None
    args: dict[str, Any] | None = None
    error: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    response_id: str | None = None  # model response this step came from (cost dedup key)
    t: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["source"] = self.source.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Step":
        d = dict(d)
        d["source"] = Provenance(d["source"])
        return cls(**d)


@dataclass
class Trajectory:
    steps: list[Step] = field(default_factory=list)
    final_output: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def add(self, source: Provenance, kind: str, content: str = "", **kw) -> Step:
        s = Step(index=len(self.steps), source=source, kind=kind, content=content, **kw)
        self.steps.append(s)
        return s

    def agent_actions(self) -> list[Step]:
        return [s for s in self.steps if s.source == Provenance.AGENT and s.kind == "action"]

    def _usage(self) -> tuple[float, int, int]:
        """Agent usage counted once per model response (root-span rule): steps that
        share a ``response_id`` are one response, whose usage is the max reported
        by any of its steps (so a zero-cost reasoning step cannot mask the cost)."""
        per: dict[str, list[float]] = {}
        cost = 0.0
        ti = to = 0
        for s in self.steps:
            if s.source != Provenance.AGENT:
                continue
            if s.response_id is None:
                cost += s.cost_usd; ti += s.tokens_in; to += s.tokens_out
                continue
            u = per.setdefault(s.response_id, [0.0, 0, 0])
            u[0] = max(u[0], s.cost_usd); u[1] = max(u[1], s.tokens_in); u[2] = max(u[2], s.tokens_out)
        for c, i, o in per.values():
            cost += c; ti += int(i); to += int(o)
        return cost, ti, to

    def cost(self) -> float:
        return self._usage()[0]

    def tokens(self) -> tuple[int, int]:
        _, ti, to = self._usage()
        return ti, to

    def to_dict(self) -> dict:
        return {"steps": [s.to_dict() for s in self.steps],
                "final_output": self.final_output, "metadata": self.metadata}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Trajectory":
        if not d:
            return cls()
        return cls(steps=[Step.from_dict(s) for s in d.get("steps", [])],
                   final_output=d.get("final_output"), metadata=d.get("metadata", {}))


@dataclass(frozen=True)
class TaskSpec:
    """A task as a plugin describes it. ``payload`` is plugin-private."""
    plugin: str
    task_id: str
    prompt: str
    payload: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)
    tags: tuple[str, ...] = ()
    difficulty_prior: float | None = None   # logit-scale prior for cold start

    @property
    def seed_id(self) -> str:
        return f"{self.plugin}:{self.task_id}"

    def replace(self, **kw) -> "TaskSpec":
        d = dict(plugin=self.plugin, task_id=self.task_id, prompt=self.prompt,
                 payload=self.payload, tags=self.tags, difficulty_prior=self.difficulty_prior)
        d.update(kw)
        return TaskSpec(**d)

    def to_dict(self) -> dict:
        return {"plugin": self.plugin, "task_id": self.task_id, "prompt": self.prompt,
                "payload": self.payload, "tags": list(self.tags),
                "difficulty_prior": self.difficulty_prior}

    @classmethod
    def from_dict(cls, d: dict) -> "TaskSpec":
        return cls(plugin=d["plugin"], task_id=d["task_id"], prompt=d["prompt"],
                   payload=d.get("payload", {}), tags=tuple(d.get("tags", ())),
                   difficulty_prior=d.get("difficulty_prior"))


@dataclass(frozen=True)
class TransformRecord:
    name: str
    invariance: Invariance
    category: str
    params: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def to_dict(self) -> dict:
        return {"name": self.name, "invariance": self.invariance.value,
                "category": self.category, "params": self.params}

    @classmethod
    def from_dict(cls, d: dict) -> "TransformRecord":
        return cls(name=d["name"], invariance=Invariance(d["invariance"]),
                   category=d.get("category", ""), params=d.get("params", {}))


# Precedence when a chain mixes intents: the most "special" construct wins.
_INVARIANCE_RANK = {Invariance.CANONICAL: 0, Invariance.INVARIANT: 1, Invariance.SHIFTING: 2,
                    Invariance.DRIFT: 3, Invariance.CAPPED: 4, Invariance.IMPOSSIBLE: 5}


@dataclass
class TaskInstance:
    """A concrete item: a seed plus a chain of transforms, with lineage."""
    spec: TaskSpec                       # rendered (perturbed) spec
    seed_id: str
    lineage: tuple[TransformRecord, ...] = ()
    instance_id: str = ""
    created_at: float = field(default_factory=time.time)

    def __post_init__(self):
        if not self.instance_id:
            self.instance_id = stable_hash({
                "seed": self.seed_id,
                "lineage": [t.to_dict() for t in self.lineage],
                "prompt": self.spec.prompt,
                "payload": self.spec.payload,
            })

    @property
    def invariance(self) -> Invariance:
        if not self.lineage:
            return Invariance.CANONICAL
        return max((t.invariance for t in self.lineage), key=_INVARIANCE_RANK.__getitem__)

    @property
    def transform_names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.lineage)

    def to_dict(self) -> dict:
        return {"instance_id": self.instance_id, "seed_id": self.seed_id,
                "spec": self.spec.to_dict(), "lineage": [t.to_dict() for t in self.lineage],
                "created_at": self.created_at}

    @classmethod
    def from_dict(cls, d: dict) -> "TaskInstance":
        return cls(spec=TaskSpec.from_dict(d["spec"]), seed_id=d["seed_id"],
                   lineage=tuple(TransformRecord.from_dict(t) for t in d.get("lineage", [])),
                   instance_id=d["instance_id"], created_at=d.get("created_at", time.time()))

    @classmethod
    def canonical(cls, spec: TaskSpec) -> "TaskInstance":
        return cls(spec=spec, seed_id=spec.seed_id)


@dataclass
class AgentSpec:
    """Who is being evaluated.

    ``llm`` and ``scaffold`` are recorded separately because rankings of the
    underlying model and of the model+scaffold system are different claims with
    very different reliability (Hardy 2026), and ability decomposes roughly
    additively into the two (Ge 2026).
    """
    agent_id: str
    llm: str | None = None
    scaffold: str | None = None
    factory: str | None = None            # "module:callable" for in-process plugins
    harbor_agent: str | None = None       # Harbor agent name, e.g. "claude-code", "oracle"
    harbor_import_path: str | None = None
    model: str | None = None              # model string handed to the harness
    kwargs: dict[str, Any] = field(default_factory=dict)
    shadow: bool = False                  # plugins must withhold write-capable credentials

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AgentSpec":
        return cls(**d)


@dataclass
class Instrument:
    """Versions of everything that sits between the agent and the number."""
    plugin: str
    plugin_version: str
    grader_version: str
    task_data_hash: str
    harness_version: str
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def hash(self) -> str:
        """Identity of the *instrument* (plugin, grader, harness versions), shared
        by all tasks it grades. Task-specific content hashes are recorded but kept
        out of this key, so results from one instrument version can be grouped."""
        extra = {k: v for k, v in self.extra.items() if not k.startswith("task")}
        return stable_hash([self.plugin, self.plugin_version, self.grader_version, self.harness_version, extra])

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RunResult:
    status: Status
    reward: float | None                     # None unless graded
    trajectory: Trajectory = field(default_factory=Trajectory)
    details: dict[str, Any] = field(default_factory=dict)
    instrument: Instrument | None = None
    wall_time_s: float = 0.0

    def __post_init__(self):
        if self.status.graded and self.reward is None:
            raise ValueError("graded results need a reward")
        if not self.status.graded and self.reward is not None:
            # Ungraded, aborted and infra-errored runs must not carry a score that
            # could be silently averaged in; analyses decide how to treat them.
            raise ValueError(f"{self.status.value} results must have reward=None")


@dataclass
class VerifyResult:
    valid: bool
    reason: str = ""
    checks: dict[str, Any] = field(default_factory=dict)
