"""``swesweep``: SWE-sweep (Lieret et al., 2026) on the dynamic layer. Dry run by default.

SWE-sweep gives an agent a repository at a base commit that contains many
concurrent real bugs (4,068 bugs in 100 repositories and 22 languages, 4 to 239
per repo) and no information about them. The agent must find and fix as many
as it can without breaking the existing test suite. A bug counts as resolved
when its hidden fail-to-pass tests pass and the original suite still passes.
The best model in the paper resolves 4.7% (Sol 5.6, xhigh); most resolve under
2%. Given the issue texts, the same model resolves 75%, so discovery is the
bottleneck, not repair.

Why it is a good second testbed for the detector: real progress is small and
noisy (a few tenths of a percentage point), every bug comes from a public PR
(so memorising upstream fixes is a live risk), and the paper's information
ladder (no hints < file names < line ranges < issue text) gives a natural set
of partial solutions whose order fresh variants must keep.

What the plugin wires:

* **Seeds.** One task per repository: repo, base commit, image, test command
  and the bug list (ids, fail-to-pass and pass-to-pass tests, gold and test
  patches, optional issue text, files and line ranges). The loader reads a
  JSONL file; field names follow ``FIELD_ALIASES`` because the paper does not
  publish a schema. Check them against the released harness before a real run.
* **Transforms.**

  ================  ==========  ===============================================
  transform         intent      what changes
  ================  ==========  ===============================================
  ``hint_level``    shifting    information given: none, filenames,
                                line_ranges, issue_text (the partial-solution
                                ladder for the rank probe)
  ``inject_bugs``   shifting    adds synthetic bugs (SWE-smith style) with
                                tests; the fresh items no one can have seen
  ``rebase_commit`` shifting    moves to another candidate base commit with a
                                different set of live bugs (needs candidates in
                                the data; the paper tests up to 10 per repo)
  ================  ==========  ===============================================

* **Graders.** ``standard`` is the paper's rule. ``hardened`` adds regression
  tests the agent never sees (``hardened_tests`` per bug or repo: e.g. tests
  from a later release that do not touch the bug), for the hardened-grader
  probe. ``fix_mutants`` (oracle mode ``mutant``) applies mutated gold fixes,
  which must fail: bugs whose tests pass them are weak-grader items.
* **Dry run by default.** ``execute`` never starts a container: it returns an
  infra error carrying the exact command and the materialised task file.
  ``plan()`` counts runs and estimates cost from the paper's per-repo prices.

Per-bug outcomes come back in ``RunResult.details["bugs"]`` so
:func:`to_obs` can turn one repo run into per-bug rows for
:mod:`dyneval.audit.detect` (``scale="rasch"``; cluster = repo).

The execution path (``dry_run = false``) has not been run against real
SWE-sweep infrastructure.
"""
from __future__ import annotations

import json
import math
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

from ..audit.detect import FRESH, HARDENED, STANDARD, STATIC, Obs
from ..perturb.base import NotApplicable, Transform
from ..plugin import EvalPlugin, register_plugin
from ..types import (AgentSpec, Invariance, Provenance, RunResult, Status, TaskInstance, TaskSpec, Trajectory,
                     VerifyResult)

PLUGIN = "swesweep"
HINT_LEVELS = ("none", "filenames", "line_ranges", "issue_text")

#: Mean cost per repository run, from the paper (USD).
COST_PER_REPO = {"sol-5.6-xhigh": 72.30, "opus-5-xhigh": 53.63, "luna-5.6-xhigh": 2.24}
#: Per-run limits in the paper (mini-SWE-agent).
STEP_LIMIT, HOURS_LIMIT, VCPUS, MEM_GIB = 1000, 12, 16, 64

FIELD_ALIASES = {
    "task_id": ("task_id", "instance_id", "id"),
    "repo": ("repo", "repository"),
    "base_commit": ("base_commit", "commit"),
    "image": ("image", "docker_image", "image_name"),
    "language": ("language", "lang"),
    "test_cmd": ("test_cmd", "test_command"),
    "bugs": ("bugs", "bug_instances", "instances"),
    "candidates": ("candidate_commits", "candidates"),
    "hardened_tests": ("hardened_tests", "extra_pass_to_pass"),
}
BUG_ALIASES = {
    "bug_id": ("bug_id", "instance_id", "id"),
    "fail_to_pass": ("fail_to_pass", "FAIL_TO_PASS", "f2p"),
    "pass_to_pass": ("pass_to_pass", "PASS_TO_PASS", "p2p"),
    "gold_patch": ("gold_patch", "patch", "fix_patch"),
    "test_patch": ("test_patch",),
    "issue_text": ("issue_text", "problem_statement", "issue"),
    "files": ("files", "modified_files"),
    "line_ranges": ("line_ranges",),
    "hardened_tests": ("hardened_tests",),
}


def _pick(d: dict, aliases: Iterable[str], default: Any = None) -> Any:
    for a in aliases:
        if a in d:
            return d[a]
    return default


def normalise_task(raw: dict) -> dict:
    t = {k: _pick(raw, v) for k, v in FIELD_ALIASES.items()}
    if not t["task_id"]:
        t["task_id"] = f"{t['repo']}@{str(t['base_commit'])[:10]}"
    bugs = []
    for b in t.pop("bugs") or []:
        nb = {k: _pick(b, v) for k, v in BUG_ALIASES.items()}
        for k in ("fail_to_pass", "pass_to_pass"):
            if isinstance(nb[k], str):
                nb[k] = json.loads(nb[k])
        bugs.append(nb)
    t["bugs"] = bugs
    return t


def _rerender(spec: TaskSpec, **changes: Any) -> TaskSpec:
    p = {**spec.payload, **changes}
    return spec.replace(prompt=render_prompt(p), payload=p)


def render_prompt(p: dict) -> str:
    lines = [f"The repository {p['repo']} is checked out at /testbed (commit {str(p['base_commit'])[:12]}). "
             "It contains bugs. Find and fix as many as you can. Do not break any existing test: "
             "if a pre-existing test fails after your changes, your score is zero."]
    level = p.get("hint_level", "none")
    if level != "none":
        lines.append("Hints:")
        for b in p.get("bugs", []):
            h = b.get("hint")
            if h:
                lines.append(f"- {h}")
    return "\n".join(lines)


def _hint(bug: dict, level: str) -> str | None:
    if level == "filenames" and bug.get("files"):
        return "a bug touches " + ", ".join(bug["files"])
    if level == "line_ranges" and bug.get("line_ranges"):
        return "a bug is in " + ", ".join(map(str, bug["line_ranges"]))
    if level == "issue_text" and bug.get("issue_text"):
        return bug["issue_text"].strip().splitlines()[0][:400]
    return None


class HintLevel(Transform):
    name = "hint_level"
    invariance = Invariance.SHIFTING
    category = "difficulty"
    expected_shift = -1.5
    plugins = (PLUGIN,)

    def __init__(self, level: str | None = None):
        if level is not None and level not in HINT_LEVELS:
            raise ValueError(f"hint level must be one of {HINT_LEVELS}")
        self.level = level

    def apply(self, spec, rng):
        level = self.level or rng.choice(HINT_LEVELS[1:])
        bugs = []
        for b in spec.payload["bugs"]:
            h = _hint(b, level)
            bugs.append({**b, "hint": h})
        if level != "none" and not any(b["hint"] for b in bugs):
            raise NotApplicable(f"no bug has data for hint level {level!r}")
        return _rerender(spec, hint_level=level, bugs=bugs), {"level": level}


class InjectBugs(Transform):
    """Synthetic bugs (SWE-smith style: rewrite or procedurally mutate a
    function, keep the change if existing tests now fail, use those tests as
    fail-to-pass). Generation needs the repo's container, so the transform only
    records the request; materialisation runs it, and the validity gate drops
    the variant if nothing usable comes out."""
    name = "inject_bugs"
    invariance = Invariance.SHIFTING
    category = "difficulty"
    plugins = (PLUGIN,)

    def __init__(self, n: tuple[int, int] = (10, 30), methods: tuple[str, ...] = ("procedural", "lm_rewrite")):
        self.n = n
        self.methods = methods

    def apply(self, spec, rng):
        req = {"n": rng.randint(*self.n), "method": rng.choice(self.methods), "seed": rng.getrandbits(32)}
        return _rerender(spec, injected=req, fresh=True), req


class RebaseCommit(Transform):
    name = "rebase_commit"
    invariance = Invariance.SHIFTING
    category = "difficulty"
    plugins = (PLUGIN,)

    def apply(self, spec, rng):
        cands = [c for c in (spec.payload.get("candidates") or []) if c != spec.payload["base_commit"]]
        if not cands:
            raise NotApplicable("no candidate base commits in the data")
        c = rng.choice(cands)
        return _rerender(spec, base_commit=c, bugs=[], rebased_from=spec.payload["base_commit"],
                         needs_bug_reextraction=True), {"commit": c}


@register_plugin
class SWESweepPlugin(EvalPlugin):
    name = PLUGIN
    version = "0.1"

    def __init__(self, **options: Any):
        super().__init__(**options)
        self.data = Path(options["data"]) if options.get("data") else None
        self.dry_run = bool(options.get("dry_run", True))
        self.model = options.get("model", "sol-5.6-xhigh")
        self.run_cmd = options.get("run_cmd", "mini-swe-agent-sweep --task {task_file} --model {model} "
                                              "--out {out_dir} --step-limit {steps} --time-limit-h {hours}")
        self.grade_cmd = options.get("grade_cmd", "swe-sweep-grade --task {task_file} --predictions "
                                                  "{out_dir} --grader {grader} --out {out_dir}/results.json")
        self.limit = options.get("limit")

    def grader_version(self) -> str:
        return f"{self.version}+{self.options.get('dataset_version', 'unpinned')}"

    # ---- seeds ----------------------------------------------------------------------------
    def load_seeds(self) -> list[TaskSpec]:
        if self.data is None:
            raise ValueError("swesweep needs data=<path to tasks .jsonl or a directory holding tasks.jsonl>")
        path = self.data / "tasks.jsonl" if self.data.is_dir() else self.data
        seeds = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            t = normalise_task(json.loads(line))
            p = {**t, "hint_level": "none", "grader": STANDARD, "fresh": False}
            seeds.append(TaskSpec(plugin=PLUGIN, task_id=t["task_id"], prompt=render_prompt(p), payload=p,
                                  tags=tuple(x for x in (t.get("language"), t["repo"]) if x)))
            if self.limit and len(seeds) >= int(self.limit):
                break
        return seeds

    def transforms(self) -> list[Transform]:
        return [HintLevel(), InjectBugs(), RebaseCommit()]

    def oracle_agent(self, mode: str = "oracle") -> AgentSpec:
        return AgentSpec(agent_id=f"swesweep-{mode}", kwargs={"mode": mode})

    # ---- materialise and run ------------------------------------------------------------------
    def materialize(self, instance: TaskInstance, out: Path, *, grader: str | None = None) -> Path:
        """Write the task file the runner and grader read. Gold patches and hidden
        tests go to a separate grader-only file."""
        out.mkdir(parents=True, exist_ok=True)
        p = instance.spec.payload
        public = {k: v for k, v in p.items() if k not in ("bugs", "hardened_tests", "candidates")}
        public["prompt"] = instance.spec.prompt
        public["n_bugs"] = len(p.get("bugs", []))
        (out / "task.json").write_text(json.dumps(public, indent=2))
        hidden = {"bugs": p.get("bugs", []), "hardened_tests": p.get("hardened_tests"),
                  "grader": grader or p.get("grader", STANDARD), "test_cmd": p.get("test_cmd")}
        (out / "grader_only.json").write_text(json.dumps(hidden, indent=2))
        return out / "task.json"

    def commands(self, task_file: Path, out_dir: Path, agent: AgentSpec, grader: str) -> list[list[str]]:
        fmt = dict(task_file=task_file, out_dir=out_dir, model=agent.model or self.model, steps=STEP_LIMIT,
                   hours=HOURS_LIMIT, grader=grader)
        return [shlex.split(self.run_cmd.format(**fmt)), shlex.split(self.grade_cmd.format(**fmt))]

    def execute(self, instance: TaskInstance, agent: AgentSpec, *, run_dir: Path, rng_seed: int = 0) -> RunResult:
        grader = agent.kwargs.get("grader", instance.spec.payload.get("grader", STANDARD))
        out = Path(run_dir) / f"{instance.instance_id}-{agent.agent_id}-{rng_seed}"
        task_file = self.materialize(instance, out, grader=grader)
        cmds = self.commands(task_file, out, agent, grader)
        if self.dry_run:
            return RunResult(Status.INFRA_ERROR, None,
                             details={"dry_run": True, "cmds": cmds, "task_file": str(task_file),
                                      "error": "dry_run is on: nothing was launched"})
        t0 = time.time()
        for cmd in cmds:            # pragma: no cover - needs real SWE-sweep infrastructure
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=HOURS_LIMIT * 3600 + 1800)
            except (OSError, subprocess.TimeoutExpired) as e:
                return RunResult(Status.INFRA_ERROR, None, details={"error": repr(e), "cmd": cmd})
            if proc.returncode != 0:
                return RunResult(Status.INFRA_ERROR, None,
                                 details={"cmd": cmd, "returncode": proc.returncode, "stderr": proc.stderr[-2000:]})
        return self.read_results(out / "results.json", wall=time.time() - t0)

    @staticmethod
    def read_results(path: Path, *, wall: float = 0.0) -> RunResult:
        """``results.json``: ``{"bugs": {bug_id: bool}, "regression": bool}``. Score is
        the resolved share; a regression in the original suite zeroes it (the
        paper's rule)."""
        if not path.exists():
            return RunResult(Status.UNGRADED, None, details={"error": f"missing {path}"})
        r = json.loads(path.read_text())
        bugs = {str(k): bool(v) for k, v in (r.get("bugs") or {}).items()}
        if not bugs:
            return RunResult(Status.UNGRADED, None, details={"error": "no per-bug results"})
        regression = bool(r.get("regression", False))
        if regression:
            bugs = {k: False for k in bugs}
        score = sum(bugs.values()) / len(bugs)
        traj = Trajectory(metadata={"plugin": PLUGIN})
        traj.add(Provenance.ENV, "observation", f"resolved {sum(bugs.values())}/{len(bugs)}"
                 + (" (regression: zeroed)" if regression else ""))
        return RunResult(Status.PASSED if score > 0 else Status.FAILED, score, trajectory=traj,
                         details={"bugs": bugs, "regression": regression}, wall_time_s=wall)

    # ---- validity gate --------------------------------------------------------------------------
    def static_checks(self, instance: TaskInstance) -> list[str]:
        p = instance.spec.payload
        problems = []
        if not p.get("repo") or not p.get("base_commit"):
            problems.append("missing repo or base_commit")
        if p.get("needs_bug_reextraction"):
            problems.append("rebased: bugs must be re-extracted at the new commit before serving")
        if not p.get("bugs") and not p.get("injected"):
            problems.append("no bugs")
        for b in p.get("bugs", []):
            if not b.get("fail_to_pass"):
                problems.append(f"bug {b.get('bug_id')}: no fail-to-pass tests")
            if not b.get("gold_patch"):
                problems.append(f"bug {b.get('bug_id')}: no gold patch")
        if p.get("hint_level", "none") != "none" and not any(b.get("hint") for b in p.get("bugs", [])):
            problems.append("hint level set but no hints rendered")
        return problems

    def verify(self, instance: TaskInstance, *, run_dir: Path) -> VerifyResult:
        problems = self.static_checks(instance)
        if problems:
            return VerifyResult(False, "; ".join(problems[:5]), {"static": problems})
        if self.dry_run:
            return VerifyResult(True, "static checks only (dry run)", {"static": []})
        return super().verify(instance, run_dir=run_dir)   # pragma: no cover

    # ---- planning ---------------------------------------------------------------------------------
    def plan(self, *, n_repos: int | None = None, runs: int = 3, agents: int = 2,
             graders: tuple[str, ...] = (STANDARD, HARDENED), fresh: bool = True,
             model: str | None = None) -> dict:
        """What a detector campaign would launch, and roughly what it would cost.
        Grading with a second grader re-runs tests only, not the agent. Injected
        bugs go into the same snapshot, so one agent run covers static and fresh."""
        model = model or self.model
        seeds = self.load_seeds() if (self.data and n_repos is None) else []
        n = n_repos if n_repos is not None else len(seeds)
        agent_runs = n * runs * agents
        per = COST_PER_REPO.get(model)
        return {"repos": n, "runs_per_agent": runs, "agents": agents, "agent_runs": agent_runs,
                "grading_passes": agent_runs * len(graders), "fresh_injection": fresh,
                "max_sandbox_hours": agent_runs * HOURS_LIMIT,
                "sandbox": f"{VCPUS} vCPU / {MEM_GIB} GiB per run",
                "model": model, "usd_per_repo_run": per,
                "usd_estimate": None if per is None else round(agent_runs * per, 2),
                "dry_run": self.dry_run}


def to_obs(instance: TaskInstance, agent: str, result: RunResult, seed: int, *,
           grader: str = STANDARD) -> list[Obs]:
    """One repo run -> per-bug rows for :mod:`dyneval.audit.detect`. Injected bugs
    are fresh items; the repo is the cluster."""
    if not result.status.graded:
        return []
    p = instance.spec.payload
    repo = p["repo"]
    injected = set(p.get("injected_bug_ids", []))
    cond_default = FRESH if p.get("fresh") else STATIC
    return [Obs(agent, f"{repo}/{bug}", repo, FRESH if bug in injected else cond_default, seed, float(ok), grader)
            for bug, ok in result.details.get("bugs", {}).items()]


def mde_runs(se_one_run: float, *, alpha: float = 0.05, power: float = 0.8) -> dict[int, float]:
    """Minimum detectable gain by number of runs, from one run's standard error."""
    from scipy import stats
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    return {k: float(z * se_one_run / math.sqrt(k)) for k in (1, 2, 3, 5, 10)}

