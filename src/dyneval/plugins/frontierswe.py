"""``frontierswe``: FrontierSWE v2 (Proximal-Labs/frontier-swe-v2) on the dynamic layer.

FrontierSWE v2 tasks are Harbor tasks, so this plugin extends ``harbor`` with
what the benchmark needs on top:

* **Pinning.** ``expected_commit`` (default ``da83f84``, v2.0.0) is checked
  against the checkout, and the commit goes into the grader version, so results
  from different task revisions never pool.
* **Seeds with the full config.** Each seed's payload carries the per-task
  manifest the parity checks use: both pinned images, resources, GPU types,
  agent and verifier timeouts, verifier env, artifacts,
  ``oracle_reward_threshold``, whether ``solution/solve.sh`` exists, and known
  upstream issues.
* **Harness env.** Every materialised task sets ``TASK_BUDGET_SECS`` (equal to
  the possibly scaled agent timeout, so ``sandbox-timer`` reports the real
  budget) and ``PX_TASK_NETWORK_MODE`` (without it the egress preflight
  silently skips) in ``[environment.env]``. ``HARBOR_ORACLE_FLAG`` is passed
  only for oracle runs and stripped from every other run.
* **Generators.** Three task generators make new hidden test content
  (see :mod:`dyneval.plugins.fswe_generators`). Variants that change baked-in
  files need a rebuilt image; the plugin unpins the images (or pins them to
  ``image_registry`` tags you build) and ``plan()`` lists the build commands.
* **Validity gate.** Static checks first (no containers). Then, only when
  ``dry_run = false``: a null run must score at most ``null_max``; the oracle
  must reach ``oracle_reward_threshold`` when the task has ``solve.sh`` and a
  positive threshold, and is recorded as vacuous otherwise (about half the
  tasks), in which case the static checks carry the gate.
* **Dry run by default.** With ``dry_run = true`` (the default) ``execute``
  never launches Harbor: it returns an infra error carrying the exact command.
  Use ``dyneval fswe plan`` to see what a pool build would generate, build and
  run, with an upper bound on sandbox hours.

Scores are continuous in [0, 1]. ``RunResult.reward`` keeps the raw score;
``status`` is PASSED when it reaches ``pass_threshold`` (per task via
``pass_thresholds``), which is what the IRT layer consumes.

FrontierSWE is not wired into ``dyneval.rsi``: the self-improvement loop is
for post-training evals only.
"""
from __future__ import annotations

import subprocess
import tomllib
from pathlib import Path
from typing import Any

from ..plugin import register_plugin
from ..types import AgentSpec, Invariance, RunResult, Status, TaskInstance, TaskSpec, VerifyResult, stable_hash
from .fswe_generators import frontierswe_generators
from .harbor import _DIFFICULTY_WORDS, HarborPlugin, _dir_hash
from .harbor_gen import GeneratedEdits, HarborGenerator

PINNED_COMMIT = "da83f84"

# Open upstream issues that make oracle runs fail on ports (checked 2026-10-29).
KNOWN_ISSUES = {
    "msms-denovo-generation": ["#14 verifier deletes the /logs/verifier bind mount and returns 0"],
    "flight-sim-renderer-in-opengl": ["#12 artifact ownership breaks the separate verifier build",
                                      "#7 core dumps trip the 16 MiB source cap"],
    "reconnaissance-blind-chess-recovery": ["#11 hidden /proc mounts: worker startup EINVAL",
                                            "#10 missing mount target, stripped entropy keys"],
    "fitness-recap-video-in-remotion": ["#6 rejected reference requests still trigger a root chown"],
}
ORACLE_FLAG = "HARBOR_ORACLE_FLAG"
FSWE_DIFFICULTY = {**_DIFFICULTY_WORDS, "frontier": 2.5}


def manifest_entry(task_dir: Path, toml: dict) -> dict:
    env, agent, ver = toml.get("environment", {}) or {}, toml.get("agent", {}) or {}, toml.get("verifier", {}) or {}
    venv = ver.get("environment", {}) or {}
    res = lambda e: {k: e.get(k) for k in ("docker_image", "cpus", "memory_mb", "storage_mb", "gpus", "gpu_types")}  # noqa: E731
    thr = (toml.get("metadata") or {}).get("oracle_reward_threshold")
    return {
        "agent": {**res(env), "user": agent.get("user"), "timeout_sec": agent.get("timeout_sec"),
                  "network_mode": env.get("network_mode"), "env": dict(env.get("env") or {})},
        "verifier": {**res(venv), "user": ver.get("user"), "timeout_sec": ver.get("timeout_sec"),
                     "environment_mode": ver.get("environment_mode"), "env": dict(ver.get("env") or {})},
        "build_timeout_sec": env.get("build_timeout_sec"),
        "artifacts": toml.get("artifacts", []),
        "oracle_reward_threshold": thr,
        "has_solve_sh": (task_dir / "solution" / "solve.sh").exists(),
        "known_issues": KNOWN_ISSUES.get(task_dir.name, []),
    }


@register_plugin
class FrontierSWEPlugin(HarborPlugin):
    name = "frontierswe"
    version = "0.1.0"

    def __init__(self, **options: Any):
        options = dict(options)
        options.setdefault("work_dir", "runs/frontierswe")
        options.setdefault("timeout_sec", 26 * 3600)   # 20 h agent + up to 8 h verifier, minus margin
        options.setdefault("pass_threshold", 0.5)
        super().__init__(**options)
        root = self.dataset
        self.repo_root = root.parent if root.name == "tasks" else root
        self.tasks_dir = root if root.name == "tasks" else root / "tasks"
        self.expected_commit = options.get("expected_commit", PINNED_COMMIT)
        self.dry_run = bool(options.get("dry_run", True))
        self.null_max = float(options.get("null_max", 0.05))
        self.pass_thresholds = {k: float(v) for k, v in (options.get("pass_thresholds") or {}).items()}
        self.cpu_only = bool(options.get("cpu_only", False))
        self.exclude = set(options.get("exclude_tasks", []) or [])
        self.allow_known_issues = bool(options.get("allow_known_issues", False))
        self.generator_options = dict(options.get("generator_options") or {})
        self._commit: str | None = None

    # ---- pinning ---------------------------------------------------------------------
    def commit(self) -> str | None:
        if self._commit is None:
            try:
                top, head = subprocess.run(
                    ["git", "-C", str(self.repo_root), "rev-parse", "--show-toplevel", "HEAD"],
                    capture_output=True, text=True, check=True).stdout.split()
                # A dataset vendored inside another repo is not a pinned FrontierSWE checkout.
                self._commit = head if Path(top).resolve() == self.repo_root.resolve() else None
            except (OSError, ValueError, subprocess.CalledProcessError):
                self._commit = None
        return self._commit

    def check_commit(self) -> None:
        if not self.expected_commit:
            return
        got = self.commit()
        if got is None:
            if not self.options.get("allow_unpinned", False):
                raise ValueError(f"{self.repo_root} is not a git checkout; cannot confirm FrontierSWE v2 is at "
                                 f"{self.expected_commit} (set allow_unpinned = true to accept)")
            return
        if not got.startswith(self.expected_commit):
            raise ValueError(f"FrontierSWE checkout is at {got[:12]}, expected {self.expected_commit}: task "
                             "content and scoring change between revisions")

    def grader_version(self) -> str:
        return f"frontierswe@{(self.commit() or 'unpinned')[:12]}"

    # ---- seeds -----------------------------------------------------------------------
    def load_seeds(self) -> list[TaskSpec]:
        if getattr(self, "_seeds", None) is not None:
            return self._seeds
        self.check_commit()
        if not self.tasks_dir.is_dir():
            raise FileNotFoundError(f"no FrontierSWE tasks directory at {self.tasks_dir}")
        out = []
        for d in sorted(p for p in self.tasks_dir.iterdir() if p.is_dir()):
            if (self.only and d.name not in self.only) or d.name in self.exclude:
                continue
            toml_p, instr = d / "task.toml", d / "instruction.md"
            if not toml_p.exists() or not instr.exists():
                continue
            t = tomllib.loads(toml_p.read_text())
            man = manifest_entry(d, t)
            gpus = int(man["agent"].get("gpus") or 0)
            if self.cpu_only and gpus:
                continue
            md = t.get("metadata", {}) or {}
            diff = md.get("difficulty")
            prior = (float(diff) if isinstance(diff, (int, float)) else
                     FSWE_DIFFICULTY.get(str(diff).lower()) if diff is not None else None)
            tags = tuple(x for x in [md.get("category"), "gpu" if gpus else "cpu"] if x)
            out.append(TaskSpec(plugin=self.name, task_id=d.name, prompt=instr.read_text(),
                                payload={"path": str(d), "toml": t, "fswe": man, "dockerfile_append": [],
                                         "solution_append": [], "agent_timeout_scale": 1.0, "drift": None,
                                         "content_hash": _dir_hash(d),
                                         "protected_paths": ["/root/tests", "/solution", "/tests"]},
                                tags=tags, difficulty_prior=prior))
        self._seeds = out
        return out

    def generators(self) -> list[HarborGenerator]:
        return frontierswe_generators(**self.generator_options) + super().generators()

    # ---- materialisation -------------------------------------------------------------
    def task_toml_edits(self, instance: TaskInstance, edits: GeneratedEdits):
        out = super().task_toml_edits(instance, edits)
        man = instance.spec.payload.get("fswe") or {}
        agent_t = (man.get("agent") or {}).get("timeout_sec")
        envsec = out.setdefault("environment.env", {})
        if agent_t:
            scale = float(instance.spec.payload.get("agent_timeout_scale", 1.0))
            envsec.setdefault("TASK_BUDGET_SECS", str(int(float(agent_t) * scale)))
        if (man.get("agent") or {}).get("network_mode"):
            envsec.setdefault("PX_TASK_NETWORK_MODE", man["agent"]["network_mode"])
        return out

    # ---- execution -------------------------------------------------------------------
    def run_env(self, agent: AgentSpec) -> dict[str, str]:
        env = super().run_env(agent)
        env.pop(ORACLE_FLAG, None)
        if agent.harbor_agent == "oracle":
            env[ORACLE_FLAG] = "1"
        return env

    def task_pass_threshold(self, task_id: str) -> float:
        return self.pass_thresholds.get(task_id, self.pass_threshold)

    def execute(self, instance: TaskInstance, agent: AgentSpec, *, run_dir: Path, rng_seed: int = 0) -> RunResult:
        if self.dry_run:
            task_dir = self.materialize(instance, solution_mode=agent.kwargs.get("_solution_mode", "current"))
            cmd = self.harbor_command(task_dir, agent, self.work / "jobs", f"dyn-{instance.instance_id[:10]}")
            return RunResult(Status.INFRA_ERROR, None,
                             details={"dry_run": True, "cmd": cmd, "task_dir": str(task_dir),
                                      "error": "dry_run is on: nothing was launched"})
        old = self.pass_threshold
        self.pass_threshold = self.task_pass_threshold(instance.spec.task_id)
        try:
            return super().execute(instance, agent, run_dir=run_dir, rng_seed=rng_seed)
        finally:
            self.pass_threshold = old

    # ---- validity gate ---------------------------------------------------------------
    def verify(self, instance: TaskInstance, *, run_dir: Path) -> VerifyResult:
        man = instance.spec.payload.get("fswe") or {}
        checks: dict[str, Any] = {"freshness": [g["generator"] for g in instance.spec.payload.get("generated", [])]}
        problems = self.static_check(instance)
        checks["static"] = problems
        if problems:
            return VerifyResult(False, "static check failed: " + problems[0], checks)
        if man.get("known_issues") and not self.allow_known_issues:
            checks["known_issues"] = man["known_issues"]
            return VerifyResult(False, "known upstream issue: " + man["known_issues"][0], checks)
        if self.dry_run:
            checks["planned"] = self.plan_instance(instance)
            return VerifyResult(False, "dry-run: static checks passed, container gate not run", checks)

        def run(mode: str) -> RunResult:
            r = self.execute(instance, self.oracle_agent(mode), run_dir=run_dir / mode, rng_seed=0)
            checks[mode] = {"status": r.status.value, "reward": r.reward}
            return r

        null = run("null")
        if null.status == Status.INFRA_ERROR or null.reward is None:
            return VerifyResult(False, "infra error while running null agent", checks)
        if null.reward > self.null_max:
            return VerifyResult(False, f"null submission scores {null.reward:.3f} > null_max {self.null_max}", checks)

        thr = man.get("oracle_reward_threshold")
        oracle_meaningful = bool(man.get("has_solve_sh")) and isinstance(thr, (int, float)) and thr > 0
        if not man.get("has_solve_sh"):
            checks["oracle"] = {"skipped": "task ships no solution/solve.sh"}
        else:
            oracle = run("oracle")
            if oracle.status == Status.INFRA_ERROR or oracle.reward is None:
                return VerifyResult(False, "infra error while running oracle", checks)
            if oracle_meaningful and oracle.reward < float(thr):
                return VerifyResult(False, f"oracle scores {oracle.reward:.3f} < threshold {thr}", checks)
        if not oracle_meaningful:
            checks["oracle_vacuous"] = True   # the static checks carry the gate for this task
        if instance.invariance == Invariance.DRIFT and man.get("has_solve_sh"):
            stale = run("stale_oracle")
            if stale.reward is not None and oracle_meaningful and stale.reward >= float(thr):
                return VerifyResult(False, "stale oracle still passes: drift is not relevant", checks)
        return VerifyResult(True, "ok", checks)

    # ---- planning (no execution) -----------------------------------------------------
    def plan_instance(self, instance: TaskInstance) -> dict:
        man = instance.spec.payload.get("fswe") or {}
        edits = self.render_generated(instance)
        d = self.materialize(instance)
        tag = self.image_tag(instance)
        build = []
        if edits.rebuild:
            if tag:
                build = [f"docker build -t {tag} {d / 'environment'}", f"docker push {tag}"]
            else:
                build = [f"(harbor builds {d / 'environment'}/Dockerfile: images unpinned)"]
        v_t = float((man.get("verifier") or {}).get("timeout_sec") or 0)
        b_t = float(man.get("build_timeout_sec") or 0) if edits.rebuild else 0.0
        n_runs = 1 + int(bool(man.get("has_solve_sh"))) + int(instance.invariance == Invariance.DRIFT)
        cmds = [self.harbor_command(d, self.oracle_agent(m), self.work / "jobs", f"gate-{m}")
                for m in (["null", "oracle"] if man.get("has_solve_sh") else ["null"])]
        return {
            "instance_id": instance.instance_id, "task": instance.spec.task_id,
            "transforms": list(instance.transform_names), "invariance": instance.invariance.value,
            "task_dir": str(d), "rebuild": edits.rebuild, "image_tag": tag, "build": build,
            "files_changed": sorted(edits.files), "verifier_env": edits.verifier_env,
            "gate_commands": [" ".join(c) for c in cmds],
            # Upper bound on gate cost: oracle runtimes are unknown, so assume each gate run may
            # use the full verifier timeout (the null agent itself returns immediately).
            "gate_upper_bound_hours": round((b_t + n_runs * v_t) / 3600, 2),
            "gpus": (man.get("agent") or {}).get("gpus") or 0,
            "gpu_types": (man.get("agent") or {}).get("gpu_types") or [],
        }

    def instrument(self, instance: TaskInstance):
        ins = super().instrument(instance)
        ins.extra["fswe_commit"] = self.commit()
        ins.extra["task_generated"] = stable_hash(instance.spec.payload.get("generated", []))
        return ins
