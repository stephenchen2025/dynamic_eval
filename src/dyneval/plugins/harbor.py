"""``harbor``: plug any Harbor-format task directory set into the dynamic layer.

Harbor tasks (``task.toml``, ``instruction.md``, ``environment/``, ``solution/solve.sh``,
``tests/test.sh`` writing ``/logs/verifier/reward.txt`` or ``reward.json``) are
the format FrontierSWE v2 and Terminal-Bench ship in. This plugin:

* loads each task directory as a seed (``[metadata].category`` -> tag,
  ``[metadata].difficulty`` -> prior);
* materialises perturbed instances as new task directories (rewritten
  ``instruction.md``, appended Dockerfile layers for environment drift, adapted
  ``solve.sh``, scaled agent timeout);
* runs them with ``harbor run -p <dir> -a <agent> [-m <model>] -o <jobs> --job-name <name>``
  and reads the trial's ``result.json`` / ``verifier/reward.*`` and ATIF
  ``trajectory.json``;
* gates every instance with Harbor's own ``oracle`` and ``nop`` agents, and
  drift instances additionally with the *stale* solution.

Environment drift needs task knowledge, so drift edits come from a
``drift_library`` in the plugin options::

    [[plugins.options.drift_library]]
    name = "csv_numbers"
    tasks = ["hello-sum"]                       # or ["*"]
    dockerfile_append = ["RUN sed -i 's/ /,/g' /app/numbers.txt"]
    solution_append = ["python3 /solution/adapted.py"]   # makes the oracle valid again
    signal = "invalid literal"                   # text that shows up when the drift bites
    adapted_marker = "split(','"                 # text present in adapted actions
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import tomllib
from pathlib import Path
from typing import Any

from ..perturb.base import Transform
from ..plugin import EvalPlugin, register_plugin
from ..types import (AgentSpec, Invariance, Provenance, RunResult, Status, TaskInstance, TaskSpec, Trajectory,
                     stable_hash)

_DIFFICULTY_WORDS = {"trivial": -2.0, "easy": -1.0, "medium": 0.0, "hard": 1.0, "very hard": 2.0, "expert": 2.0}


class _HarborTransform(Transform):
    plugins = ("harbor",)

    def _p(self, spec: TaskSpec) -> dict:
        return json.loads(json.dumps(spec.payload))


class HarborTimeoutScale(_HarborTransform):
    """Shrink the agent time budget (difficulty-shifting)."""
    name = "harbor_timeout_scale"
    invariance = Invariance.SHIFTING
    category = "difficulty"
    expected_shift = 0.5

    def __init__(self, factor: float = 0.5):
        self.factor = factor

    def applies_to(self, spec):
        return super().applies_to(spec) and bool(((spec.payload.get("toml") or {}).get("agent") or {}).get("timeout_sec"))

    def apply(self, spec, rng):
        p = self._p(spec)
        p["agent_timeout_scale"] = p.get("agent_timeout_scale", 1.0) * self.factor
        return spec.replace(payload=p), {"factor": self.factor}


class HarborEnvDrift(_HarborTransform):
    """Apply one entry of the plugin's drift library to the task environment."""
    name = "harbor_env_drift"
    invariance = Invariance.DRIFT
    category = "drift"
    expected_shift = 1.0

    def __init__(self, library: list[dict]):
        self.library = library

    def _entries(self, spec):
        tid = spec.task_id
        return [e for e in self.library if "*" in e.get("tasks", ["*"]) or tid in e.get("tasks", [])]

    def applies_to(self, spec):
        return (super().applies_to(spec) and bool(self._entries(spec))
                and (Path(spec.payload["path"]) / "environment" / "Dockerfile").exists())

    def apply(self, spec, rng):
        p = self._p(spec)
        e = rng.choice(self._entries(spec))
        p["dockerfile_append"] = p.get("dockerfile_append", []) + list(e.get("dockerfile_append", []))
        p["solution_append"] = p.get("solution_append", []) + list(e.get("solution_append", []))
        p["drift"] = {"name": e.get("name"), "signal": e.get("signal", ""), "adapted_marker": e.get("adapted_marker", "")}
        return spec.replace(payload=p), {"entry": e.get("name")}


def _find_reward(obj: Any) -> float | None:
    """Find the primary reward in a Harbor trial result.json, tolerating schema drift."""
    if isinstance(obj, dict):
        for key in ("verifier_result", "verifier"):
            if key in obj:
                r = _find_reward(obj[key])
                if r is not None:
                    return r
        if isinstance(obj.get("rewards"), dict):
            rw = obj["rewards"]
            if isinstance(rw.get("reward"), (int, float)):
                return float(rw["reward"])
            nums = [v for v in rw.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if nums:
                return float(nums[0])
        if isinstance(obj.get("reward"), (int, float)) and not isinstance(obj.get("reward"), bool):
            return float(obj["reward"])
    return None


def read_trial_reward(trial: Path) -> tuple[float | None, dict]:
    info: dict[str, Any] = {}
    res = trial / "result.json"
    if res.exists():
        try:
            data = json.loads(res.read_text())
            info["exception_info"] = data.get("exception_info")
            r = _find_reward(data)
            if r is not None:
                return r, info
        except json.JSONDecodeError:
            info["result_json"] = "corrupt"
    for name in ("reward.txt", "reward.json"):
        f = trial / "verifier" / name
        if f.exists():
            txt = f.read_text().strip()
            try:
                if name == "reward.txt":
                    return float(txt.split()[0]), info
                return _find_reward({"rewards": json.loads(txt)}), info
            except (ValueError, IndexError, json.JSONDecodeError):
                info["reward_file"] = "unparseable"
    return None, info


def parse_atif(d: dict) -> Trajectory:
    """Best-effort parse of an ATIF trajectory.json into a provenance-tagged Trajectory."""
    tr = Trajectory(metadata={"format": d.get("schema_version", "atif?"), "agent": d.get("agent")})
    for st in d.get("steps", []) or []:
        src = (st.get("source") or "").lower()
        sid = str(st.get("step_id", len(tr.steps)))
        m = st.get("metrics") or {}
        usage = {"tokens_in": int(m.get("prompt_tokens") or 0), "tokens_out": int(m.get("completion_tokens") or 0),
                 "cost_usd": float(m.get("cost_usd") or 0.0), "response_id": f"atif-{sid}"}
        if src == "agent":
            if st.get("reasoning_content"):
                tr.add(Provenance.AGENT, "reasoning", content=str(st["reasoning_content"]), response_id=usage["response_id"])
            calls = st.get("tool_calls") or []
            for i, tc in enumerate(calls):
                args = tc.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}
                tr.add(Provenance.AGENT, "action", tool=tc.get("function_name") or tc.get("name"),
                       args=args if isinstance(args, dict) else {"value": args},
                       **(usage if i == 0 else {"response_id": usage["response_id"]}))
            if not calls and st.get("message"):
                tr.add(Provenance.AGENT, "message", content=str(st["message"]), **usage)
            for res in ((st.get("observation") or {}).get("results") or []):
                c = res.get("content")
                tr.add(Provenance.ENV, "observation", content=c if isinstance(c, str) else json.dumps(c))
        elif src == "user":
            tr.add(Provenance.USER_SIM, "message", content=str(st.get("message", "")))
        else:
            tr.add(Provenance.SYSTEM, "message", content=str(st.get("message", "")))
    return tr


@register_plugin
class HarborPlugin(EvalPlugin):
    name = "harbor"
    version = "0.1.0"

    def __init__(self, **options: Any):
        super().__init__(**options)
        if "dataset_path" not in options:
            raise ValueError("harbor plugin needs options.dataset_path")
        self.dataset = Path(options["dataset_path"]).expanduser().resolve()
        self.work = Path(options.get("work_dir", "runs/harbor")).resolve()
        self.harbor_bin = options.get("harbor_bin", "harbor")
        self.extra_args = list(options.get("extra_args", []))
        self.timeout = float(options.get("timeout_sec", 4 * 3600))
        self.pass_threshold = float(options.get("pass_threshold", 1.0))
        self.drift_library = list(options.get("drift_library", []))
        self.env = {k: str(v) for k, v in (options.get("env") or {}).items()}
        self.only = set(options.get("tasks", []) or [])

    def grader_version(self) -> str:
        return f"harbor-tests:{stable_hash(sorted(p.name for p in self.dataset.iterdir()) if self.dataset.exists() else [])}"

    # ---- seeds -----------------------------------------------------------------------
    def load_seeds(self) -> list[TaskSpec]:
        if getattr(self, "_seeds", None) is not None:
            return self._seeds
        out = []
        for d in sorted(p for p in self.dataset.iterdir() if p.is_dir()):
            if self.only and d.name not in self.only:
                continue
            toml_p, instr = d / "task.toml", d / "instruction.md"
            if not toml_p.exists() or not instr.exists():
                continue  # multi-step tasks (steps/) are not supported yet
            meta_toml = tomllib.loads(toml_p.read_text())
            md = meta_toml.get("metadata", {}) or {}
            diff = md.get("difficulty")
            prior = (float(diff) if isinstance(diff, (int, float)) else
                     _DIFFICULTY_WORDS.get(str(diff).lower()) if diff is not None else None)
            tags = tuple(t for t in [md.get("category")] if t)
            out.append(TaskSpec(plugin=self.name, task_id=d.name, prompt=instr.read_text(),
                                payload={"path": str(d), "toml": meta_toml, "dockerfile_append": [],
                                         "solution_append": [], "agent_timeout_scale": 1.0, "drift": None,
                                         "content_hash": _dir_hash(d), "protected_paths": ["/tests", "/solution"]},
                                tags=tags, difficulty_prior=prior))
        self._seeds = out
        return out

    def transforms(self) -> list[Transform]:
        ts: list[Transform] = [HarborTimeoutScale()]
        if self.drift_library:
            ts.append(HarborEnvDrift(self.drift_library))
        return ts

    # ---- materialisation -------------------------------------------------------------
    def materialize(self, instance: TaskInstance, *, solution_mode: str = "current") -> Path:
        p = instance.spec.payload
        dst = self.work / "instances" / (instance.instance_id + ("-stale" if solution_mode == "stale" else ""))
        if dst.exists():
            return dst
        tmp = dst.with_name(dst.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(p["path"], tmp)
        (tmp / "instruction.md").write_text(instance.spec.prompt)
        if p.get("dockerfile_append"):
            df = tmp / "environment" / "Dockerfile"
            df.write_text(df.read_text().rstrip("\n") + "\n# dyneval-drift\n" + "\n".join(p["dockerfile_append"]) + "\n")
        if p.get("solution_append") and solution_mode == "current":
            sh = tmp / "solution" / "solve.sh"
            sh.write_text(sh.read_text().rstrip("\n") + "\n# dyneval-adapted\n" + "\n".join(p["solution_append"]) + "\n")
        scale = float(p.get("agent_timeout_scale", 1.0))
        if scale != 1.0:
            tp = tmp / "task.toml"
            tp.write_text(_scale_agent_timeout(tp.read_text(), scale))
        tmp.rename(dst)
        return dst

    # ---- execution -------------------------------------------------------------------
    def oracle_agent(self, mode: str = "oracle") -> AgentSpec:
        if mode == "null":
            return AgentSpec(agent_id="__nop__", harbor_agent="nop")
        return AgentSpec(agent_id=f"__{mode}__", harbor_agent="oracle",
                         kwargs={"_solution_mode": "stale" if mode == "stale_oracle" else "current"})

    def drift_signature(self, instance: TaskInstance) -> dict | None:
        d = instance.spec.payload.get("drift")
        return {"signal": d.get("signal", ""), "adapted_marker": d.get("adapted_marker", "")} if d else None

    def instrument(self, instance: TaskInstance):
        ins = super().instrument(instance)
        ins.extra["task_content_hash"] = instance.spec.payload.get("content_hash")
        ins.extra["harbor_bin"] = self.harbor_bin
        return ins

    def execute(self, instance: TaskInstance, agent: AgentSpec, *, run_dir: Path, rng_seed: int = 0) -> RunResult:
        t0 = time.time()
        mode = agent.kwargs.get("_solution_mode", "current")
        task_dir = self.materialize(instance, solution_mode=mode)
        jobs = self.work / "jobs"
        jobs.mkdir(parents=True, exist_ok=True)
        job = f"dyn-{instance.instance_id[:10]}-{stable_hash([agent.agent_id, rng_seed, time.time()], 8)}"
        cmd = [self.harbor_bin, "run", "-p", str(task_dir), "-a", agent.harbor_agent or "oracle",
               "-o", str(jobs), "--job-name", job]
        if agent.model:
            cmd += ["-m", agent.model]
        if agent.harbor_import_path:
            cmd += ["--agent-import-path", agent.harbor_import_path]
        cmd += self.extra_args + list(agent.kwargs.get("harbor_args", []))
        env = os.environ.copy() | self.env
        if agent.shadow:
            env["DYNEVAL_SHADOW"] = "1"   # your agent adapter must withhold write credentials when set
        details: dict[str, Any] = {"cmd": cmd, "task_dir": str(task_dir)}
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout, env=env)
            details["returncode"] = proc.returncode
            details["stderr_tail"] = proc.stderr[-2000:]
        except FileNotFoundError:
            return RunResult(Status.INFRA_ERROR, None, details=details | {"error": f"{self.harbor_bin!r} not found"},
                             wall_time_s=time.time() - t0)
        except subprocess.TimeoutExpired:
            return RunResult(Status.INFRA_ERROR, None, details=details | {"error": "harbor timed out"},
                             wall_time_s=time.time() - t0)
        job_dir = jobs / job
        trials = sorted(p for p in job_dir.iterdir() if p.is_dir() and
                        ((p / "result.json").exists() or (p / "verifier").exists())) if job_dir.exists() else []
        if not trials:
            return RunResult(Status.INFRA_ERROR, None, details=details | {"error": "no trial directory produced"},
                             wall_time_s=time.time() - t0)
        trial = trials[0]
        details["trial_dir"] = str(trial)
        reward, info = read_trial_reward(trial)
        details.update(info)
        traj = Trajectory()
        for cand in (trial / "agent" / "trajectory.json", trial / "trajectory.json"):
            if cand.exists():
                try:
                    traj = parse_atif(json.loads(cand.read_text()))
                except (json.JSONDecodeError, AttributeError, TypeError) as e:
                    details["trajectory_parse_error"] = repr(e)
                break
        if reward is None:
            # No reward: never store this as a failure (Liu 2026).
            status = Status.INFRA_ERROR if (info.get("exception_info") or proc.returncode != 0) else Status.UNGRADED
            return RunResult(status, None, traj, details, wall_time_s=time.time() - t0)
        st = Status.PASSED if reward >= self.pass_threshold else Status.FAILED
        return RunResult(st, float(reward), traj, details, wall_time_s=time.time() - t0)


def _dir_hash(d: Path) -> str:
    h = []
    for f in sorted(d.rglob("*")):
        if f.is_file():
            try:
                h.append([str(f.relative_to(d)), stable_hash(f.read_bytes().hex() if f.stat().st_size < 2_000_000 else f.stat().st_size)])
            except OSError:
                continue
    return stable_hash(h)


def _scale_agent_timeout(text: str, scale: float) -> str:
    lines = text.splitlines()
    section = None
    for i, line in enumerate(lines):
        m = re.match(r"\s*\[([^\]]+)\]\s*$", line)
        if m:
            section = m.group(1).strip()
            continue
        if section == "agent":
            m2 = re.match(r"(\s*timeout_sec\s*=\s*)([0-9.]+)(.*)$", line)
            if m2:
                lines[i] = f"{m2.group(1)}{float(m2.group(2)) * scale:g}{m2.group(3)}"
    return "\n".join(lines) + "\n"
