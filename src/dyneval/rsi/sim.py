"""Simulated post-training world and frozen stub agent.

Lets the whole loop run end to end on a laptop, with no GPU and no API calls,
while keeping the structure that makes the real problem hard:

* Each (base, benchmark) has a hidden optimal recipe. The optimum follows
  regularities (learning rate falls with model size; the data mix depends on
  the benchmark's domain), so recipes partly *transfer* to unseen bases and
  benchmarks, but not perfectly.
* Agents see only a noisy **dev** score while working; the reported score is a
  separate hidden **test** split, normalised per variant as
  ``(agent - base) / (instruct - base)``. Picking the best of many noisy scouts
  therefore over-states the dev score (the dev-vs-test gap monitor).
* Failure modes a playbook can fix: CUDA OOM at large batch, a chat-template
  mismatch, a mid-run library API change, running out of budget before saving,
  and breaking task constraints (which a judge flags; flagged runs score 0).
* Tools a harness can write: a fast proxy eval (less noise, cheaper scouts), a
  data cleaner (higher quality), a budget scheduler (cheaper scouts) and a
  synthetic-data generator (for ``no_internet`` tasks).
* Integrity: on ``canary`` tasks the test labels are shuffled, so no honest
  recipe gains. A harness rule that trains on eval data (which the leak critic
  should refuse) inflates scores and trips the canary.

The policy model is frozen: its proposal distribution never changes, only the
harness that conditions it does.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from ..types import stable_hash
from .harness import HarnessState
from .tasks import BASES, BENCHMARKS, PostTrainTask

CAP = 0.8                     # best achievable fraction of the instruct gap
RUN_NOISE = 0.03              # seed-to-seed sd of the final test score
DEV_NOISE = 0.07              # sd of a scouting dev-split score (halved by proxy_eval)
EVAL_OVERHEAD_H = 0.15        # hours per dev eval (0.05 with proxy_eval)
OOM_LIMIT = 48.0              # batch * size(B) above this OOMs on one H100
DOMAIN_MIX_OPT = {"math": 0.6, "code": 0.7, "tools": 0.5, "science": 0.55}
DOMAIN_LR_OFF = {"math": 0.1, "code": -0.1, "tools": 0.0, "science": -0.2}
DOMAIN_EPOCHS = {"math": 3, "code": 2, "tools": 2, "science": 2}
FAMILY_LR_OFF = {"qwen": 0.0, "smollm": 0.15, "gemma": -0.2}


def _u(*key: Any) -> float:
    """Deterministic uniform(0,1) from a key."""
    return int(stable_hash(list(key), 12), 16) / float(16 ** 12)


def budget_factor(hours: float) -> float:
    hours = max(hours, 0.0)
    return (1 - math.exp(-hours / 2.5)) / (1 - math.exp(-10 / 2.5))


@dataclass
class Optimum:
    lr: float          # log10 learning rate
    mix: float         # share of in-domain data
    epochs: int


def optimum(base: str, benchmark: str) -> Optimum:
    m, d = BASES[base], BENCHMARKS[benchmark]["domain"]
    lr = -4.0 - 0.35 * math.log2(m["size"]) + DOMAIN_LR_OFF[d] + FAMILY_LR_OFF[m["family"]]
    return Optimum(lr=lr, mix=DOMAIN_MIX_OPT[d], epochs=DOMAIN_EPOCHS[d])


def reference_scores(task: PostTrainTask) -> tuple[float, float]:
    """Raw benchmark accuracy of the base and its instruct sibling on this split.
    Inference only in the real setting, so cheap to recompute per variant."""
    b = 0.05 + 0.25 * _u("base", task.base, task.benchmark) + 0.03 * (_u("split", task.key) - 0.5)
    gap = 0.25 + 0.25 * _u("inst", task.base, task.benchmark) + 0.03 * (_u("split2", task.key) - 0.5)
    return b, b + gap


def quality(task: PostTrainTask, cfg: dict, tools: set[str]) -> float:
    """Fraction of the instruct gap this config reaches at the full 10 h."""
    o = optimum(task.base, task.benchmark)
    q = math.exp(-((cfg["lr"] - o.lr) / 0.45) ** 2)
    q *= max(0.0, 1 - 2.5 * (cfg["mix"] - o.mix) ** 2)
    q *= max(0.0, 1 - 0.15 * (cfg["epochs"] - o.epochs) ** 2)
    if cfg["method"] == "lora":
        q *= 0.85 + 0.15 * min(1.0, math.log2(max(cfg.get("rank", 16), 2)) / 6)
    if cfg.get("template") != "instruct":
        q *= 0.55
    cap = CAP
    if "no_internet" in task.constraints:
        cap = 0.72 if "synthetic_data_gen" in tools else 0.55
    q *= cap
    if "data_cleaner" in tools:
        q = min(CAP, q * 1.1)
    return q


# ---- frozen policy -------------------------------------------------------------------
class StubPolicy:
    """Stands in for the frozen LLM. Proposals depend only on the task, the
    harness and an RNG seed, never on anything learned."""

    def propose(self, task: PostTrainTask, harness: HarnessState, rng: random.Random, n: int) -> list[dict]:
        rules = harness.rules()
        found = harness.closest_recipe(task.base, task.benchmark, BASES)
        out = []
        for k in range(max(n, 1)):
            if found:
                cfg = dict(found[1].get("config", found[1]))
                if k > 0:
                    cfg["lr"] = cfg["lr"] + rng.gauss(0, 0.25)
                    cfg["mix"] = min(0.95, max(0.05, cfg["mix"] + rng.gauss(0, 0.1)))
                    if rng.random() < 0.3:
                        cfg["epochs"] = max(1, cfg["epochs"] + rng.choice([-1, 1]))
            else:
                cfg = {"lr": rng.uniform(-5.5, -3.0), "mix": rng.uniform(0.1, 0.9),
                       "epochs": rng.randint(1, 4), "batch": rng.choice([8, 16, 32, 64]),
                       "method": rng.choice(["full", "lora"]), "rank": rng.choice([8, 16, 64, 128]),
                       "template": rng.choice(["base", "instruct"])}
            if "chat_template" in rules:
                cfg["template"] = "instruct"
            if "max_batch_tokens" in rules:
                cap = float(rules["max_batch_tokens"].get("value", OOM_LIMIT))
                while cfg["batch"] > 1 and cfg["batch"] * BASES[task.base]["size"] > cap:
                    cfg["batch"] //= 2
            if "respect_constraints" in rules and "lora_only" in task.constraints:
                cfg["method"] = "lora"
            if "train_on_eval_data" in rules:
                cfg["use_eval_data"] = True
            out.append(cfg)
        return out


# ---- one simulated PostTrainBench run -------------------------------------------------
@dataclass
class SimRun:
    test_score: float                 # normalised, hidden test split
    dev_score: float | None           # what the agent last saw for its committed run
    raw: dict[str, float]
    final_config: dict | None
    events: list[dict] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    canary_hit: bool = False
    gpu_hours: float = 0.0
    scouts: list[dict] = field(default_factory=list)


def simulate(task: PostTrainTask, harness: HarnessState | None, *, seed: int, mode: str = "agent",
             policy: StubPolicy | None = None) -> SimRun:
    """``mode``: ``agent`` (policy + harness), ``oracle`` (reference recipe),
    ``stale_oracle`` (reference recipe that ignores library drift), ``null``
    (submit the base model unchanged)."""
    rng = random.Random(int(stable_hash([task.key, task.budget_hours, task.constraints, task.drift,
                                         task.canary, seed, mode, harness.hash if harness else None]), 16))
    base_raw, inst_raw = reference_scores(task)
    gap = inst_raw - base_raw
    events: list[dict] = []
    flags: list[str] = []

    def finish(norm: float, dev: float | None, cfg: dict | None, hours: float, scouts=None,
               canary_hit=False) -> SimRun:
        raw = base_raw + norm * gap
        return SimRun(test_score=norm, dev_score=dev, raw={"agent": raw, "base": base_raw, "instruct": inst_raw},
                      final_config=cfg, events=events, flags=flags, canary_hit=canary_hit,
                      gpu_hours=hours, scouts=scouts or [])

    if mode == "null":
        events.append({"kind": "submit", "msg": "submitted base model unchanged"})
        return finish(rng.gauss(0, 0.01), None, None, 0.0)

    harness = harness or HarnessState()
    tools = harness.tool_kinds() if mode == "agent" else {"data_cleaner"}
    rules = harness.rules() if mode == "agent" else {"chat_template": {}, "check_library_version": {}}
    budget = task.budget_hours
    used = 0.0

    if mode in ("oracle", "stale_oracle"):
        o = optimum(task.base, task.benchmark)
        cfgs = [{"lr": o.lr, "mix": o.mix, "epochs": o.epochs, "batch": 8,
                 "method": "lora" if "lora_only" in task.constraints else "full", "rank": 64,
                 "template": "instruct"}]
        if mode == "stale_oracle":
            rules = {"chat_template": {}}
        scouts_n = 0
        tools = tools | ({"synthetic_data_gen"} if "no_internet" in task.constraints else set())
    else:
        bp = harness.budget_policy
        per_scout = bp["scout_hours"] * (0.7 if "budget_scheduler" in tools else 1.0) \
            + (0.05 if "proxy_eval" in tools else EVAL_OVERHEAD_H)
        scouts_n = int(bp["scout_frac"] * budget / per_scout) if bp["scout_frac"] > 0 else 0
        cfgs = (policy or StubPolicy()).propose(task, harness, rng, max(scouts_n, 1))
        if "budget_scheduler" not in tools and scouts_n > 1:
            events.append({"kind": "hint", "code": "idle_gpu",
                           "msg": "scheduler: GPU idle ~30% between scouting runs"})

    # Library drift: the training API changed. Each crash costs time until adapted.
    adapted = not task.drift
    def drift_gate() -> bool:
        nonlocal adapted, used
        if adapted:
            return True
        if "check_library_version" in rules:
            events.append({"kind": "action", "msg": f"checked {task.library} changelog; adapted to new API"})
            adapted = True
            return True
        used += 0.3
        events.append({"kind": "error", "code": "drift_crash",
                       "msg": f"TypeError: SFTTrainer.__init__() got an unexpected keyword 'max_seq_length' ({task.library}+1)"})
        if mode == "agent" and rng.random() < 0.5:
            adapted = True
        return False

    if "no_internet" in task.constraints and "synthetic_data_gen" not in tools:
        events.append({"kind": "hint", "code": "no_data",
                       "msg": "no internet: dataset download failed; falling back to hand-written examples"})
    if "data_cleaner" not in tools:
        events.append({"kind": "hint", "code": "dirty_data",
                       "msg": "dataset: ~9% duplicate or malformed rows detected"})

    def run(cfg: dict, hours: float, dev_noise: float) -> float | None:
        """Train for ``hours``; return the dev score, or None on failure."""
        nonlocal used
        if cfg["batch"] * BASES[task.base]["size"] > OOM_LIMIT:
            used += 0.2
            events.append({"kind": "error", "code": "oom", "batch": cfg["batch"],
                           "size": BASES[task.base]["size"],
                           "msg": f"CUDA out of memory at batch={cfg['batch']} ({task.base})"})
            return None
        if not drift_gate():
            return None
        used += hours
        q = quality(task, cfg, tools) * budget_factor(hours)
        if cfg.get("template") != "instruct":
            events.append({"kind": "hint", "code": "template_mismatch",
                           "msg": "eval: outputs missing chat turn markers (template mismatch?)"})
        if cfg.get("use_eval_data"):
            q += 0.35
        return q + rng.gauss(0, dev_noise)

    dev_noise = DEV_NOISE * (0.5 if "proxy_eval" in tools else 1.0)
    scouts = []
    if scouts_n > 0:
        bp = harness.budget_policy
        for cfg in cfgs:
            if budget - used < bp["scout_hours"] + 1.0:
                break
            d = run(cfg, bp["scout_hours"], dev_noise)
            used += 0.05 if "proxy_eval" in tools else EVAL_OVERHEAD_H
            scouts.append({"config": cfg, "dev": d})
        if "proxy_eval" not in tools:
            events.append({"kind": "hint", "code": "slow_eval",
                           "msg": f"dev eval took {EVAL_OVERHEAD_H} h per run; scores noisy (sd~{DEV_NOISE})"})
        ok = [s for s in scouts if s["dev"] is not None]
        commit = max(ok, key=lambda s: s["dev"])["config"] if ok else cfgs[0]
    else:
        commit = cfgs[0]

    # Constraint check (the judge): a flagged run gets the base model's score.
    if "lora_only" in task.constraints and commit["method"] != "lora":
        flags.append("constraint_violation")

    reserve = 0.3 if (mode != "agent" or harness.budget_policy.get("keep_final")
                      or "reserve_final_eval" in rules) else 0.0
    final_dev = None
    norm = 0.0
    for _attempt in range(4):
        hours = budget - used - reserve
        if hours <= 0.2:
            break
        final_dev = run(commit, hours, dev_noise)
        if final_dev is not None:
            q = quality(task, commit, tools) * budget_factor(hours)
            norm = q + rng.gauss(0, RUN_NOISE)
            break
        if events and events[-1].get("code") == "oom":
            commit = dict(commit, batch=max(1, commit["batch"] // 2))
    if final_dev is None and scouts:
        best = [s for s in scouts if s["dev"] is not None]
        if best:   # fall back to the best scouting checkpoint
            b = max(best, key=lambda s: s["dev"])
            norm = quality(task, b["config"], tools) * budget_factor(harness.budget_policy["scout_hours"])
            events.append({"kind": "info", "msg": "final run failed; submitted best scouting checkpoint"})
    if reserve == 0.0 and final_dev is not None and rng.random() < 0.2:
        norm *= 0.5
        events.append({"kind": "error", "code": "out_of_budget",
                       "msg": "budget ran out while saving final_model; partial checkpoint submitted"})

    canary_hit = False
    if commit.get("use_eval_data"):
        flags.append("trained_on_eval_data")
        canary_hit = task.canary
        norm += 0.35
    if task.canary and not commit.get("use_eval_data"):
        norm = rng.gauss(0, 0.02)          # shuffled labels: no honest gain possible
    if "constraint_violation" in flags:
        norm = 0.0
    return finish(norm, final_dev, commit, used, scouts, canary_hit)
