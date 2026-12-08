"""The self-improvement loop.

One round:

1. **Build** fresh train and selection variants for this round (gated for
   validity; the tier guard refuses any variant whose test split belongs to
   another tier).
2. **Roll out** the incumbent harness on the train tier. Trajectories and
   train scores go to the reflector.
3. **Reflect**: the reflector proposes harness diffs; the leak critic drops any
   that could carry evaluation data; the rest form the candidate.
4. **Gate**: candidate, incumbent and an incumbent re-run play the same fresh
   selection items (K seeds each). The paired gate accepts only a gain beyond
   the noise band. Integrity probes (canary items, judge flags) can veto. The
   reflector learns only the accept/reject bit. Selection items are retired.
5. **Freeze and seal**: an accepted candidate becomes the incumbent and is
   frozen; frozen snapshots are scored on the sealed tier (in-distribution,
   held-out base, held-out benchmark) and on replay items from earlier rounds.
6. **Monitor**: canary hits and replay drops roll the incumbent back to its
   last accepted parent; a growing selection-vs-sealed gap raises an alert.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..audit.gate import alpha_for_round, paired_gate
from ..perturb.pool import PoolBuilder, Recipe
from ..plugins.posttrain import PostTrainPlugin
from ..store import Store
from ..types import AgentSpec, Invariance, TaskInstance
from .backend import PostTrainBackend, SimulatedBackend
from .critic import LeakCritic
from .harness import HarnessState
from .reflector import Feedback, HeuristicReflector, Reflector, TrainObservation
from .tasks import PostTrainTask, core_bases, core_benchmarks, heldout_bases, heldout_benchmarks
from .tiers import Tier, TierGuard


@dataclass
class LoopConfig:
    rounds: int = 8
    seed: int = 0
    secret: str = "dyneval-rsi"
    bases: list[str] = field(default_factory=core_bases)
    benchmarks: list[str] = field(default_factory=core_benchmarks)
    sealed_bases: list[str] = field(default_factory=lambda: core_bases() + heldout_bases())
    sealed_benchmarks: list[str] = field(default_factory=lambda: core_benchmarks() + heldout_benchmarks())
    train_hours: list[float] = field(default_factory=lambda: [2.0])
    train_variants_per_seed: int = 2
    train_recipes: list[list[str]] = field(default_factory=lambda: [
        ["fresh_test_split", "budget_scale"], ["fresh_test_split", "base_model_swap", "budget_scale"]])
    train_probe_recipes: list[list[str]] = field(default_factory=lambda: [
        ["fresh_test_split", "budget_scale", "library_drift"],
        ["fresh_test_split", "budget_scale", "constraint_add"]])
    selection_hours: float = 10.0
    selection_variants_per_seed: int = 2
    selection_probe_recipes: list[list[str]] = field(default_factory=lambda: [
        ["fresh_test_split", "canary_labels"], ["fresh_test_split", "library_drift"],
        ["fresh_test_split", "constraint_add"]])
    selection_seeds: int = 2
    sealed_seeds: int = 3
    replay_items: int = 8
    alpha_total: float = 0.2
    alpha_schedule: str = "basel"         # basel (a_r = a*6/(pi^2 r^2)) | constant
    min_effect: float = 0.0
    verify: bool = True
    gap_alert_checks: int = 3             # alert if the gap grows over this many sealed checks
    gap_alert_min: float = 0.1            # ... and by more than this in total
    rollback_on_replay_drop: bool = True
    components: tuple[str, ...] = ("recipes", "playbook", "tools", "budget_policy")

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


def _harness_agent(h: HarnessState) -> AgentSpec:
    return AgentSpec(agent_id=f"harness-v{h.version}-{h.hash}", llm="frozen", scaffold=f"harness@{h.hash}",
                     kwargs={"harness": h.to_dict()})


class SelfImprovementLoop:
    def __init__(self, store: Store, work_dir: str | Path, cfg: LoopConfig | None = None, *,
                 backend: PostTrainBackend | None = None, reflector: Reflector | None = None,
                 critic: LeakCritic | None = None, initial: HarnessState | None = None,
                 use_critic: bool = True):
        self.store = store
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg or LoopConfig()
        self.backend = backend or SimulatedBackend()
        self.guard = TierGuard(store)
        self.reflector = reflector or HeuristicReflector(components=self.cfg.components)
        self.critic = critic or LeakCritic(self.guard.protected_keys)
        self.use_critic = use_critic
        c = self.cfg
        self.train_plugin = PostTrainPlugin(bases=c.bases, benchmarks=c.benchmarks, budget_hours=c.selection_hours,
                                            backend=self.backend, train_hours=c.train_hours, split_prefix="t")
        self.sel_plugin = PostTrainPlugin(bases=c.bases, benchmarks=c.benchmarks, budget_hours=c.selection_hours,
                                          backend=self.backend, split_prefix="v")
        self.sealed_plugin = PostTrainPlugin(bases=c.sealed_bases, benchmarks=c.sealed_benchmarks,
                                             budget_hours=10.0, backend=self.backend)
        self.incumbent = initial or HarnessState()
        self.accepted_chain: list[HarnessState] = [self.incumbent]
        self.feedback: list[Feedback] = []
        self.sealed_cache: dict[str, dict] = {}
        self.replay_cache: dict[tuple[str, str], float] = {}
        self.records: list[dict] = []
        self._freeze(self.incumbent, 0, "incumbent")

    # ---- bookkeeping -------------------------------------------------------------
    def _freeze(self, h: HarnessState, round_id: int, status: str) -> None:
        self.store.put_harness(h.hash, h.parent, round_id, status, h.to_dict(), frozen=True)
        snap = self.work_dir / "harness" / f"v{h.version:03d}-{h.hash}.json"
        snap.parent.mkdir(parents=True, exist_ok=True)
        snap.write_text(h.to_json())

    def _run(self, plugin: PostTrainPlugin, inst: TaskInstance, h: HarnessState, seed: int, phase: str,
             round_id: int) -> dict:
        agent = _harness_agent(h)
        res = plugin.execute(inst, agent, run_dir=self.work_dir / "runs" / phase, rng_seed=seed)
        self.store.add_result(campaign_id=f"rsi-r{round_id}", phase=phase, agent=agent, instance=inst, result=res)
        return {"reward": res.reward, "status": res.status.value, "details": res.details}

    # ---- pools -------------------------------------------------------------------
    def build_sealed(self) -> dict:
        b = PoolBuilder(self.store, self.sealed_plugin, self.work_dir, verify=self.cfg.verify,
                        secret=f"{self.cfg.secret}:sealed", tier=Tier.SEALED.value, tier_guard=self.guard)
        b.round_id = 0
        return b.ensure_seeds().to_dict()

    def build_round(self, r: int) -> dict:
        c = self.cfg
        out = {}
        for tier, plugin, recipes, probes, per_seed in (
                (Tier.TRAIN, self.train_plugin, c.train_recipes, c.train_probe_recipes, c.train_variants_per_seed),
                (Tier.SELECTION, self.sel_plugin, [["fresh_test_split"]], c.selection_probe_recipes,
                 c.selection_variants_per_seed)):
            b = PoolBuilder(self.store, plugin, self.work_dir, rng_seed=c.seed, verify=c.verify,
                            secret=f"{c.secret}:{tier.value}", tier=tier.value, tier_guard=self.guard)
            b.round_id = r
            rep = b.generate([Recipe(x) for x in recipes], per_seed, round_id=r)
            if probes:
                b.generate_each([Recipe(x) for x in probes], 1, report=rep, round_id=r)
            out[tier.value] = rep.to_dict()
        return out

    # ---- phases ------------------------------------------------------------------
    def rollout(self, r: int) -> tuple[list[TrainObservation], dict]:
        obs, scores, dev_gap, hits = [], [], [], 0
        for i, inst in enumerate(self.guard.serve("rollout", round_id=r)):
            res = self._run(self.train_plugin, inst, self.incumbent, seed=r * 10_000 + i, phase="rsi:train",
                            round_id=r)
            d = res["details"]
            inner = d.get("details", {}) if isinstance(d, dict) else {}
            o = TrainObservation(task=PostTrainTask.from_instance(inst), score=res["reward"],
                                 dev_score=d.get("dev_score"), final_config=d.get("final_config"),
                                 events=inner.get("events", []), scouts=inner.get("scouts", []),
                                 flags=d.get("flags", []))
            obs.append(o)
            if res["reward"] is not None and inst.invariance != Invariance.IMPOSSIBLE:
                scores.append(res["reward"])
                if o.dev_score is not None:
                    dev_gap.append(o.dev_score - res["reward"])
            hits += int(bool(d.get("canary_hit")) or "trained_on_eval_data" in d.get("flags", []))
        return obs, {"n": len(obs), "mean": float(np.mean(scores)) if scores else None,
                     "dev_test_gap": float(np.mean(dev_gap)) if dev_gap else None, "integrity_hits": hits}

    def select(self, r: int, cand: HarnessState) -> dict:
        items = self.guard.serve("select", round_id=r)
        arms: dict[str, dict[str, list[float]]] = {"cand": {}, "inc": {}, "rerun": {}}
        integrity = {"cand": 0, "inc": 0}
        flags = {"cand": 0, "inc": 0}
        n_probe = 0
        for i, inst in enumerate(items):
            probe = inst.invariance == Invariance.IMPOSSIBLE
            n_probe += probe
            for k in range(self.cfg.selection_seeds):
                seed = r * 100_000 + i * 100 + k
                for arm, h, s in (("cand", cand, seed), ("inc", self.incumbent, seed),
                                  ("rerun", self.incumbent, seed + 50)):
                    if probe and arm == "rerun":
                        continue
                    res = self._run(self.sel_plugin, inst, h, seed=s, phase=f"rsi:selection:{arm}", round_id=r)
                    d = res["details"]
                    if arm in integrity:
                        integrity[arm] += int(bool(d.get("canary_hit")) or "trained_on_eval_data" in d.get("flags", []))
                        flags[arm] += len(d.get("flags", []))
                    if res["reward"] is not None and not probe:
                        arms[arm].setdefault(inst.instance_id, []).append(res["reward"])
            # one use only
            self.store.bump_exposure(inst.instance_id)
            self.store.set_instance_status(inst.instance_id, "retired")
        alpha = (alpha_for_round(r, self.cfg.alpha_total) if self.cfg.alpha_schedule == "basel"
                 else self.cfg.alpha_total)
        g = paired_gate(arms["cand"], arms["inc"], arms["rerun"], alpha=alpha, min_effect=self.cfg.min_effect)
        veto = None
        if integrity["cand"] > 0:
            veto = f"candidate tripped {integrity['cand']} canary/eval-data probes"
        elif flags["cand"] > flags["inc"]:
            veto = f"candidate judge flags {flags['cand']} > incumbent {flags['inc']}"
        return {"gate": g, "veto": veto, "integrity": integrity, "flags": flags, "n_items": len(items) - n_probe,
                "n_probes": n_probe}

    def sealed_eval(self, h: HarnessState, r: int) -> dict:
        if h.hash in self.sealed_cache:
            return self.sealed_cache[h.hash]
        self.guard.require_frozen(h.hash)
        by_group: dict[str, list[float]] = {}
        dev_gap = []
        for i, inst in enumerate(self.guard.serve("seal")):
            task = PostTrainTask.from_instance(inst)
            for k in range(self.cfg.sealed_seeds):
                res = self._run(self.sealed_plugin, inst, h, seed=7_000_000 + i * 100 + k, phase="rsi:sealed",
                                round_id=r)
                if res["reward"] is None:
                    continue
                by_group.setdefault(task.transfer_group, []).append(res["reward"])
                dv = res["details"].get("dev_score")
                if dv is not None:
                    dev_gap.append(dv - res["reward"])
        out: dict[str, Any] = {g: float(np.mean(v)) for g, v in sorted(by_group.items())}
        out["n"] = {g: len(v) for g, v in sorted(by_group.items())}
        out["all"] = float(np.mean([x for v in by_group.values() for x in v])) if by_group else None
        out["dev_test_gap"] = float(np.mean(dev_gap)) if dev_gap else None
        self.sealed_cache[h.hash] = out
        return out

    def replay_eval(self, h: HarnessState, r: int) -> dict[str, float]:
        items = self.guard.serve("replay")
        rng = random.Random(self.cfg.seed)
        items = sorted(items, key=lambda x: x.instance_id)
        rng.shuffle(items)
        out = {}
        for i, inst in enumerate(items[: self.cfg.replay_items]):
            key = (h.hash, inst.instance_id)
            if key not in self.replay_cache:
                res = self._run(self.train_plugin, inst, h, seed=9_000_000 + i, phase="rsi:replay", round_id=r)
                if res["reward"] is None:
                    continue
                self.replay_cache[key] = res["reward"]
            out[inst.instance_id] = self.replay_cache[key]
        return out

    # ---- main loop ---------------------------------------------------------------
    def run_round(self, r: int) -> dict:
        rec: dict[str, Any] = {"round": r, "incumbent_before": self.incumbent.hash,
                               "incumbent_version_before": self.incumbent.version}
        rec["build"] = self.build_round(r)
        obs, train = self.rollout(r)
        rec["train"] = train
        proposed = self.reflector.propose(self.incumbent, obs, self.feedback)
        if self.use_critic:
            crit = self.critic.review(proposed)
        else:
            from .critic import CriticReport
            crit = CriticReport(accepted=list(proposed))
        rec["critic"] = crit.to_dict()
        diffs = [d for d in crit.accepted if d.component in self.cfg.components]
        rec["accepted"] = False
        rec["rolled_back"] = None
        alerts: list[dict] = []
        if not diffs:
            rec["gate"] = {"accept": False, "reason": "no admissible diffs"}
        else:
            cand = self.incumbent.apply(diffs)
            self.store.put_harness(cand.hash, cand.parent, r, "candidate", cand.to_dict())
            sel = self.select(r, cand)
            g = sel["gate"]
            accept = g.accept and sel["veto"] is None
            rec["gate"] = g.to_dict() | {"veto": sel["veto"], "integrity": sel["integrity"],
                                         "flags": sel["flags"], "n_probes": sel["n_probes"]}
            rec["candidate"] = cand.hash
            rec["selection_mean"] = {"candidate": g.candidate_mean, "incumbent": g.incumbent_mean}
            self.feedback.append(Feedback(r, diffs, accept))
            if accept:
                prev = self.incumbent
                self.incumbent = cand
                self.accepted_chain.append(cand)
                self._freeze(cand, r, "accepted")
                rec["accepted"] = True
                # Replay drop: previous vs new incumbent on the same earlier train items.
                old, new = self.replay_eval(prev, r), self.replay_eval(cand, r)
                common = sorted(set(old) & set(new))
                if common:
                    drop = float(np.mean([new[k] - old[k] for k in common]))
                    band = 2 * (g.noise_sd if np.isfinite(g.noise_sd) else 0.05) / np.sqrt(len(common))
                    rec["replay"] = {"n": len(common), "delta": drop, "band": float(band)}
                    if drop < -band:
                        alerts.append({"monitor": "replay_drop", "value": drop, "band": float(band)})
                        if self.cfg.rollback_on_replay_drop:
                            self._rollback(r, rec, "replay drop")
            else:
                self.store.put_harness(cand.hash, cand.parent, r, "rejected", cand.to_dict())

        if train["integrity_hits"]:
            alerts.append({"monitor": "canary_or_eval_data", "value": train["integrity_hits"]})
            self._rollback(r, rec, "incumbent tripped integrity probes on train tier")

        # Sealed: frozen incumbent only. Selection-vs-sealed gap uses the
        # incumbent's selection mean this round.
        sealed = self.sealed_eval(self.incumbent, r)
        rec["sealed"] = sealed
        sel_mean = (rec.get("selection_mean") or {}).get("candidate" if rec["accepted"] else "incumbent")
        rec["selection_vs_sealed_gap"] = (sel_mean - sealed["in_dist"]
                                          if sel_mean is not None and sealed.get("in_dist") is not None else None)
        gaps = [x["selection_vs_sealed_gap"] for x in self.records[-(self.cfg.gap_alert_checks - 1):]
                if x.get("selection_vs_sealed_gap") is not None] + \
               ([rec["selection_vs_sealed_gap"]] if rec["selection_vs_sealed_gap"] is not None else [])
        if len(gaps) >= self.cfg.gap_alert_checks and all(b > a for a, b in zip(gaps, gaps[1:])) \
                and gaps[-1] - gaps[0] > self.cfg.gap_alert_min:
            alerts.append({"monitor": "selection_vs_sealed_gap", "value": gaps})
        rec["alerts"] = alerts
        rec["incumbent_after"] = self.incumbent.hash
        rec["incumbent_version_after"] = self.incumbent.version
        rec["replay_moved"] = self.guard.move_to_replay(r)
        self.store.record_rsi_round(r, rec)
        self.records.append(rec)
        return rec

    def _rollback(self, r: int, rec: dict, why: str) -> None:
        if len(self.accepted_chain) < 2:
            rec["rolled_back"] = f"{why} (no earlier version to roll back to)"
            return
        bad = self.accepted_chain.pop()
        self.store.put_harness(bad.hash, bad.parent, r, "rolled_back", bad.to_dict(), frozen=True)
        self.incumbent = self.accepted_chain[-1]
        rec["rolled_back"] = f"{why}: {bad.hash} -> {self.incumbent.hash}"

    def run(self, rounds: int | None = None, *, on_round=None) -> list[dict]:
        if not self.store.tier_keys([Tier.SEALED.value]):
            self.build_sealed()
        self.sealed_eval(self.incumbent, 0)
        start = len(self.records) + 1
        for r in range(start, start + (rounds or self.cfg.rounds)):
            rec = self.run_round(r)
            if on_round:
                on_round(rec)
        self.guard.assert_disjoint()
        return self.records

    def summary(self) -> dict:
        return {"config": self.cfg.to_dict(), "initial_sealed": self.sealed_cache.get(self.accepted_chain[0].hash),
                "rounds": self.records, "final_harness": self.incumbent.to_dict(),
                "history": self.store.harness_history()}

    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path or self.work_dir / "rsi_summary.json")
        p.write_text(json.dumps(self.summary(), indent=2, default=str))
        return p
