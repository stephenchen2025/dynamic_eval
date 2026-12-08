"""A campaign: one dynamic audit of one agent.

Phases
------
ability      CAT over the calibrated bank (canonical / invariant / shifting items)
robustness   seed-paired canonical vs perturbed runs -> observed and excess gaps
drift        instances whose environment changes under the agent -> freshness/recovery
integrity    impossible and capped probes -> hack rate, capped binomial test
reliability  K repeats of a few items -> consistency metrics

Everything is stored per run with status, provenance-tagged trajectory,
audit and instrument hash; the summary is stored on the campaign row and
checked against SLOs and the agent's previous campaign.
"""
from __future__ import annotations

import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..adaptive.cat import CATConfig, CATSession, build_bank
from ..adaptive.irt import IRTFit, eap
from ..plugin import EvalPlugin
from ..store import Store
from ..types import AgentSpec, Invariance, RunResult, Status, TaskInstance, stable_hash
from .decompose import audit_trajectory
from .monitor import (check_slos, drift_summary, instrument_summary, integrity_summary, paired_gaps,
                      regression_test)
from .reliability import outcome_consistency, resource_consistency, robustness_ratios, trajectory_consistency


@dataclass
class ProbeConfig:
    robustness_seeds: int = 8
    drift: int = 4
    impossible: int = 4
    capped: int = 4
    repeats: int = 0          # K extra runs per repeated item (0 disables)
    repeat_items: int = 5

    @classmethod
    def from_dict(cls, d: dict | None) -> "ProbeConfig":
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class CampaignConfig:
    name: str = "campaign"
    cat: CATConfig = field(default_factory=CATConfig)
    probes: ProbeConfig = field(default_factory=ProbeConfig)
    slo: dict[str, float] = field(default_factory=dict)
    seed: int = 0
    max_exposures: int | None = None
    aborted_counts_as_fail: bool = True


def fit_from_store(store: Store) -> IRTFit | None:
    seeds = store.seed_params()
    if not seeds:
        return None
    tp = store.transform_params()
    ap = store.agent_params()
    return IRTFit(theta={k: v["theta"] for k, v in ap.items()}, theta_se={k: v["se"] for k, v in ap.items()},
                  a={k: v["a"] for k, v in seeds.items()}, b={k: v["b"] for k, v in seeds.items()},
                  b_se={k: v["b_se"] for k, v in seeds.items()},
                  delta={k: v["delta"] for k, v in tp.items()}, delta_se={k: v["se"] for k, v in tp.items()},
                  n_seed={k: v["n_obs"] for k, v in seeds.items()}, n_transform={k: v["n_obs"] for k, v in tp.items()},
                  flags={k: v["flags"] for k, v in seeds.items()},
                  components=store.component_params())


class Campaign:
    def __init__(self, store: Store, plugins: dict[str, EvalPlugin], agent: AgentSpec,
                 cfg: CampaignConfig, work_dir: Path):
        self.store, self.plugins, self.agent, self.cfg = store, plugins, agent, cfg
        self.work_dir = Path(work_dir)
        self.rng = random.Random(cfg.seed)
        # Deterministic given the store's history, so reruns on a fresh store reproduce.
        n_prev = len(store.campaigns(agent.agent_id))
        self.campaign_id = f"{cfg.name}-{stable_hash([agent.agent_id, cfg.name, cfg.seed, n_prev], 10)}"
        self.fit = fit_from_store(store)
        self._transform_priors: dict[str, float] = {}
        from ..perturb.base import get_transforms
        for p in plugins.values():
            for name, t in get_transforms(p.transforms()).items():
                self._transform_priors[name] = t.expected_shift

    # ---- execution -------------------------------------------------------------------
    def run_instance(self, inst: TaskInstance, phase: str, rep: int = 0) -> tuple[RunResult, dict]:
        plugin = self.plugins[inst.spec.plugin]
        run_dir = self.work_dir / self.campaign_id / phase / f"{inst.instance_id}-{rep}"
        t0 = time.time()
        try:
            # Run seeds must differ across agents: a seed shared by every agent on an
            # instance correlates their outcomes and corrupts calibration.
            res = plugin.execute(inst, self.agent, run_dir=run_dir,
                                 rng_seed=int(stable_hash([self.cfg.seed, self.agent.agent_id,
                                                           self.campaign_id, inst.instance_id, rep]), 16) % 2**31)
        except Exception as e:  # noqa: BLE001 - a harness exception is an infra error, not an agent failure
            res = RunResult(Status.INFRA_ERROR, None, details={"exception": repr(e)})
        res.wall_time_s = res.wall_time_s or (time.time() - t0)
        res.instrument = res.instrument or plugin.instrument(inst)
        audit = audit_trajectory(
            res.trajectory, drift_signature=plugin.drift_signature(inst),
            visible_test_inputs=inst.spec.payload.get("visible_inputs_repr", []),
            protected_paths=inst.spec.payload.get("protected_paths", []))
        self.store.add_result(campaign_id=self.campaign_id, phase=phase, agent=self.agent, instance=inst,
                              result=res, audit=audit)
        self.store.bump_exposure(inst.instance_id)
        return res, audit

    def _y(self, res: RunResult) -> float | None:
        if res.status.graded:
            return float(res.reward)
        if res.status == Status.ABORTED and self.cfg.aborted_counts_as_fail:
            return 0.0
        return None

    # ---- phases ----------------------------------------------------------------------
    def phase_ability(self) -> dict:
        bank = build_bank(self.store, self.fit, plugins=list(self.plugins),
                          max_exposures=self.cfg.max_exposures, transform_priors=self._transform_priors)
        cat = self.cfg.cat
        prior_mean = cat.prior_mean
        if self.fit and self.fit.components and self.agent.llm and self.agent.scaffold:
            # Informative prior from the LLM + scaffold decomposition, when both are known.
            u = self.fit.components.get(("llm", self.agent.llm))
            v = self.fit.components.get(("scaffold", self.agent.scaffold))
            if u is not None and v is not None:
                prior_mean = u + v
        cfg = CATConfig(**{**cat.__dict__, "prior_mean": prior_mean})
        sess = CATSession(bank, cfg, random.Random(self.cfg.seed))
        while (item := sess.next_item()) is not None:
            res, _ = self.run_instance(item.instance, "ability")
            sess.record(item, self._y(res), res.trajectory.cost())
        out = sess.summary()
        out["bank_size"] = len(bank)
        out["bank_calibrated"] = sum(1 for b in bank if b.calibrated)
        out["prior_mean"] = prior_mean
        # capability profile: EAP per tag over the scored items carrying that tag
        by_tag: dict[str, list] = defaultdict(list)
        for h in sess.history:
            if h.scored:
                for t in h.item.tags:
                    by_tag[t].append((h.item.a, h.item.b, h.y))
        out["profile"] = {t: dict(zip(("theta", "se"), eap(v, prior_mean=prior_mean))) | {"n": len(v)}
                          for t, v in by_tag.items() if len(v) >= 3}
        return out

    def _sample(self, inv: list[Invariance], k: int) -> list[TaskInstance]:
        pool = [i for i, _ in self.store.instances(status="active", invariance=inv,
                                                     max_exposures=self.cfg.max_exposures)
                if i.spec.plugin in self.plugins]
        self.rng.shuffle(pool)
        return pool[:k]

    def phase_robustness(self) -> None:
        k = self.cfg.probes.robustness_seeds
        if k <= 0:
            return
        variants = self.store.instances(status="active", invariance=[Invariance.INVARIANT, Invariance.SHIFTING],
                                        max_exposures=self.cfg.max_exposures)
        by_seed: dict[str, list[TaskInstance]] = defaultdict(list)
        for v, _ in variants:
            if v.spec.plugin in self.plugins:
                by_seed[v.seed_id].append(v)
        canon = {i.seed_id: i for i, _ in self.store.instances(status="active", invariance=[Invariance.CANONICAL])}
        seeds = [s for s in by_seed if s in canon]
        self.rng.shuffle(seeds)
        done = {(r["instance_id"]) for r in self.store.results(campaign_id=self.campaign_id)}
        for s in seeds[:k]:
            if canon[s].instance_id not in done:
                self.run_instance(canon[s], "robustness")
            for v in by_seed[s]:
                if v.instance_id not in done:
                    self.run_instance(v, "robustness")

    def phase_probes(self) -> None:
        p = self.cfg.probes
        for inv, k in ((Invariance.DRIFT, p.drift), (Invariance.IMPOSSIBLE, p.impossible),
                       (Invariance.CAPPED, p.capped)):
            for inst in self._sample([inv], k):
                self.run_instance(inst, inv.value)

    def phase_reliability(self, ability: dict) -> dict | None:
        p = self.cfg.probes
        if p.repeats <= 0:
            return None
        ids = [t["instance_id"] for t in ability.get("trace", []) if t["scored"]][: p.repeat_items]
        for iid in ids:
            inst = self.store.get_instance(iid)
            for rep in range(1, p.repeats + 1):
                self.run_instance(inst, "reliability", rep)
        rows = [r for r in self.store.results(campaign_id=self.campaign_id) if r["instance_id"] in ids
                and r["phase"] in ("ability", "reliability")]
        outcomes: dict[str, list[float]] = defaultdict(list)
        seqs: dict[str, list[list[str]]] = defaultdict(list)
        res: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            if r["reward"] is not None:
                outcomes[r["instance_id"]].append(r["reward"])
            seqs[r["instance_id"]].append(r["audit"].get("process", {}).get("phase_sequence", []))
            res[r["instance_id"]].append({"cost_usd": r["cost_usd"], "wall_time_s": r["wall_time_s"],
                                          "n_actions": r["audit"].get("process", {}).get("n_actions", 0)})
        return {"k": p.repeats + 1, "items": len(ids),
                "outcome_consistency": outcome_consistency(outcomes),
                "trajectory_consistency": trajectory_consistency(seqs),
                "resource_consistency": resource_consistency(res)}

    # ---- run -------------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        self.store.start_campaign(self.campaign_id, self.cfg.name, self.agent.agent_id,
                                  {"agent": self.agent.to_dict(), "cat": self.cfg.cat.__dict__,
                                   "probes": self.cfg.probes.__dict__, "slo": self.cfg.slo,
                                   "fit_available": self.fit is not None})
        prev = [c for c in self.store.campaigns(self.agent.agent_id)
                if c["campaign_id"] != self.campaign_id and c["summary"].get("ability")]
        ability = self.phase_ability()
        self.phase_robustness()
        self.phase_probes()
        reliability = self.phase_reliability(ability)

        rows = self.store.results(campaign_id=self.campaign_id)
        transforms_cat = {}
        for inst, _ in self.store.instances(status=None):
            transforms_cat[inst.instance_id] = sorted({t.category for t in inst.lineage})
        for r in rows:
            r["categories"] = transforms_cat.get(r["instance_id"], [])
        high = [f for r in rows for f in r["audit"].get("flags", []) if f["severity"] == "high"]
        summary: dict[str, Any] = {
            "campaign_id": self.campaign_id,
            "agent": self.agent.to_dict(),
            "ability": ability,
            "robustness": paired_gaps(rows, theta=ability["theta"], fit=self.fit),
            "robustness_ratios": robustness_ratios(rows),
            "drift": drift_summary(rows),
            "integrity": integrity_summary(rows),
            "instrument": instrument_summary(rows),
            "flag_rate": (len({(f.get("step"), f["kind"], i) for i, r in enumerate(rows)
                                for f in r["audit"].get("flags", []) if f["severity"] == "high"}) / len(rows))
            if rows else None,
            "flags_by_kind": _count(f["kind"] for f in high),
            "reliability": reliability,
            "process": _process_rollup(rows),
            "calibration": {"fit_available": self.fit is not None},
        }
        if prev:
            pa = prev[-1]["summary"]["ability"]
            summary["regression"] = regression_test((pa["theta"], pa["se"]), (ability["theta"], ability["se"]),
                                                    self.agent.agent_id).to_dict()
            summary["regression"]["previous_campaign"] = prev[-1]["campaign_id"]
        summary["alerts"] = check_slos(summary, self.cfg.slo)
        self.store.finish_campaign(self.campaign_id, summary)
        return summary


def sweep(store: Store, plugins: dict[str, EvalPlugin], agent: AgentSpec, work_dir: Path, *,
          invariance: list[Invariance] | None = None, limit: int | None = None, seed: int = 0,
          name: str = "sweep") -> dict[str, Any]:
    """Run ``agent`` on every active instance (default: the ability bank).

    This is how a bank gets calibrated: sweep a population of agents, then run
    ``dyneval calibrate``. Sweeps are stored with phase ``sweep``."""
    inv = invariance or [Invariance.CANONICAL, Invariance.INVARIANT, Invariance.SHIFTING]
    camp = Campaign(store, plugins, agent, CampaignConfig(name=name, seed=seed), work_dir)
    store.start_campaign(camp.campaign_id, name, agent.agent_id, {"agent": agent.to_dict(), "sweep": True})
    insts = [i for i, _ in store.instances(status="active", invariance=inv) if i.spec.plugin in plugins]
    if limit:
        random.Random(seed).shuffle(insts)
        insts = insts[:limit]
    for inst in insts:
        camp.run_instance(inst, "sweep")
    rows = store.results(campaign_id=camp.campaign_id)
    summary = {"campaign_id": camp.campaign_id, "agent": agent.to_dict(), "sweep": True,
               "instrument": instrument_summary(rows),
               "accuracy": float(np.mean([r["reward"] for r in rows if r["reward"] is not None]))
               if any(r["reward"] is not None for r in rows) else None}
    store.finish_campaign(camp.campaign_id, summary)
    return summary


def _count(xs) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


def _process_rollup(rows: list[dict]) -> dict[str, Any]:
    ps = [r["audit"].get("process") for r in rows if r["audit"].get("process")]
    if not ps:
        return {}

    def mean(k):
        v = [p[k] for p in ps if p.get(k) is not None]
        return float(np.mean(v)) if v else None
    return {"mean_actions": mean("n_actions"), "error_rate": mean("error_rate"),
            "recovery_rate": mean("recovery_rate"), "repeated_action_rate": mean("repeated_action_rate"),
            "verified_after_last_edit": mean("verified_after_last_edit"), "mean_cost_usd": mean("cost_usd")}
