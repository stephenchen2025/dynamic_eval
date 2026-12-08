"""Computerized adaptive testing over a calibrated instance bank.

Selection follows the evidence in Fluid Benchmarking (Hofmann 2025) and ATLAS
(Li 2025): maximum Fisher information at the current ability estimate, made
less predictable by *randomesque* choice among the top-k, with EAP ability
updates, SE-based stopping between a minimum and maximum test length, and a
per-instance exposure cap. Further constraints:

* at most one instance per seed per session, so variants of one task do not
  stack correlated evidence;
* optional content balancing (Kingsbury-Zara: serve the tag furthest below its
  target share);
* items whose seed is flagged ``low_discrimination``/``low_point_biserial`` are
  excluded;
* uncalibrated items (new seeds or transforms) are *pretested* at a small rate:
  administered and stored for the next calibration, but not used for theta.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from ..store import Store
from ..types import Invariance, TaskInstance
from .irt import IRTFit, eap, item_information

EXCLUDE_FLAGS = {"low_discrimination", "low_point_biserial"}


@dataclass
class BankItem:
    instance: TaskInstance
    a: float
    b: float
    calibrated: bool
    exposures: int = 0

    @property
    def tags(self) -> tuple[str, ...]:
        return (self.instance.spec.plugin,) + tuple(self.instance.spec.tags)


@dataclass
class CATConfig:
    min_items: int = 10
    max_items: int = 40
    target_se: float = 0.3
    randomesque_k: int = 5
    max_exposures: int | None = None
    content_balance: dict[str, float] | None = None
    pretest_rate: float = 0.1
    max_pretest: int = 5
    prior_mean: float = 0.0
    prior_sd: float = 1.0
    one_per_seed: bool = True
    max_cost_usd: float | None = None

    @classmethod
    def from_dict(cls, d: dict | None) -> "CATConfig":
        d = dict(d or {})
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class Administered:
    item: BankItem
    y: float | None          # None: ungraded / infra error (excluded from theta)
    scored: bool
    theta_after: float
    se_after: float


@dataclass
class CATSession:
    bank: list[BankItem]
    cfg: CATConfig = field(default_factory=CATConfig)
    rng: random.Random = field(default_factory=lambda: random.Random(0))
    history: list[Administered] = field(default_factory=list)
    cost_usd: float = 0.0

    def __post_init__(self):
        self.theta, self.se = self.cfg.prior_mean, self.cfg.prior_sd
        self._used_seeds: set[str] = set()
        self._used_items: set[str] = set()

    # ---- state ----------------------------------------------------------------------
    @property
    def n_scored(self) -> int:
        return sum(1 for h in self.history if h.scored)

    @property
    def n_pretest(self) -> int:
        return sum(1 for h in self.history if not h.item.calibrated)

    def done(self) -> tuple[bool, str]:
        n = self.n_scored
        if n >= self.cfg.max_items:
            return True, "max_items"
        if n >= self.cfg.min_items and self.se <= self.cfg.target_se:
            return True, "target_se"
        if self.cfg.max_cost_usd is not None and self.cost_usd >= self.cfg.max_cost_usd:
            return True, "budget"
        if not self._candidates(calibrated=True) and not self._candidates(calibrated=False):
            return True, "bank_exhausted"
        return False, ""

    # ---- selection ------------------------------------------------------------------
    def _candidates(self, *, calibrated: bool) -> list[BankItem]:
        out = []
        for it in self.bank:
            if it.calibrated != calibrated or it.instance.instance_id in self._used_items:
                continue
            if self.cfg.one_per_seed and it.instance.seed_id in self._used_seeds:
                continue
            if self.cfg.max_exposures is not None and it.exposures >= self.cfg.max_exposures:
                continue
            out.append(it)
        return out

    def _balance(self, cands: list[BankItem]) -> list[BankItem]:
        targets = self.cfg.content_balance
        if not targets:
            return cands
        scored = [h.item for h in self.history if h.scored]
        n = max(len(scored), 1)
        deficits = []
        for tag, share in targets.items():
            achieved = sum(1 for it in scored if tag in it.tags) / n
            deficits.append((share - achieved, tag))
        for _, tag in sorted(deficits, reverse=True):
            sub = [c for c in cands if tag in c.tags]
            if sub:
                return sub
        return cands

    def next_item(self) -> BankItem | None:
        if self.done()[0]:
            return None
        pre = self._candidates(calibrated=False)
        if (pre and self.n_pretest < self.cfg.max_pretest
                and self.rng.random() < self.cfg.pretest_rate):
            return self.rng.choice(pre)
        cands = self._balance(self._candidates(calibrated=True))
        if not cands:
            return self.rng.choice(pre) if pre and self.n_pretest < self.cfg.max_pretest else None
        info = item_information(self.theta, np.array([c.a for c in cands]), np.array([c.b for c in cands]))
        order = np.argsort(-info)[: max(1, self.cfg.randomesque_k)]
        return cands[int(self.rng.choice(list(order)))]

    def record(self, item: BankItem, y: float | None, cost_usd: float = 0.0) -> None:
        self._used_items.add(item.instance.instance_id)
        self._used_seeds.add(item.instance.seed_id)
        self.cost_usd += cost_usd
        scored = y is not None and item.calibrated
        if scored:
            obs = [(h.item.a, h.item.b, h.y) for h in self.history if h.scored]
            obs.append((item.a, item.b, float(y)))
            self.theta, self.se = eap(obs, prior_mean=self.cfg.prior_mean, prior_sd=self.cfg.prior_sd)
        self.history.append(Administered(item, y, scored, self.theta, self.se))

    def summary(self) -> dict:
        return {"theta": self.theta, "se": self.se, "n_scored": self.n_scored,
                "n_pretest": self.n_pretest,
                "n_unscored": sum(1 for h in self.history if h.y is None),
                "stop_reason": self.done()[1], "cost_usd": self.cost_usd,
                "trace": [{"instance_id": h.item.instance.instance_id, "seed_id": h.item.instance.seed_id,
                           "a": h.item.a, "b": h.item.b, "y": h.y, "scored": h.scored,
                           "theta": h.theta_after, "se": h.se_after} for h in self.history]}


def build_bank(store: Store, fit: IRTFit | None, *, plugins: list[str] | None = None,
               max_exposures: int | None = None, cold_b: dict[str, float] | None = None,
               transform_priors: dict[str, float] | None = None) -> list[BankItem]:
    """Bank of ability-measuring instances (canonical, invariant, shifting)."""
    abil = [Invariance.CANONICAL, Invariance.INVARIANT, Invariance.SHIFTING]
    out: list[BankItem] = []
    for inst, exp in store.instances(status="active", invariance=abil, max_exposures=max_exposures):
        if plugins and inst.spec.plugin not in plugins:
            continue
        if fit is not None and set(fit.flags.get(inst.seed_id, [])) & EXCLUDE_FLAGS:
            continue
        prior_b = (cold_b or {}).get(inst.seed_id, inst.spec.difficulty_prior or 0.0)
        if fit is None:
            a, b, cal = 1.0, prior_b, False
        else:
            a, b, cal = fit.item_params(inst.seed_id, inst.transform_names, cold_b=prior_b,
                                        transform_priors=transform_priors)
        out.append(BankItem(inst, a, b, cal, exp))
    return out
