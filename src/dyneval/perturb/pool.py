"""Instance pool: generate fresh variants, gate them for validity, track exposure."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..plugin import EvalPlugin
from ..store import Store
from ..types import TaskInstance, stable_hash
from .base import NotApplicable, Transform, apply_chain, get_transforms


@dataclass
class Recipe:
    chain: list[str]
    weight: float = 1.0

    @classmethod
    def parse(cls, d: dict | list | str) -> "Recipe":
        if isinstance(d, str):
            return cls([d])
        if isinstance(d, list):
            return cls(list(d))
        return cls(list(d["chain"]), float(d.get("weight", 1.0)))


@dataclass
class BuildReport:
    seeds: int = 0
    generated: int = 0
    valid: int = 0
    duplicates: int = 0
    not_applicable: int = 0
    invalid_reasons: Counter = field(default_factory=Counter)
    by_chain: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))

    def to_dict(self) -> dict[str, Any]:
        return {"seeds": self.seeds, "generated": self.generated, "valid": self.valid,
                "duplicates": self.duplicates, "not_applicable": self.not_applicable,
                "invalid_reasons": dict(self.invalid_reasons),
                "by_chain": {k: dict(v) for k, v in self.by_chain.items()}}


class PoolBuilder:
    def __init__(self, store: Store, plugin: EvalPlugin, work_dir: Path, *, rng_seed: int = 0,
                 verify: bool = True, secret: str = "", tier: str | None = None,
                 tier_guard: Any = None):
        # ``secret`` salts every variant's RNG: without it, anyone with the public code
        # and the round number can regenerate the exact variants.
        self.secret = secret
        # ``tier``/``tier_guard`` are used by the self-improvement loop: every new
        # instance is tagged with its tier, and the guard refuses (marks invalid) an
        # instance whose content key already belongs to a different tier.
        self.tier = tier
        self.tier_guard = tier_guard
        self.round_id: int | None = None
        self.store = store
        self.plugin = plugin
        self.work_dir = Path(work_dir)
        self.rng_seed = rng_seed
        self.verify_enabled = verify
        self.transforms: dict[str, Transform] = get_transforms(plugin.transforms())

    def _gate(self, inst: TaskInstance, report: BuildReport, chain_key: str) -> None:
        kw = {"tier": self.tier, "round_id": self.round_id}
        if self.tier_guard is not None:
            leak = self.tier_guard.claim(inst, self.tier)
            if leak:
                self.store.put_instance(inst, status="invalid", verify={"valid": False, "reason": leak}, **kw)
                report.invalid_reasons[leak] += 1
                report.by_chain[chain_key]["invalid"] += 1
                return
        if not self.verify_enabled:
            self.store.put_instance(inst, status="active", verify={"skipped": True}, **kw)
            report.valid += 1
            report.by_chain[chain_key]["valid"] += 1
            return
        v = self.plugin.verify(inst, run_dir=self.work_dir / "verify" / inst.instance_id)
        status = "active" if v.valid else "invalid"
        self.store.put_instance(inst, status=status,
                                verify={"valid": v.valid, "reason": v.reason, "checks": v.checks}, **kw)
        if v.valid:
            report.valid += 1
            report.by_chain[chain_key]["valid"] += 1
        else:
            report.invalid_reasons[v.reason] += 1
            report.by_chain[chain_key]["invalid"] += 1

    def _known(self, instance_id: str) -> bool:
        return self.store.db.execute("SELECT 1 FROM instances WHERE instance_id=?",
                                     (instance_id,)).fetchone() is not None

    def ensure_seeds(self, report: BuildReport | None = None) -> BuildReport:
        report = report or BuildReport()
        for spec in self.plugin.load_seeds():
            report.seeds += 1
            inst = TaskInstance.canonical(spec)
            if self._known(inst.instance_id):
                continue
            report.generated += 1
            self._gate(inst, report, "canonical")
        return report

    def generate_each(self, recipes: list[Recipe], per_recipe: int = 1, *,
                      report: BuildReport | None = None, round_id: int = 0) -> BuildReport:
        """Generate ``per_recipe`` instances for every (seed, applicable recipe) pair.
        Used for probes, where each construct should be covered on every seed it
        applies to rather than sampled."""
        report = report or BuildReport()
        for r in recipes:
            for k in range(per_recipe):
                self.generate([r], 1, report=report, round_id=round_id * 1000 + k + 1)
        return report

    def generate(self, recipes: list[Recipe], variants_per_seed: int, *,
                 report: BuildReport | None = None, round_id: int = 0) -> BuildReport:
        """Generate ``variants_per_seed`` instances per seed, sampling recipes by
        weight among those whose transforms all exist. ``round_id`` makes later
        refreshes produce new instances deterministically."""
        report = report or BuildReport()
        usable = [r for r in recipes if all(n in self.transforms for n in r.chain)]
        missing = {n for r in recipes for n in r.chain if n not in self.transforms}
        if missing:
            report.invalid_reasons[f"unknown transforms skipped: {sorted(missing)}"] += 1
        if not usable:
            return report
        seeds = self.plugin.load_seeds()
        for spec in seeds:
            # Only recipes that can apply to this seed are candidates.
            for k in range(variants_per_seed):
                rng = random.Random(int(stable_hash([self.secret, self.rng_seed, round_id, spec.seed_id, k]), 16))
                candidates = [r for r in usable
                              if all(self.transforms[n].applies_to(spec) for n in r.chain)]
                if not candidates:
                    report.not_applicable += 1
                    break
                recipe = rng.choices(candidates, weights=[r.weight for r in candidates])[0]
                key = "+".join(recipe.chain)
                try:
                    inst = apply_chain(spec, [self.transforms[n] for n in recipe.chain], rng)
                except NotApplicable:
                    report.not_applicable += 1
                    report.by_chain[key]["not_applicable"] += 1
                    continue
                if self._known(inst.instance_id):
                    report.duplicates += 1
                    continue
                report.generated += 1
                report.by_chain[key]["generated"] += 1
                self._gate(inst, report, key)
        return report


def build_pool(store: Store, plugin: EvalPlugin, work_dir: Path, recipes: list[Recipe],
               variants_per_seed: int, *, probe_recipes: list[Recipe] | None = None, probes_per_seed: int = 1,
               rng_seed: int = 0, round_id: int = 0, verify: bool = True, secret: str = "") -> BuildReport:
    b = PoolBuilder(store, plugin, work_dir, rng_seed=rng_seed, verify=verify, secret=secret)
    rep = b.ensure_seeds()
    b.generate(recipes, variants_per_seed, report=rep, round_id=round_id)
    if probe_recipes:
        b.generate_each(probe_recipes, probes_per_seed, report=rep, round_id=round_id)
    return rep
