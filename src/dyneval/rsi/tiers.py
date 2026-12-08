"""Task tiers and the firewall between them.

=========  ==================================================  ========================
tier       what it is for                                      what the improver sees
=========  ==================================================  ========================
train      fresh generated variants, rolled out every round    full trajectories, scores
selection  fresh variants, one use each, for accept/reject     the accept/reject bit only
sealed     fixed configs, scored only on frozen snapshots      nothing
replay     earlier train variants, re-run to catch forgetting  nothing
=========  ==================================================  ========================

``TierGuard`` enforces three rules:

1. **One key, one tier.** Every instance has a content key (for PostTrainBench,
   ``base|benchmark|split``). The first tier to claim a key owns it; any other
   tier's claim is refused and the instance is marked invalid. ``train`` may
   later *move* its own instances to ``replay``; nothing moves into or out of
   ``sealed`` or ``selection``.
2. **Purpose-scoped reads.** ``serve(purpose)`` returns only the tiers a purpose
   may read (rollout -> train, select -> selection, seal -> sealed,
   replay -> replay).
3. **Sealed needs a frozen snapshot.** ``require_frozen`` refuses to score a
   harness on the sealed tier unless that exact hash was frozen first.
"""
from __future__ import annotations

import enum
from typing import Callable

from ..store import Store
from ..types import TaskInstance


class Tier(str, enum.Enum):
    TRAIN = "train"
    SELECTION = "selection"
    SEALED = "sealed"
    REPLAY = "replay"


PURPOSE_TIERS = {
    "rollout": (Tier.TRAIN,),
    "select": (Tier.SELECTION,),
    "seal": (Tier.SEALED,),
    "replay": (Tier.REPLAY,),
}


class TierLeak(RuntimeError):
    pass


def default_key(inst: TaskInstance) -> str:
    p = inst.spec.payload
    if "base" in p and "benchmark" in p:
        return f"{p['base']}|{p['benchmark']}|{p.get('split', 'orig')}"
    return inst.instance_id


class TierGuard:
    def __init__(self, store: Store, key_fn: Callable[[TaskInstance], str] = default_key):
        self.store = store
        self.key_fn = key_fn

    def claim(self, inst: TaskInstance, tier: str | Tier | None) -> str | None:
        """Register ``inst``'s key for ``tier``. Returns None if allowed, else a reason."""
        if tier is None:
            return None
        tier = Tier(tier).value
        key = self.key_fn(inst)
        owner = self.store.tier_of_key(key)
        if owner is None:
            self.store.put_tier_key(key, tier, inst.instance_id)
            return None
        if owner == tier or (owner == Tier.TRAIN.value and tier == Tier.REPLAY.value):
            return None
        return f"tier leak: key {key} belongs to {owner}, refused for {tier}"

    def serve(self, purpose: str, *, round_id: int | None = None, plugin: str | None = None) -> list[TaskInstance]:
        tiers = [t.value for t in PURPOSE_TIERS[purpose]]
        return [i for i, _ in self.store.instances(plugin=plugin, status="active", tier=tiers, round_id=round_id)]

    def move_to_replay(self, round_id: int) -> int:
        n = 0
        for inst, _ in self.store.instances(status="active", tier=Tier.TRAIN.value, round_id=round_id):
            self.store.set_instance_tier(inst.instance_id, Tier.REPLAY.value)
            n += 1
        return n

    def protected_keys(self) -> set[str]:
        """Keys the improving agent must never see in its own harness."""
        return set(self.store.tier_keys([Tier.SELECTION.value, Tier.SEALED.value]))

    def require_frozen(self, harness_hash: str) -> None:
        h = self.store.harness(harness_hash)
        if not h or not h["frozen"]:
            raise TierLeak(f"harness {harness_hash} is not a frozen snapshot; refusing sealed evaluation")

    def assert_disjoint(self) -> None:
        """Sanity check over the whole store: no key in two tiers."""
        rows = self.store.db.execute(
            "SELECT data_json, tier FROM instances WHERE tier IS NOT NULL AND status != 'invalid'").fetchall()
        import json
        owner: dict[str, str] = {}
        for r in rows:
            inst = TaskInstance.from_dict(json.loads(r["data_json"]))
            k, t = self.key_fn(inst), r["tier"]
            t = Tier.TRAIN.value if t == Tier.REPLAY.value else t
            if owner.setdefault(k, t) != t:
                raise TierLeak(f"key {k} served in both {owner[k]} and {t}")
