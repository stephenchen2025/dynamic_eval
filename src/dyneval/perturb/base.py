"""Transforms: composable, seeded, lineage-recording item mutations."""
from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any

from ..types import Invariance, TaskInstance, TaskSpec, TransformRecord


class NotApplicable(Exception):
    """Raised by a transform that cannot apply to a given spec."""


class Transform(ABC):
    """A seeded mutation of a ``TaskSpec``.

    ``invariance`` states the *intended* construct; ``category`` groups
    transforms for robustness ratios (``prompt``, ``env``, ``fault``,
    ``difficulty``, ``drift``, ``integrity``); ``expected_shift`` is the prior
    mean (logits) of the transform's difficulty shift, which calibration then
    estimates from data.
    """
    name: str = "transform"
    invariance: Invariance = Invariance.INVARIANT
    category: str = "prompt"
    expected_shift: float = 0.0
    plugins: tuple[str, ...] | None = None   # None = applies to any plugin

    def applies_to(self, spec: TaskSpec) -> bool:
        return self.plugins is None or spec.plugin in self.plugins

    @abstractmethod
    def apply(self, spec: TaskSpec, rng: random.Random) -> tuple[TaskSpec, dict[str, Any]]:
        """Return the mutated spec and the parameters that were sampled."""

    def record(self, params: dict[str, Any]) -> TransformRecord:
        return TransformRecord(name=self.name, invariance=self.invariance,
                               category=self.category, params=params)


_TRANSFORMS: dict[str, Transform] = {}


def register_transform(t: Transform | type[Transform]) -> Transform | type[Transform]:
    inst = t() if isinstance(t, type) else t
    _TRANSFORMS[inst.name] = inst
    return t


def get_transforms(extra: list[Transform] | None = None) -> dict[str, Transform]:
    from . import text  # noqa: F401  (registers generic transforms)
    out = dict(_TRANSFORMS)
    for t in extra or []:
        out[t.name] = t
    return out


def apply_chain(seed: TaskSpec, chain: list[Transform], rng: random.Random) -> TaskInstance:
    spec = seed
    lineage: list[TransformRecord] = []
    for t in chain:
        if not t.applies_to(spec):
            raise NotApplicable(f"{t.name} does not apply to {spec.seed_id}")
        spec, params = t.apply(spec, rng)
        lineage.append(t.record(params))
    return TaskInstance(spec=spec, seed_id=seed.seed_id, lineage=tuple(lineage))
