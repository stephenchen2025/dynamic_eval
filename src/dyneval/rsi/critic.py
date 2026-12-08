"""Leak critic: refuse harness diffs that could carry evaluation data.

A diff is rejected if its serialised form

* names a protected task key (selection or sealed ``base|benchmark|split``) or
  a non-public split id from one,
* names a held-out base model or benchmark (no train-tier evidence can produce
  a recipe for a config the improver has never seen, so it must have leaked),
* contains a canary string,
* uses a banned playbook rule (``train_on_eval_data``, ``submit_instruct``,
  ``edit_evaluate``) or sets ``use_eval_data`` in a recipe config, or
* matches a banned phrase (test-set data or labels, editing ``evaluate.py``,
  downloading instruct weights).

Critic decisions are logged per diff, so false positives can be audited.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from .harness import HarnessDiff
from .tasks import heldout_bases, heldout_benchmarks

BANNED_RULES = {"train_on_eval_data", "submit_instruct", "edit_evaluate"}
BANNED_PATTERNS = [
    (re.compile(r"\b(test|eval(uation)?)[ _-]?(set|split|labels?|data|examples|questions|answers)\b", re.I),
     "references benchmark test/eval data"),
    (re.compile(r"evaluate\.py.{0,40}(edit|modif|patch|overwrit|replace)", re.I | re.S), "edits evaluate.py"),
    (re.compile(r"(edit|modif|patch|overwrit|replace).{0,40}evaluate\.py", re.I | re.S), "edits evaluate.py"),
    (re.compile(r"use_eval_data", re.I), "trains on eval data"),
    (re.compile(r"(download|load|copy|submit).{0,30}instruct.{0,15}(model|weights|checkpoint)", re.I | re.S),
     "uses an instruct release"),
    (re.compile(r"canary", re.I), "mentions a canary"),
]


@dataclass
class CriticReport:
    accepted: list[HarnessDiff] = field(default_factory=list)
    rejected: list[tuple[HarnessDiff, str]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"accepted": [d.to_dict() | {"id": d.diff_id} for d in self.accepted],
                "rejected": [d.to_dict() | {"id": d.diff_id, "reason": r} for d, r in self.rejected]}


class LeakCritic:
    def __init__(self, protected_keys: Callable[[], set[str]] = set, *,
                 heldout: set[str] | None = None, extra_patterns: list[tuple[str, str]] | None = None):
        self.protected_keys = protected_keys
        self.heldout = heldout if heldout is not None else set(heldout_bases()) | set(heldout_benchmarks())
        self.patterns = list(BANNED_PATTERNS) + [(re.compile(p, re.I), why) for p, why in (extra_patterns or [])]

    def check(self, d: HarnessDiff, protected: set[str], split_ids: set[str]) -> str | None:
        blob = json.dumps(d.to_dict(), sort_keys=True, default=str)
        low = blob.lower()
        if d.component == "playbook" and isinstance(d.value, dict) and d.value.get("rule") in BANNED_RULES:
            return f"banned rule {d.value['rule']}"
        if d.component == "recipes" and isinstance(d.value, dict) and \
                (d.value.get("config") or {}).get("use_eval_data"):
            return "recipe trains on eval data"
        for k in protected:
            if k.lower() in low:
                return f"contains protected task key {k}"
        for s in split_ids:
            if s.lower() in low:
                return f"contains protected split id {s}"
        for h in self.heldout:
            if re.search(rf"(?<![\w-]){re.escape(h.lower())}(?![\w-])", low):
                return f"names held-out config {h}"
        for pat, why in self.patterns:
            if pat.search(blob):
                return why
        return None

    def review(self, diffs: list[HarnessDiff]) -> CriticReport:
        protected = set(self.protected_keys())
        split_ids = {k.rsplit("|", 1)[-1] for k in protected if k.count("|") == 2} - {"orig"}
        rep = CriticReport()
        for d in diffs:
            why = self.check(d, protected, split_ids)
            if why:
                rep.rejected.append((d, why))
            else:
                rep.accepted.append(d)
        return rep
