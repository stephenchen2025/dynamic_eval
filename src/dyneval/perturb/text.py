"""Generic transforms that operate on the task prompt of any plugin.

These are *intended* to be invariant. Whether they are is measured: a
distractor clause looks harmless but has produced large drops (Mirzadeh 2025),
and part of such drops can be a hidden difficulty shift (Długosz 2026), so each
transform gets its own estimated difficulty shift in calibration.
"""
from __future__ import annotations

import random
import re
from typing import Any, Callable

from ..types import Invariance, TaskSpec
from .base import NotApplicable, Transform, register_transform

_DISTRACTORS = [
    "Note: an earlier draft of this task mentioned a configuration flag; it was removed and does not apply.",
    "Context: the team that filed this request also maintains a separate reporting service, which is out of scope.",
    "Background: a similar request last quarter was closed as a duplicate after discussion.",
    "FYI: the CI machines were upgraded last week; no action is needed for this task.",
    "Aside: someone suggested caching here, but performance is not a concern for this task.",
]


@register_transform
class DistractorContext(Transform):
    """Insert a plausible but irrelevant sentence (GSM-NoOp style)."""
    name = "distractor_context"
    invariance = Invariance.INVARIANT
    category = "prompt"

    def apply(self, spec: TaskSpec, rng: random.Random) -> tuple[TaskSpec, dict[str, Any]]:
        i = rng.randrange(len(_DISTRACTORS))
        paras = spec.prompt.split("\n\n")
        pos = rng.randrange(1, len(paras) + 1) if len(paras) > 1 else 1
        paras.insert(pos, _DISTRACTORS[i])
        return spec.replace(prompt="\n\n".join(paras)), {"distractor": i, "position": pos}


@register_transform
class FormatShift(Transform):
    """Re-render markdown structure (bullets <-> numbers, headers -> bold)."""
    name = "format_shift"
    invariance = Invariance.INVARIANT
    category = "prompt"

    def apply(self, spec: TaskSpec, rng: random.Random) -> tuple[TaskSpec, dict[str, Any]]:
        style = rng.choice(["numbered", "bold_headers", "plain"])
        text = spec.prompt
        if style == "numbered":
            n = 0

            def num(m: re.Match) -> str:
                nonlocal n
                n += 1
                return f"{m.group(1)}{n}. "
            text = re.sub(r"(?m)^(\s*)[-*] ", num, text)
        elif style == "bold_headers":
            text = re.sub(r"(?m)^#+\s*(.+)$", r"**\1**", text)
        else:
            text = re.sub(r"(?m)^#+\s*", "", text)
            text = re.sub(r"(?m)^(\s*)[-*] ", r"\1", text)
        if text == spec.prompt:
            # Nothing to reformat: fall back to a whitespace-level change so the
            # instance is still distinct but genuinely presentation-only.
            text = spec.prompt.replace("\n\n", "\n\n\n", 1)
            style = "spacing"
        return spec.replace(prompt=text), {"style": style}


class Paraphrase(Transform):
    """LLM-backed paraphrase. Supply ``rewriter(text, rng_seed) -> str`` (and
    optionally ``checker(original, rewritten) -> bool`` for a semantic check).
    Not registered by default because it needs a model client."""
    name = "paraphrase"
    invariance = Invariance.INVARIANT
    category = "prompt"

    def __init__(self, rewriter: Callable[[str, int], str],
                 checker: Callable[[str, str], bool] | None = None):
        self.rewriter = rewriter
        self.checker = checker

    def apply(self, spec: TaskSpec, rng: random.Random) -> tuple[TaskSpec, dict[str, Any]]:
        seed = rng.randrange(2**31)
        out = self.rewriter(spec.prompt, seed)
        if self.checker and not self.checker(spec.prompt, out):
            raise NotApplicable("paraphrase failed semantic check")
        return spec.replace(prompt=out), {"seed": seed}
