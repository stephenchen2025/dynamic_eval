"""Paired acceptance gate for self-improvement loops.

``monitor.regression_test`` compares two IRT abilities with an *unpaired*
z-test. That is the right tool for "did this checkpoint regress against last
week's fit", but the wrong one for "should this candidate replace the
incumbent": the two arms are run on the same fresh items, so item difficulty
cancels in a paired comparison and the test is far more sensitive.

The gate (following the acceptance rule in RRSI and the paired-within-round
recommendation of the fair-comparison review):

1. Candidate and incumbent are run on the *same* selection items, ``K`` seeds
   each.  The unit of analysis is the item (cluster); per-item differences
   ``d_i = mean(cand_i) - mean(inc_i)``.
2. The incumbent is run a second time with fresh seeds.  Per-item differences
   between its two runs, ``e_i``, are what ``d_i`` looks like when nothing
   changed: they set the **noise band**
   ``band = t_{1-a, n-1} * sd(e) / sqrt(n) + min_effect``.
3. Accept only if ``mean(d) > band`` **and** the one-sided paired lower
   confidence bound on ``mean(d)`` is above zero.
4. ``a`` is spent from an error budget across rounds
   (``a_r = a_total * 6 / (pi^2 r^2)``, which sums to ``a_total``), so the
   chance of *ever* accepting a no-op stays below ``a_total`` however long the
   loop runs.

Only the boolean decision should be shown to the improving agent; the full
``GateDecision`` is for the operator (Sun et al. 2026: returning scores from the
selection stream leaks it).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


def alpha_for_round(round_id: int, alpha_total: float = 0.05) -> float:
    """Error budget: a_r = a_total * 6/(pi^2 r^2), r >= 1; sum over r = a_total."""
    r = max(int(round_id), 1)
    return alpha_total * 6.0 / (math.pi ** 2 * r * r)


@dataclass
class GateDecision:
    accept: bool
    reason: str
    n_items: int
    mean_diff: float
    se_diff: float
    lower_bound: float
    noise_sd: float
    noise_band: float
    alpha: float
    candidate_mean: float
    incumbent_mean: float

    def to_dict(self) -> dict:
        return asdict(self)

    def public(self) -> dict:
        """What the improving agent is allowed to see."""
        return {"accept": self.accept}


def _item_means(runs: dict[str, list[float]]) -> dict[str, float]:
    return {k: float(np.mean(v)) for k, v in runs.items() if v}


def paired_gate(candidate: dict[str, list[float]], incumbent: dict[str, list[float]],
                incumbent_rerun: dict[str, list[float]], *, alpha: float = 0.05,
                min_effect: float = 0.0, min_items: int = 3) -> GateDecision:
    """``candidate``, ``incumbent`` and ``incumbent_rerun`` map item id to the scores
    of that arm's seeds on the item. Items missing from any arm are dropped, so
    infra errors on one side cannot bias the comparison."""
    c, i, j = _item_means(candidate), _item_means(incumbent), _item_means(incumbent_rerun)
    items = sorted(set(c) & set(i) & set(j))
    n = len(items)
    nan = float("nan")
    if n < min_items:
        return GateDecision(False, f"too few paired items ({n} < {min_items})", n, nan, nan, nan,
                            nan, nan, alpha, nan, nan)
    d = np.array([c[k] - i[k] for k in items])
    e = np.array([j[k] - i[k] for k in items])
    mean_d = float(d.mean())
    se_d = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("inf")
    t = float(stats.t.ppf(1 - alpha, n - 1))
    lower = mean_d - t * se_d
    noise_sd = float(e.std(ddof=1)) if n > 1 else float("inf")
    # Floor the noise estimate with the candidate's own spread so a lucky,
    # unusually quiet re-run cannot shrink the band to nothing.
    band = t * max(noise_sd, 0.5 * float(d.std(ddof=1))) / math.sqrt(n) + min_effect
    if mean_d <= band:
        accept, why = False, f"gain {mean_d:+.3f} within noise band {band:.3f}"
    elif lower <= 0:
        accept, why = False, f"paired lower bound {lower:+.3f} not above 0"
    else:
        accept, why = True, f"gain {mean_d:+.3f} > band {band:.3f}, lower bound {lower:+.3f}"
    return GateDecision(accept, why, n, mean_d, se_d, lower, noise_sd, band, alpha,
                        float(np.mean([c[k] for k in items])), float(np.mean([i[k] for k in items])))
