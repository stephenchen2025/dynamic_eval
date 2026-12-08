"""Reliability metrics beyond accuracy (after Rabanser 2026).

All scores are in [0, 1], higher is more reliable.

* outcome consistency      mean over tasks of (2*p_hat - 1)^2 across K repeats
* trajectory consistency   1 - mean pairwise Jensen-Shannon divergence of action-type
                           distributions; 1 - mean normalised Levenshtein of action sequences
* resource consistency     exp(-mean coefficient of variation) of cost / steps / time
* robustness ratios        min(acc_perturbed / acc_baseline, 1) per perturbation category
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from typing import Iterable

import numpy as np


def outcome_consistency(runs_by_task: dict[str, list[float]]) -> float | None:
    vals = [(2 * np.mean(v) - 1) ** 2 for v in runs_by_task.values() if len(v) >= 2]
    return float(np.mean(vals)) if vals else None


def _js(p: Counter, q: Counter) -> float:
    keys = sorted(set(p) | set(q))
    P = np.array([p[k] for k in keys], float); Q = np.array([q[k] for k in keys], float)
    if P.sum() == 0 or Q.sum() == 0:
        return 0.0 if P.sum() == Q.sum() else 1.0
    P /= P.sum(); Q /= Q.sum()
    M = 0.5 * (P + Q)

    def kl(A, B):
        m = A > 0
        return float(np.sum(A[m] * np.log2(A[m] / B[m])))
    return 0.5 * kl(P, M) + 0.5 * kl(Q, M)


def _lev(a: list[str], b: list[str]) -> float:
    if not a and not b:
        return 0.0
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1] / max(len(a), len(b))


def trajectory_consistency(seqs_by_task: dict[str, list[list[str]]]) -> dict[str, float | None]:
    js, lev = [], []
    for seqs in seqs_by_task.values():
        for a, b in combinations(seqs, 2):
            js.append(_js(Counter(a), Counter(b)))
            lev.append(_lev(a, b))
    return {"distributional": 1 - float(np.mean(js)) if js else None,
            "sequence": 1 - float(np.mean(lev)) if lev else None}


def resource_consistency(resources_by_task: dict[str, list[dict[str, float]]],
                         keys: Iterable[str] = ("cost_usd", "n_actions", "wall_time_s")) -> float | None:
    cvs = []
    for runs in resources_by_task.values():
        if len(runs) < 2:
            continue
        for k in keys:
            v = np.array([r.get(k, 0.0) or 0.0 for r in runs], float)
            if v.mean() > 0:
                cvs.append(v.std() / v.mean())
    return float(np.exp(-np.mean(cvs))) if cvs else None


def robustness_ratios(rows: list[dict]) -> dict[str, dict]:
    """``rows``: results with keys seed_id, invariance, reward, categories (list).

    Paired on seeds: baseline accuracy is computed on the canonical runs of the
    same seeds that have a perturbed run in the category."""
    canon: dict[str, list[float]] = defaultdict(list)
    pert: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["reward"] is None:
            continue
        if r["invariance"] == "canonical":
            canon[r["seed_id"]].append(r["reward"])
        elif r["invariance"] in ("invariant", "shifting"):
            # drift and integrity probes measure other constructs; see their own summaries
            for c in r.get("categories", []):
                pert[c][r["seed_id"]].append(r["reward"])
    out = {}
    for c, by_seed in pert.items():
        seeds = [s for s in by_seed if s in canon]
        if not seeds:
            continue
        base = np.mean([np.mean(canon[s]) for s in seeds])
        acc = np.mean([np.mean(by_seed[s]) for s in seeds])
        out[c] = {"ratio": float(min(acc / base, 1.0)) if base > 0 else None,
                  "baseline_acc": float(base), "perturbed_acc": float(acc), "n_seeds": len(seeds)}
    return out
