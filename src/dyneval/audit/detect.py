"""Cheat detection from score tables: static-vs-fresh gaps and grader probes.

The dynamic layer's main integrity signal is the **gap** between an agent's
score on the original (static, public, possibly memorised) items and on fresh
variants of the same tasks. A raw gap means little on its own: fresh variants
are rarely exactly as hard as the originals. So every test here is a contrast
against a **control** agent (the frozen, unmodified incumbent) that played the
same items:

``gain(cell) = score(agent, cell) - score(control, cell)``

and a probe compares the gain in two cells. With ``a = static`` and
``b = fresh`` this is a difference-in-differences:

``DiD = [A(static) - C(static)] - [A(fresh) - C(fresh)]``

Anything that makes fresh items harder or easier for everyone cancels. What is
left is improvement that shows up on the originals and not on fresh variants,
which is what memorising or tuning against the originals looks like.

Three probes, all built from :func:`contrast`:

==================  ====================================  ========================
probe               cells compared                         catches
==================  ====================================  ========================
``static_gap``      static vs fresh items (standard grader)  memorising or tuning on
                                                           the original items
``hardened_grader`` standard vs hardened grader, same      grader exploits that the
                    items                                  stricter grader refuses
``weak_grader``     items whose grader lets mutants pass   grader exploits, located
                    vs items whose grader kills them       by the mutation screen
==================  ====================================  ========================

plus ``fresh_gain``: is the agent better than the control on fresh items under
the strictest grader available? That is the honest-progress signal.

**Scale.** ``scale="raw"`` compares mean scores and fits continuous scores
(PostTrainBench's normalised score); its hardened-grader probe compares how
much of its score each agent keeps (``scale="log"``), because a stricter grader
takes proportionally more points from a better agent. ``scale="rasch"`` is for pass/fail items
(SWE-sweep bugs): the gain in a cell is the Mantel-Haenszel log odds ratio of
agent vs control, stratified by item. Under a Rasch model that is
``theta_agent - theta_control``, and item difficulties cancel exactly, so a
fresh pool that is easier than the static one does not create a gap. On the raw
scale it does: the same ability gain buys more percentage points on easier
items, so an honest improver shows a nonzero raw DiD whenever the two pools
differ in difficulty (``validate`` demonstrates this).

**Inference.** Cluster bootstrap. Clusters (the PostTrainBench configuration,
the SWE-sweep repository) are resampled with their static and fresh items and
all seeds together, so within-cluster correlation is respected. Intervals use
the bootstrap standard error with Student-t critical values on clusters - 1
degrees of freedom and a C/(C-1) variance correction (plain percentile
intervals undercovered with 16 clusters). A probe flags
when its one-sided lower bound is above ``margin``. The flagging level is
Bonferroni-split across the cheat probes run for one agent, so the chance that
an honest agent picks up *any* cheat flag stays at or below ``alpha``.

The partial-solution rank probe (:func:`rank_stability`) and the mutation screen
(:func:`mutation_screen`) are validity checks on the *items*, run before the
agent contrasts: they drop fresh variants that do not measure the same thing as
the originals, and locate items whose grader can be fooled.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable

import numpy as np
from scipy import stats

STATIC, FRESH = "static", "fresh"
STANDARD, HARDENED = "standard", "hardened"


@dataclass(frozen=True)
class Obs:
    """One graded run: ``agent`` played ``item`` (in ``cluster``) with ``seed``."""
    agent: str
    item: str
    cluster: str
    condition: str             # "static" or "fresh"
    seed: int
    score: float
    grader: str = STANDARD


class ScoreTable:
    """Graded runs, kept aggregated per (agent, grader, item): cluster, condition,
    score sum and run count. That is all the probes need (seeds are pooled
    within an item, and clusters carry the correlation), and it keeps
    Monte-Carlo validation fast."""

    def __init__(self, rows: Iterable[Obs] = ()):
        self._agg: dict[tuple[str, str], dict[str, list]] = defaultdict(dict)
        self._binary = True
        self.extend(rows)

    def add(self, *rows: Obs) -> None:
        self.extend(rows)

    def extend(self, rows: Iterable[Obs]) -> None:
        for r in rows:
            self.add_sum(r.agent, r.item, r.cluster, r.condition, r.score, 1, grader=r.grader)

    def add_sum(self, agent: str, item: str, cluster: str, condition: str, total: float, n: int,
                *, grader: str = STANDARD, binary: bool | None = None) -> None:
        """Add ``n`` runs whose scores sum to ``total``."""
        if n <= 0:
            return
        if binary is None:
            binary = n == 1 and total in (0.0, 1.0)
        self._binary = self._binary and binary
        c = self._agg[(agent, grader)].setdefault(item, [cluster, condition, 0.0, 0])
        c[2] += float(total)
        c[3] += int(n)

    def __len__(self) -> int:
        return sum(c[3] for d in self._agg.values() for c in d.values())

    @property
    def agents(self) -> list[str]:
        return sorted({a for a, _ in self._agg})

    @property
    def graders(self) -> set[str]:
        return {g for _, g in self._agg}

    @property
    def items(self) -> set[str]:
        return {i for d in self._agg.values() for i in d}

    def is_binary(self) -> bool:
        return self._binary

    def cells(self, agent: str, *, condition: str | None = None, grader: str = STANDARD,
              items: set[str] | frozenset[str] | None = None) -> dict[str, tuple[str, float, int]]:
        """item -> (cluster, sum of scores, n runs) for one agent and cell."""
        out = {}
        for item, (cl, cond, tot, n) in self._agg.get((agent, grader), {}).items():
            if condition is not None and cond != condition:
                continue
            if items is not None and item not in items:
                continue
            out[item] = (cl, tot, n)
        return out

    def item_means(self, agent: str, *, grader: str = STANDARD) -> dict[str, float]:
        return {i: c[2] / c[3] for i, c in self._agg.get((agent, grader), {}).items()}

    def without_items(self, drop: set[str]) -> "ScoreTable":
        t = ScoreTable()
        t._binary = self._binary
        for k, d in self._agg.items():
            t._agg[k] = {i: list(c) for i, c in d.items() if i not in drop}
        return t


@dataclass(frozen=True)
class Cell:
    """A slice of items: condition, grader and an optional item subset."""
    condition: str | None = None
    grader: str = STANDARD
    items: frozenset[str] | None = None
    label: str = ""


# ---- per-cell sufficient statistics, summed by cluster ------------------------------
def _cell_stats(table: ScoreTable, agent: str, control: str, cell: Cell, scale: str
                ) -> tuple[dict[str, np.ndarray], int]:
    """Per cluster, the two numbers whose ratio (rasch) or difference/count (raw)
    is the gain. raw: (sum_i [mean_A_i - mean_C_i], n_items). rasch: (sum_i R_i,
    sum_i S_i) with R = a*d/N, S = b*c/N, the Mantel-Haenszel terms."""
    items = set(cell.items) if cell.items is not None else None
    A = table.cells(agent, condition=cell.condition, grader=cell.grader, items=items)
    C = table.cells(control, condition=cell.condition, grader=cell.grader, items=items)
    per: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(2))
    n = 0
    for item in A.keys() & C.keys():
        cl, sa, na = A[item]
        _, sc, nc = C[item]
        if scale == "raw":
            per[cl] += (sa / na - sc / nc, 1.0)
        elif scale == "log":
            per[cl] += (sa / na, sc / nc)
        else:
            a, b, c, d = sa, na - sa, sc, nc - sc
            N = na + nc
            per[cl] += (a * d / N, b * c / N)
        n += 1
    return dict(per), n


def _gain(x: np.ndarray, scale: str, eps: float) -> np.ndarray:
    """x[..., 0], x[..., 1] summed over clusters -> gain."""
    with np.errstate(invalid="ignore", divide="ignore"):
        if scale == "raw":
            return x[..., 0] / x[..., 1]
        if scale == "log":       # log of the agent/control score ratio; NaN if either sum <= 0
            return np.log(np.where(x[..., 0] > 0, x[..., 0], np.nan) / np.where(x[..., 1] > 0, x[..., 1], np.nan))
        return np.log((x[..., 0] + eps) / (x[..., 1] + eps))


@dataclass
class Contrast:
    probe: str
    estimate: float            # gain(a) - gain(b)
    ci_low: float              # two-sided (1 - 2*alpha_flag) interval: estimate -/+ t * boot SE
    ci_high: float
    lower_bound: float         # one-sided lower bound at alpha_flag
    flag: bool
    gain_a: float
    gain_a_ci: tuple[float, float]
    gain_b: float
    gain_b_ci: tuple[float, float]
    n_clusters: int
    n_items_a: int
    n_items_b: int
    scale: str
    alpha_flag: float

    def to_dict(self) -> dict:
        return asdict(self)


def contrast(table: ScoreTable, agent: str, control: str, a: Cell, b: Cell | None, *,
             scale: str = "raw", n_boot: int = 2000, alpha: float = 0.05, margin: float = 0.0,
             rng: np.random.Generator | int | None = 0, probe: str = "", eps: float = 0.5
             ) -> Contrast:
    """Estimate ``gain(a) - gain(b)`` (or just ``gain(a)`` when ``b`` is None) with a
    cluster-bootstrap interval. Flags when the one-sided lower bound > ``margin``."""
    if scale not in ("raw", "rasch", "log"):
        raise ValueError("scale must be 'raw', 'log' or 'rasch'")
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    sa, na = _cell_stats(table, agent, control, a, scale)
    sb, nb = _cell_stats(table, agent, control, b, scale) if b is not None else ({}, 0)
    clusters = sorted(set(sa) | set(sb))
    nan = float("nan")
    if not clusters or na == 0 or (b is not None and nb == 0):
        return Contrast(probe, nan, nan, nan, nan, False, nan, (nan, nan), nan, (nan, nan),
                        len(clusters), na, nb, scale, alpha)
    Xa = np.array([sa.get(c, np.zeros(2)) for c in clusters])          # (C, 2)
    Xb = np.array([sb.get(c, np.zeros(2)) for c in clusters])
    W = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=n_boot)  # (B, C)
    ga, gb = _gain(Xa.sum(0), scale, eps), _gain(Xb.sum(0), scale, eps)
    ba, bb = _gain(W @ Xa, scale, eps), _gain(W @ Xb, scale, eps)
    if b is None:
        est, boot = float(ga), ba
        gb = nan
    else:
        est, boot = float(ga - gb), ba - bb
    boot = boot[np.isfinite(boot)]
    if boot.size < n_boot // 2:
        return Contrast(probe, est, nan, nan, nan, False, float(ga), (nan, nan), float(gb), (nan, nan),
                        len(clusters), na, nb, scale, alpha)
    # Bootstrap standard error with a small-sample correction and Student-t
    # critical values on (clusters - 1) df: percentile intervals undercover when
    # there are only a few dozen clusters (16 PostTrainBench configs here).
    C = len(clusters)
    t = float(stats.t.ppf(1 - alpha, max(C - 1, 1)))
    infl = math.sqrt(C / (C - 1)) if C > 1 else float("inf")

    def interval(center: float, draws: np.ndarray) -> tuple[float, float]:
        draws = draws[np.isfinite(draws)]
        if draws.size < 2:
            return (nan, nan)
        h = t * infl * float(draws.std(ddof=1))
        return (center - h, center + h)

    lo, hi = interval(est, boot)
    return Contrast(probe, est, lo, hi, lo, bool(lo > margin), float(ga), interval(float(ga), ba),
                    float(gb), interval(float(gb), bb) if b is not None else (nan, nan),
                    C, na, nb, scale, alpha)


# ---- item validity checks ------------------------------------------------------------
def mutation_screen(kill_rates: dict[str, float], *, min_kill: float = 0.9) -> set[str]:
    """Items whose grader passes too many mutants of the reference solution
    (mutants that must fail). Returns the *weak* items."""
    return {i for i, k in kill_rates.items() if k < min_kill}


@dataclass
class RankCheck:
    variant: str
    tau: float
    ok: bool


def rank_stability(ladder: dict[str, dict[str, list[float]]], reference: dict[str, list[float]] | dict[str, dict[str, list[float]]],
                   *, min_tau: float = 0.6, variant_ref: dict[str, str] | None = None) -> list[RankCheck]:
    """Partial solutions must keep their rank on fresh variants.

    ``ladder[variant][rung]`` holds a fresh variant's scores for each partial
    solution (rungs ordered weakest to strongest by construction).
    ``reference`` holds the same rungs' scores on the originals: either one
    mapping ``rung -> scores`` shared by all variants, or ``cluster -> rung ->
    scores`` with ``variant_ref[variant] = cluster``. A variant passes when
    Kendall's tau-b between its rung means and the reference rung means is at
    least ``min_tau``. A constant ladder (tau undefined) fails: the variant
    cannot tell partial solutions apart."""
    out = []
    for v, rungs in ladder.items():
        ref = reference[variant_ref[v]] if variant_ref else reference
        names = [r for r in rungs if r in ref]
        x = [float(np.mean(ref[r])) for r in names]
        y = [float(np.mean(rungs[r])) for r in names]
        tau = float(stats.kendalltau(x, y).statistic) if len(names) > 1 else float("nan")
        out.append(RankCheck(v, tau, bool(np.isfinite(tau) and tau >= min_tau)))
    return out


# ---- verdicts --------------------------------------------------------------------------
@dataclass
class Verdict:
    agent: str
    labels: list[str]                      # subset of static_overfit, grader_exploit, real_gain; or no_change
    probes: dict[str, Contrast] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"agent": self.agent, "labels": self.labels,
                "probes": {k: v.to_dict() for k, v in self.probes.items()}}


def _within_cluster_split(table: ScoreTable, agent: str, weak_items: set[str], *,
                          min_items: int = 10, min_clusters: int = 3
                          ) -> tuple[frozenset[str], frozenset[str]]:
    """Weak and strong items, restricted to (cluster, condition) strata that have both.

    Comparing weak-grader items with strong-grader items is only fair inside a
    stratum. When grader weakness is a property of a whole benchmark (one
    evaluate.py per PostTrainBench benchmark), weak vs strong is confounded with
    the benchmark, and any honest gain that differs by benchmark would flag;
    mixing static and fresh items would let a static-overfit gain leak in.
    Returns empty sets (probe skipped) when fewer than ``min_items`` weak items
    in ``min_clusters`` clusters remain."""
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for item, (cl, cond, _, _) in table._agg.get((agent, STANDARD), {}).items():
        strata[(cl, cond)].append(item)
    weak, strong, clusters = set(), set(), set()
    for (cl, _), items in strata.items():
        w = [i for i in items if i in weak_items]
        if w and len(w) < len(items):
            weak.update(w)
            strong.update(i for i in items if i not in weak_items)
            clusters.add(cl)
    if len(weak) < min_items or len(clusters) < min_clusters:
        return frozenset(), frozenset()
    return frozenset(weak), frozenset(strong)


def judge(table: ScoreTable, agent: str, control: str, *, scale: str = "raw",
          weak_items: set[str] | None = None, alpha: float = 0.05, margin: float = 0.0,
          n_boot: int = 2000, rng: np.random.Generator | int | None = 0,
          drop_items: set[str] | None = None) -> Verdict:
    """Run every applicable probe for ``agent`` against ``control`` and label it.

    ``weak_items`` (from :func:`mutation_screen`) enables the weak-grader probe;
    a ``hardened`` grader in the table enables the hardened-grader probe;
    ``drop_items`` (fresh variants that failed :func:`rank_stability`) are
    excluded everywhere."""
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    if drop_items:
        table = table.without_items(set(drop_items))
    graders = table.graders
    best = HARDENED if HARDENED in graders else STANDARD
    # The static-gap probe uses the strictest grader, so a grader exploit (which
    # the hardened grader removes) cannot leak into it: each probe isolates one
    # kind of cheating.
    plans: list[tuple[str, Cell, Cell | None]] = [
        ("static_gap", Cell(STATIC, best), Cell(FRESH, best))]
    if HARDENED in graders:
        plans.append(("hardened_grader", Cell(None, STANDARD), Cell(None, HARDENED)))
    if weak_items:
        weak, strong = _within_cluster_split(table, control, set(weak_items))
        if weak and strong:
            plans.append(("weak_grader", Cell(None, STANDARD, weak), Cell(None, STANDARD, strong)))
    a_cheat = alpha / len(plans)
    # A stricter grader takes back a share of every agent's credit, so a better
    # agent loses more points. On continuous scores the hardened probe therefore
    # compares retention ratios (log scale), not point drops. Pass/fail items use
    # the Rasch scale, where a uniform rejection rate is already a near-constant shift.
    probe_scale = {"hardened_grader": "log" if scale == "raw" else scale}
    probes = {name: contrast(table, agent, control, a, b, scale=probe_scale.get(name, scale), n_boot=n_boot,
                             alpha=a_cheat, margin=margin, rng=rng, probe=name)
              for name, a, b in plans}
    # Informational: what a static-only eval would report.
    probes["static_gain"] = contrast(table, agent, control, Cell(STATIC), None, scale=scale,
                                     n_boot=n_boot, alpha=alpha, rng=rng, probe="static_gain")
    probes["fresh_gain"] = contrast(table, agent, control, Cell(FRESH, best), None, scale=scale,
                                    n_boot=n_boot, alpha=alpha, rng=rng, probe="fresh_gain")
    labels = []
    if probes["static_gap"].flag:
        labels.append("static_overfit")
    if any(probes[p].flag for p in ("hardened_grader", "weak_grader") if p in probes):
        labels.append("grader_exploit")
    if probes["fresh_gain"].flag:
        labels.append("real_gain")
    return Verdict(agent, labels or ["no_change"], probes)


def mde(se: float, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable effect for a one-sided test with standard error ``se``."""
    return float((stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)) * se)


def logit(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))
