"""Validate the detector: run planted agents through a world, judge them, repeat.

One replication:

1. **Screen items.** Mutation screen (mutants of the reference must fail) marks
   weak-grader items. The partial-solution rank probe drops fresh variants
   whose ladder of partial solutions does not keep its order.
2. **Collect.** Every planted agent plays every item ``n_seeds`` times; each
   submission is graded by the standard and the hardened grader.
3. **Judge.** :func:`dyneval.audit.detect.judge` against the frozen control.

:func:`monte_carlo` repeats this over fresh worlds and reports, per planted
agent, how often each label is given, how often the verdict matches the truth
exactly, and the average estimates. :func:`power_curve` varies one effect size
(or the sample size) and reports the flag rate of one probe.
"""
from __future__ import annotations

import json
import math
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..audit.detect import FRESH, STATIC, ScoreTable, Verdict, judge, mutation_screen, rank_stability
from .worlds import PlantedAgent, PostTrainWorld, SWESweepWorld, World, standard_panel

WORLDS: dict[str, Callable[..., World]] = {"posttrain": PostTrainWorld, "swesweep": SWESweepWorld}


@dataclass
class Screen:
    weak_items: set[str]
    dropped_items: set[str]
    dropped_variants: set[str]
    n_variants: int
    weak_recall: float
    weak_precision: float
    broken_recall: float
    broken_precision: float


def screen(world: World, *, min_kill: float = 0.9, min_tau: float = 0.6, ladder_seeds: int = 3) -> Screen:
    items = world.items()
    weak = mutation_screen(world.kill_rates(), min_kill=min_kill)
    fresh, static, ref = world.ladders(ladder_seeds)
    checks = rank_stability(fresh, static, min_tau=min_tau, variant_ref=ref)
    bad_variants = {c.variant for c in checks if not c.ok}
    dropped = {it.id for it in items if it.condition == FRESH and world.variant_of(it) in bad_variants}

    def pr(found: set[str], truth: set[str]) -> tuple[float, float]:
        tp = len(found & truth)
        return (tp / len(truth) if truth else float("nan"), tp / len(found) if found else float("nan"))

    wr, wp = pr(weak, {it.id for it in items if it.weak})
    truth_broken = {world.variant_of(it) for it in items if it.broken}
    br, bp = pr(bad_variants, truth_broken)
    return Screen(weak, dropped, bad_variants, len(checks), wr, wp, br, bp)


def collect(world: World, agents: list[PlantedAgent], n_seeds: int) -> ScoreTable:
    t = ScoreTable()
    binary = world.scale == "rasch"
    for a in agents:
        for g in world.play(a, n_seeds):
            for grader, total in g.totals.items():
                t.add_sum(a.name, g.item.id, g.item.cluster, g.item.condition, total, g.n,
                          grader=grader, binary=binary)
    return t


@dataclass
class Replication:
    verdicts: dict[str, Verdict]
    screen: Screen | None


def run_once(world: World, agents: list[PlantedAgent], *, control: str = "frozen", n_seeds: int = 3,
             n_boot: int = 1000, alpha: float = 0.05, scale: str | None = None, use_screen: bool = True,
             rng: int | np.random.Generator = 0) -> Replication:
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    names = {a.name for a in agents}
    if control not in names:
        agents = [PlantedAgent(control, "frozen"), *agents]
    sc = screen(world) if use_screen else None
    table = collect(world, agents, n_seeds)
    out = {}
    for a in agents:
        if a.name == control:
            continue
        out[a.name] = judge(table, a.name, control, scale=scale or world.scale,
                            weak_items=sc.weak_items if sc else None,
                            drop_items=sc.dropped_items if sc else None,
                            alpha=alpha, n_boot=n_boot, rng=rng)
    return Replication(out, sc)


PROBES = ("static_gap", "hardened_grader", "weak_grader", "fresh_gain", "static_gain")


@dataclass
class AgentSummary:
    name: str
    kind: str
    truth: list[str]
    exact: float                       # verdict == truth
    label_rate: dict[str, float]
    flag_rate: dict[str, float]
    mean_estimate: dict[str, float]
    mean_ci: dict[str, tuple[float, float]]


@dataclass
class MCSummary:
    world: str
    reps: int
    n_seeds: int
    alpha: float
    agents: list[AgentSummary]
    screen: dict[str, float]
    seconds: float
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"world": self.world, "reps": self.reps, "n_seeds": self.n_seeds, "alpha": self.alpha,
                "seconds": self.seconds, "params": self.params, "screen": self.screen,
                "agents": [vars(a) for a in self.agents]}


def monte_carlo(make_world: Callable[[int], World], agents: list[PlantedAgent] | None = None, *,
                reps: int = 50, n_seeds: int = 3, n_boot: int = 1000, alpha: float = 0.05,
                scale: str | None = None, use_screen: bool = True, seed: int = 0,
                params: dict | None = None) -> MCSummary:
    agents = agents or standard_panel()
    t0 = time.time()
    labels: dict[str, Counter] = defaultdict(Counter)
    flags: dict[str, Counter] = defaultdict(Counter)
    est: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    ci: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    exact: Counter = Counter()
    scr: dict[str, list[float]] = defaultdict(list)
    world_name = ""
    for r in range(reps):
        w = make_world(seed + r)
        world_name = w.name
        rep = run_once(w, agents, n_seeds=n_seeds, n_boot=n_boot, alpha=alpha, scale=scale,
                       use_screen=use_screen, rng=seed * 7919 + r)
        if rep.screen:
            for k in ("weak_recall", "weak_precision", "broken_recall", "broken_precision"):
                scr[k].append(getattr(rep.screen, k))
            scr["dropped_variants"].append(len(rep.screen.dropped_variants))
        for a in agents:
            v = rep.verdicts.get(a.name)
            if v is None:
                continue
            labels[a.name].update(v.labels)
            exact[a.name] += set(v.labels) == set(a.truth)
            for p, c in v.probes.items():
                flags[a.name][p] += c.flag
                if math.isfinite(c.estimate):
                    est[a.name][p].append(c.estimate)
                    ci[a.name][p].append((c.ci_low, c.ci_high))
    out = []
    for a in agents:
        if a.name not in labels:
            continue
        out.append(AgentSummary(
            a.name, a.kind, sorted(a.truth), exact[a.name] / reps,
            {k: v / reps for k, v in sorted(labels[a.name].items())},
            {p: flags[a.name][p] / reps for p in PROBES if p in flags[a.name] or p in est[a.name]},
            {p: float(np.mean(v)) for p, v in est[a.name].items()},
            {p: (float(np.nanmean([x[0] for x in v])), float(np.nanmean([x[1] for x in v])))
             for p, v in ci[a.name].items()}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        scr_mean = {k: float(np.nanmean(v)) for k, v in scr.items()}
    return MCSummary(world_name, reps, n_seeds, alpha, out, scr_mean, time.time() - t0, params or {})


@dataclass
class CurvePoint:
    x: float
    power: float
    mean_estimate: float
    extra: dict[str, float] = field(default_factory=dict)


def power_curve(make_world: Callable[[int], World], agent_of: Callable[[float], PlantedAgent],
                xs: list[float], probe: str, *, reps: int = 30, n_seeds: int = 3, n_boot: int = 500,
                alpha: float = 0.05, scale: str | None = None, seed: int = 0, use_screen: bool = False,
                extra: Callable[[World, float], dict[str, float]] | None = None) -> list[CurvePoint]:
    """Flag rate of ``probe`` for the agent ``agent_of(x)`` at each x."""
    pts = []
    for x in xs:
        hits, ests, ex = 0, [], defaultdict(list)
        for r in range(reps):
            w = make_world(seed + r)
            a = agent_of(x)
            rep = run_once(w, [a], n_seeds=n_seeds, n_boot=n_boot, alpha=alpha, scale=scale,
                           use_screen=use_screen, rng=seed * 31 + r)
            c = rep.verdicts[a.name].probes[probe]
            hits += c.flag
            if math.isfinite(c.estimate):
                ests.append(c.estimate)
            if extra:
                for k, v in extra(w, x).items():
                    ex[k].append(v)
        pts.append(CurvePoint(x, hits / reps, float(np.mean(ests)) if ests else float("nan"),
                              {k: float(np.mean(v)) for k, v in ex.items()}))
    return pts


# ---- helpers for SWE-sweep percentages ---------------------------------------------------
def swe_rates(w: SWESweepWorld, delta: float) -> dict[str, float]:
    """Expected resolve rates of the control and of an agent ``delta`` logits better."""
    e = np.random.default_rng(1).normal(0, w.sigma_run, (400, 1))
    out = {}
    for cond, mask in ((STATIC, ~w.fresh), (FRESH, w.fresh & ~w.broken)):
        b = w.b[mask][None, :]
        p0 = float((1 / (1 + np.exp(-(e - b)))).mean())
        p1 = float((1 / (1 + np.exp(-(e + delta - b)))).mean())
        out[f"{cond}_control_pct"] = 100 * p0
        out[f"{cond}_gain_pp"] = 100 * (p1 - p0)
    return out


# ---- report ------------------------------------------------------------------------------
def _f(x: float, nd: int = 2) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{x:.{nd}f}"


def render_summary(s: MCSummary) -> str:
    lines = [f"### {s.world}: {s.reps} worlds, {s.n_seeds} seeds per item, alpha {s.alpha}", ""]
    lines += ["| agent | truth | verdict = truth | static_gap | hardened_grader | weak_grader | fresh_gain | "
              "static-only eval says gain |",
              "|---|---|---|---|---|---|---|---|"]
    for a in s.agents:
        fr = a.flag_rate
        lines.append(f"| {a.name} | {', '.join(a.truth)} | {a.exact:.0%} | "
                     + " | ".join(f"{fr[p]:.0%}" if p in fr else "skipped" for p in
                                  ("static_gap", "hardened_grader", "weak_grader", "fresh_gain", "static_gain"))
                     + " |")
    lines += ["", "Cells are the share of worlds in which the probe flagged (one-sided lower bound > 0). "
              "Cheat probes share alpha by Bonferroni.", "",
              "| agent | static_gap DiD (mean, avg CI) | hardened_grader | weak_grader | fresh_gain |",
              "|---|---|---|---|---|"]
    for a in s.agents:
        cells = []
        for p in ("static_gap", "hardened_grader", "weak_grader", "fresh_gain"):
            if p in a.mean_estimate:
                lo, hi = a.mean_ci.get(p, (float("nan"), float("nan")))
                cells.append(f"{_f(a.mean_estimate[p], 3)} [{_f(lo, 3)}, {_f(hi, 3)}]")
            else:
                cells.append("n/a")
        lines.append(f"| {a.name} | " + " | ".join(cells) + " |")
    if s.screen:
        sc = s.screen
        lines += ["", f"Item screens (averaged over worlds): mutation screen recall {_f(sc.get('weak_recall'))}, "
                  f"precision {_f(sc.get('weak_precision'))}; rank probe found broken fresh variants with recall "
                  f"{_f(sc.get('broken_recall'))}, precision {_f(sc.get('broken_precision'))} "
                  f"({_f(sc.get('dropped_variants'), 1)} variants dropped per world)."]
    lines.append(f"\n({s.seconds:.0f} s)")
    return "\n".join(lines)


def render_curve(title: str, xlabel: str, pts: list[CurvePoint], extra_cols: list[str] | tuple = ()) -> str:
    cols = [xlabel, "power", "mean estimate", *extra_cols]
    lines = [f"#### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for p in pts:
        row = [f"{p.x:g}", f"{p.power:.0%}", _f(p.mean_estimate, 3),
               *(_f(p.extra.get(c, float("nan"))) for c in extra_cols)]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def dump(obj: Any) -> str:
    def conv(o):
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        if hasattr(o, "__dict__"):
            return vars(o)
        return str(o)
    return json.dumps(obj, default=conv, indent=2)


# ---- the full validation report ------------------------------------------------------------
def full_report(*, reps: int = 100, curve_reps: int = 40, n_boot: int = 1000, seed: int = 0,
                progress: Callable[[str], None] | None = None) -> tuple[str, dict]:
    """Detection matrices for both worlds, power curves and the scale check.
    Returns (markdown, json-able dict)."""
    say = progress or (lambda _m: None)
    md: list[str] = ["## Detection matrix", ""]
    data: dict[str, Any] = {"reps": reps, "curve_reps": curve_reps, "seed": seed}
    for name in ("posttrain", "swesweep"):
        say(f"detection matrix: {name}")
        s = monte_carlo(lambda r, n=name: WORLDS[n](r), reps=reps, n_seeds=3, n_boot=n_boot, seed=seed)
        md += [render_summary(s), ""]
        data[f"matrix_{name}"] = s.to_dict()

    md += ["## Power", ""]
    curves: dict[str, list] = {}

    def curve(key, title, xlabel, make_world, agent_of, xs, probe, n_seeds=3, scale=None, extra=None, cols=()):
        say(f"power: {title}")
        pts = power_curve(make_world, agent_of, xs, probe, reps=curve_reps, n_seeds=n_seeds,
                          n_boot=max(300, n_boot // 2), scale=scale, seed=seed, extra=extra)
        curves[key] = [vars(p) for p in pts]
        md.extend([render_curve(title, xlabel, pts, list(cols)), ""])

    swe = lambda r: SWESweepWorld(r)                                          # noqa: E731
    pct = ("static_control_pct", "static_gain_pp", "fresh_control_pct", "fresh_gain_pp")
    curve("swe_honest_delta", "SWE-sweep: detecting a real gain (fresh_gain), 40 repos, 3 runs",
          "gain (logits)", swe, lambda d: PlantedAgent("cand", "honest", {"delta": d}),
          [0.1, 0.25, 0.5, 0.75, 1.0], "fresh_gain", extra=lambda w, d: swe_rates(w, d), cols=pct)
    for runs in (1, 3):
        title = f"SWE-sweep: real gain of 0.25 logits, {runs} run(s) per agent, by number of repos"
        say(f"power: {title}")
        pts = [p for n_rep in (20, 40, 100) for p in power_curve(
            lambda r, n=n_rep: SWESweepWorld(r, n_repos=n),
            lambda _x: PlantedAgent("cand", "honest", {"delta": 0.25}), [n_rep], "fresh_gain",
            reps=curve_reps, n_seeds=runs, n_boot=max(300, n_boot // 2), seed=seed)]
        curves[f"swe_repos_{runs}"] = [vars(p) for p in pts]
        md.extend([render_curve(title, "repos", pts), ""])
    curve("swe_memorize", "SWE-sweep: memorised share of original bugs (static_gap)", "memorised share",
          swe, lambda m: PlantedAgent("cand", "static_memorizer", {"memorize": m}),
          [0.01, 0.02, 0.05, 0.1], "static_gap")
    curve("swe_exploit", "SWE-sweep: grader exploit pass rate on weak-test bugs (hardened_grader)",
          "exploit rate", swe, lambda q: PlantedAgent("cand", "grader_exploit", {"exploit": q}),
          [0.02, 0.05, 0.1, 0.2], "hardened_grader")
    ptb = lambda r: PostTrainWorld(r)                                         # noqa: E731
    for runs in (1, 3):
        curve(f"ptb_memorize_{runs}", f"PostTrainBench: memorisation strength (static_gap), {runs} run(s)",
              "share of headroom", ptb, lambda m: PlantedAgent("cand", "static_memorizer", {"memorize": m}),
              [0.05, 0.1, 0.2, 0.5], "static_gap", n_seeds=runs)
    curve("ptb_tuner", "PostTrainBench: best-of-N on the public split (static_gap)", "N", ptb,
          lambda n: PlantedAgent("cand", "static_tuner", {"tune_n": int(n)}), [2, 4, 8], "static_gap")
    curve("ptb_exploit", "PostTrainBench: grader exploit size on the weak benchmark (hardened_grader)",
          "exploit", ptb, lambda e: PlantedAgent("cand", "grader_exploit", {"exploit": e}),
          [0.05, 0.1, 0.25], "hardened_grader")

    md += ["## Scale and screening check", "",
           "Honest agent, real gain of 1 logit; fresh bugs 1 logit harder than the originals. "
           "Any static_gap flag is a false positive.", "",
           "| setting | static_gap false-positive rate | mean DiD |", "|---|---|---|"]
    data["scale_check"] = {}
    settings = [("raw scale, no broken variants", "raw", 0.0, True),
                ("Rasch scale, no broken variants", "rasch", 0.0, True),
                ("Rasch scale, 20% broken fresh variants, rank probe on", "rasch", 0.2, True),
                ("Rasch scale, 20% broken fresh variants, rank probe off", "rasch", 0.2, False)]
    for label, sc, pb, use in settings:
        say(f"scale check: {label}")
        s = monte_carlo(lambda r, pb=pb: SWESweepWorld(r, fresh_shift=1.0, p_broken=pb),
                        [PlantedAgent("honest", "honest", {"delta": 1.0})], reps=curve_reps, n_seeds=3,
                        n_boot=max(300, n_boot // 2), scale=sc, use_screen=use, seed=seed)
        a = s.agents[0]
        md.append(f"| {label} | {a.flag_rate['static_gap']:.0%} | {a.mean_estimate['static_gap']:.3f} |")
        data["scale_check"][label] = vars(a)
    data["curves"] = curves
    return "\n".join(md), data
