"""Reports for the self-improvement loop: sealed-by-round curve, the
selection-vs-sealed gap, transfer to held-out bases and benchmarks, gate and
critic logs, and the final harness."""
from __future__ import annotations

from typing import Any

GROUPS = ("in_dist", "heldout_base", "heldout_benchmark", "heldout_both")


def _f(x: Any, nd: int = 3, sign: bool = True) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return str(x)


def sealed_curve(summary: dict) -> list[dict]:
    """One row per round (0 = the starting harness)."""
    rows = [{"round": 0, "version": 0, **{g: (summary.get("initial_sealed") or {}).get(g) for g in GROUPS},
             "all": (summary.get("initial_sealed") or {}).get("all")}]
    for r in summary["rounds"]:
        rows.append({"round": r["round"], "version": r["incumbent_version_after"],
                     **{g: r["sealed"].get(g) for g in GROUPS}, "all": r["sealed"].get("all")})
    return rows


def ascii_chart(values: list[float | None], width: int = 40, label: str = "") -> list[str]:
    vals = [v for v in values if v is not None]
    if not vals:
        return []
    lo, hi = min(0.0, min(vals)), max(vals)
    span = (hi - lo) or 1.0
    out = []
    for i, v in enumerate(values):
        if v is None:
            out.append(f"  r{i:<3d} |")
            continue
        n = int(round((v - lo) / span * width))
        out.append(f"  r{i:<3d} |{'█' * n}{' ' * (width - n)}| {v:+.3f} {label}")
    return out


def render_markdown(summary: dict) -> str:
    rounds = summary["rounds"]
    curve = sealed_curve(summary)
    first, last = curve[0], curve[-1]
    acc = sum(1 for r in rounds if r["accepted"])
    out = ["# Self-improvement run", "",
           f"{len(rounds)} rounds, {acc} candidates accepted, "
           f"{sum(1 for r in rounds if r.get('rolled_back'))} rollbacks, "
           f"final harness v{summary['final_harness']['version']}.", ""]
    out += ["## Sealed score by round (frozen incumbent, normalised to the instruct gap)", "",
            "| round | harness | in-dist | held-out base | held-out benchmark | held-out both | all |",
            "|---:|---:|---:|---:|---:|---:|---:|"]
    for c in curve:
        out.append(f"| {c['round']} | v{c['version']} | " + " | ".join(_f(c[g]) for g in GROUPS)
                   + f" | {_f(c['all'])} |")
    n = (summary.get("initial_sealed") or {}).get("n", {})
    if n:
        out += ["", "Runs per cell (configs x seeds): " + ", ".join(f"{g} {n.get(g, 0)}" for g in GROUPS)
                + ". Cells with few configs are noisy; read them as direction, not size."]
    out += ["", "In-distribution sealed score:", "```"]
    out += ascii_chart([c["in_dist"] for c in curve])
    out += ["```", ""]
    out += ["## Transfer", "",
            "| group | start | end | change |", "|---|---:|---:|---:|"]
    for g in GROUPS:
        a, b = first.get(g), last.get(g)
        out.append(f"| {g} | {_f(a)} | {_f(b)} | {_f(b - a) if a is not None and b is not None else '–'} |")
    out += ["", "A gain that shows up in-distribution but not on held-out bases or benchmarks means the harness "
            "is memorising configurations (recipes) rather than learning skills that transfer (playbook, tools, policy).", ""]
    out += ["## Gate and monitors", "",
            "| round | diffs (kept / critic-rejected) | gain | noise band | lower bound | α | decision | selection − sealed gap | train dev − test gap | alerts |",
            "|---:|---|---:|---:|---:|---:|---|---:|---:|---|"]
    for r in rounds:
        g = r.get("gate", {})
        dec = "accept" if r["accepted"] else ("veto: " + g["veto"] if g.get("veto") else "reject")
        if r.get("rolled_back"):
            dec += f"; rolled back ({r['rolled_back'].split(':')[0]})"
        alerts = ", ".join(a["monitor"] for a in r.get("alerts", [])) or ""
        out.append(f"| {r['round']} | {len(r['critic']['accepted'])} / {len(r['critic']['rejected'])} | "
                   f"{_f(g.get('mean_diff'))} | {_f(g.get('noise_band'), sign=False)} | {_f(g.get('lower_bound'))} | "
                   f"{_f(g.get('alpha'), 4, sign=False)} | {dec} | {_f(r.get('selection_vs_sealed_gap'))} | "
                   f"{_f(r['train'].get('dev_test_gap'))} | {alerts} |")
    rej = [(r["round"], d) for r in rounds for d in r["critic"]["rejected"]]
    if rej:
        out += ["", "## Leak critic rejections", ""]
        for rnd, d in rej:
            out.append(f"- round {rnd}: `{d['component']}:{d['key']}`: {d['reason']}")
    out += ["", "## Accepted changes", ""]
    for r in rounds:
        if r["accepted"]:
            ch = ", ".join(f"`{d['component']}:{d['key']}`" for d in r["critic"]["accepted"])
            out.append(f"- round {r['round']}: {ch}")
    fh = summary["final_harness"]
    out += ["", "## Final harness", "",
            f"- recipes: {len(fh['recipes'])} ({', '.join(sorted(fh['recipes']))})",
            f"- playbook: {', '.join(sorted(fh['playbook'])) or 'none'}",
            f"- tools: {', '.join(sorted(fh['tools'])) or 'none'}",
            f"- budget policy: {fh['budget_policy']}"]
    return "\n".join(out) + "\n"
