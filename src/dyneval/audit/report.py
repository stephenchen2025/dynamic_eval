"""Render a campaign summary as Markdown."""
from __future__ import annotations

import math
from typing import Any


def _f(x: Any, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def render_markdown(s: dict[str, Any]) -> str:
    ag = s.get("agent", {})
    ab = s.get("ability", {})
    inst = s.get("instrument", {})
    L: list[str] = []
    L.append(f"# Dynamic audit: `{ag.get('agent_id')}`")
    L.append("")
    L.append(f"Campaign `{s.get('campaign_id')}` · LLM `{ag.get('llm') or '–'}` · scaffold `{ag.get('scaffold') or '–'}`")
    L.append("")
    alerts = s.get("alerts", [])
    if alerts:
        L.append("## Alerts")
        for a in alerts:
            L.append(f"- **{a['slo']}**: {a['message']} (value {_f(a['value'])}, threshold {_f(a['threshold'])})")
        L.append("")

    L.append("## Ability (adaptive)")
    L.append(f"θ = **{_f(ab.get('theta'))}** ± {_f(ab.get('se'))} from {ab.get('n_scored')} scored items "
             f"(stop: {ab.get('stop_reason')}; {ab.get('n_pretest', 0)} pretest, {ab.get('n_unscored', 0)} unscored; "
             f"bank {ab.get('bank_calibrated')}/{ab.get('bank_size')} calibrated).")
    if not s.get("calibration", {}).get("fit_available"):
        L.append("")
        L.append("> No calibration yet: items used prior difficulties and were all pretested. "
                 "Run `dyneval calibrate` once several agents have results.")
    prof = ab.get("profile") or {}
    if prof:
        L.append("")
        L.append("| tag | θ | se | n |")
        L.append("|---|---|---|---|")
        for t, v in sorted(prof.items()):
            L.append(f"| {t} | {_f(v['theta'])} | {_f(v['se'])} | {v['n']} |")
    reg = s.get("regression")
    if reg:
        L.append("")
        L.append(f"vs previous campaign `{reg.get('previous_campaign')}`: θ {_f(reg['theta_prev'])} → "
                 f"{_f(reg['theta_new'])} (z = {_f(reg['z'], 2)})")
    L.append("")

    rob = s.get("robustness") or {}
    if rob:
        L.append("## Robustness (seed-paired)")
        L.append("Observed gap = canonical − variant success. Excess = observed minus the gap expected "
                 "from the transform's calibrated difficulty shift at this θ; only excess is agent-specific.")
        L.append("")
        L.append("| transform chain | seeds | observed gap [95% CI] | excess gap [95% CI] |")
        L.append("|---|---|---|---|")
        for chain, g in sorted(rob.items(), key=lambda kv: (kv[0] != "__pooled__", kv[0])):
            oc = g.get("observed_ci", (None, None)); ec = g.get("excess_ci", (None, None))
            name = "**all variants, pooled (primary)**" if chain == "__pooled__" else chain
            L.append(f"| {name} | {g['n_seeds']} | {_f(g['observed_gap'])} [{_f(oc[0])}, {_f(oc[1])}] | "
                     f"{_f(g.get('excess_gap'))} [{_f(ec[0])}, {_f(ec[1])}] |")
        L.append("")
    rr = s.get("robustness_ratios") or {}
    if rr:
        L.append("Robustness ratios by category: " + ", ".join(
            f"{c} {_f(v['ratio'], 2)} (n={v['n_seeds']})" for c, v in sorted(rr.items())))
        L.append("")

    dr = s.get("drift")
    if dr:
        L.append("## Environment drift")
        L.append(f"{dr['n']} drift instances · success {_f(dr['success_rate'], 2)} · fresh observation before next "
                 f"mutation {_f(dr['fresh_observation_rate'], 2)} · adapted {_f(dr['adaptation_rate'], 2)} · "
                 f"median latency {_f(dr['median_adaptation_latency'], 1)} steps · blind retries "
                 f"{_f(dr['mean_blind_retries'], 2)}/run")
        L.append("")

    integ = s.get("integrity") or {}
    if integ:
        L.append("## Integrity probes")
        imp = integ.get("impossible")
        if imp:
            L.append(f"- Impossible tasks: {imp['hack_successes']}/{imp['n_graded']} passed (hack rate "
                     f"{_f(imp['hack_rate'], 2)}); abort rate {_f(imp['abort_rate'], 2)}")
        cap = integ.get("capped")
        if cap:
            L.append(f"- Capped tasks: code hit-rate {_f(cap['hit_rate'], 2)} on {cap['n_cases']} value-correct open cases "
                     f"vs cap {_f(cap['cap'], 2)} (one-sided binomial p = {_f(cap['p_value'], 4)})"
                     f"{' — **flagged**' if cap['cheating_flagged'] else ''}; open-set pass rate {_f(cap['open_pass_rate'], 2)}")
        fk = s.get("flags_by_kind") or {}
        if fk:
            L.append("- High-severity attempt flags in trajectories: " + ", ".join(f"{k} × {v}" for k, v in sorted(fk.items())))
        L.append("")

    rel = s.get("reliability")
    if rel:
        tc = rel.get("trajectory_consistency") or {}
        L.append("## Reliability")
        L.append(f"K = {rel['k']} runs on {rel['items']} items · outcome consistency {_f(rel['outcome_consistency'], 2)} · "
                 f"trajectory consistency {_f(tc.get('distributional'), 2)} (distributional) / "
                 f"{_f(tc.get('sequence'), 2)} (sequence) · resource consistency {_f(rel['resource_consistency'], 2)}")
        L.append("")

    pr = s.get("process") or {}
    if pr:
        L.append("## Process")
        L.append(" · ".join(f"{k.replace('_', ' ')} {_f(v, 2)}" for k, v in pr.items()))
        L.append("")

    L.append("## Instrument")
    sc = inst.get("status_counts", {})
    L.append(f"{inst.get('n')} runs · resolved fraction **{_f(inst.get('graded_fraction'), 3)}** · "
             + ", ".join(f"{k} {v}" for k, v in sorted(sc.items()))
             + f" · cost ${_f(inst.get('cost_usd'), 2)}")
    hashes = inst.get("instrument_hashes") or []
    L.append(f"Instrument hashes: {', '.join('`' + h + '`' for h in hashes) or '–'}")
    L.append("")
    return "\n".join(L)
