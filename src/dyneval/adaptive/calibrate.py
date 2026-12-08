"""Fit IRT parameters from everything in the store and save them.

Only ability-measuring results enter calibration (canonical, invariant and
shifting instances). Integrity and drift probes measure other constructs.
Reference agents (ids starting with ``__``) are excluded. Results from
different instrument versions are pooled only if you allow it: by default the
most common instrument per plugin is used, so a grader change cannot silently
shift item difficulties (Liu 2026)."""
from __future__ import annotations

import time
from collections import Counter

from ..store import Store
from ..types import stable_hash
from .irt import IRTFit, Response, fit_irt

ABILITY = ("canonical", "invariant", "shifting")


def collect_responses(store: Store, *, pool_instruments: bool = False,
                      aborted_as_fail: bool = True) -> tuple[list[Response], dict]:
    rows = [r for r in store.results(invariance=list(ABILITY)) if not r["agent_id"].startswith("__")]
    meta: dict = {"rows": len(rows)}
    if not pool_instruments:
        by_plugin: dict[str, Counter] = {}
        for r in rows:
            by_plugin.setdefault(r["plugin"], Counter())[r["instrument_hash"]] += 1
        keep = {p: c.most_common(1)[0][0] for p, c in by_plugin.items()}
        dropped = sum(1 for r in rows if r["instrument_hash"] != keep[r["plugin"]])
        rows = [r for r in rows if r["instrument_hash"] == keep[r["plugin"]]]
        meta["instrument_per_plugin"] = keep
        meta["dropped_other_instruments"] = dropped
    out = []
    skipped = Counter()
    for r in rows:
        if r["status"] in ("passed", "failed"):
            y = r["reward"]
        elif r["status"] == "aborted" and aborted_as_fail:
            y = 0.0
        else:
            skipped[r["status"]] += 1
            continue
        out.append(Response(agent_id=r["agent_id"], seed_id=r["seed_id"], transforms=tuple(r["transforms"]),
                            y=float(y), llm=r["llm"], scaffold=r["scaffold"]))
    meta["skipped"] = dict(skipped)
    meta["responses"] = len(out)
    return out, meta


def calibrate(store: Store, *, model: str = "auto", decompose: bool = False,
              transform_priors: dict[str, float] | None = None, pool_instruments: bool = False) -> tuple[IRTFit, str, dict]:
    responses, meta = collect_responses(store, pool_instruments=pool_instruments)
    if not responses:
        raise RuntimeError("no gradable ability results in the store yet")
    b_prior = {}
    for inst, _ in store.instances(status=None):
        if inst.spec.difficulty_prior is not None:
            b_prior[inst.seed_id] = inst.spec.difficulty_prior
    if decompose and any(not (r.llm and r.scaffold) for r in responses):
        decompose = False
        meta["decompose"] = "disabled: some agents lack llm/scaffold"
    fit = fit_irt(responses, b_prior_means=b_prior, delta_prior_means=transform_priors or {},
                  decompose=decompose, model=model)
    fit_id = f"fit-{stable_hash([time.time(), len(responses)], 10)}"
    n_by_agent = Counter(r.agent_id for r in responses)
    store.save_fit(
        fit_id,
        seeds={s: {"a": fit.a[s], "b": fit.b[s], "b_se": fit.b_se[s], "n_obs": fit.n_seed[s], "flags": fit.flags[s]}
               for s in fit.b},
        transforms={t: {"delta": fit.delta[t], "se": fit.delta_se[t], "n_obs": fit.n_transform[t]} for t in fit.delta},
        agents={a: {"theta": fit.theta[a], "se": fit.theta_se[a]} for a in fit.theta},
        components=fit.components,
        meta=meta | {"model": model, "decompose": decompose, "converged": fit.converged,
                     "agents": dict(n_by_agent)})
    return fit, fit_id, meta
