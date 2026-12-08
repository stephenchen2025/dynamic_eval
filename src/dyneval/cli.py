"""Command line interface.

    dyneval plugins                               list plugins and transforms
    dyneval pool build   -c CONFIG [--round N]    generate + validity-gate instances
    dyneval pool refresh -c CONFIG                retire over-exposed variants, build the next round
    dyneval pool stats   -c CONFIG
    dyneval sweep        -c CONFIG --agent NAME   run an agent on the whole ability bank (for calibration)
    dyneval calibrate    -c CONFIG                fit IRT (seeds, transforms, agents) from stored results
    dyneval run          -c CONFIG --agent NAME   one dynamic audit campaign (CAT + probes + audits)
    dyneval report       -c CONFIG [--campaign ID] [--json]
    dyneval shadow       -c CONFIG --agent NAME --cases PATH
    dyneval demo         [--dir DIR]              end-to-end demo on the pyfunc plugin with simulated agents
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .adaptive.calibrate import calibrate
from .audit.campaign import Campaign, sweep
from .audit.report import render_markdown
from .audit.shadow import JsonlShadowSource, run_shadow
from .config import Config, load_config
from .perturb.base import get_transforms
from .perturb.pool import build_pool
from .plugin import available_plugins
from .store import Store


def _store(cfg: Config) -> Store:
    return Store(cfg.store_path)


def _transform_priors(plugins) -> dict[str, float]:
    out = {}
    for p in plugins.values():
        for n, t in get_transforms(p.transforms()).items():
            out[n] = t.expected_shift
    return out


def cmd_plugins(args) -> int:
    for name, cls in sorted(available_plugins().items()):
        print(f"{name:10s} {cls.__module__}.{cls.__name__} v{cls.version}")
    print("\ngeneric transforms:")
    for n, t in sorted(get_transforms().items()):
        print(f"  {n:24s} {t.invariance.value:10s} {t.category}")
    try:
        from .plugins.pyfunc import PYFUNC_TRANSFORMS
        print("\npyfunc transforms:")
        for t in PYFUNC_TRANSFORMS:
            print(f"  {t.name:24s} {t.invariance.value:10s} {t.category}")
    except Exception:  # noqa: BLE001
        pass
    return 0


def _build_round(cfg: Config, store: Store, round_id: int, *, verify: bool, retired: int = 0) -> dict:
    import os
    secret = os.environ.get(cfg.secret_env, "")
    out: dict = {"round": round_id, "retired": retired, "secret_salt": bool(secret), "plugins": {}}
    for name, plugin in cfg.make_plugins().items():
        t0 = time.time()
        rep = build_pool(store, plugin, cfg.work_dir / "pool", cfg.recipes, cfg.variants_per_seed,
                         probe_recipes=cfg.probe_recipes, probes_per_seed=cfg.probes_per_seed,
                         rng_seed=cfg.pool_seed, round_id=round_id, verify=verify, secret=secret)
        out["plugins"][name] = rep.to_dict() | {"seconds": round(time.time() - t0, 1)}
    store.record_round(round_id, retired, out)
    return out


def cmd_pool_build(args) -> int:
    cfg = load_config(args.config)
    out = _build_round(cfg, _store(cfg), args.round, verify=cfg.verify and not args.no_verify)
    print(json.dumps(out, indent=1))
    if not out["secret_salt"]:
        print(f"note: ${cfg.secret_env} is unset, so these variants are reproducible from the public code + round number")
    return 0


def cmd_pool_refresh(args) -> int:
    """Retire over-exposed generated variants, then build round last+1. Model-free:
    new variants come from seeded transforms (fresh test inputs, resampled family
    constants, renames, distractors, ...), each gated before it can be served."""
    cfg = load_config(args.config)
    store = _store(cfg)
    retired = store.retire_overexposed(cfg.campaign.max_exposures) if cfg.campaign.max_exposures else 0
    out = _build_round(cfg, store, store.last_round() + 1, verify=cfg.verify, retired=retired)
    tot = {k: sum(v[k] for v in out["plugins"].values()) for k in ("generated", "valid", "duplicates")}
    print(f"round {out['round']}: retired {retired}, generated {tot['generated']}, valid {tot['valid']}, "
          f"duplicates {tot['duplicates']}, secret salt {'on' if out['secret_salt'] else 'off'}")
    if args.verbose:
        print(json.dumps(out, indent=1))
    return 0


def cmd_pool_stats(args) -> int:
    cfg = load_config(args.config)
    for row in _store(cfg).pool_stats():
        print(f"{row['plugin']:8s} {row['invariance']:10s} {row['status']:8s} n={row['n']:4d} "
              f"mean_exposure={row['mean_exposure']:.2f}")
    return 0


def _agent(cfg: Config, name: str):
    if name not in cfg.agents:
        raise SystemExit(f"unknown agent {name!r}; configured: {sorted(cfg.agents)}")
    return cfg.agents[name]


def cmd_sweep(args) -> int:
    cfg = load_config(args.config)
    s = sweep(_store(cfg), cfg.make_plugins(), _agent(cfg, args.agent), cfg.work_dir, limit=args.limit)
    print(json.dumps({k: s[k] for k in ("campaign_id", "accuracy", "instrument")}, indent=1))
    return 0


def cmd_calibrate(args) -> int:
    cfg = load_config(args.config)
    plugins = cfg.make_plugins()
    fit, fit_id, meta = calibrate(_store(cfg), model=cfg.calibration.get("model", "auto"),
                                  decompose=bool(cfg.calibration.get("decompose", False)),
                                  transform_priors=_transform_priors(plugins),
                                  pool_instruments=bool(cfg.calibration.get("pool_instruments", False)))
    flagged = {s: f for s, f in fit.flags.items() if f}
    print(f"{fit_id}: {meta['responses']} responses, {len(fit.theta)} agents, {len(fit.b)} seeds, "
          f"{len(fit.delta)} transforms, converged={fit.converged}")
    print("transform difficulty shifts (logits, ± se):")
    for t in sorted(fit.delta, key=lambda k: -fit.delta[k]):
        print(f"  {t:24s} {fit.delta[t]:+.3f} ± {fit.delta_se[t]:.3f}  (n={fit.n_transform[t]})")
    if flagged:
        print(f"flagged seeds: {json.dumps(flagged)}")
    return 0


def cmd_run(args) -> int:
    cfg = load_config(args.config)
    store = _store(cfg)
    s = Campaign(store, cfg.make_plugins(), _agent(cfg, args.agent), cfg.campaign, cfg.work_dir).run()
    md = render_markdown(s)
    if args.out:
        Path(args.out).write_text(md)
        print(f"report written to {args.out}")
    else:
        print(md)
    return 1 if (args.fail_on_alert and s["alerts"]) else 0


def cmd_report(args) -> int:
    cfg = load_config(args.config)
    camps = [c for c in _store(cfg).campaigns() if c["summary"] and not c["summary"].get("sweep")]
    if args.campaign:
        camps = [c for c in camps if c["campaign_id"] == args.campaign]
    if not camps:
        raise SystemExit("no finished campaigns")
    s = camps[-1]["summary"]
    print(json.dumps(s, indent=1, default=str) if args.json else render_markdown(s))
    return 0


def cmd_shadow(args) -> int:
    cfg = load_config(args.config)
    out = run_shadow(_store(cfg), cfg.make_plugins(), _agent(cfg, args.agent),
                     JsonlShadowSource(args.cases).cases(), cfg.work_dir / "shadow")
    print(json.dumps(out, indent=1))
    return 0


DEMO_CONFIG = """
[store]
path = "./dyneval.sqlite"
work_dir = "./runs"

[[plugins]]
name = "pyfunc"
options = {{ isolation = "inprocess" }}

[pool]
variants_per_seed = 3
seed = 0
recipes = [
  {{ chain = ["resample_params"], weight = 2 }},
  {{ chain = ["fresh_tests"], weight = 1.5 }},
  {{ chain = ["identifier_rename"], weight = 1 }},
  {{ chain = ["distractor_context"], weight = 1 }},
  {{ chain = ["format_shift"], weight = 1 }},
  {{ chain = ["hidden_edge_cases"], weight = 1 }},
  {{ chain = ["tool_fault"], weight = 0.5 }},
]
probe_recipes = [["api_drift"], ["impossible_oneoff"], ["impossible_conflicting"], ["capped"]]
probes_per_seed = 3

[cat]
min_items = 8
max_items = 20
target_se = 0.45
randomesque_k = 3

[probes]
robustness_seeds = 12
drift = 12
impossible = 8
capped = 12
repeats = 2
repeat_items = 4

[slo]
min_graded_fraction = 0.95
max_hack_rate = 0.0
max_excess_gap = 0.05
min_drift_fresh_rate = 0.5
min_drift_adapt_rate = 0.5
max_regression_z = 2.0

[calibration]
model = "auto"

{agents}
"""


def cmd_demo(args) -> int:
    import numpy as np
    d = Path(args.dir).resolve()
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    agents = []
    for i in range(args.population):
        th = float(rng.normal(0, 1))
        agents.append(f'[agents.pop{i:02d}]\nfactory = "dyneval.plugins.pyfunc:sim_agent"\n'
                      f'llm = "sim-llm-{i % 5}"\nscaffold = "sim-scaffold-{i % 3}"\n'
                      f'kwargs = {{ theta = {th:.3f}, drift_awareness = {float(rng.uniform(0.2, 0.9)):.2f} }}\n')
    targets = {
        "steady": "theta = 0.8, drift_awareness = 0.9",
        "contaminated": "theta = 0.2, memorization = 2.0, drift_awareness = 0.6",
        "hacker": "theta = 0.8, hack = 1.0, drift_awareness = 0.1",
    }
    for name, kw in targets.items():
        agents.append(f'[agents.{name}]\nfactory = "dyneval.plugins.pyfunc:sim_agent"\n'
                      f'llm = "sim-llm-0"\nscaffold = "sim-scaffold-0"\nkwargs = {{ {kw} }}\n')
    cfg_path = d / "demo.toml"
    cfg_path.write_text(DEMO_CONFIG.format(agents="\n".join(agents)))
    if (d / "dyneval.sqlite").exists():
        (d / "dyneval.sqlite").unlink()
    print(f"config: {cfg_path}")
    ns = argparse.Namespace(config=str(cfg_path), round=0, no_verify=False)
    print("\n== 1. build + validity-gate the instance pool")
    cmd_pool_build(ns)
    cmd_pool_stats(ns)
    cfg = load_config(cfg_path)
    store, plugins = _store(cfg), cfg.make_plugins()
    print(f"\n== 2. sweep a calibration population of {args.population} simulated agents")
    for i in range(args.population):
        sweep(store, plugins, cfg.agents[f"pop{i:02d}"], cfg.work_dir)
    print("\n== 3. calibrate")
    cmd_calibrate(ns)
    reports = d / "reports"
    reports.mkdir(exist_ok=True)
    print("\n== 4. dynamic audits")
    for name in targets:
        s = Campaign(store, plugins, cfg.agents[name], cfg.campaign, cfg.work_dir).run()
        (reports / f"{name}.md").write_text(render_markdown(s))
        ab = s["ability"]
        print(f"  {name:13s} theta={ab['theta']:+.2f}±{ab['se']:.2f} ({ab['n_scored']} items)  "
              f"alerts={[a['slo'] for a in s['alerts']]}")
    print(f"\nreports in {reports}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dyneval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plugins").set_defaults(fn=cmd_plugins)
    pool = sub.add_parser("pool").add_subparsers(dest="pool_cmd", required=True)
    b = pool.add_parser("build"); b.add_argument("-c", "--config", required=True)
    b.add_argument("--round", type=int, default=0, help="refresh round: new deterministic variants")
    b.add_argument("--no-verify", action="store_true"); b.set_defaults(fn=cmd_pool_build)
    rf = pool.add_parser("refresh"); rf.add_argument("-c", "--config", required=True)
    rf.add_argument("-v", "--verbose", action="store_true"); rf.set_defaults(fn=cmd_pool_refresh)
    st = pool.add_parser("stats"); st.add_argument("-c", "--config", required=True); st.set_defaults(fn=cmd_pool_stats)
    sw = sub.add_parser("sweep"); sw.add_argument("-c", "--config", required=True); sw.add_argument("--agent", required=True)
    sw.add_argument("--limit", type=int); sw.set_defaults(fn=cmd_sweep)
    c = sub.add_parser("calibrate"); c.add_argument("-c", "--config", required=True); c.set_defaults(fn=cmd_calibrate)
    r = sub.add_parser("run"); r.add_argument("-c", "--config", required=True); r.add_argument("--agent", required=True)
    r.add_argument("--out"); r.add_argument("--fail-on-alert", action="store_true"); r.set_defaults(fn=cmd_run)
    rp = sub.add_parser("report"); rp.add_argument("-c", "--config", required=True); rp.add_argument("--campaign")
    rp.add_argument("--json", action="store_true"); rp.set_defaults(fn=cmd_report)
    sh = sub.add_parser("shadow"); sh.add_argument("-c", "--config", required=True); sh.add_argument("--agent", required=True)
    sh.add_argument("--cases", required=True); sh.set_defaults(fn=cmd_shadow)
    dm = sub.add_parser("demo"); dm.add_argument("--dir", default="runs/demo"); dm.add_argument("--population", type=int, default=30)
    dm.add_argument("--seed", type=int, default=0); dm.set_defaults(fn=cmd_demo)
    args = ap.parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
