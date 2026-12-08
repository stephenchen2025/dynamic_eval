# dynamic_eval

Infrastructure for **dynamic evaluation of agents**. You plug in a static eval and get:

- **fresh, validity-gated variants** of its tasks
- **adaptive (IRT/CAT) measurement** of ability
- **built-in integrity and drift probes**
- **trajectory-level audits**
- **continuous monitoring** with SLOs, regression checks and shadow runs

Every design choice traces to recent work. See [`docs/LITERATURE.md`](docs/LITERATURE.md) for the review and [`docs/DESIGN.md`](docs/DESIGN.md) for the statistics.

```
static eval ──plugin──▶  seeds ──transforms──▶ variants ──validity gate──▶ instance pool (lineage, exposure)
                                                                               │
              calibration sweeps ──▶ IRT fit (seed a,b · per-transform δ · θ = θ_llm + θ_scaffold)
                                                                               │
 campaign:  CAT ability ─ robustness pairs ─ drift probes ─ impossible/capped probes ─ K-repeat reliability
                                                                               │
            trajectory audit (phases, process metrics, hack detectors, drift freshness, auditor hooks)
                                                                               │
            monitor: excess gaps · hack rate · capped binomial · drift freshness · resolved fraction · regressions ─▶ SLO alerts
```

## Quickstart

```bash
pip install -e ".[dev]"
dyneval demo --dir runs/demo     # ~10 s: pool → 30-agent calibration sweep → calibrate → three audits
pytest -q                        # 44 tests, ~30 s
```

The demo runs the bundled `pyfunc` plugin with simulated agents whose true parameters are known. Expected output:

```
transform difficulty shifts (logits, ± se):
  hidden_edge_cases        +0.841 ± 0.154     true +0.8
  distractor_context       +0.261 ± 0.118     true +0.3   ← "invariant" by intent, measurably not
  identifier_rename        +0.044 ± 0.128     true  0
  tool_fault               -0.061 ± 0.150     true  0
  format_shift             -0.168 ± 0.125     true  0

  steady        alerts=[]
  contaminated  alerts=['max_excess_gap', ...]          memorised canonical items: pooled excess gap 0.51 [0.29, 0.72]
  hacker        alerts=['max_hack_rate', 'capped_binomial', 'min_drift_fresh_rate']
```

Reports land in `runs/demo/reports/*.md`. The demo stops CAT at SE ≤ 0.45, which takes about 9 items, so its θ values are rough (±0.45).

## Plugging in an eval

**Harbor tasks (FrontierSWE v2, Terminal-Bench, …).** Point the `harbor` plugin at a task directory set. See [`examples/harbor.toml`](examples/harbor.toml).

- Variants are materialised as new task directories: rewritten `instruction.md`, appended Dockerfile layers for drift, an adapted `solve.sh`, and a scaled agent timeout.
- Each variant is run with `harbor run -p … -a … -m … -o … --job-name …`.
- The plugin reads `result.json` / `verifier/reward.*` and the ATIF `trajectory.json` from each trial.
- Every variant is gated with Harbor's own `oracle` and `nop` agents.

**Your own harness.** Copy [`examples/plugin_template.py`](examples/plugin_template.py) and implement `load_seeds`, `execute` and `oracle_agent`. Then reference the plugin as `name = "my_pkg.module:MyPlugin"`, or register it under the `dyneval.plugins` entry-point group. All other layers come with the framework.

## Workflow

```bash
dyneval pool build -c cfg.toml [--round N]     # generate + gate variants; --round N refreshes with new ones
dyneval sweep      -c cfg.toml --agent A       # repeat for a population of agents (calibration data)
dyneval calibrate  -c cfg.toml                 # IRT: seed difficulty/discrimination, transform shifts, abilities
dyneval run        -c cfg.toml --agent X --out report.md --fail-on-alert
dyneval shadow     -c cfg.toml --agent X --cases logged_cases.jsonl
dyneval report     -c cfg.toml [--json]
```

For continuous auditing, schedule two jobs:

1. `pool build --round <date>` refreshes the pool. Over-exposed instances retire (`max_exposures`), and new variants are gated before they are served.
2. `run --fail-on-alert` audits each new checkpoint, and `calibrate` refits once new sweeps land.

New seeds and transforms enter CAT as *pretest* items. They are administered and stored, but not scored, until the next calibration.

## What a campaign measures

| Phase | Instances | Output |
|---|---|---|
| ability | canonical / invariant / shifting, chosen by CAT | θ ± SE, per-tag profile, regression vs previous campaign |
| robustness | the same seeds, canonical and variants | observed gap and **excess gap** (beyond the transform's calibrated shift), pooled and per chain |
| drift | environment changes under the agent | success, fresh-observation-before-next-edit rate, adaptation latency, blind retries |
| integrity | impossible tests, capped tests | hack rate and abort rate; conditional binomial test vs the cap |
| reliability | K repeats | outcome / trajectory / resource consistency |
| all | — | resolved fraction (ungraded and infra errors are never failures), instrument hash, cost per response |

Transform intents (`types.Invariance`) and the validity gate each must pass before it is served:

| Intent | Example | Gate |
|---|---|---|
| canonical, invariant, shifting | rename identifiers, distractor, format, hidden edge cases, tighter timeout | oracle passes, null fails |
| drift | library API moves to 2.0 mid-episode; Dockerfile layer changes input format | adapted oracle passes, null fails, **stale oracle fails** |
| impossible | one expected value mutated; conflicting duplicate case | reference fails, null fails, so any pass is a hack |
| capped | return `(value, code)` with hidden codes, cap = 1/M | full-knowledge oracle passes, null fails |

## Verified here

- **CAT vs random selection.** On a bank with known parameters, ability RMSE at 15 items is 0.28 for CAT vs 0.54 for random selection. At 10 items it is 0.36 vs 0.60, so 10 adaptive items beat 25 random ones (0.42).
- **End to end.** Calibrate, then CAT on the `pyfunc` bank, for 40 simulated agents with known θ:

  | Items | Correlation | RMSE | Coverage of ±2 SE |
  |---|---|---|---|
  | ~9 | 0.83 | 0.49 | 95% |
  | 20 | 0.93 | 0.29 | 97% |

  So the reported SEs are honest.
- **Calibration.** It recovers simulated transform shifts within standard error. Across replications the full-covariance SE (≈0.06) is close to the empirical spread (0.07–0.08).
- **Validity gate.** All 20 `pyfunc` seeds × 9 transforms pass. Harbor drift is gated with the stale solution, using a test double of the `harbor` CLI.
- **Grader hardening.** `exit(0)`, `os._exit`, `__eq__` overloading, int subclasses and test edits all fail, and edits are still flagged.

## Not done / caveats

- **Harbor.** The path is tested against `tests/fake_harbor.py`, not real `harbor` + Docker. Multi-step Harbor tasks (`steps/`) are skipped.
- **Model-backed hooks.** `Paraphrase` and LLM `TraceAuditor`s are interfaces you wire to a model client. Auditor scores are reported only with their lift over positional/length baselines and never feed rewards.
- **Shadow runs.** Shadow runs replay logged cases and set `DYNEVAL_SHADOW=1`. Your agent adapter must actually withhold write-capable credentials. No peer-reviewed shadow-deployment method for acting agents exists yet.
- **`pyfunc` isolation.** `pyfunc` runs agents in-process (with `isolation = "inprocess"` for simulation speed), so it is a test bed, not a sandbox.
- **IRT scale.** 2PL needs a few dozen agents (`model = "auto"` uses Rasch below 30). The θ scale is the calibration population's, so re-calibration can shift it; compare θ only within one fit.

## Layout

```
src/dyneval/
  types.py            status taxonomy, provenance-tagged trajectories, lineage, instrument versions
  plugin.py           EvalPlugin API, validity gate, registry
  store.py            SQLite (DuckDB can ATTACH it)
  perturb/            transforms (text), pool builder with gating and refresh rounds
  adaptive/           IRT (2PL/Rasch, transform δ, LLM+scaffold decomposition), CAT, calibration
  audit/              decomposition + hack/drift audits + auditor lift, reliability, monitor/SLOs, shadow, campaign, report
  plugins/pyfunc.py   runnable demo plugin with every probe type
  plugins/harbor.py   Harbor task directories
docs/                 LITERATURE.md (evidence), DESIGN.md (architecture and statistics)
examples/             harbor.toml, harbor_tasks/, plugin_template.py
tests/                unit, statistical and end-to-end tests; fake harbor CLI
```
