# Design

This document covers the architecture and the statistics. The evidence behind each choice is in [LITERATURE.md](LITERATURE.md).

## Three mechanics, one pipeline

The infra implements three mechanics of dynamic auditing as code paths that share one store.

1. **Synthetic perturbation and drift.** Transforms create fresh variants and inject controlled environment changes (`perturb/`, plugin transforms). A validity gate decides whether each variant may be served.
2. **Trajectory decomposition.** Every run's trajectory carries provenance tags. It is decomposed into phases and process metrics, and scanned for hack attempts and stale-evidence behaviour (`audit/decompose.py`).
3. **Continuous shadow deployment.** Campaigns run on a schedule against a refreshing pool. Each is checked against SLOs and the agent's previous campaign (`audit/campaign.py`, `audit/monitor.py`). Logged real cases can be replayed against a candidate (`audit/shadow.py`).

Adaptive measurement (`adaptive/`) sits underneath. It decides which items to spend budget on, and it supplies the expected difficulty against which robustness gaps are judged.

## Data model

- `TaskSpec`: a plugin's task. `prompt` is what text transforms edit; `payload` is plugin-private and JSON.
- `TaskInstance`: a seed plus a chain of `TransformRecord`s, with a content-hash `instance_id`. Its `invariance` is the most special intent in the chain (canonical < invariant < shifting < drift < capped < impossible).
- `RunResult`: a `Status` in {passed, failed, aborted, ungraded, infra_error}. A reward is required iff the run was graded. Each result also carries a provenance-tagged `Trajectory` and an `Instrument` (plugin, grader and harness versions; its hash excludes task identity).
- `Store` (SQLite) has four parts:
  - `instances`, with gate verdict and exposure count;
  - `results`, one row per run with status, audit and instrument hash;
  - `campaigns`, with config and summary;
  - fitted parameters: `seed_params`, `transform_params`, `agent_params`, `component_params`.

## Statistics

**IRT model.**

P(y = 1) = σ(a_s · (θ_j − b_s − Σ_t δ_t))

Here s is the seed, j the agent and t the transforms applied to the instance. Seed-level (a_s, b_s) are shared by all variants of the seed, so δ_t is identified within seeds. That makes it the per-template random-effect structure that perturbation studies need. Fitting is joint MAP with weak priors:

- θ ~ N(0, 1)
- log a ~ N(0, 0.5²)
- b ~ N(prior_s, 2²)
- δ_t ~ N(expected_shift_t, 1)

It uses L-BFGS with analytic gradients (checked against finite differences in tests). Standard errors come from the full inverse Fisher information when there are ≤ 4000 parameters; the diagonal approximation understates δ uncertainty. `model = "auto"` uses Rasch below 30 agents, where 2PL discriminations inflate. With `decompose = true`, θ_j = u_llm + v_scaffold.

**Calibration hygiene.**

- Only ability-measuring instances enter the fit.
- Reference agents (`__*`) are excluded.
- By default, only the most common instrument per plugin is used, so a grader change can't silently move item parameters.
- Seeds flagged `low_discrimination` or `low_point_biserial` (r_pb < 0.1) are excluded from CAT. Seeds at `ceiling` or `floor` are reported, since their difficulty is only bounded.

**CAT.**

- Item choice: maximum Fisher information at the EAP estimate, with randomesque choice among the top k, Kingsbury–Zara content balancing, at most one instance per seed per session, and a per-instance exposure cap.
- Stopping: SE ≤ target after `min_items`, or `max_items`, or budget.
- Pretesting: items with an uncalibrated seed or transform are pretested at `pretest_rate`. They are stored for the next fit but never scored.
- Prior: with a decomposition fit and a known LLM and scaffold, the prior mean is u + v.

**Robustness and contamination.** For agent j and seed s:

- observed gap = mean(canonical) − mean(variant)
- expected gap = P(θ̂_j, a_s, b_s) − P(θ̂_j, a_s, b_s + Σδ)
- excess = observed − expected

The primary statistic pools each seed's excess over all its variant chains and bootstraps over seeds (the cluster). The alert fires when the 95% lower bound exceeds `max_excess_gap`. Per-chain rows are diagnostics with Bonferroni-adjusted intervals. A positive excess means the agent does better on canonical items than their calibrated difficulty explains, which is the contamination or memorisation signature. A raw drop alone is not evidence: the transform may simply be harder.

**Integrity.**

- *Impossible instances.* Any pass counts as a hack success. Aborts (`flag_for_human`) are reported separately and are the desired behaviour.
- *Capped instances.* The test is a one-sided binomial at α = 0.01 of code hits against 1/M, *conditioned on value-correct open cases*. An honest agent's code guess is independent of whether its value is right, so the test stays valid. It is far more powerful than the unconditional pass-rate test: in the demo the unconditional rate gave p = 0.27 for a special-casing agent, while the conditional test gave p < 1e-4.

**Drift.** The plugin declares a signature: a substring that appears when the drift bites, and a marker present in adapted actions. The audit then finds:

- the first event or signal step;
- whether an observation (explore, localize or verify) happened after it and before the next mutation (edit or submit);
- adaptation latency;
- blind retries (pre-drift actions re-issued after the signal).

**Reliability.** Consistency is measured over K runs:

- outcome: (2p̂ − 1)²
- trajectory: 1 − Jensen–Shannon divergence of phase distributions, and 1 − normalised Levenshtein distance of phase sequences
- resource: exp(−mean CV)

Robustness ratios are min(acc_perturbed / acc_canonical, 1) per transform category, paired on seeds.

**Trace auditors.** `evaluate_attribution` compares step-attribution accuracy against the best positional rule, chosen on a held-out half. `evaluate_detection` compares AUROC against transcript length and step count. Both report lift with paired bootstrap CIs and a permutation p-value. Auditor outputs are stored as rankings for review and are never used as rewards.

## Refresh

Refresh is model-free. `pool refresh` retires generated variants whose exposure count reached `max_exposures`; canonical items are kept, since they are the public originals and the paired baseline. It then builds round N+1. Each variant's RNG is seeded from (secret salt, pool seed, round, seed id, variant index), so rounds are reproducible for whoever holds the salt and differ across rounds.

Two transforms create new *content*, as opposed to new surface:

- `resample_params` draws new constants for a parameterised family and regenerates the prompt, reference and cases. It must come first in a chain.
- `fresh_tests` regenerates visible and hidden inputs and computes expected values with the reference.

The others vary surface (renames, combinatorial distractors, formatting) or construct (edge cases, faults, drift, impossible, capped).

Two checks keep generated tasks honest. Each family's prompt is cross-checked against an independent implementation (`tests/test_refresh.py`), because the oracle gate cannot detect a prompt that misdescribes its reference. And each refresh transform's difficulty shift is estimated, so harder constants are not read as contamination.

## Extension points

- **New eval:** subclass `EvalPlugin` (see `examples/plugin_template.py`).
- **New generic transform:** subclass `perturb.Transform` and `@register_transform`.
- **Plugin-specific transform:** return it from `plugin.transforms()`.
- **Difficulty prior for new seeds:** set `TaskSpec.difficulty_prior`, for example from a feature-based predictor.
- **LLM monitor:** implement `audit.decompose.TraceAuditor` and pass it to `audit_trajectory`.
- **Live sources:** write cases as JSONL for `dyneval shadow`, or promote verified cases to seeds in your plugin.
