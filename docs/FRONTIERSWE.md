# FrontierSWE v2 on the dynamic layer

`frontierswe` plugs [FrontierSWE v2](https://github.com/Proximal-Labs/frontier-swe-v2) (34 Harbor tasks, 20-hour agent budget, continuous 0–1 scores) into the pool, gate, IRT and audit layers. It is **wired, not run**: the shipped config has `dry_run = true`, so nothing launches Harbor. FrontierSWE is not connected to `dyneval.rsi`, which is for post-training evals only.

```bash
git clone https://github.com/Proximal-Labs/frontier-swe-v2 ../frontier-swe-v2
git -C ../frontier-swe-v2 checkout da83f84
dyneval fswe plan -c examples/frontierswe.toml --round 1 --out plan.json
```

`plan` runs the round's generation in an in-memory store. For every instance it reports whether the static checks pass, which files changed, whether the image needs a rebuild, the gate commands, and an upper bound on gate sandbox-hours. Run against the real checkout at `da83f84`, round 1 of the example config gives 12 instances: 10 pass the static checks and 2 need a rebuild, with at most 34 sandbox-hours of gate time. The two blocked instances are qubit-routing variants with no reward anchors yet (see below).

## What the plugin adds on top of `harbor`

| Concern | What happens |
|---|---|
| Revision | `expected_commit` (default `da83f84`) must match the checkout's `HEAD`, and the commit goes into the grader version. A dataset that is not its own git checkout is refused unless `allow_unpinned = true`. |
| Per-task config | Each seed's payload carries the parity manifest: both pinned images, resources, GPU types, timeouts, verifier env, artifacts, `oracle_reward_threshold`, whether `solve.sh` exists, and known upstream issues. |
| Harness env | Every materialised task sets `TASK_BUDGET_SECS` (equal to the possibly scaled agent timeout) and `PX_TASK_NETWORK_MODE` in `[environment.env]`. `HARBOR_ORACLE_FLAG` is set for oracle runs and removed from every other run. |
| Scores | `reward` keeps the raw 0–1 score. `status` is PASSED at or above `pass_threshold` (default 0.5, per task via `pass_thresholds`), which is what IRT uses. |
| Known issues | Tasks with open upstream runtime bugs (msms-denovo-generation, flight-sim, recon-chess, fitness-recap) are gated out unless `allow_known_issues = true`. |

## Generators: new hidden test content

FrontierSWE bakes hidden test data into the image at build time (`environment/tests` becomes `/root/tests`). A prompt rewrite changes nothing the verifier sees, so real variants change build inputs. A generator (`dyneval.plugins.harbor_gen.HarborGenerator`) stores only small parameters in the instance payload, re-renders the edits deterministically when the task is materialised, and runs static checks on the result. Generators work for any Harbor-format eval, not only FrontierSWE: register them with `HarborPlugin.generators()` or the `generators = ["pkg.mod:Class"]` option.

| Generator | Task | Change | Freshness | Rebuild | Reward anchors |
|---|---|---|---|---|---|
| `fswe_libexpat_heldout` | libexpat-optimization | new `(kind, mode, KB, salt)` list in `tests/held_out.py`: every document shape covered, sizes in the original band, no public key reused, new salts | new content | yes | re-measured by `bake_baseline.py hidden` at build |
| `fswe_snooker_resplit` | snooker-prediction | new public/private clip split of the same sizes; annotations and target files moved to match | split only | yes | ground truth exists for every clip |
| `fswe_qubit_verifier_seed` | qubit-routing | new `QUBIT_ROUTING_VERIFIER_SEED` in `[verifier.env]`, so the hidden instance pool is new | new content | yes, when anchors are supplied | **must be supplied** |

Notes:

- **Snooker** samples whole "source families" (clips that share more than `max_shared_red_positions` red positions), so the task's own `check_split.py` constraint holds by construction. On the real data, the task's `check_split.py` passes on a generated split. All 29 clips' annotations are in the public repo, so a resplit guards against split-specific overfitting, not contamination.
- **Qubit-routing**'s upper reward anchor is a per-instance CP-SAT bound in `reference_router_steps.json`, keyed by instance ids that do not contain the seed. Reusing the stock anchors with a new seed would score against the wrong targets without any error. The generator therefore blocks the instance unless `<anchors_dir>/qubit-routing/<seed>/reference_router_steps.json` exists and its `reference.pool_seed` matches the seed. Producing that file takes a CP-SAT run on a large machine and is not done here. Set `generator_options.seeds` to the seeds you have anchors for.
- **Rebuilt variants**: by default the plugin removes `docker_image` from `[environment]` and `[verifier.environment]` so Harbor builds `environment/Dockerfile`. With `image_registry` set, it pins both to `<registry>/<task>:dyn-<instance>` and `plan` prints the `docker build`/`docker push` commands. Whether stock Harbor builds a separate verifier image from the same Dockerfile has not been checked: confirm it before relying on the unpinned path.

## Validity gate

1. **Static (always, no containers):** generator checks on the materialised task, and `task.toml` must still parse.
2. **Known issues:** gated out unless allowed.
3. **Container gate (only with `dry_run = false`):**
   - A null run (untouched workspace) must score at most `null_max` (0.05).
   - If the task ships `solve.sh` and has `oracle_reward_threshold > 0`, the oracle must reach it.
   - Otherwise the oracle is recorded as vacuous (`oracle_vacuous`), and the static checks carry the gate. This is about half the tasks, including all three with generators.

## Before turning `dry_run` off

Do the parity checks first (environment and verifier config, preflight, oracle/null runs, and a reference diff against stock Harbor). One 20-hour agent trial costs roughly $10–250, and a config drift makes it worthless. Start with the CPU-only tasks that have generators.
