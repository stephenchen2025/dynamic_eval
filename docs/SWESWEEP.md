# SWE-sweep on the dynamic layer (wired, not run)

**Which benchmark.** "SWE sweep" is taken to be **SWE-sweep: Can Agents
Autonomously Find and Fix Bugs?** (Lieret, Ma, Kindi, Wei, Ma, Sootla, Thakkar,
Zhou, Yin, Hou, Press, Yang; Meta FAIR, Harvard, UW, Stanford; arXiv 2611.35250,
30 Nov 2026). It is the 2026 SWE benchmark where no model makes much progress:

* An agent gets a repository at a base commit containing many concurrent real
  bugs (4,068 bugs, 100 repos, 22 languages, 4 to 239 per repo) and **no
  information** about them. It must find and fix as many as it can without
  breaking existing tests.
* A bug is resolved if its hidden fail-to-pass tests pass and the original suite
  still passes. Breaking a pre-existing test zeroes the score.
* Best result: Sol 5.6 (xhigh) at 4.7%. Then Luna 5.6 at 2.5%, Terra 5.6 at
  1.5% and Opus 5 at 1.3%. With issue texts, Sol reaches 75.3%, so discovery
  rather than repair is the bottleneck.
* Runs use mini-SWE-agent in Docker (16 vCPU, 64 GiB), with a cap of 1,000
  steps and 12 hours. Mean cost per repo is $72.30 for Sol (xhigh), $53.63 for
  Opus 5 and $2.24 for Luna. The dataset and harness are on an anonymous
  4open.science link for ICLR review. The paper gives no field schema and no
  run-to-run variance.

Not to be confused with SWEeper-Bench (arXiv 2610.14096), which is about
discovering bugs in interactive software.

## Why it is a good second testbed

* **Real progress is tiny**, so it tests whether a dynamic eval can tell small
  gains from noise. In the simulation, a +0.35 pp gain on the original bugs
  needs about 100 repos × 3 runs per agent to detect at 70% power. A +0.8 pp
  gain needs 40 repos × 3 runs (see [DETECTION.md](DETECTION.md)).
* **Contamination is a live risk.** Every bug comes from a public issue and PR,
  so a model can have trained on the fixes. That is the `static_memorizer`
  case. Fresh injected bugs are the comparison no one can have seen.
* **It has a built-in partial-solution ladder.** The paper's information levels
  (none < file names < line ranges < issue text: 4.8 < 11 < 19 < 75% for Sol)
  give the rank probe its rungs.
* **Pass/fail at very low rates** is where the raw-scale DiD fails and the Rasch
  scale is needed.

## What is wired (`dyneval.plugins.swesweep`)

| piece | what it does |
|---|---|
| loader | reads `tasks.jsonl`, one repository per line, through `FIELD_ALIASES` (SWE-bench-style names are accepted). **Check against the released harness**: the paper does not publish a schema. |
| `hint_level` | renders the information ladder into the prompt (shifting) |
| `inject_bugs` | records a SWE-smith-style injection request (count, method, seed). It is materialised in the repo's container, and the validity gate drops empty results. These are the fresh items. |
| `rebase_commit` | moves to another candidate base commit. Bugs must be re-extracted there before the variant is served; the gate refuses it until then. |
| graders | `standard` is the paper's rule. `hardened` adds hidden regression tests, such as tests from a later release that do not touch the bug. Oracle mode `mutant` applies mutated gold fixes for the mutation screen. |
| `execute` | **dry run by default**: writes `task.json` (no bugs, no gold patches, no hidden tests) and a separate `grader_only.json`, then returns an infra error that carries the exact runner and grader commands. Launches nothing. |
| `read_results` / `to_obs` | per-bug results → `RunResult` (a regression zeroes the score) → per-bug detector rows, with repo as the cluster and injected bugs as fresh items |
| `plan()` / `dyneval swesweep plan` | counts agent runs, grading passes and sandbox hours, and estimates USD from the paper's per-repo prices |

```bash
dyneval swesweep plan --repos 100 --runs 3 --agents 2 --model sol-5.6-xhigh
# 600 agent runs, up to 7,200 sandbox hours, about $43k
```

The runner and grader commands (`run_cmd`, `grade_cmd`) are placeholders until
the released harness is checked. The non-dry-run path has not been run.

## Suggested first real step (needs your go-ahead)

A cheap pilot that measures the one number the simulation guesses: run-to-run
noise. Use Luna 5.6 (about $2 per repo) on the 20-repo ablation subset from the
paper, 3 runs each for a frozen control and one candidate. That is 120 runs, about
$270. Feed the per-bug results through `to_obs` and `judge`, then re-run
the power analysis with the measured noise.
