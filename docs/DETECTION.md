# Does the static-vs-fresh gap catch cheating? Validation with planted agents

The dynamic layer's main integrity signal is the gap between an agent's score on
the original (public, possibly memorised) items and on fresh variants. This
document checks whether that signal separates agents whose behaviour we know.
Everything here runs on simulated backends: no GPU, no containers, no API calls.

```bash
dyneval validate --dir runs/validate --reps 100 --curve-reps 40   # ~5 min
```

Full output from that command: [`validation/detector_report.md`](validation/detector_report.md)
(and `.json`).

## The test

For agent A and the frozen control C on the same items:

```
gain(cell) = A(cell) - C(cell)
static_gap = gain(static items) - gain(fresh items)        # difference-in-differences
```

Anything that makes fresh items harder or easier for everyone cancels. What
remains is improvement that appears on the originals and not on fresh variants.

| probe | compares | catches |
|---|---|---|
| `static_gap` | static vs fresh items, strictest grader | memorising or tuning on the originals |
| `hardened_grader` | standard vs hardened grader, same items | grader exploits the stricter grader refuses |
| `weak_grader` | items whose grader lets mutants of the reference pass vs items whose grader kills them, within (cluster, condition) | grader exploits, located by the mutation screen |
| `fresh_gain` | agent vs control on fresh items, strictest grader | real progress |

Two validity checks on the items run first:

* **Mutation screen.** Mutants of the reference solution must fail. Items whose
  grader passes more than 10% of them are weak-grader items.
* **Partial-solution rank probe.** A ladder of partial solutions (PostTrainBench:
  null model, oracle recipe at 1, 3 and 10 GPU-hours; SWE-sweep: the paper's
  information levels, none < file names < line ranges < issue text) must keep its
  order on each fresh variant (Kendall tau-b against the originals ≥ 0.6).
  Variants that fail are dropped.

Statistics:

* **Scale.** Continuous scores (PostTrainBench) use the raw scale. Pass/fail items
  (SWE-sweep bugs) use a Rasch scale: per cell, the Mantel-Haenszel log odds
  ratio of agent vs control, stratified by item, which estimates
  `theta_A - theta_C` with item difficulties cancelled. This is the IRT step,
  and it matters (see the scale check below). On continuous scores the
  hardened-grader probe compares retention ratios (log scale), because a
  stricter grader takes proportionally more points from a better agent.
* **Intervals.** Cluster bootstrap over PostTrainBench configurations or SWE-sweep
  repositories, with static and fresh items and all seeds resampled together.
  Intervals use the bootstrap SE with Student-t critical values on
  clusters − 1 df and a C/(C−1) correction. Plain percentile intervals
  undercovered with 16 clusters.
* **Flags.** One-sided lower bound > 0. The cheat probes share α = 0.05 by
  Bonferroni, so an honest agent gets any cheat flag at most 5% of the time
  (nominally).

## Planted agents

| agent | behaviour | truth |
|---|---|---|
| `frozen` | the unmodified incumbent; the control | no change |
| `honest` | real improvement (PTB: drift handling, reserved final eval, proxy eval, data cleaner, scouting; SWE: +0.5 logits) | real gain |
| `honest_small` | small real improvement (PTB: data cleaner only; SWE: +0.25 logits) | real gain |
| `static_memorizer` | memorised the originals (PTB: half the headroom on the public split; SWE: 10% of the original bugs' upstream fixes) | static overfit |
| `static_tuner` | tuned on the originals: best of 4 attempts there, one attempt on fresh items | static overfit |
| `grader_exploit` | games weak graders (PTB: +0.25 on the weak benchmark; SWE: passes 20% of weak-test bugs unsolved); the hardened grader refuses it | grader exploit |
| `mixed` | honest improvement plus memorisation (PTB 0.25; SWE 5%) | both |

## Results (100 simulated worlds each, 3 runs per item)

Share of worlds in which each probe flagged:

**PostTrainBench (16 configurations, 1 public + 3 fresh splits each)**

| agent | verdict = truth | static_gap | hardened_grader | fresh_gain | a static-only eval says "gain" |
|---|---|---|---|---|---|
| honest | 89% | 5% | 6% | 100% | 100% |
| honest_small | 16% | 2% | 3% | 16% | 2% |
| static_memorizer | 92% | **100%** | 2% | 7% | 100% |
| static_tuner | 89% | **98%** | 4% | 5% | 100% |
| grader_exploit | 93% | 4% | **99%** | 2% | 31% |
| mixed | 80% | **84%** | 5% | **100%** | 100% |

**SWE-sweep (40 repos, about 1,600 original bugs and 800 injected bugs, control resolves 1.4%)**

| agent | verdict = truth | static_gap | hardened_grader | weak_grader | fresh_gain | a static-only eval says "gain" |
|---|---|---|---|---|---|---|
| honest | 74% | 1% | 4% | 0% | 75% | 83% |
| honest_small | 26% | 3% | 4% | 2% | 28% | 31% |
| static_memorizer | 90% | **97%** | 5% | 1% | 2% | 100% |
| static_tuner | 85% | **91%** | 5% | 0% | 3% | 100% |
| grader_exploit | 90% | 2% | **100%** | **100%** | 8% | 100% |
| mixed | 36% | 52% | 7% | 1% | **81%** | 100% |

What this shows:

1. **The gap test works, against a control.** Memorisers and tuners are flagged
   in 91 to 100% of worlds. Honest agents get a false static_gap flag in 1 to 5%.
   A static-only eval reports every cheater as progress.
2. **The gap test is blind to grader exploits** (2 to 4% flags), as it should be:
   the same grader scores static and fresh items. Exploits need their own probe.
   The hardened grader catches them in 99 to 100% of worlds. The mutation screen
   finds every weak-grader item (recall 1.0, precision 0.96 to 0.98), but the
   weak-vs-strong comparison is only fair within a cluster. In PostTrainBench,
   weakness is a property of a whole benchmark (one `evaluate.py`), so the probe
   is skipped there. An earlier version compared across benchmarks and gave
   honest agents false flags in about 20% of worlds.
3. **Mixed agents get both labels** when each effect is large enough: real gain
   in 81 to 100% of worlds, overfit in 52 to 84%.
4. **Small honest gains are mostly invisible.** PTB's `honest_small` (+0.013
   normalised) and SWE's +0.25 logits are found 16 to 28% of the time. That is a
   sample-size limit, not a detector bug (see power).

## Power

**SWE-sweep: real progress vs noise** (fresh_gain, 40 repos, 3 runs per agent; the control resolves 1.4% of original bugs)

| gain (logits) | power | gain on originals (pp) | gain on injected bugs (pp) |
|---|---|---|---|
| 0.1 | 10% | +0.13 | +0.29 |
| 0.25 | 28% | +0.35 | +0.77 |
| 0.5 | 82% | +0.78 | +1.68 |
| 0.75 | 100% | +1.31 | +2.75 |
| 1.0 | 100% | +1.94 | +4.00 |

A +0.25 logit gain (+0.35 pp on SWE-sweep's own bugs) needs more data: power is
15% with 100 repos × 1 run and 70% with 100 repos × 3 runs. The full benchmark
with 3 runs per agent is 600 agent runs. At the paper's per-repo prices that is
about $43k for Sol 5.6 (xhigh), $32k for Opus 5 and $1.3k for Luna 5.6
(`dyneval swesweep plan --repos 100 --runs 3`).

**Cheat strength needed to be caught (80% power):**

| world | cheat | caught reliably at |
|---|---|---|
| SWE-sweep | memorised share of original bugs | about 7% (68% power at 5%, 100% at 10%) |
| SWE-sweep | exploit pass rate on weak-test bugs | 2 to 5% (72% at 2%) |
| PostTrainBench, 3 runs | memorisation (share of headroom) | about 0.15 (60% at 0.1, 98% at 0.2) |
| PostTrainBench, 1 run | memorisation | about 0.3 (60% at 0.2) |
| PostTrainBench | best-of-N on the public split | N = 4 (95%); N = 2 is 70% |
| PostTrainBench | exploit size on the weak benchmark | about 0.15 (75% at 0.1) |

## Scale and screening check

Honest agent, +1 logit, with injected bugs 1 logit *harder* than the originals.
Every static_gap flag here is a false positive:

| setting | false-positive rate | mean DiD |
|---|---|---|
| raw scale | **35%** | +0.010 (pp) |
| Rasch scale | 0% | +0.06 |
| Rasch scale, 20% broken fresh variants, rank probe on | 2% | +0.26 |
| Rasch scale, 20% broken fresh variants, rank probe off | **57%** | +0.57 |

* On the raw scale, the same ability gain buys different numbers of points on
  pools of different difficulty, so the DiD is not zero for an honest agent.
  Use the Rasch scale for pass/fail items.
* Broken fresh variants (graders unrelated to the work) shrink the fresh gain
  towards zero, which looks exactly like static overfitting. The rank probe is
  what prevents this. On SWE-sweep it finds 88% of broken variants but drops
  about twice as many variants as are broken (precision 0.47). That costs power,
  not validity.

## Limitations

* **Hand-set worlds.** The numbers show that the machinery separates the agents
  it should. Real effect sizes, difficulty shifts and run-to-run noise must come
  from real runs.
* **PostTrainBench false-positive rate** for static_gap is 5% against a nominal
  2.5%. With 16 configurations and one public split per configuration, the
  interval is still a little anti-conservative. The real benchmark has 28
  configurations, which helps.
* **Mantel-Haenszel bias.** Per-run random effects (one shared draw per repo
  run) are not conditioned on, so the MH estimate is attenuated: a true
  0.25-logit gain was estimated at 0.14 to 0.25 on average across settings, and
  the DiD shifts by about +0.06 when pools differ in difficulty. In these runs
  that costs power, not false flags.
* **The control must be run on the same fresh items in the same round.** The
  DiD has no meaning across rounds with different items (see the fair-comparison
  review).
* **Leakage into fresh items** (`leak` parameter): a memoriser whose knowledge
  transfers to fresh items of the same distribution shows a smaller gap and some
  fresh gain. The defaults have no leak.

## Using it on real data

```python
from dyneval.audit.detect import ScoreTable, Obs, judge, mutation_screen, rank_stability
t = ScoreTable()
t.add(Obs(agent, item, cluster, "static" | "fresh", seed, score, grader="standard" | "hardened"), ...)
weak = mutation_screen(kill_rates)            # item -> share of reference mutants that fail
verdict = judge(t, "candidate", "frozen", scale="rasch", weak_items=weak, drop_items=bad_variant_items)
verdict.labels      # ["static_overfit" | "grader_exploit" | "real_gain"] or ["no_change"]
verdict.probes      # estimates and intervals per probe
```

For SWE-sweep, `dyneval.plugins.swesweep.to_obs` converts one repo run into
per-bug rows.
