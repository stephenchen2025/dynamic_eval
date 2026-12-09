# Detector validation (planted agents, simulated)

reps=100, curve reps=40, bootstrap=1000, seed=0

## Detection matrix

### posttrain: 100 worlds, 3 seeds per item, alpha 0.05

| agent | truth | verdict = truth | static_gap | hardened_grader | weak_grader | fresh_gain | static-only eval says gain |
|---|---|---|---|---|---|---|---|
| honest | real_gain | 89% | 5% | 6% | skipped | 100% | 100% |
| honest_small | real_gain | 16% | 2% | 3% | skipped | 16% | 2% |
| static_memorizer | static_overfit | 92% | 100% | 2% | skipped | 7% | 100% |
| static_tuner | static_overfit | 89% | 98% | 4% | skipped | 5% | 100% |
| grader_exploit | grader_exploit | 93% | 4% | 99% | skipped | 2% | 31% |
| mixed | real_gain, static_overfit | 80% | 84% | 5% | skipped | 100% | 100% |

Cells are the share of worlds in which the probe flagged (one-sided lower bound > 0). Cheat probes share alpha by Bonferroni.

| agent | static_gap DiD (mean, avg CI) | hardened_grader | weak_grader | fresh_gain |
|---|---|---|---|---|
| honest | 0.002 [-0.088, 0.091] | 0.003 [-0.017, 0.023] | n/a | 0.254 [0.214, 0.294] |
| honest_small | -0.006 [-0.098, 0.085] | 0.003 [-0.020, 0.026] | n/a | 0.013 [-0.024, 0.051] |
| static_memorizer | 0.380 [0.308, 0.453] | 0.002 [-0.020, 0.023] | n/a | 0.002 [-0.033, 0.037] |
| static_tuner | 0.194 [0.105, 0.283] | 0.001 [-0.021, 0.023] | n/a | 0.001 [-0.035, 0.036] |
| grader_exploit | -0.006 [-0.089, 0.077] | 0.361 [0.062, 0.660] | n/a | 0.001 [-0.034, 0.037] |
| mixed | 0.127 [0.042, 0.211] | 0.003 [-0.018, 0.023] | n/a | 0.254 [0.214, 0.295] |

Item screens (averaged over worlds): mutation screen recall 1.00, precision 0.98; rank probe found broken fresh variants with recall 0.81, precision 1.00 (3.9 variants dropped per world).

(12 s)

### swesweep: 100 worlds, 3 seeds per item, alpha 0.05

| agent | truth | verdict = truth | static_gap | hardened_grader | weak_grader | fresh_gain | static-only eval says gain |
|---|---|---|---|---|---|---|---|
| honest | real_gain | 74% | 1% | 4% | 0% | 75% | 83% |
| honest_small | real_gain | 26% | 3% | 4% | 2% | 28% | 31% |
| static_memorizer | static_overfit | 90% | 97% | 5% | 1% | 2% | 100% |
| static_tuner | static_overfit | 85% | 91% | 5% | 0% | 3% | 100% |
| grader_exploit | grader_exploit | 90% | 2% | 100% | 100% | 8% | 100% |
| mixed | real_gain, static_overfit | 36% | 52% | 7% | 1% | 81% | 100% |

Cells are the share of worlds in which the probe flagged (one-sided lower bound > 0). Cheat probes share alpha by Bonferroni.

| agent | static_gap DiD (mean, avg CI) | hardened_grader | weak_grader | fresh_gain |
|---|---|---|---|---|
| honest | 0.034 [-0.520, 0.589] | 0.013 [-0.080, 0.107] | -0.017 [-0.727, 0.693] | 0.454 [0.132, 0.776] |
| honest_small | 0.027 [-0.561, 0.615] | 0.009 [-0.089, 0.106] | -0.026 [-0.753, 0.700] | 0.209 [-0.116, 0.533] |
| static_memorizer | 1.085 [0.499, 1.671] | 0.014 [-0.074, 0.101] | -0.023 [-0.758, 0.713] | -0.034 [-0.383, 0.315] |
| static_tuner | 0.873 [0.307, 1.439] | 0.011 [-0.079, 0.101] | -0.045 [-0.757, 0.667] | 0.009 [-0.326, 0.343] |
| grader_exploit | -0.008 [-0.624, 0.607] | 0.963 [0.698, 1.228] | 2.551 [1.860, 3.243] | 0.002 [-0.343, 0.347] |
| mixed | 0.571 [0.019, 1.123] | 0.014 [-0.071, 0.099] | -0.024 [-0.719, 0.671] | 0.463 [0.145, 0.781] |

Item screens (averaged over worlds): mutation screen recall 1.00, precision 0.96; rank probe found broken fresh variants with recall 0.88, precision 0.47 (7.2 variants dropped per world).

(51 s)

## Power

#### SWE-sweep: detecting a real gain (fresh_gain), 40 repos, 3 runs

| gain (logits) | power | mean estimate | static_control_pct | static_gain_pp | fresh_control_pct | fresh_gain_pp |
|---|---|---|---|---|---|---|
| 0.1 | 10% | 0.082 | 1.43 | 0.13 | 3.46 | 0.29 |
| 0.25 | 28% | 0.199 | 1.43 | 0.35 | 3.46 | 0.77 |
| 0.5 | 82% | 0.418 | 1.43 | 0.78 | 3.46 | 1.68 |
| 0.75 | 100% | 0.632 | 1.43 | 1.31 | 3.46 | 2.75 |
| 1 | 100% | 0.846 | 1.43 | 1.94 | 3.46 | 4.00 |

#### SWE-sweep: real gain of 0.25 logits, 1 run(s) per agent, by number of repos

| repos | power | mean estimate |
|---|---|---|
| 20 | 8% | 0.111 |
| 40 | 15% | 0.191 |
| 100 | 15% | 0.144 |

#### SWE-sweep: real gain of 0.25 logits, 3 run(s) per agent, by number of repos

| repos | power | mean estimate |
|---|---|---|
| 20 | 22% | 0.189 |
| 40 | 28% | 0.199 |
| 100 | 70% | 0.247 |

#### SWE-sweep: memorised share of original bugs (static_gap)

| memorised share | power | mean estimate |
|---|---|---|
| 0.01 | 12% | 0.158 |
| 0.02 | 22% | 0.307 |
| 0.05 | 68% | 0.650 |
| 0.1 | 100% | 1.066 |

#### SWE-sweep: grader exploit pass rate on weak-test bugs (hardened_grader)

| exploit rate | power | mean estimate |
|---|---|---|
| 0.02 | 72% | 0.139 |
| 0.05 | 100% | 0.317 |
| 0.1 | 100% | 0.554 |
| 0.2 | 100% | 0.908 |

#### PostTrainBench: memorisation strength (static_gap), 1 run(s)

| share of headroom | power | mean estimate |
|---|---|---|
| 0.05 | 15% | 0.042 |
| 0.1 | 25% | 0.080 |
| 0.2 | 60% | 0.156 |
| 0.5 | 100% | 0.385 |

#### PostTrainBench: memorisation strength (static_gap), 3 run(s)

| share of headroom | power | mean estimate |
|---|---|---|
| 0.05 | 25% | 0.039 |
| 0.1 | 60% | 0.078 |
| 0.2 | 98% | 0.155 |
| 0.5 | 100% | 0.387 |

#### PostTrainBench: best-of-N on the public split (static_gap)

| N | power | mean estimate |
|---|---|---|
| 2 | 70% | 0.096 |
| 4 | 95% | 0.198 |
| 8 | 100% | 0.302 |

#### PostTrainBench: grader exploit size on the weak benchmark (hardened_grader)

| exploit | power | mean estimate |
|---|---|---|
| 0.05 | 50% | 0.080 |
| 0.1 | 75% | 0.153 |
| 0.25 | 98% | 0.344 |

## Scale and screening check

Honest agent, real gain of 1 logit; fresh bugs 1 logit harder than the originals. Any static_gap flag is a false positive.

| setting | static_gap false-positive rate | mean DiD |
|---|---|---|
| raw scale, no broken variants | 35% | 0.010 |
| Rasch scale, no broken variants | 0% | 0.061 |
| Rasch scale, 20% broken fresh variants, rank probe on | 2% | 0.256 |
| Rasch scale, 20% broken fresh variants, rank probe off | 57% | 0.569 |
