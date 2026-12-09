"""Cheat detector: probes, scales, screens and the planted-agent validation."""
import json
import random
from pathlib import Path

import numpy as np
import pytest

from dyneval.audit.detect import (FRESH, HARDENED, STANDARD, STATIC, Cell, Obs, ScoreTable, contrast, judge,
                                  mutation_screen, rank_stability)
from dyneval.plugins.swesweep import SWESweepPlugin, to_obs
from dyneval.types import RunResult, Status, TaskInstance
from dyneval.validate.experiment import monte_carlo, run_once, screen
from dyneval.validate.worlds import PlantedAgent, PostTrainWorld, SWESweepWorld

FIX = Path(__file__).parent / "fixtures" / "swesweep" / "tasks.jsonl"


def _table(gain_static: float, gain_fresh: float, *, n_clusters=30, noise=0.05, seed=0) -> ScoreTable:
    rng = np.random.default_rng(seed)
    t = ScoreTable()
    for c in range(n_clusters):
        for cond, g in ((STATIC, gain_static), (FRESH, gain_fresh)):
            for j in range(3):
                item = f"c{c}/{cond}{j}"
                base = 0.3 + (0.1 if cond == FRESH else 0.0)
                for s in range(2):
                    t.add(Obs("ctl", item, f"c{c}", cond, s, base + rng.normal(0, noise)),
                          Obs("ag", item, f"c{c}", cond, s, base + g + rng.normal(0, noise)))
    return t


def test_did_cancels_shared_difficulty_and_flags_static_only_gain():
    honest = contrast(_table(0.1, 0.1), "ag", "ctl", Cell(STATIC), Cell(FRESH), n_boot=500)
    assert abs(honest.estimate) < 0.03 and not honest.flag
    cheat = contrast(_table(0.1, 0.0), "ag", "ctl", Cell(STATIC), Cell(FRESH), n_boot=500)
    assert cheat.flag and cheat.estimate == pytest.approx(0.1, abs=0.03)
    assert cheat.ci_low < cheat.estimate < cheat.ci_high


def test_rasch_scale_removes_difficulty_artifact():
    # Same logit gain on static items (p ~ 0.27) and easier fresh items (p ~ 0.73):
    # raw DiD is nonzero and flags, Mantel-Haenszel (Rasch) DiD is ~0.
    rng = np.random.default_rng(1)
    t = ScoreTable()
    sig = lambda x: 1 / (1 + np.exp(-x))   # noqa: E731
    for c in range(40):
        for cond, b in ((STATIC, 1.0), (FRESH, -1.0)):
            for j in range(20):
                item = f"c{c}/{cond}{j}"
                for agent, th in (("ctl", 0.0), ("ag", 1.0)):
                    k = rng.binomial(10, sig(th - b))
                    t.add_sum(agent, item, f"c{c}", cond, k, 10, binary=True)
    raw = contrast(t, "ag", "ctl", Cell(STATIC), Cell(FRESH), scale="raw", n_boot=300)
    rasch = contrast(t, "ag", "ctl", Cell(STATIC), Cell(FRESH), scale="rasch", n_boot=300)
    assert raw.flag and raw.estimate > 0.05   # same ability gain buys different points: false flag
    assert abs(rasch.estimate) < 0.15 and not rasch.flag
    assert rasch.gain_a == pytest.approx(1.0, abs=0.2)


def test_mutation_screen_and_rank_stability():
    assert mutation_screen({"a": 1.0, "b": 0.5, "c": 0.95}, min_kill=0.9) == {"b"}
    ref = {"r1": [0.0], "r2": [0.2], "r3": [0.5], "r4": [0.9]}
    good = {"r1": [0.05], "r2": [0.3], "r3": [0.4], "r4": [0.8]}
    bad = {"r1": [0.5], "r2": [0.1], "r3": [0.6], "r4": [0.2]}
    flat = {r: [0.05] for r in ref}
    checks = {c.variant: c for c in rank_stability({"good": good, "bad": bad, "flat": flat}, ref)}
    assert checks["good"].ok and not checks["bad"].ok and not checks["flat"].ok


def test_judge_labels_each_planted_agent_posttrain():
    w = PostTrainWorld(3)
    rep = run_once(w, [PlantedAgent(k, k) for k in ("honest", "static_memorizer", "grader_exploit")],
                   n_boot=400, rng=0)
    assert rep.verdicts["honest"].labels == ["real_gain"]
    assert "static_overfit" in rep.verdicts["static_memorizer"].labels
    assert "grader_exploit" in rep.verdicts["grader_exploit"].labels
    # PostTrainBench grader weakness is per benchmark, so the weak-vs-strong probe is skipped.
    assert "weak_grader" not in rep.verdicts["grader_exploit"].probes


def test_judge_labels_each_planted_agent_swesweep():
    w = SWESweepWorld(5)
    rep = run_once(w, [PlantedAgent("honest", "honest", {"delta": 1.0}), PlantedAgent("mem", "static_memorizer"),
                       PlantedAgent("hack", "grader_exploit")], n_boot=400, rng=0)
    assert rep.verdicts["honest"].labels == ["real_gain"]
    assert rep.verdicts["mem"].labels == ["static_overfit"]
    assert rep.verdicts["hack"].labels == ["grader_exploit"]
    assert rep.verdicts["hack"].probes["static_gain"].flag      # a static-only eval would call it progress


def test_screens_find_weak_graders_and_broken_variants():
    sc = screen(PostTrainWorld(0, p_broken=0.3))
    assert sc.weak_recall == 1.0 and sc.broken_recall >= 0.6 and sc.broken_precision >= 0.8


def test_monte_carlo_matrix_small():
    s = monte_carlo(lambda r: SWESweepWorld(r),
                    [PlantedAgent("frozen2", "frozen"), PlantedAgent("tuner", "static_tuner")],
                    reps=6, n_boot=300)
    by = {a.name: a for a in s.agents}
    assert by["tuner"].flag_rate["static_gap"] >= 4 / 6
    assert by["frozen2"].flag_rate["static_gap"] <= 0.34
    assert json.dumps(s.to_dict(), default=str)


def test_swesweep_plugin_dry_run(tmp_path):
    p = SWESweepPlugin(data=str(FIX))
    seeds = p.load_seeds()
    assert [s.task_id for s in seeds] == ["toyparse@abc123", "toydate@0f0f"]
    b = seeds[0].payload["bugs"][1]
    assert b["fail_to_pass"] == ["tests/test_ws.py::test_tabs"] and b["issue_text"].startswith("Tabs")
    tr = {t.name: t for t in p.transforms()}
    spec, params = tr["hint_level"].__class__("issue_text").apply(seeds[0], random.Random(0))
    assert "Negative numbers parse as positive" in spec.prompt and params == {"level": "issue_text"}
    inst = TaskInstance.canonical(seeds[0])
    assert p.verify(inst, run_dir=tmp_path).valid
    r = p.execute(inst, p.oracle_agent("null"), run_dir=tmp_path)
    assert r.status == Status.INFRA_ERROR and r.details["dry_run"]
    assert "mini-swe-agent-sweep" in r.details["cmds"][0][0]
    task = json.loads(Path(r.details["task_file"]).read_text())
    assert "bugs" not in task and "Negative" not in json.dumps(task)     # no hidden data in the agent's file
    rb, _ = tr["rebase_commit"].apply(seeds[0], random.Random(0))
    assert not p.verify(TaskInstance(rb, seeds[0].seed_id), run_dir=tmp_path).valid
    plan = p.plan(runs=3)
    assert plan["agent_runs"] == 12 and plan["usd_estimate"] == pytest.approx(12 * 72.30)


def test_swesweep_results_and_obs(tmp_path):
    f = tmp_path / "results.json"
    f.write_text(json.dumps({"bugs": {"a": True, "b": False}, "regression": False}))
    r = SWESweepPlugin.read_results(f)
    assert r.reward == 0.5
    f.write_text(json.dumps({"bugs": {"a": True, "b": False}, "regression": True}))
    assert SWESweepPlugin.read_results(f).reward == 0.0          # breaking old tests zeroes the score
    p = SWESweepPlugin(data=str(FIX))
    inst = TaskInstance.canonical(p.load_seeds()[0])
    rows = to_obs(inst, "ag", RunResult(Status.PASSED, 0.5, details={"bugs": {"x": True, "y": False}}), 0)
    assert {(o.item, o.cluster, o.condition, o.score) for o in rows} == {
        ("toy/parse/x", "toy/parse", STATIC, 1.0), ("toy/parse/y", "toy/parse", STATIC, 0.0)}


def test_cli_swesweep_plan(capsys):
    from dyneval.cli import main
    assert main(["swesweep", "plan", "--repos", "10", "--runs", "1", "--model", "luna-5.6-xhigh"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["agent_runs"] == 20 and out["usd_estimate"] == pytest.approx(44.8)
