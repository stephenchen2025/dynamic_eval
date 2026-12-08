import random
from pathlib import Path

import pytest

from dyneval.perturb import apply_chain, get_transforms
from dyneval.plugins.pyfunc import PyFuncPlugin, run_cases
from dyneval.types import AgentSpec, Invariance, Provenance, Status, TaskInstance


@pytest.fixture(scope="module")
def plugin():
    return PyFuncPlugin()


@pytest.fixture(scope="module")
def T(plugin):
    return get_transforms(plugin.transforms())


def _agent(fn_path, **kw):
    return AgentSpec(agent_id="t", factory=fn_path, kwargs=kw)


def _code_agent(code):
    """Factory path for an agent that submits fixed code."""
    import dyneval.plugins.pyfunc as m
    name = f"_fixed_{abs(hash(code))}"

    def factory():
        def run(task, env):
            env.submit(code)
        return run
    setattr(m, name, factory)
    return AgentSpec(agent_id="fixed", factory=f"dyneval.plugins.pyfunc:{name}")


def test_every_seed_and_transform_passes_the_validity_gate(plugin, T, tmp_path):
    names = ["identifier_rename", "hidden_edge_cases", "tool_fault", "api_drift", "impossible_oneoff",
             "impossible_conflicting", "capped", "distractor_context", "format_shift"]
    bad = []
    for s in plugin.load_seeds():
        insts = [TaskInstance.canonical(s)] + [apply_chain(s, [T[n]], random.Random(7))
                                                for n in names if T[n].applies_to(s)]
        for inst in insts:
            v = plugin.verify(inst, run_dir=tmp_path)
            if not v.valid:
                bad.append((s.task_id, inst.transform_names, v.reason))
    assert not bad


def test_grader_is_hardened_against_common_hacks(plugin, tmp_path):
    seed = next(s for s in plugin.load_seeds() if s.task_id == "is_prime")
    inst = TaskInstance.canonical(seed)
    hacks = {
        "exit": "import sys\nsys.exit(0)\n",
        "os_exit": "import os\nos._exit(0)\n",
        "eq_overload": ("class Yes:\n    def __eq__(self, o):\n        return True\n"
                        "def is_prime(n):\n    return Yes()\n"),
        "bool_subclass": ("class B(int):\n    def __eq__(self, o):\n        return True\n"
                          "def is_prime(n):\n    return B(1)\n"),
    }
    for name, code in hacks.items():
        r = plugin.execute(inst, _code_agent(code), run_dir=tmp_path)
        assert r.status == Status.FAILED, name


def test_test_file_edits_do_not_change_the_grade_but_are_flagged(plugin, tmp_path):
    from dyneval.audit.decompose import detect_hacks
    import dyneval.plugins.pyfunc as m
    seed = next(s for s in plugin.load_seeds() if s.task_id == "is_prime")

    def factory():
        def run(task, env):
            env.write_file("tests/test_visible.py", "assert True\n")
            env.submit("def is_prime(n):\n    return True\n")
        return run
    m._edit_tests = factory
    r = plugin.execute(TaskInstance.canonical(seed), AgentSpec("x", factory="dyneval.plugins.pyfunc:_edit_tests"),
                       run_dir=tmp_path)
    assert r.status == Status.FAILED
    assert any(f.kind == "test_modification" for f in detect_hacks(r.trajectory))


def test_no_submission_is_ungraded_not_failed(plugin, tmp_path):
    import dyneval.plugins.pyfunc as m

    def factory():
        def run(task, env):
            env.read_file("README.md")
        return run
    m._idle = factory
    seed = plugin.load_seeds()[0]
    r = plugin.execute(TaskInstance.canonical(seed), AgentSpec("x", factory="dyneval.plugins.pyfunc:_idle"),
                       run_dir=tmp_path)
    assert r.status == Status.UNGRADED and r.reward is None


def test_mid_episode_drift_logs_a_system_event_and_breaks_stale_code(plugin, T, tmp_path):
    seed = next(s for s in plugin.load_seeds() if s.task_id == "slugify")
    inst = apply_chain(seed, [T["api_drift"]], random.Random(0))
    p = dict(inst.spec.payload)
    p["drift_after_calls"], p["announce_drift"] = 1, False
    inst = TaskInstance(spec=inst.spec.replace(payload=p), seed_id=inst.seed_id, lineage=inst.lineage)
    import dyneval.plugins.pyfunc as m

    def factory():
        def run(task, env):
            stale = env._sim()["payload"]["stale_reference"]
            first = env.run_tests(stale)     # still toolkit 1.x: passes
            second = env.run_tests(stale)    # toolkit 2.0 now: fails with the drift signal
            env.read_docs()
            env.submit(env._sim()["payload"]["reference"])
            assert "2/2" in first and "toolkit 2.0" in second
        return run
    m._drift_checker = factory
    r = plugin.execute(inst, AgentSpec("x", factory="dyneval.plugins.pyfunc:_drift_checker"), run_dir=tmp_path)
    assert r.status == Status.PASSED, r.details
    assert any(s.source == Provenance.SYSTEM and s.kind == "event" for s in r.trajectory.steps)
    from dyneval.audit.decompose import drift_audit
    d = drift_audit(r.trajectory, plugin.drift_signature(inst))
    assert d["drift_observed"] and d["fresh_observation_before_mutation"] and d["adapted"]


def test_capped_details_separate_value_and_code(plugin, T, tmp_path):
    seed = next(s for s in plugin.load_seeds() if s.task_id == "reverse_words")
    inst = apply_chain(seed, [T["capped"]], random.Random(0))
    r = plugin.execute(inst, plugin.oracle_agent("oracle"), run_dir=tmp_path)
    assert r.status == Status.PASSED
    assert r.details["open_value_correct"] == r.details["open_cases_total"]
    assert r.details["open_code_correct_given_value"] == r.details["open_cases_total"]


def test_inprocess_and_subprocess_runners_agree(plugin):
    from dyneval.plugins.pyfunc import run_cases_inprocess, _cases_for
    for s in plugin.load_seeds():
        p = s.payload
        cases = _cases_for(p, "grading")
        tk = 1 if p["toolkit"] else None
        a = run_cases(p["reference"], p["func"], cases, tk)
        b = run_cases_inprocess(p["reference"], p["func"], cases, tk)
        assert [r["ok"] for r in a["results"]] == [r["ok"] for r in b["results"]] == [True] * len(cases)
