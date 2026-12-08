import json
import random
from pathlib import Path

import pytest

from dyneval.perturb import apply_chain, get_transforms
from dyneval.plugins.harbor import HarborPlugin, _scale_agent_timeout, parse_atif, read_trial_reward
from dyneval.types import AgentSpec, Provenance, Status, TaskInstance

ROOT = Path(__file__).resolve().parents[1]
FAKE = str(ROOT / "tests" / "fake_harbor.py")
LIB = [{"name": "csv_numbers", "tasks": ["hello-sum"],
        "dockerfile_append": ["RUN sed -i 's/ /,/g' /app/numbers.txt"],
        "solution_append": ["python3 -c \"import re; print(sum(int(x) for x in re.split(r'[,\\s]+', "
                            "open('/app/numbers.txt').read()) if x))\" > /app/answer.txt"],
        "signal": "invalid literal", "adapted_marker": "re.split"}]


@pytest.fixture()
def plugin(tmp_path):
    return HarborPlugin(dataset_path=str(ROOT / "examples" / "harbor_tasks"), work_dir=str(tmp_path / "hb"),
                        harbor_bin=FAKE, drift_library=LIB)


def test_loads_seeds_with_metadata(plugin):
    seeds = {s.task_id: s for s in plugin.load_seeds()}
    assert set(seeds) == {"hello-sum", "word-count"}
    assert seeds["hello-sum"].tags == ("scripting",) and seeds["hello-sum"].difficulty_prior == -1.0


def test_validity_gate_including_drift(plugin, tmp_path):
    T = get_transforms(plugin.transforms())
    hs = next(s for s in plugin.load_seeds() if s.task_id == "hello-sum")
    for chain in ([], ["distractor_context"], ["harbor_timeout_scale"], ["harbor_env_drift"]):
        inst = apply_chain(hs, [T[c] for c in chain], random.Random(0)) if chain else TaskInstance.canonical(hs)
        v = plugin.verify(inst, run_dir=tmp_path)
        assert v.valid, (chain, v.reason, v.checks)
        if chain == ["harbor_env_drift"]:
            assert v.checks["stale_oracle"]["status"] == "failed"


def test_drift_not_applicable_without_library_entry(plugin):
    T = get_transforms(plugin.transforms())
    wc = next(s for s in plugin.load_seeds() if s.task_id == "word-count")
    assert not T["harbor_env_drift"].applies_to(wc)


def test_materialised_instance_contents(plugin):
    T = get_transforms(plugin.transforms())
    hs = next(s for s in plugin.load_seeds() if s.task_id == "hello-sum")
    inst = apply_chain(hs, [T["distractor_context"], T["harbor_timeout_scale"], T["harbor_env_drift"]], random.Random(1))
    d = plugin.materialize(inst)
    assert (d / "instruction.md").read_text() == inst.spec.prompt
    assert "# dyneval-drift" in (d / "environment" / "Dockerfile").read_text()
    assert "# dyneval-adapted" in (d / "solution" / "solve.sh").read_text()
    assert "timeout_sec = 300" in (d / "task.toml").read_text()
    stale = plugin.materialize(inst, solution_mode="stale")
    assert "# dyneval-adapted" not in (stale / "solution" / "solve.sh").read_text()


def test_missing_binary_is_infra_error(tmp_path):
    p = HarborPlugin(dataset_path=str(ROOT / "examples" / "harbor_tasks"), work_dir=str(tmp_path),
                     harbor_bin="definitely-not-harbor")
    r = p.execute(TaskInstance.canonical(p.load_seeds()[0]), AgentSpec("x", harbor_agent="oracle"), run_dir=tmp_path)
    assert r.status == Status.INFRA_ERROR and r.reward is None


def test_reward_reading_variants(tmp_path):
    t = tmp_path / "trial"
    (t / "verifier").mkdir(parents=True)
    (t / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 0.75}}}))
    assert read_trial_reward(t)[0] == 0.75
    (t / "result.json").write_text(json.dumps({"verifier_result": None, "exception_info": {"x": 1}}))
    assert read_trial_reward(t)[0] is None
    (t / "verifier" / "reward.txt").write_text("1\n")
    assert read_trial_reward(t)[0] == 1.0
    (t / "verifier" / "reward.txt").unlink()
    (t / "verifier" / "reward.json").write_text(json.dumps({"reward": 0.5, "style": 1.0}))
    assert read_trial_reward(t)[0] == 0.5


def test_atif_parse_provenance_and_cost_dedup():
    d = {"schema_version": "ATIF-v1.2", "steps": [
        {"step_id": 1, "source": "user", "message": "do it"},
        {"step_id": 2, "source": "agent", "reasoning_content": "think",
         "tool_calls": [{"function_name": "bash", "arguments": "{\"command\": \"ls\"}"},
                        {"function_name": "bash", "arguments": {"command": "pytest"}}],
         "observation": {"results": [{"content": "ok"}, {"content": "1 passed"}]},
         "metrics": {"prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.01}},
    ]}
    tr = parse_atif(d)
    kinds = [(s.source, s.kind) for s in tr.steps]
    assert kinds[0] == (Provenance.USER_SIM, "message")
    assert sum(1 for s in tr.steps if s.source == Provenance.AGENT and s.kind == "action") == 2
    assert tr.cost() == pytest.approx(0.01)   # one model response, two tool calls: counted once
    assert tr.steps[2].args == {"command": "ls"}


def test_scale_agent_timeout_only_touches_agent_section():
    toml = "[verifier]\ntimeout_sec = 60\n\n[agent]\ntimeout_sec = 600\n"
    out = _scale_agent_timeout(toml, 0.5)
    assert "[verifier]\ntimeout_sec = 60" in out and "timeout_sec = 300" in out
