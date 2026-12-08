"""FrontierSWE v2 wiring, tested on synthetic fixtures shaped like the real tasks.

Nothing here builds images or starts Harbor: generators and static checks are
pure file operations, and the container gate runs against a stubbed ``execute``
or a stubbed ``subprocess.run``.
"""
import csv
import io
import json
import random
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from dyneval.config import load_config
from dyneval.perturb import apply_chain, get_transforms
from dyneval.perturb.base import NotApplicable
from dyneval.plugins.frontierswe import ORACLE_FLAG, FrontierSWEPlugin
from dyneval.plugins.fswe_generators import SnookerResplit
from dyneval.plugins.harbor import _toml_set
from dyneval.types import AgentSpec, RunResult, Status, TaskInstance

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "fswe"


def make(tmp_path, **kw):
    opts = dict(dataset_path=str(FIX), work_dir=str(tmp_path / "w"), allow_unpinned=True)
    opts.update(kw)
    return FrontierSWEPlugin(**opts)


@pytest.fixture()
def plugin(tmp_path):
    return make(tmp_path)


def seed(p, task):
    return next(s for s in p.load_seeds() if s.task_id == task)


def gen(p, task, name, k=0):
    return apply_chain(seed(p, task), [get_transforms(p.transforms())[name]], random.Random(k))


def rows(path):
    return list(csv.DictReader(io.StringIO(Path(path).read_text())))


# ---- loading and pinning ------------------------------------------------------------------
def test_seeds_carry_the_parity_manifest(plugin):
    seeds = {s.task_id: s for s in plugin.load_seeds()}
    assert set(seeds) == {"astro-mini", "libexpat-optimization", "msms-denovo-generation", "qubit-routing",
                          "snooker-prediction"}
    m = seeds["libexpat-optimization"].payload["fswe"]
    assert m["agent"]["timeout_sec"] == 72000.0 and m["verifier"]["timeout_sec"] == 9000.0
    assert m["agent"]["docker_image"] != m["verifier"]["docker_image"]          # two images per task
    assert m["verifier"]["environment_mode"] == "separate" and m["agent"]["network_mode"] == "allowlist"
    assert m["has_solve_sh"] and not seeds["qubit-routing"].payload["fswe"]["has_solve_sh"]
    assert seeds["msms-denovo-generation"].payload["fswe"]["known_issues"]
    assert seeds["astro-mini"].tags == ("fixture", "gpu") and seeds["astro-mini"].difficulty_prior == 2.5


def test_cpu_only_and_task_filters(tmp_path):
    assert {s.task_id for s in make(tmp_path, cpu_only=True).load_seeds()} == {
        "libexpat-optimization", "qubit-routing", "snooker-prediction"}
    assert [s.task_id for s in make(tmp_path, tasks=["qubit-routing"]).load_seeds()] == ["qubit-routing"]


def test_commit_pin_is_enforced(tmp_path):
    repo = tmp_path / "fswe"
    shutil.copytree(FIX, repo)
    with pytest.raises(ValueError, match="not a git checkout"):
        FrontierSWEPlugin(dataset_path=str(repo), work_dir=str(tmp_path / "w")).load_seeds()
    git = ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-qm", "x"], check=True)
    with pytest.raises(ValueError, match="expected da83f84"):
        FrontierSWEPlugin(dataset_path=str(repo), work_dir=str(tmp_path / "w")).load_seeds()
    head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    p = FrontierSWEPlugin(dataset_path=str(repo / "tasks"), work_dir=str(tmp_path / "w"), expected_commit=head[:7])
    assert p.load_seeds() and p.grader_version() == f"frontierswe@{head[:12]}"


# ---- materialisation and harness env ------------------------------------------------------
def test_harness_env_tracks_scaled_budget(plugin):
    T = get_transforms(plugin.transforms())
    canon = TaskInstance.canonical(seed(plugin, "libexpat-optimization"))
    t = tomllib.loads((plugin.materialize(canon) / "task.toml").read_text())
    assert t["environment"]["env"] == {"TASK_BUDGET_SECS": "72000", "PX_TASK_NETWORK_MODE": "allowlist"}
    assert t["environment"]["docker_image"].endswith("b" * 64)                 # pin kept without a rebuild
    half = apply_chain(seed(plugin, "libexpat-optimization"), [T["harbor_timeout_scale"]], random.Random(0))
    t = tomllib.loads((plugin.materialize(half) / "task.toml").read_text())
    assert t["agent"]["timeout_sec"] == 36000 and t["environment"]["env"]["TASK_BUDGET_SECS"] == "36000"


def test_rebuild_unpins_or_retags_images(tmp_path):
    p = make(tmp_path)
    inst = gen(p, "libexpat-optimization", "fswe_libexpat_heldout")
    t = tomllib.loads((p.materialize(inst) / "task.toml").read_text())
    assert "docker_image" not in t["environment"] and "docker_image" not in t["verifier"]["environment"]
    assert t["verifier"]["environment"]["cpus"] == 4                          # rest of the table survives
    p2 = make(tmp_path / "b", image_registry="reg.example/dyn")
    t = tomllib.loads((p2.materialize(inst) / "task.toml").read_text())
    tag = f"reg.example/dyn/libexpat-optimization:dyn-{inst.instance_id[:12]}"
    assert t["environment"]["docker_image"] == tag == t["verifier"]["environment"]["docker_image"]


def test_toml_set_keeps_comments_and_creates_tables():
    text = "[a]\n# keep\nx = 1\n\n[b]\ny = 2\n"
    out = _toml_set(_toml_set(text, "a", {"x": None, "z": "q"}), "c.env", {"K": "v"})
    assert "# keep" in out and tomllib.loads(out) == {"a": {"z": "q"}, "b": {"y": 2}, "c": {"env": {"K": "v"}}}


# ---- generators ---------------------------------------------------------------------------
def test_libexpat_heldout_is_new_and_deterministic(plugin):
    a, b = gen(plugin, "libexpat-optimization", "fswe_libexpat_heldout", 3), \
        gen(plugin, "libexpat-optimization", "fswe_libexpat_heldout", 3)
    assert a.instance_id == b.instance_id
    bench = a.spec.payload["generated"][0]["params"]["bench"]
    assert {x[0] for x in bench} == {"tags", "attrs", "text", "ns"}
    assert not {x[3] for x in bench} & {5011, 5021, 5039, 5077, 5107}
    assert all(80 <= x[2] <= 160 and x[2] % 16 == 0 for x in bench)
    d = plugin.materialize(a)
    src = (d / "environment/tests/held_out.py").read_text()
    assert all(str(x[3]) in src for x in bench) and "def workloads()" in src
    assert plugin.static_check(a) == []
    assert gen(plugin, "libexpat-optimization", "fswe_libexpat_heldout", 4).instance_id != a.instance_id


def test_snooker_resplit_moves_annotations_and_respects_families(plugin):
    inst = gen(plugin, "snooker-prediction", "fswe_snooker_resplit", 1)
    assert plugin.static_check(inst) == []
    d = plugin.materialize(inst)
    split = json.loads((d / SnookerResplit.SPLIT).read_text())
    pub, priv = set(split["public_clip_ids"]), set(split["private_clip_ids"])
    assert len(pub) == 3 and len(priv) == 5 and not pub & priv
    assert pub != {"clip_002", "clip_004", "clip_006"}
    # clip_000 and clip_001 share a red layout, so they must land on the same side
    assert ({"clip_000", "clip_001"} <= pub) or ({"clip_000", "clip_001"} <= priv)
    assert {r["clip_id"] for r in rows(d / SnookerResplit.PUB_ANN)} == pub
    assert {r["clip_id"] for r in rows(d / SnookerResplit.PRIV_ANN)} == priv
    assert {r["clip_id"] for r in rows(d / SnookerResplit.PRIV_TGT)} == priv
    n_before = len(rows(FIX / "tasks/snooker-prediction" / SnookerResplit.PUB_ANN)) + \
        len(rows(FIX / "tasks/snooker-prediction" / SnookerResplit.PRIV_ANN))
    assert len(rows(d / SnookerResplit.PUB_ANN)) + len(rows(d / SnookerResplit.PRIV_ANN)) == n_before
    assert inst.lineage[0].params["freshness"] == "split-only"


def test_snooker_resplit_gives_up_when_families_cannot_separate(tmp_path):
    task = tmp_path / "snooker-prediction"
    shutil.copytree(FIX / "tasks/snooker-prediction", task)
    m = json.loads((task / SnookerResplit.SPLIT).read_text())
    same = m["source_red_layouts"]["clip_000"]
    m["source_red_layouts"] = {c: same for c in m["source_red_layouts"]}   # every clip one family
    (task / SnookerResplit.SPLIT).write_text(json.dumps(m))
    with pytest.raises(NotApplicable):
        SnookerResplit(max_tries=50).sample(task, random.Random(0))


def test_qubit_seed_blocked_without_anchors_then_served_with_them(tmp_path):
    p = make(tmp_path)
    inst = gen(p, "qubit-routing", "fswe_qubit_verifier_seed")
    seed_v = inst.spec.payload["generated"][0]["params"]["seed"]
    assert seed_v != 90419
    v = p.verify(inst, run_dir=tmp_path)
    assert not v.valid and "CP-SAT reward anchors" in v.reason
    t = tomllib.loads((p.materialize(inst) / "task.toml").read_text())
    assert t["verifier"]["env"]["QUBIT_ROUTING_VERIFIER_SEED"] == str(seed_v)

    anchors = tmp_path / "anchors"
    f = anchors / "qubit-routing" / str(seed_v) / "reference_router_steps.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"reference": {"pool_seed": seed_v}, "steps": {"hidden-000": 12}}))
    p2 = make(tmp_path / "b", generator_options={"anchors_dir": str(anchors), "seeds": [seed_v]})
    inst2 = gen(p2, "qubit-routing", "fswe_qubit_verifier_seed")
    assert p2.static_check(inst2) == []
    d = p2.materialize(inst2)
    assert json.loads((d / "environment/tests/reference_router_steps.json").read_text())["reference"]["pool_seed"] == seed_v
    assert "docker_image" not in tomllib.loads((d / "task.toml").read_text())["verifier"]["environment"]

    f.write_text(json.dumps({"reference": {"pool_seed": 1}, "steps": {"x": 1}}))   # wrong pool
    p3 = make(tmp_path / "c", generator_options={"anchors_dir": str(anchors), "seeds": [seed_v]})
    assert any("pool_seed" in m for m in p3.static_check(gen(p3, "qubit-routing", "fswe_qubit_verifier_seed")))


def test_generators_only_apply_to_their_task(plugin):
    T = get_transforms(plugin.transforms())
    assert not T["fswe_snooker_resplit"].applies_to(seed(plugin, "libexpat-optimization"))
    assert not T["fswe_libexpat_heldout"].applies_to(seed(plugin, "astro-mini"))


# ---- validity gate ------------------------------------------------------------------------
def fake_execute(rewards):
    def ex(instance, agent, *, run_dir, rng_seed=0):
        mode = "null" if agent.harbor_agent == "nop" else agent.kwargs.get("_solution_mode", "current")
        r = rewards[mode]
        return RunResult(Status.PASSED if r >= 0.5 else Status.FAILED, r)
    return ex


def test_dry_run_never_launches(plugin, monkeypatch):
    inst = TaskInstance.canonical(seed(plugin, "astro-mini"))

    def boom(*a, **k):
        raise AssertionError("subprocess launched in dry-run")
    monkeypatch.setattr(subprocess, "run", boom)
    r = plugin.execute(inst, AgentSpec("x", harbor_agent="claude-code", model="m"), run_dir=Path("."))
    assert r.status == Status.INFRA_ERROR and r.details["dry_run"] and "claude-code" in r.details["cmd"]
    v = plugin.verify(inst, run_dir=Path("."))
    assert not v.valid and v.reason.startswith("dry-run") and v.checks["planned"]["gate_commands"]


def test_gate_with_meaningful_oracle(tmp_path, monkeypatch):
    p = make(tmp_path, dry_run=False)
    inst = TaskInstance.canonical(seed(p, "astro-mini"))           # threshold 0.9, has solve.sh
    monkeypatch.setattr(p, "execute", fake_execute({"null": 0.0, "current": 0.95}))
    assert p.verify(inst, run_dir=tmp_path).valid
    monkeypatch.setattr(p, "execute", fake_execute({"null": 0.0, "current": 0.6}))
    assert "threshold" in p.verify(inst, run_dir=tmp_path).reason
    monkeypatch.setattr(p, "execute", fake_execute({"null": 0.2, "current": 1.0}))
    assert "null submission" in p.verify(inst, run_dir=tmp_path).reason


def test_gate_with_vacuous_oracle_and_known_issues(tmp_path, monkeypatch):
    p = make(tmp_path, dry_run=False)
    monkeypatch.setattr(p, "execute", fake_execute({"null": 0.0, "current": 0.0}))
    v = p.verify(gen(p, "libexpat-optimization", "fswe_libexpat_heldout"), run_dir=tmp_path)
    assert v.valid and v.checks["oracle_vacuous"] and v.checks["static"] == []
    v = p.verify(TaskInstance.canonical(seed(p, "qubit-routing")), run_dir=tmp_path)   # no solve.sh
    assert v.valid and "skipped" in v.checks["oracle"]
    v = p.verify(TaskInstance.canonical(seed(p, "msms-denovo-generation")), run_dir=tmp_path)
    assert not v.valid and v.reason.startswith("known upstream issue")


def test_oracle_flag_only_reaches_oracle_runs(tmp_path, monkeypatch):
    p = make(tmp_path, dry_run=False, pass_thresholds={"astro-mini": 0.8})
    seen = []

    def fake_run(cmd, **kw):
        seen.append((cmd[cmd.index("-a") + 1], kw["env"].get(ORACLE_FLAG)))
        job = Path(cmd[cmd.index("-o") + 1]) / cmd[cmd.index("--job-name") + 1] / "t1"
        (job / "verifier").mkdir(parents=True)
        (job / "verifier" / "reward.json").write_text(json.dumps({"reward": 0.85}))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setenv(ORACLE_FLAG, "leaked")
    monkeypatch.setattr(subprocess, "run", fake_run)
    inst = TaskInstance.canonical(seed(p, "astro-mini"))
    r = p.execute(inst, AgentSpec("cand", harbor_agent="claude-code"), run_dir=tmp_path)
    assert r.status == Status.PASSED and r.reward == 0.85                   # per-task threshold 0.8
    p.execute(inst, p.oracle_agent("oracle"), run_dir=tmp_path)
    assert seen == [("claude-code", None), ("oracle", "1")]
    assert p.pass_threshold == 0.5


# ---- config and plan ----------------------------------------------------------------------
def test_example_config_plans_without_running(tmp_path, monkeypatch):
    from dyneval.cli import main, plan_harbor_round
    text = (ROOT / "examples" / "frontierswe.toml").read_text()
    text = text.replace('dataset_path = "../frontier-swe-v2"', f'dataset_path = "{FIX}"\nallow_unpinned = true')
    text = text.replace('"./runs/', f'"{tmp_path}/runs/')
    cfg_path = tmp_path / "fswe.toml"
    cfg_path.write_text(text)
    cfg = load_config(cfg_path)
    assert cfg.make_plugins()["frontierswe"].dry_run

    real_run = subprocess.run

    def guard(cmd, *a, **k):
        assert cmd[0] == "git", f"plan launched {cmd!r}"
        return real_run(cmd, *a, **k)
    monkeypatch.setattr(subprocess, "run", guard)
    out = plan_harbor_round(cfg, "frontierswe", round_id=1)
    by = {}
    for i in out["items"]:
        by.setdefault((i["task"], "+".join(i["transforms"])), []).append(i)
    assert {t for t, _ in by} == {"libexpat-optimization", "snooker-prediction", "qubit-routing"}
    qub = [i for (t, tr), xs in by.items() for i in xs if tr == "fswe_qubit_verifier_seed"]
    assert qub and all(not i["static_ok"] and "anchors" in i["reason"] for i in qub)
    ok = [i for i in out["items"] if i["static_ok"] and i["plan"]["rebuild"]]
    assert ok and all(i["plan"]["gate_upper_bound_hours"] > 0 for i in ok)
    assert main(["fswe", "plan", "-c", str(cfg_path), "--out", str(tmp_path / "plan.json")]) == 0
    assert json.loads((tmp_path / "plan.json").read_text())["items"]
