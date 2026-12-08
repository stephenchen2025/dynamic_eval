"""Model-free refresh: families, fresh test inputs, surface pools, salt, rounds, retirement."""
import itertools
import random
import re

import numpy as np
import pytest

from dyneval.perturb import apply_chain, get_transforms
from dyneval.perturb.pool import PoolBuilder, Recipe
from dyneval.perturb.text import distractor_sentence
from dyneval.plugins.pyfunc import PyFuncPlugin, _run_reference
from dyneval.plugins.pyfunc_gen import FAMILIES, INPUT_GENS, fresh_inputs
from dyneval.store import Store
from dyneval.types import Invariance, TaskInstance


# ---- independent implementations: the family docs must describe the generated references
def ind_divisor_words(fp, n):
    out = []
    for i in range(1, n + 1):
        if i % fp["a"] == 0 and i % fp["b"] == 0:
            out.append(fp["w1"] + fp["w2"])
        elif i % fp["a"] == 0:
            out.append(fp["w1"])
        elif i % fp["b"] == 0:
            out.append(fp["w2"])
        else:
            out.append(str(i))
    return out


def ind_shift_cipher(fp, text):
    k = fp["shift"] % 26 if fp["direction"] == "forward" else (-fp["shift"]) % 26
    lo, up = "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return text.translate(str.maketrans(lo + up, lo[k:] + lo[:k] + up[k:] + up[:k]))


def ind_to_base(fp, n):
    s = np.base_repr(n, fp["base"])
    return s if fp["upper"] else s.lower()


def ind_window_stat(fp, nums):
    agg = {"sum": sum, "max": max, "min": min}[fp["agg"]]
    w = fp["w"]
    return [agg(nums[i:i + w]) for i in range(0, max(len(nums) - w + 1, 0))]


def ind_parse_pairs(fp, text):
    out = {}
    for m in re.finditer(rf"([^{re.escape(fp['pair_sep'])}{re.escape(fp['kv_sep'])}]+){re.escape(fp['kv_sep'])}(-?\d+)", text):
        out[m.group(1)] = int(m.group(2))
    return out


def ind_encode_runs(fp, s):
    groups = []
    for ch, g in itertools.groupby(s):
        k = len(list(g))
        groups.append(f"{ch}{k}" if fp["order"] == "char_count" else f"{k}{ch}")
    return fp["sep"].join(groups)


INDEPENDENT = {"divisor_words": ind_divisor_words, "shift_cipher": ind_shift_cipher, "to_base": ind_to_base,
               "window_stat": ind_window_stat, "parse_pairs": ind_parse_pairs, "encode_runs": ind_encode_runs}


@pytest.mark.parametrize("fid", sorted(FAMILIES))
def test_family_reference_matches_an_independent_reading_of_its_doc(fid):
    fam, ind = FAMILIES[fid], INDEPENDENT[fid]
    rng = random.Random(fid)
    for fp in [fam.default] + [fam.sample(rng) for _ in range(25)]:
        args = [fam.gen(rng, fp) for _ in range(15)] + fam.edge(fp)
        got = _run_reference(fam.reference(fp), fam.id, args, None)
        want = [ind(fp, *a) for a in args]
        assert got == want, (fp, args)


def test_every_seed_has_an_input_generator_and_generators_are_valid():
    plugin = PyFuncPlugin()
    for s in plugin.load_seeds():
        p = s.payload
        gen = (lambda r, f=FAMILIES[p["family"]], fp=p["family_params"]: f.gen(r, fp)) if p["family"] else INPUT_GENS[p["task_key"]]
        args = fresh_inputs(gen, random.Random(0), 6)
        assert len(args) == 6, s.task_id
        tk = 1 if p["toolkit"] else None
        _run_reference(p["reference"], p["func"], args, tk)   # reference accepts every generated input


def test_resampled_family_breaks_memorised_canonical_answers():
    plugin = PyFuncPlugin()
    T = get_transforms(plugin.transforms())
    broke = total = 0
    for s in plugin.load_seeds():
        if not s.payload["family"]:
            continue
        for k in range(10):
            inst = apply_chain(s, [T["resample_params"]], random.Random(k))
            p = inst.spec.payload
            canon_ref = s.payload["reference"]   # what a model that memorised the famous version would write
            total += 1
            for a, e in p["visible"] + p["hidden"]:
                try:
                    wrong = _run_reference(canon_ref, p["func"], [a], None)[0] != e
                except Exception:
                    wrong = True   # crashing counts as a wrong answer
                if wrong:
                    broke += 1
                    break
    assert broke / total > 0.9


def test_validity_gate_on_refresh_transforms_and_chains(tmp_path):
    plugin = PyFuncPlugin(isolation="inprocess")
    T = get_transforms(plugin.transforms())
    chains = [["resample_params"], ["fresh_tests"], ["resample_params", "fresh_tests", "identifier_rename"],
              ["resample_params", "distractor_context", "format_shift"], ["fresh_tests", "impossible_oneoff"],
              ["fresh_tests", "capped"], ["fresh_tests", "api_drift"], ["resample_params", "hidden_edge_cases"]]
    bad, n = [], 0
    for s in plugin.load_seeds():
        for chain in chains:
            if not all(T[c].applies_to(s) for c in chain[:1]):
                continue
            try:
                inst = apply_chain(s, [T[c] for c in chain], random.Random(3))
            except Exception:
                continue   # later transforms may legitimately not apply
            n += 1
            v = plugin.verify(inst, run_dir=tmp_path)
            if not v.valid:
                bad.append((s.task_id, chain, v.reason))
    assert n > 60 and not bad


def test_fresh_tests_replace_all_cases_and_rerender_examples():
    plugin = PyFuncPlugin()
    T = get_transforms(plugin.transforms())
    s = next(x for x in plugin.load_seeds() if x.task_id == "merge_intervals")
    inst = apply_chain(s, [T["distractor_context"], T["fresh_tests"]], random.Random(1))
    old = {repr(a) for a, _ in s.payload["visible"] + s.payload["hidden"]}
    new = [repr(a) for a, _ in inst.spec.payload["visible"] + inst.spec.payload["hidden"]]
    assert not (old & set(new))
    assert inst.spec.prompt.count("\n\n") > s.prompt.count("\n\n")   # the distractor survived the re-render
    for a, e in inst.spec.payload["visible"]:
        assert repr(e) in inst.spec.prompt


def test_resample_must_come_first():
    plugin = PyFuncPlugin()
    T = get_transforms(plugin.transforms())
    s = next(x for x in plugin.load_seeds() if x.payload["family"])
    moved = apply_chain(s, [T["distractor_context"]], random.Random(0))
    assert not T["resample_params"].applies_to(moved.spec)


def test_surface_pools_are_large():
    rng = random.Random(0)
    assert len({distractor_sentence(rng)[0] for _ in range(3000)}) > 1500
    from dyneval.plugins.pyfunc_gen import function_pool, identifier_pool
    assert len(identifier_pool()) >= 120 and len(function_pool()) >= 40


def _builder(store, tmp_path, secret=""):
    return PoolBuilder(store, PyFuncPlugin(isolation="inprocess", tasks=["divisor_words", "reverse_words"]),
                       tmp_path, verify=False, secret=secret)


def test_secret_salt_changes_variants_and_same_salt_reproduces(tmp_path):
    ids = {}
    for name, secret in [("a", ""), ("b", ""), ("c", "s3cret")]:
        st = Store(":memory:")
        _builder(st, tmp_path, secret).generate([Recipe(["resample_params"]), Recipe(["fresh_tests"])], 3)
        ids[name] = {i.instance_id for i, _ in st.instances(status=None)}
    assert ids["a"] == ids["b"] and ids["a"] != ids["c"]


def test_rounds_produce_new_variants_and_retirement_keeps_canonicals(tmp_path):
    st = Store(":memory:")
    b = _builder(st, tmp_path)
    b.ensure_seeds()
    b.generate([Recipe(["fresh_tests"])], 2, round_id=1)
    r1 = {i.instance_id for i, _ in st.instances(invariance=[Invariance.INVARIANT])}
    b.generate([Recipe(["fresh_tests"])], 2, round_id=2)
    r2 = {i.instance_id for i, _ in st.instances(invariance=[Invariance.INVARIANT])} - r1
    assert r1 and r2 and not (r1 & r2)
    for iid in list(r1) + [i.instance_id for i, _ in st.instances(invariance=[Invariance.CANONICAL])]:
        for _ in range(5):
            st.bump_exposure(iid)
    retired = st.retire_overexposed(5)
    assert retired == len(r1)
    assert len(st.instances(invariance=[Invariance.CANONICAL])) == 2
    assert {i.instance_id for i, _ in st.instances(invariance=[Invariance.INVARIANT])} == r2


def test_cli_refresh_increments_rounds(tmp_path, capsys):
    from dyneval.cli import main
    cfg = tmp_path / "c.toml"
    cfg.write_text('''
[store]
path = "./s.sqlite"
work_dir = "./runs"
[[plugins]]
name = "pyfunc"
options = { isolation = "inprocess", tasks = ["divisor_words", "slugify"] }
[pool]
variants_per_seed = 2
max_exposures = 3
recipes = [["resample_params"], ["fresh_tests"]]
''')
    assert main(["pool", "refresh", "-c", str(cfg)]) == 0
    assert main(["pool", "refresh", "-c", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "round 1:" in out and "round 2:" in out and "secret salt off" in out
