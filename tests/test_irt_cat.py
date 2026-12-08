import random

import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.special import expit

import dyneval.adaptive.irt as irt
from dyneval.adaptive.cat import BankItem, CATConfig, CATSession
from dyneval.adaptive.irt import IRTPriors, Response, eap, fit_irt
from dyneval.types import TaskInstance, TaskSpec


def _simulate(J=40, S=150, a_sd=0.0, shifts=None, seed=0):
    shifts = shifts or {"zero": 0.0, "half": 0.5, "one": 1.0}
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 1, J)
    a = np.exp(rng.normal(0, a_sd, S))
    b = rng.normal(0, 1.2, S)
    out = []
    for j in range(J):
        for s in range(S):
            for t in [()] + [(k,) for k in shifts]:
                if t and rng.random() < 0.5:
                    continue
                p = expit(a[s] * (theta[j] - b[s] - sum(shifts[x] for x in t)))
                out.append(Response(f"a{j}", f"s{s}", t, float(rng.random() < p),
                                    llm=f"L{j % 4}", scaffold=f"S{j % 3}"))
    return out, theta, a, b, shifts


@pytest.mark.parametrize("decompose", [False, True])
def test_gradient_matches_finite_differences(decompose):
    captured = {}
    orig = irt.minimize

    def spy(f, x0, **kw):
        captured["f"], captured["x0"] = f, x0
        return orig(f, x0, **kw)
    irt.minimize = spy
    try:
        resp, *_ = _simulate(J=6, S=8)
        fit_irt(resp, decompose=decompose, model="2pl")
    finally:
        irt.minimize = orig
    f = captured["f"]
    x = captured["x0"] + np.random.default_rng(1).normal(0, 0.3, captured["x0"].shape)
    g = f(x)[1]
    gn = approx_fprime(x, lambda z: f(z)[0], 1e-6)
    assert np.abs(g - gn).max() < 1e-3


def test_recovers_abilities_difficulties_and_transform_shifts():
    resp, theta, a, b, shifts = _simulate()
    fit = fit_irt(resp, model="rasch")
    th = np.array([fit.theta[f"a{j}"] for j in range(len(theta))])
    bh = np.array([fit.b[f"s{s}"] for s in range(len(b))])
    assert np.corrcoef(th, theta)[0, 1] > 0.95
    assert np.corrcoef(bh, b)[0, 1] > 0.95
    for t, true in shifts.items():
        assert abs(fit.delta[t] - true) < 4 * fit.delta_se[t] + 0.05, (t, fit.delta[t], fit.delta_se[t])


def test_auto_model_uses_rasch_for_small_populations():
    resp, *_ = _simulate(J=10, S=30)
    fit = fit_irt(resp, model="auto")
    assert max(fit.a.values()) - min(fit.a.values()) < 1e-2


def test_decomposition_recovers_additive_components():
    rng = np.random.default_rng(3)
    u = {f"L{i}": rng.normal(0, 1) for i in range(4)}
    v = {f"S{i}": rng.normal(0, 0.5) for i in range(3)}
    b = rng.normal(0, 1, 200)
    resp = []
    for l in u:
        for s in v:
            for k in range(200):
                p = expit(u[l] + v[s] - b[k])
                resp.append(Response(f"{l}/{s}", f"q{k}", (), float(rng.random() < p), llm=l, scaffold=s))
    fit = fit_irt(resp, decompose=True, model="rasch")
    est = np.array([fit.components[("llm", l)] for l in u])
    assert np.corrcoef(est, list(u.values()))[0, 1] > 0.95


def test_eap_moves_with_evidence():
    m0, s0 = eap([])
    m1, s1 = eap([(1.0, 0.0, 1.0)] * 5)
    m2, s2 = eap([(1.0, 0.0, 0.0)] * 5)
    assert m0 == pytest.approx(0, abs=1e-6) and s0 == pytest.approx(1, abs=1e-2)
    assert m1 > 0.5 and m2 < -0.5 and s1 < s0


def _bank(n=300, seed=0, tags=("x", "y")):
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n):
        spec = TaskSpec(plugin="sim", task_id=f"t{i}", prompt=str(i), tags=(tags[i % len(tags)],))
        items.append(BankItem(TaskInstance.canonical(spec), a=float(np.exp(rng.normal(0.2, 0.3))),
                              b=float(rng.normal(0, 1.5)), calibrated=True))
    return items


def _administer(bank, theta, cfg, rng, order="cat"):
    sess = CATSession(list(bank), cfg, random.Random(int(rng.integers(1 << 30))))
    if order == "random":
        pool = list(bank)
        rng.shuffle(pool)
        for it in pool[: cfg.max_items]:
            p = expit(it.a * (theta - it.b))
            sess.record(it, float(rng.random() < p))
        return sess
    while (it := sess.next_item()) is not None:
        p = expit(it.a * (theta - it.b))
        sess.record(it, float(rng.random() < p))
    return sess


def test_cat_is_more_accurate_than_random_selection_at_equal_length():
    """The core claim behind adaptive testing (Hofmann 2025; Li 2025), checked on a
    bank with known parameters: same number of items, lower ability error."""
    bank = _bank()
    rng = np.random.default_rng(0)
    cfg = CATConfig(min_items=15, max_items=15, target_se=0.0, randomesque_k=3, pretest_rate=0.0)
    err_cat, err_rand = [], []
    for _ in range(150):
        th = rng.normal(0, 1.2)
        err_cat.append(_administer(bank, th, cfg, rng, "cat").theta - th)
        err_rand.append(_administer(bank, th, cfg, rng, "random").theta - th)
    rmse_cat = float(np.sqrt(np.mean(np.square(err_cat))))
    rmse_rand = float(np.sqrt(np.mean(np.square(err_rand))))
    assert rmse_cat < 0.85 * rmse_rand, (rmse_cat, rmse_rand)


def test_cat_stops_on_target_se_and_respects_constraints():
    bank = _bank()
    for it in bank[:50]:
        it.exposures = 10
    # a second instance of an existing seed: never administered together with the first
    twin = BankItem(TaskInstance(spec=bank[60].instance.spec.replace(prompt="variant"),
                                 seed_id=bank[60].instance.seed_id), a=bank[60].a, b=bank[60].b, calibrated=True)
    bank.append(twin)
    cfg = CATConfig(min_items=5, max_items=60, target_se=0.35, randomesque_k=5, max_exposures=10,
                    content_balance={"x": 0.5, "y": 0.5}, pretest_rate=0.0)
    rng = np.random.default_rng(1)
    sess = _administer(bank, 0.3, cfg, rng)
    assert sess.done()[1] == "target_se" and sess.se <= 0.35
    used = [h.item for h in sess.history]
    assert not any(it.exposures >= 10 for it in used)
    assert len({it.instance.seed_id for it in used}) == len(used)
    share_x = sum(1 for it in used if "x" in it.tags) / len(used)
    assert 0.3 <= share_x <= 0.7
    assert not ({bank[60].instance.instance_id, twin.instance.instance_id}
                <= {it.instance.instance_id for it in used})


def test_uncalibrated_items_are_pretested_not_scored():
    bank = _bank(60)
    for it in bank[:30]:
        it.calibrated = False
    cfg = CATConfig(min_items=10, max_items=10, target_se=0.0, pretest_rate=1.0, max_pretest=3)
    sess = _administer(bank, 0.0, cfg, np.random.default_rng(2))
    assert sess.n_pretest == 3
    assert all(not h.scored for h in sess.history if not h.item.calibrated)
    assert sess.n_scored == 10
