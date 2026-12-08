"""2PL IRT with transform effects and optional LLM/scaffold ability decomposition.

Model for a response of agent j to an instance i of seed s with transform set T_i::

    P(y=1) = sigmoid( a_s * (theta_j - b_s - sum_{t in T_i} delta_t) )

* Seed-level (a_s, b_s) are shared by every variant of a seed, which plays the
  role of the per-template random effect recommended for perturbation studies
  (Długosz 2026): variant effects are estimated *within* seeds.
* ``delta_t`` is each transform's difficulty shift (a linear-logistic-test-model
  term). For transforms intended to be invariant it should be ~0; a reliably
  non-zero estimate means the transform is not invariant, and observed
  robustness gaps must be read against it rather than against zero.
* With ``decompose=True``, theta_j = u_llm(j) + v_scaffold(j) (Ge 2026), which
  lets the bank pool evidence across agents that share an LLM or a scaffold.

Fitting is joint MAP with weak Gaussian priors (L-BFGS with analytic
gradients). Rewards in [0,1] are allowed (fractional Bernoulli likelihood).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


@dataclass
class Response:
    agent_id: str
    seed_id: str
    transforms: tuple[str, ...]
    y: float
    llm: str | None = None
    scaffold: str | None = None


@dataclass
class IRTPriors:
    theta_sd: float = 1.0
    scaffold_sd: float = 0.5
    log_a_mean: float = 0.0
    log_a_sd: float = 0.5
    b_sd: float = 2.0
    delta_sd: float = 1.0


@dataclass
class IRTFit:
    theta: dict[str, float]
    theta_se: dict[str, float]
    a: dict[str, float]
    b: dict[str, float]
    b_se: dict[str, float]
    delta: dict[str, float]
    delta_se: dict[str, float]
    n_seed: dict[str, int]
    n_transform: dict[str, int]
    flags: dict[str, list[str]]
    components: dict[tuple[str, str], float] = field(default_factory=dict)
    converged: bool = True
    message: str = ""

    def item_params(self, seed_id: str, transforms: tuple[str, ...] = (), *,
                    cold_b: float = 0.0, transform_priors: dict[str, float] | None = None
                    ) -> tuple[float, float, bool]:
        """(a, b, calibrated) for an instance. Uncalibrated seeds or transforms
        fall back to priors and are reported as not calibrated."""
        calibrated = seed_id in self.b
        a = self.a.get(seed_id, 1.0)
        b = self.b.get(seed_id, cold_b)
        for t in transforms:
            if t in self.delta:
                b += self.delta[t]
            else:
                calibrated = False
                b += (transform_priors or {}).get(t, 0.0)
        return a, b, calibrated


def prob(theta: float | np.ndarray, a: float | np.ndarray, b: float | np.ndarray) -> np.ndarray:
    return expit(np.asarray(a) * (np.asarray(theta) - np.asarray(b)))


def item_information(theta: float, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    p = prob(theta, a, b)
    return np.asarray(a) ** 2 * p * (1.0 - p)


def fit_irt(responses: list[Response], *, priors: IRTPriors | None = None,
            b_prior_means: dict[str, float] | None = None,
            delta_prior_means: dict[str, float] | None = None,
            decompose: bool = False, model: str = "auto", maxiter: int = 2000,
            full_se: bool | None = None,
            min_discrimination: float = 0.3, min_point_biserial: float = 0.1) -> IRTFit:
    """Fit the model.

    ``model``: ``"2pl"``, ``"rasch"`` (discriminations pinned at 1) or ``"auto"``
    (Rasch below 30 agents: with few test takers 2PL discriminations are
    inflated and over-fit, the reason Truong 2025 chose Rasch).
    ``full_se``: standard errors from the full inverse Fisher information (default
    when the parameter count is <= 4000); otherwise a diagonal approximation,
    which understates uncertainty in transform shifts.
    """
    if not responses:
        raise ValueError("no responses to fit")
    pr = priors or IRTPriors()
    n_agents = len({r.agent_id for r in responses})
    if model == "auto":
        model = "rasch" if n_agents < 30 else "2pl"
    if model == "rasch":
        pr = IRTPriors(**{**pr.__dict__, "log_a_mean": 0.0, "log_a_sd": 1e-3})
    elif model != "2pl":
        raise ValueError(f"unknown IRT model {model!r}")
    agents = sorted({r.agent_id for r in responses})
    seeds = sorted({r.seed_id for r in responses})
    tnames = sorted({t for r in responses for t in r.transforms})
    ai = {a: i for i, a in enumerate(agents)}
    si = {s: i for i, s in enumerate(seeds)}
    ti = {t: i for i, t in enumerate(tnames)}
    N, J, S, T = len(responses), len(agents), len(seeds), len(tnames)

    j_idx = np.array([ai[r.agent_id] for r in responses])
    s_idx = np.array([si[r.seed_id] for r in responses])
    y = np.clip(np.array([r.y for r in responses], dtype=float), 0.0, 1.0)
    X = np.zeros((N, T))
    for n, r in enumerate(responses):
        for t in r.transforms:
            X[n, ti[t]] = 1.0

    # Ability design: theta = Z @ phi
    comp_keys: list[tuple[str, str]] = []
    if decompose:
        meta = {}
        for r in responses:
            if not r.llm or not r.scaffold:
                raise ValueError(f"decompose=True needs llm and scaffold for agent {r.agent_id}")
            meta[r.agent_id] = (r.llm, r.scaffold)
        llms = sorted({m[0] for m in meta.values()})
        scs = sorted({m[1] for m in meta.values()})
        comp_keys = [("llm", x) for x in llms] + [("scaffold", x) for x in scs]
        ci = {k: i for i, k in enumerate(comp_keys)}
        Z = np.zeros((J, len(comp_keys)))
        for a, (l, s) in meta.items():
            Z[ai[a], ci[("llm", l)]] = 1.0
            Z[ai[a], ci[("scaffold", s)]] = 1.0
        phi_sd = np.array([pr.theta_sd if k[0] == "llm" else pr.scaffold_sd for k in comp_keys])
    else:
        Z = np.eye(J)
        phi_sd = np.full(J, pr.theta_sd)
    P = Z.shape[1]

    b_mu = np.array([(b_prior_means or {}).get(s, 0.0) for s in seeds])
    d_mu = np.array([(delta_prior_means or {}).get(t, 0.0) for t in tnames])

    def unpack(x):
        phi = x[:P]
        log_a = x[P:P + S]
        b = x[P + S:P + 2 * S]
        d = x[P + 2 * S:]
        return phi, log_a, b, d

    def nlp(x):
        phi, log_a, b, d = unpack(x)
        theta = Z @ phi
        a = np.exp(log_a)
        diff = theta[j_idx] - b[s_idx] - (X @ d if T else 0.0)
        eta = a[s_idx] * diff
        ll = np.sum(y * eta - np.logaddexp(0.0, eta))
        lp = (-0.5 * np.sum((phi / phi_sd) ** 2)
              - 0.5 * np.sum(((log_a - pr.log_a_mean) / pr.log_a_sd) ** 2)
              - 0.5 * np.sum(((b - b_mu) / pr.b_sd) ** 2)
              - 0.5 * np.sum(((d - d_mu) / pr.delta_sd) ** 2))
        g = y - expit(eta)                      # d ll / d eta
        ga = g * a[s_idx]
        g_theta = np.bincount(j_idx, weights=ga, minlength=J)
        g_phi = Z.T @ g_theta - phi / phi_sd ** 2
        g_b = -np.bincount(s_idx, weights=ga, minlength=S) - (b - b_mu) / pr.b_sd ** 2
        g_loga = (np.bincount(s_idx, weights=g * diff * a[s_idx], minlength=S)
                  - (log_a - pr.log_a_mean) / pr.log_a_sd ** 2)
        g_d = (-(X.T @ ga) if T else np.zeros(0)) - (d - d_mu) / pr.delta_sd ** 2
        grad = np.concatenate([g_phi, g_loga, g_b, g_d])
        return -(ll + lp), -grad

    x0 = np.concatenate([np.zeros(P), np.full(S, pr.log_a_mean), b_mu.copy(), d_mu.copy()])
    res = minimize(nlp, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    phi, log_a, b, d = unpack(res.x)
    theta = Z @ phi
    a = np.exp(log_a)

    diff = theta[j_idx] - b[s_idx] - (X @ d if T else 0.0)
    p = expit(a[s_idx] * diff)
    w = a[s_idx] ** 2 * p * (1 - p)
    K = P + 2 * S + T
    if full_se is None:
        full_se = K <= 4000
    if full_se:
        # Fisher information G^T W G + prior precision, with G = d eta / d params.
        from scipy import sparse
        an = a[s_idx]
        Dn = sparse.diags(an)
        rN = np.arange(N)
        G_phi = Dn @ sparse.csr_matrix(Z)[j_idx]
        G_loga = sparse.csr_matrix((an * diff, (rN, s_idx)), shape=(N, S))
        G_b = sparse.csr_matrix((-an, (rN, s_idx)), shape=(N, S))
        G_d = -(Dn @ sparse.csr_matrix(X)) if T else sparse.csr_matrix((N, 0))
        G = sparse.hstack([G_phi, G_loga, G_b, G_d]).tocsr()
        Wd = p * (1 - p)
        H = (G.T @ sparse.diags(Wd) @ G).toarray()
        prec = np.concatenate([1 / phi_sd ** 2, np.full(S, 1 / pr.log_a_sd ** 2),
                               np.full(S, 1 / pr.b_sd ** 2), np.full(T, 1 / pr.delta_sd ** 2)])
        H[np.diag_indices(K)] += prec
        cov = np.linalg.pinv(H)
        var = np.diag(cov)
        cov_phi = cov[:P, :P]
        I_theta = 1.0 / np.maximum(np.einsum("ij,jk,ik->i", Z, cov_phi, Z), 1e-12)
        I_b = 1.0 / np.maximum(var[P + S:P + 2 * S], 1e-12)
        I_d = 1.0 / np.maximum(var[P + 2 * S:], 1e-12)
    else:
        I_theta = np.bincount(j_idx, weights=w, minlength=J) + 1.0 / pr.theta_sd ** 2
        I_b = np.bincount(s_idx, weights=w, minlength=S) + 1.0 / pr.b_sd ** 2
        I_d = (X.T @ w if T else np.zeros(0)) + 1.0 / pr.delta_sd ** 2

    n_seed = np.bincount(s_idx, minlength=S)
    flags: dict[str, list[str]] = {}
    for s, k in si.items():
        mask = s_idx == k
        f: list[str] = []
        ys = y[mask]
        if ys.mean() >= 0.999:
            f.append("ceiling")       # nobody failed: difficulty only bounded above (Hofmann 2025)
        if ys.mean() <= 0.001:
            f.append("floor")         # nobody passed: difficulty only bounded below
        if a[k] < min_discrimination:
            f.append("low_discrimination")
        if mask.sum() >= 10 and 0.0 < ys.std():
            th = theta[j_idx[mask]]
            if th.std() > 0:
                rpb = float(np.corrcoef(ys, th)[0, 1])
                if rpb < min_point_biserial:
                    f.append("low_point_biserial")  # ATLAS filter; often a mislabeled item
        flags[s] = f

    return IRTFit(
        theta={ag: float(theta[i]) for ag, i in ai.items()},
        theta_se={ag: float(1 / np.sqrt(I_theta[i])) for ag, i in ai.items()},
        a={s: float(a[i]) for s, i in si.items()},
        b={s: float(b[i]) for s, i in si.items()},
        b_se={s: float(1 / np.sqrt(I_b[i])) for s, i in si.items()},
        delta={t: float(d[i]) for t, i in ti.items()},
        delta_se={t: float(1 / np.sqrt(I_d[i])) for t, i in ti.items()},
        n_seed={s: int(n_seed[i]) for s, i in si.items()},
        n_transform={t: int(X[:, i].sum()) for t, i in ti.items()},
        flags=flags,
        components={k: float(phi[i]) for i, k in enumerate(comp_keys)},
        converged=bool(res.success), message=str(res.message),
    )


def eap(items: list[tuple[float, float, float]], *, prior_mean: float = 0.0, prior_sd: float = 1.0,
        grid: np.ndarray | None = None) -> tuple[float, float]:
    """Expected-a-posteriori ability from (a, b, y) triples; returns (mean, sd)."""
    g = np.linspace(-6, 6, 481) if grid is None else grid
    logpost = -0.5 * ((g - prior_mean) / prior_sd) ** 2
    for a, b, yv in items:
        eta = a * (g - b)
        logpost += yv * eta - np.logaddexp(0.0, eta)
    logpost -= logpost.max()
    w = np.exp(logpost)
    w /= w.sum()
    mean = float(np.sum(w * g))
    sd = float(np.sqrt(np.sum(w * (g - mean) ** 2)))
    return mean, sd
