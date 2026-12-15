"""Synthetic control with simplex-constrained weights and permutation inference.

Weights solve  min ||y_pre - X_pre w||^2  subject to  w >= 0, sum(w) = 1,
by projected gradient descent (deterministic, no solver dependency).
"""
import numpy as np
import pandas as pd


def project_simplex(v):
    n = v.size
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    idx = np.nonzero(u * np.arange(1, n + 1) > (css - 1))[0]
    if idx.size == 0:                      # numerical degeneracy: fall back to uniform
        return np.full(n, 1.0 / n)
    rho = idx[-1]
    theta = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(v - theta, 0)


def fit_weights(y_pre, X_pre, iters=20000, tol=1e-12):
    """y_pre: (T,) treated pre-period. X_pre: (T, J) donors."""
    J = X_pre.shape[1]
    scale = float(np.mean(np.abs(y_pre))) or 1.0     # scale-equivariant, improves conditioning
    y_pre = y_pre / scale
    X_pre = X_pre / scale
    w = np.full(J, 1.0 / J)
    G = X_pre.T @ X_pre
    # largest eigenvalue by power iteration: stable when G is singular
    v = np.ones(J) / np.sqrt(J)
    for _ in range(200):
        u = G @ v
        nv = np.linalg.norm(u)
        if nv <= 0:
            break
        v = u / nv
    L = 2.0 * float(v @ (G @ v))
    if not np.isfinite(L) or L <= 0:
        L = 2.0 * float(np.sum(X_pre ** 2))
    step = 1.0 / max(L, 1e-12)
    b = X_pre.T @ y_pre
    prev = np.inf
    for _ in range(iters):
        grad = 2.0 * (G @ w - b)
        w = project_simplex(w - step * grad)
        obj = float(np.sum((y_pre - X_pre @ w) ** 2))
        if abs(prev - obj) < tol * max(1.0, abs(prev)):
            break
        prev = obj
    return w


def rmspe(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


def scm_unit(Y, unit, donors, pre_idx, post_idx):
    """Y: DataFrame months x units. Returns dict with gaps and fit statistics."""
    y = Y[unit].to_numpy(dtype=float)
    X = Y[donors].to_numpy(dtype=float)
    w = fit_weights(y[pre_idx], X[pre_idx])
    synth = X @ w
    gap = y - synth
    pre_r, post_r = rmspe(gap[pre_idx]), rmspe(gap[post_idx])
    return {"unit": unit, "weights": pd.Series(w, index=donors),
            "observed": y, "synthetic": synth, "gap": gap,
            "pre_rmspe": pre_r, "post_rmspe": post_r,
            "ratio": post_r / pre_r if pre_r > 0 else np.nan}


def permutation(Y, treated, donors, pre_idx, post_idx, max_pre_ratio=5.0):
    """Placebo-in-space. Donors with poor pre-period fit are excluded from the
    reference distribution, following standard practice."""
    res = scm_unit(Y, treated, donors, pre_idx, post_idx)
    rows = [{"unit": treated, "pre_rmspe": res["pre_rmspe"],
             "post_rmspe": res["post_rmspe"], "ratio": res["ratio"], "treated": True}]
    for j, d in enumerate(donors):
        others = [c for c in donors if c != d]
        r = scm_unit(Y, d, others, pre_idx, post_idx)
        rows.append({"unit": d, "pre_rmspe": r["pre_rmspe"],
                     "post_rmspe": r["post_rmspe"], "ratio": r["ratio"], "treated": False})
    tab = pd.DataFrame(rows)
    cut = max_pre_ratio * res["pre_rmspe"]
    ref = tab[(~tab.treated) & (tab.pre_rmspe <= cut)]
    p = (1 + (ref["ratio"] >= res["ratio"]).sum()) / (1 + len(ref))
    return res, tab, float(p), len(ref)


def augmented_scm(Y, unit, donors, pre_idx, post_idx, lam=None):
    """Ridge-augmented synthetic control (Ben-Michael, Feller and Rothstein).

    Corrects the raw SCM gap by the imbalance in pre-period outcomes projected
    forward through a ridge regression fitted across donor units.
    """
    y = Y[unit].to_numpy(dtype=float)
    X = Y[donors].to_numpy(dtype=float)
    w = fit_weights(y[pre_idx], X[pre_idx])
    Zd = X[pre_idx].T                                   # donors x pre-periods
    mu = Zd.mean(axis=0)
    Zc = Zd - mu
    if lam is None:
        lam = float(np.trace(Zc.T @ Zc) / Zc.shape[1])  # scale-adaptive default
    A = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Zc.shape[1]), Zc.T)
    zt = y[pre_idx] - mu
    raw, aug = {}, {}
    for t in post_idx:
        target = X[t, :]                                # donor outcomes at t
        beta = A @ (target - target.mean())
        pred_treated = target.mean() + zt @ beta
        pred_synth = target.mean() + (Zc.T @ w - 0) @ beta
        raw[t] = y[t] - X[t] @ w
        aug[t] = raw[t] - (pred_treated - pred_synth)
    return {"weights": pd.Series(w, index=donors), "lambda": lam,
            "raw": pd.Series(raw), "augmented": pd.Series(aug)}


def permutation_cumulative(Y, treated, donors, pre_idx, post_idx, max_pre_ratio=5.0):
    """Permutation inference on the cumulative post-period gap, standardised by
    pre-period RMSPE. Complements the RMSPE-ratio statistic, which can be driven
    by a single extreme month."""
    res = scm_unit(Y, treated, donors, pre_idx, post_idx)
    def stat(r):
        return float(np.sum(r["gap"][post_idx]) / (r["pre_rmspe"] * np.sqrt(len(post_idx))))
    t_stat = stat(res)
    ref = []
    for d in donors:
        others = [c for c in donors if c != d]
        r = scm_unit(Y, d, others, pre_idx, post_idx)
        if r["pre_rmspe"] <= max_pre_ratio * res["pre_rmspe"]:
            ref.append(stat(r))
    ref = np.array(ref)
    p = (1 + np.sum(np.abs(ref) >= abs(t_stat))) / (1 + len(ref))
    return {"statistic": t_stat, "reference_n": len(ref), "p": float(p),
            "cumulative_gap": float(np.sum(res["gap"][post_idx]))}
