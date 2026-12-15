"""Fast event study by two-way within transformation, and randomisation inference
over the full admissible set of size-matched placebo triplets.

For a balanced panel the two-way fixed-effects estimator equals OLS on the
doubly demeaned data, so trust and month effects are absorbed once and each
placebo group requires only a small regression on the treated-bin indicators.
This makes exhaustive placebo enumeration feasible.
"""
import itertools
import numpy as np
import pandas as pd

from eventstudy import panel, TREATED, BREAK_TRUSTS, BREAK_DATE

REF_BIN = -3


def prepare(d, outcome, min_wl=None, start=None, bin_width=3, diff=False, log=True,
            controls=None):
    d = d.copy()
    if min_wl is not None:
        med = d.groupby('trust')['waiting_list'].median()
        keep = [t for t in med.index if med[t] > min_wl or t in TREATED]
        d = d[d.trust.isin(keep)]
    if start is not None:
        d = d[d.date >= pd.Timestamp(start)]
    if controls is not None:
        d = d[d.trust.isin(set(controls) | set(TREATED))]
    if log:
        d = d[d[outcome] > 0].copy()
        d['y'] = np.log(d[outcome])
    else:
        d = d[d[outcome].notna()].copy()
        d['y'] = d[outcome].astype(float)
    if diff:
        d = d.sort_values(['trust', 'date'])
        d['y'] = d.groupby('trust')['y'].diff()
        d = d.dropna(subset=['y'])
    d['bin'] = (np.floor(d.rel / bin_width) * bin_width).astype(int).clip(-18, 18)
    # keep a balanced panel
    n = d.date.nunique()
    cnt = d.groupby('trust')['date'].nunique()
    d = d[d.trust.isin(cnt[cnt == n].index)]
    trusts = sorted(d.trust.unique())
    dates = sorted(d.date.unique())
    ti = {t: i for i, t in enumerate(trusts)}
    di = {v: i for i, v in enumerate(dates)}
    I, T = len(trusts), len(dates)
    Y = np.full((I, T), np.nan)
    Y[d.trust.map(ti), d.date.map(di)] = d.y.values
    B = np.full((I, T), 0, dtype=int)
    B[d.trust.map(ti), d.date.map(di)] = d.bin.values
    step = np.zeros((I, T))
    for t in BREAK_TRUSTS:
        if t in ti:
            step[ti[t], [di[v] for v in dates if v >= BREAK_DATE]] = 1
    bins = sorted(b for b in np.unique(B) if b != REF_BIN)
    return dict(Y=Y, B=B, step=step, bins=bins, trusts=trusts, dates=dates,
                ti=ti, I=I, T=T)


def demean(X):
    return X - X.mean(axis=1, keepdims=True) - X.mean(axis=0, keepdims=True) + X.mean()


def fit(P, group, target_bin=12, use_step=True):
    idx = [P['ti'][t] for t in group if t in P['ti']]
    if not idx:
        return np.nan
    treat = np.zeros((P['I'], P['T']))
    treat[idx, :] = 1
    cols = [demean(P['step'])] if use_step else []
    for b in P['bins']:
        cols.append(demean(((P['B'] == b) & (treat == 1)).astype(float)))
    X = np.column_stack([c.ravel() for c in cols])
    y = demean(P['Y']).ravel()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    k = (1 if use_step else 0) + P['bins'].index(target_bin)
    return float(beta[k])


def admissible_triplets(d, tol=0.35, window=('2024-02-01', '2024-05-01')):
    w = d[(d.date >= window[0]) & (d.date <= window[1])]
    b = w.groupby('trust')['waiting_list'].mean()
    donors = [t for t in b.index if t not in TREATED]
    pools = {}
    for t in TREATED:
        pool = [c for c in donors if abs(b[c] - b[t]) / b[t] <= tol]
        if len(pool) < 5:
            pool = sorted(donors, key=lambda c: abs(np.log(b[c] / b[t])))[:15]
        pools[t] = pool
    seen, groups = set(), []
    for combo in itertools.product(*[pools[t] for t in TREATED]):
        if len(set(combo)) < len(TREATED):
            continue
        key = tuple(sorted(combo))
        if key in seen:
            continue
        seen.add(key)
        groups.append(list(combo))
    return groups, pools


def p_values(obs, null):
    """Randomisation p-values. The equal-tailed two-sided value doubles the smaller
    one-sided tail and does not assume a null distribution centred on zero; the
    absolute-value version is retained for comparison with earlier output."""
    lower = (1 + np.sum(null <= obs)) / (1 + len(null))
    upper = (1 + np.sum(null >= obs)) / (1 + len(null))
    return dict(p_lower=float(lower), p_upper=float(upper),
                p_two_equal_tailed=float(min(1.0, 2 * min(lower, upper))),
                p_two_abs=float((1 + np.sum(np.abs(null) >= abs(obs))) / (1 + len(null))))


def randomisation(outcome='waiting_list', tol=0.35, target_bin=12, use_step=True, d=None, **kw):
    d = panel() if d is None else d
    P = prepare(d, outcome, **kw)
    groups, pools = admissible_triplets(d, tol=tol)
    groups = [g for g in groups if all(t in P['ti'] for t in g)]
    obs = fit(P, TREATED, target_bin, use_step)
    null = np.array([fit(P, g, target_bin, use_step) for g in groups])
    null = null[np.isfinite(null)]
    pv = p_values(obs, null)
    return dict(outcome=outcome, tol=tol, n_placebo=len(null),
                pool_sizes={k: len(v) for k, v in pools.items()},
                observed_pct=100 * (np.exp(obs) - 1),
                p_two=pv['p_two_equal_tailed'], p_two_abs=pv['p_two_abs'],
                p_one=pv['p_lower'], p_upper=pv['p_upper'],
                null_pct={q: 100 * (np.exp(np.quantile(null, q)) - 1)
                          for q in (0.025, 0.05, 0.5, 0.95, 0.975)},
                null_raw=null, observed_raw=obs)


if __name__ == '__main__':
    r = randomisation()
    print({k: v for k, v in r.items() if k not in ('null_raw',)})
