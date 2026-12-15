"""Event study for the supplier incident (RTT outcomes).

Two-way fixed effects on log outcomes, with provider and calendar-month effects,
treated-by-bin indicators for quarterly bins and a trust-specific level shift for
the October 2023 reporting discontinuity at Guy's and St Thomas' and King's College
Hospital. Coefficients are relative to the three months before the incident.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from util import load_rtt

TREATED = ['RJ1', 'RJZ', 'RJ2']
BREAK_TRUSTS = ['RJ1', 'RJZ']
BREAK_DATE = pd.Timestamp('2023-10-01')
EVENT = pd.Timestamp('2024-06-01')
CONTAM = {'RBS', 'RRV', 'RHM', 'R1H', 'RV5', 'RBL'}


def panel(min_wl=5000):
    d = load_rtt()
    d = d[d.specialty == 'all'].copy()
    n = d.date.nunique()
    cnt = d.groupby('Provider Org Code')['date'].nunique()
    med = d.groupby('Provider Org Code')['waiting_list'].median()
    keep = [c for c in cnt[cnt == n].index
            if med[c] > min_wl and (c in TREATED or c not in CONTAM)]
    d = d[d['Provider Org Code'].isin(keep)].rename(columns={'Provider Org Code': 'trust'})
    d['over_18wk'] = d['waiting_list'] - d['within_18wk']
    d['treated'] = d.trust.isin(TREATED).astype(int)
    d['step'] = ((d.trust.isin(BREAK_TRUSTS)) & (d.date >= BREAK_DATE)).astype(int)
    d['rel'] = ((d.date.dt.year - EVENT.year) * 12 + (d.date.dt.month - EVENT.month))
    # quarterly bins, reference is the quarter immediately before the attack
    d['bin'] = (np.floor(d.rel / 3) * 3).astype(int).clip(-18, 18)
    d['month'] = d.date.dt.month
    return d


def event_study(d, outcome, ref=-3):
    """Explicit dummy construction: bin `ref` is omitted, so coefficients are
    differences from that bin in the treated group relative to controls."""
    d = d[d[outcome] > 0].copy()
    d['y'] = np.log(d[outcome])
    bins = sorted(b for b in d.bin.unique() if b != ref)
    cols = []
    for b in bins:
        c = f"e{'m' if b < 0 else 'p'}{abs(b)}"
        d[c] = ((d.bin == b) & (d.treated == 1)).astype(int)
        cols.append((b, c))
    step = "step + " if d.step.nunique() > 1 else ""
    f = "y ~ C(trust) + C(date) + " + step + " + ".join(c for _, c in cols)
    m = smf.ols(f, data=d).fit(cov_type='cluster', cov_kwds={'groups': d.trust})
    rows = [{'bin': ref, 'coef': 0.0, 'lo': np.nan, 'hi': np.nan}]
    for b, c in cols:
        v, se = m.params[c], m.bse[c]
        rows.append({'bin': b, 'coef': 100 * v, 'lo': 100 * (v - 1.96 * se),
                     'hi': 100 * (v + 1.96 * se)})
    return pd.DataFrame(rows).sort_values('bin').reset_index(drop=True), m


if __name__ == '__main__':
    d = panel()
    print(f"panel: {d.trust.nunique()} trusts, {d.date.nunique()} months, "
          f"{d.date.min().date()} to {d.date.max().date()}")
    for out in ['waiting_list', 'stops_admitted', 'new_rtt_periods']:
        tab, m = event_study(d, out)
        print(f"\n=== {out} (log points, reference: 3 months before the attack)")
        print(tab.round(1).to_string(index=False))
        pre = tab[tab.bin < -3]
        print(f"pre-attack bins: mean {pre.coef.mean():.1f}, "
              f"{(pre.lo > 0).sum() + (pre.hi < 0).sum()} of {len(pre)} exclude zero")
