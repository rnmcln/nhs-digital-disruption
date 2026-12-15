"""Persist the remaining quantities quoted in the manuscript.

Complements results.py: the October 2023 discontinuity table, the Wirral test
decomposition and robustness rows, the leave-one-out and single-trust placebo
estimates, the stock-and-flow residuals, and the pre-trend test.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from util import load_rtt, load_dm01
from scm import scm_unit, permutation_cumulative
from eventstudy import panel, event_study
from fastes import prepare, fit, admissible_triplets, TREATED

CONTAM = {'RBS', 'RRV', 'RHM', 'R1H', 'RJ1', 'RJZ', 'RJ2', 'RV5'}


def break_table():
    a = load_rtt()
    a = a[a.specialty == 'all']
    cols = ['waiting_list', 'new_rtt_periods', 'stops_admitted', 'stops_nonadmitted']
    rows = []
    for code, name in [('RJ1', "Guy's and St Thomas'"), ('RJZ', "King's College Hospital"),
                       ('RJ2', 'Lewisham and Greenwich')]:
        s = a[a['Provider Org Code'] == code].set_index('date')[cols].sort_index()
        pre, post = s.loc['2023-04-01':'2023-09-01'].mean(), s.loc['2023-10-01':'2024-03-01'].mean()
        rows.append(dict(trust=name, **{c: round(100 * (post[c] / pre[c] - 1), 1) for c in cols}))
    o = a[~a['Provider Org Code'].isin(['RJ1', 'RJZ', 'RJ2'])].groupby('date')[cols].sum().sort_index()
    pre, post = o.loc['2023-04-01':'2023-09-01'].mean(), o.loc['2023-10-01':'2024-03-01'].mean()
    rows.append(dict(trust='All other trusts', **{c: round(100 * (post[c] / pre[c] - 1), 1) for c in cols}))
    t = pd.DataFrame(rows)
    t.to_csv('out/results_T1_break.csv', index=False)
    return t


def modality_table():
    d = pd.read_csv('out/wirral_dm01_bytest.csv', parse_dates=['date'])
    p = d.pivot_table(index='date', columns='Diagnostic Tests', values='Total Activity', aggfunc='sum').sort_index()
    base = p.loc['2023-11-01':'2024-10-01'].mean()
    pct = 100 * (p / base - 1)
    keep = base.sort_values(ascending=False).head(8).index
    out = pct[keep].round(0)
    out.insert(0, 'reference_mean_note', np.nan)
    out.to_csv('out/results_S5_modality.csv')
    comp = (d[d['Diagnostic Tests'] != 'TOTAL'].groupby('date')
            [['Waiting List Activity', 'Planned Activity', 'Unscheduled Activity']].sum().sort_index())
    cb = comp.loc['2023-11-01':'2024-10-01'].mean()
    share = (cb / base['TOTAL']).round(4)
    cpct = (100 * (comp / cb - 1)).round(0)
    cpct.to_csv('out/results_S5_components.csv')
    pd.DataFrame({'component': share.index, 'share_of_baseline_total': share.values}) \
        .to_csv('out/results_S5_component_shares.csv', index=False)
    return out, share


def robustness_A1():
    d = load_dm01()
    Y0 = d.pivot_table(index='date', columns='Provider Org Code', values='diag_activity').sort_index()
    n = Y0.shape[0]
    rows = []

    def run(thr, diff=False, exclude=(), label=''):
        ok = [c for c in Y0.columns if Y0[c].notna().sum() == n and (Y0[c] == 0).sum() == 0 and Y0[c].median() > thr]
        donors = [c for c in ok if c not in CONTAM and c != 'RBL' and c not in exclude]
        Y = Y0[donors + ['RBL']]
        if diff:
            Y = Y.diff().dropna()
        pre = np.where(Y.index < '2024-11-01')[0]
        post = np.where((Y.index >= '2024-11-01') & (Y.index <= '2025-03-01'))[0]
        r = permutation_cumulative(Y, 'RBL', donors, pre, post)
        rows.append(dict(variation=label, donors=len(donors),
                         acute_gap=round(r['cumulative_gap']), p=round(r['p'], 4)))

    run(1250, label='donor threshold 1,250 tests')
    run(2500, label='main specification')
    run(5000, label='donor threshold 5,000 tests')
    run(2500, diff=True, label='first differences')
    for date, label in [('2023-11-01', 'backdated placebo, Nov 2023'), ('2024-05-01', 'backdated placebo, May 2024')]:
        ok = [c for c in Y0.columns if Y0[c].notna().sum() == n and (Y0[c] == 0).sum() == 0 and Y0[c].median() > 2500]
        donors = [c for c in ok if c not in CONTAM and c != 'RBL']
        Ys = Y0[donors + ['RBL']].loc[:'2024-10-01']
        pre = np.where(Ys.index < date)[0]
        post = np.where(Ys.index >= date)[0][:5]
        r = scm_unit(Ys, 'RBL', donors, pre, post)
        ref = []
        for dn in donors:
            q = scm_unit(Ys, dn, [c for c in donors if c != dn], pre, post)
            if q['pre_rmspe'] <= 5 * r['pre_rmspe']:
                ref.append(q['ratio'])
        ref = np.array(ref)
        rows.append(dict(variation=label, donors=len(donors),
                         acute_gap=round(float(np.sum(r['gap'][post]))),
                         p=round(float((1 + np.sum(ref >= r['ratio'])) / (1 + len(ref))), 4)))
        rows[-1]['rmspe_ratio'] = round(r['ratio'], 2)
    t = pd.DataFrame(rows)
    t.to_csv('out/results_S8_A1.csv', index=False)
    return t


def leaveout_and_placebos():
    d = panel()
    P = prepare(d, 'waiting_list')
    rows = []
    for drop in TREATED:
        d2 = d[d.trust != drop].copy()
        d2['treated'] = d2.trust.isin([t for t in TREATED if t != drop]).astype(int)
        tb, _ = event_study(d2, 'waiting_list')
        v = tb[tb.bin == 12].iloc[0]
        rows.append(dict(variation=f'leave out {drop}',
                         pct=round(100 * (np.exp(v.coef / 100) - 1), 1),
                         lo=round(100 * (np.exp(v.lo / 100) - 1), 1),
                         hi=round(100 * (np.exp(v.hi / 100) - 1), 1), p=np.nan, n_placebo=np.nan))
    w = d[(d.date >= '2024-02-01') & (d.date <= '2024-05-01')]
    base = w.groupby('trust')['waiting_list'].mean()
    obs = fit(P, ['RJ2'], 12)
    pool = [t for t in base.index if t not in TREATED and abs(base[t] - base['RJ2']) / base['RJ2'] <= 0.35]
    null = np.array([fit(P, [t], 12) for t in pool])
    from fastes import p_values
    rows.append(dict(variation='RJ2 alone vs matched singletons',
                     pct=round(100 * (np.exp(obs) - 1), 1), lo=np.nan, hi=np.nan,
                     p=round(p_values(obs, null)['p_two_equal_tailed'], 4),
                     n_placebo=len(pool)))
    Pd = prepare(d, 'waiting_list', diff=True)
    groups, _ = admissible_triplets(d)
    groups = [g for g in groups if all(t in Pd['ti'] for t in g)]
    od = fit(Pd, TREATED, 12)
    nd = np.array([fit(Pd, g, 12) for g in groups])
    rows.append(dict(variation='first differences, 12-month bin',
                     pct=round(100 * od, 2), lo=np.nan, hi=np.nan,
                     p=round(float((1 + np.sum(np.abs(nd) >= abs(od))) / (1 + len(nd))), 4),
                     n_placebo=len(nd)))
    t = pd.DataFrame(rows)
    t.to_csv('out/results_S8_B3.csv', index=False)
    return t


def residuals():
    a = load_rtt()
    a = a[a.specialty == 'all']
    t = a[a['Provider Org Code'].isin(TREATED)].groupby('date')[
        ['new_rtt_periods', 'stops_admitted', 'stops_nonadmitted', 'waiting_list']].sum().sort_index()
    t['resid'] = t.waiting_list.diff() - (t.new_rtt_periods - t.stops_admitted - t.stops_nonadmitted)
    rows = []
    for lab, sl in [('pre-incident', slice('2022-05-01', '2024-05-01')),
                    ('post-incident', slice('2024-06-01', '2026-03-01'))]:
        s = t.loc[sl]
        rows.append(dict(period=lab, mean_residual=round(s.resid.mean()),
                         pct_of_stock=round(100 * abs(s.resid.mean()) / s.waiting_list.mean(), 1),
                         pct_of_starts=round(100 * abs(s.resid.mean()) / s.new_rtt_periods.mean(), 1),
                         pct_of_stops=round(100 * abs(s.resid.mean()) /
                                            (s.stops_admitted + s.stops_nonadmitted).mean(), 1)))
    o = pd.DataFrame(rows)
    o.to_csv('out/results_S3_residuals.csv', index=False)
    return o


def pretrend_and_scale():
    import re
    g = pd.read_csv('out/cwt_panel.csv', parse_dates=['date'])
    A = g[(g.Standard_or_Item == 'FDS') & (g.Cancer_Type == 'ALL CANCERS')]
    Y = A.pivot_table(index='date', columns='Org_Code', values='Total').sort_index()
    n = Y.shape[0]
    valid = [c for c in Y.columns if re.fullmatch(r'[A-Z0-9]{3}', str(c)) and str(c) != 'Total']
    ok = [c for c in valid if Y[c].notna().sum() == n and (Y[c] == 0).sum() == 0 and Y[c].median() > 300]
    donors = [c for c in ok if c not in TREATED and c not in {'RBS', 'RRV', 'RHM', 'R1H', 'RV5', 'RBL'}]
    scale = pd.DataFrame({'statistic': ['donors', 'donor min median volume', 'donor median',
                                        'donor max median volume', 'RJ1 pre-period mean',
                                        'RJZ pre-period mean', 'RJ2 pre-period mean'],
                          'value': [len(donors), int(Y[donors].median().min()),
                                    int(Y[donors].median().median()), int(Y[donors].median().max()),
                                    int(Y['RJ1'].loc[:'2024-05-01'].mean()),
                                    int(Y['RJZ'].loc[:'2024-05-01'].mean()),
                                    int(Y['RJ2'].loc[:'2024-05-01'].mean())]})
    scale.to_csv('out/results_S3_fds_scale.csv', index=False)

    from countmodels import build as _build
    df = _build('ALL CANCERS', 300)
    cols = []
    for bn in sorted(x for x in ((np.floor(((df.date.dt.year - 2024) * 12 + (df.date.dt.month - 6)) / 3) * 3)
                                 .astype(int).clip(-18, 18)).unique() if x != -3):
        c = f"e{'m' if bn < 0 else 'p'}{abs(bn)}"
        rel = (df.date.dt.year - 2024) * 12 + (df.date.dt.month - 6)
        bins = (np.floor(rel / 3) * 3).astype(int).clip(-18, 18)
        df[c] = ((bins == bn) & (df.treated == 1)).astype(int)
        cols.append((bn, c))
    f = "count ~ C(trust) + C(month) + t + " + " + ".join(c for _, c in cols)
    m = smf.glm(f, data=df, family=sm.families.NegativeBinomial(alpha=0.1)).fit(
        cov_type='cluster', cov_kwds={'groups': df.trust})
    rows = [dict(bin=b, IRR=round(float(np.exp(m.params[c])), 3),
                 lo=round(float(np.exp(m.params[c] - 1.96 * m.bse[c])), 3),
                 hi=round(float(np.exp(m.params[c] + 1.96 * m.bse[c])), 3)) for b, c in cols]
    pre = [c for b, c in cols if b < -3]
    W = float(m.params[pre].values @ np.linalg.pinv(m.cov_params().loc[pre, pre].values) @ m.params[pre].values)
    tab = pd.DataFrame(rows)
    tab.to_csv('out/results_B2_dynamic.csv', index=False)
    pd.DataFrame([dict(test='joint pre-incident bins', df=len(pre), chi2=round(W, 1),
                       trusts=int(df.trust.nunique()),
                       p=float(1 - stats.chi2.cdf(W, len(pre))))]).to_csv('out/results_B2_pretrend.csv', index=False)
    return scale, tab, W


if __name__ == '__main__':
    print(break_table().to_string(index=False))
    print(residuals().to_string(index=False))


def wirral_fds():
    """Wirral, cancer FDS pathway counts (analysis A2): synthetic control over the
    acute window with permutation on the RMSPE ratio and on Z(W)."""
    import re as _re
    g = pd.read_csv('out/cwt_panel.csv', parse_dates=['date'])
    a = g[(g.Standard_or_Item == 'FDS') & (g.Cancer_Type == 'ALL CANCERS')]
    Y0 = a.pivot_table(index='date', columns='Org_Code', values='Total').sort_index()
    n = Y0.shape[0]
    valid = [c for c in Y0.columns if _re.fullmatch(r'[A-Z0-9]{3}', str(c)) and str(c) != 'Total']
    ok = [c for c in valid if Y0[c].notna().sum() == n and (Y0[c] == 0).sum() == 0 and Y0[c].median() > 300]
    donors = [c for c in ok if c not in CONTAM and c != 'RBL']
    Y = Y0[donors + ['RBL']]
    pre = np.where(Y.index < '2024-11-01')[0]
    w = np.where((Y.index >= '2024-11-01') & (Y.index <= '2025-03-01'))[0]
    base = scm_unit(Y, 'RBL', donors, pre, w)
    ref = []
    for dn in donors:
        r = scm_unit(Y, dn, [c for c in donors if c != dn], pre, w)
        if r['pre_rmspe'] <= 5 * base['pre_rmspe']:
            ref.append(r)
    ratio = base['ratio']
    rr = np.array([r['ratio'] for r in ref])
    z = lambda r: float(np.sum(r['gap'][w]) / (r['pre_rmspe'] * np.sqrt(len(w))))
    zr = np.array([z(r) for r in ref])
    out = pd.DataFrame([dict(analysis='A2', donors=len(donors), n_ref=len(ref),
                             cumulative_gap=round(float(np.sum(base['gap'][w]))),
                             peak_gap=round(float(base['gap'][w].min())),
                             pre_rmspe=round(base['pre_rmspe'], 1),
                             pre_mean=round(float(Y['RBL'].iloc[pre].mean())),
                             rmspe_ratio=round(ratio, 2), rank=int(1 + np.sum(rr > ratio)),
                             units=len(ref) + 1,
                             p_ratio=round(float((1 + np.sum(rr >= ratio)) / (1 + len(rr))), 4),
                             Z=round(z(base), 2),
                             p_Z=round(float((1 + np.sum(np.abs(zr) >= abs(z(base)))) / (1 + len(zr))), 4))])
    out.to_csv('out/results_A2_wirral_fds.csv', index=False)
    return out


def static_count_model():
    """Pooled negative binomial summary for all-cancer FDS counts (analysis B2)."""
    from countmodels import build
    df = build('ALL CANCERS', 300)
    m = smf.glm('count ~ did + C(trust) + C(month) + t', data=df,
                family=sm.families.NegativeBinomial(alpha=0.1)).fit(
                    cov_type='cluster', cov_kwds={'groups': df.trust})
    b, se = m.params['did'], m.bse['did']
    k = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    out = pd.DataFrame([dict(analysis='B2 static', trusts=int(df.trust.nunique()),
                             IRR=round(float(np.exp(b)), 3), lo=round(float(np.exp(b - 1.96 * se)), 3),
                             hi=round(float(np.exp(b + 1.96 * se)), 3), p=round(float(m.pvalues['did']), 3),
                             detectable_lower=round(float(np.exp(-k * se)), 3),
                             detectable_upper=round(float(np.exp(k * se)), 3))])
    out.to_csv('out/results_B2_static.csv', index=False)
    return out
