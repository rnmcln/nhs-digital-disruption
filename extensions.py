"""Additional analyses added in revision.

E1  Trust-specific synthetic controls for cancer FDS pathway volume (supplier
    incident), with placebo-in-space inference per trust and for the pooled gap.
E2  Wirral: synthetic controls for the RTT components and the 18-week measure.
E3  Supplier incident: event study and randomisation inference for the
    18-week measure and for incomplete stock split at 18 weeks.
E4  Supplier incident: control set restricted to NHS trusts; backdated
    placebo exposure dates; London comparison; Wirral donors outside its ICB.
E5  Segmented regression for the October 2023 step at RJ1 and RJZ.

Every function writes one table to out/ and returns it.
"""
import itertools
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm

from util import load_dm01, load_rtt
from scm import scm_unit
from eventstudy import panel, event_study, TREATED
from fastes import prepare, fit, admissible_triplets, p_values

WIRRAL = 'RBL'
OTHER_INCIDENTS = {'RBS', 'RRV', 'RHM', 'R1H', 'RV5'}
EV_S = pd.Timestamp('2024-06-01')
EV_W = pd.Timestamp('2024-11-01')


def icb_map(path='out/ods_icb_map.csv'):
    m = pd.read_csv(path)
    return m.set_index('code')['icb']


def london_codes(path='out/ods_icb_map.csv'):
    m = pd.read_csv(path)
    return set(m.loc[m.icb_name.fillna('').str.contains('LONDON'), 'code'])


def is_nhs_trust(code):
    """Three-character codes beginning with R are NHS trusts; independent-sector
    sites carry other prefixes or five-character site codes."""
    return bool(re.fullmatch(r'R[A-Z0-9]{2}', str(code)))


# ---------------------------------------------------------------------- E1

def fds_matrix():
    g = pd.read_csv('out/cwt_panel.csv', parse_dates=['date'])
    a = g[(g.Standard_or_Item == 'FDS') & (g.Cancer_Type == 'ALL CANCERS')]
    Y = a.pivot_table(index='date', columns='Org_Code', values='Total').sort_index()
    n = Y.shape[0]
    valid = [c for c in Y.columns if re.fullmatch(r'[A-Z0-9]{3}', str(c)) and str(c) != 'Total']
    ok = [c for c in valid if Y[c].notna().sum() == n and (Y[c] == 0).sum() == 0 and Y[c].median() > 300]
    donors = [c for c in ok if c not in TREATED and c not in OTHER_INCIDENTS | {WIRRAL}]
    return Y, donors


def fds_supplier(max_pre_ratio=5.0):
    """Percentage gap = cumulative (observed - synthetic) / cumulative synthetic.
    Placebo units are donors refitted on the remaining donors; those with
    pre-period RMSPE (as % of their mean) above five times the treated trust's
    are dropped. The pooled statistic is the volume-weighted gap of the three
    trusts; its reference distribution draws one placebo per trust from donors
    within 35% of that trust's pre-period mean volume."""
    Y, donors = fds_matrix()
    pre = np.where(Y.index < EV_S)[0]
    windows = {'6m': np.where((Y.index >= EV_S) & (Y.index < '2024-12-01'))[0],
               'full': np.where(Y.index >= EV_S)[0]}
    fits = {}
    for u in list(TREATED) + donors:
        pool = [c for c in donors if c != u]
        r = scm_unit(Y[pool + [u]], u, pool, pre, windows['full'])
        r['pre_mean'] = float(Y[u].iloc[pre].mean())
        fits[u] = r
    rows = []
    for w, idx in windows.items():
        def pct(u):
            r = fits[u]
            return 100 * float(np.sum(r['gap'][idx]) / np.sum(r['synthetic'][idx]))
        for t in TREATED:
            rel = fits[t]['pre_rmspe'] / fits[t]['pre_mean']
            ref = [d for d in donors if fits[d]['pre_rmspe'] / fits[d]['pre_mean'] <= max_pre_ratio * rel]
            null = np.array([pct(d) for d in ref])
            pv = p_values(pct(t), null)
            rows.append(dict(unit=t, window=w, pct=round(pct(t), 2),
                             gap=round(float(np.sum(fits[t]['gap'][idx]))),
                             pre_rmspe=round(fits[t]['pre_rmspe'], 1),
                             pre_rmspe_pct=round(100 * rel, 2), pre_mean=round(fits[t]['pre_mean']),
                             max_weight=round(float(fits[t]['weights'].max()), 3),
                             donors_w_gt_01=int((fits[t]['weights'] > 0.01).sum()),
                             n_ref=len(ref), p_two=round(pv['p_two_equal_tailed'], 4)))
        num = sum(np.sum(fits[t]['gap'][idx]) for t in TREATED)
        den = sum(np.sum(fits[t]['synthetic'][idx]) for t in TREATED)
        pooled = 100 * num / den
        pools = {t: [d for d in donors if abs(fits[d]['pre_mean'] - fits[t]['pre_mean'])
                     / fits[t]['pre_mean'] <= 0.35] for t in TREATED}
        null = []
        for combo in itertools.product(*[pools[t] for t in TREATED]):
            if len(set(combo)) < 3:
                continue
            null.append(100 * sum(np.sum(fits[d]['gap'][idx]) for d in combo)
                        / sum(np.sum(fits[d]['synthetic'][idx]) for d in combo))
        null = np.array(null)
        pv = p_values(pooled, null)
        rows.append(dict(unit='pooled', window=w, pct=round(pooled, 2), gap=round(float(num)),
                         n_ref=len(null), p_two=round(pv['p_two_equal_tailed'], 4),
                         null_p2_5=round(float(np.quantile(null, .025)), 2),
                         null_p97_5=round(float(np.quantile(null, .975)), 2)))
    out = pd.DataFrame(rows)
    out.attrs['donors'] = len(donors)
    out['donors'] = len(donors)
    out['donor_median_min'] = int(Y[donors].median().min())
    out['donor_median_max'] = int(Y[donors].median().max())
    out.to_csv('out/results_E1_fds_supplier.csv', index=False)
    return out


# ---------------------------------------------------------------------- E2

def wirral_rtt(max_pre_ratio=5.0):
    """Synthetic control for Wirral on each RTT measure; donors are NHS trusts with
    a complete series and median stock above 5,000, excluding other incident trusts
    and the supplier-exposed trusts. Pre-period April 2022 to October 2024."""
    a = load_rtt()
    a = a[a.specialty == 'all'].rename(columns={'Provider Org Code': 'trust'})
    a['stops_total'] = a.stops_admitted + a.stops_nonadmitted
    n = a.date.nunique()
    cnt = a.groupby('trust')['date'].nunique()
    med = a.groupby('trust')['waiting_list'].median()
    ok = [c for c in cnt[cnt == n].index if med[c] > 5000 and is_nhs_trust(c)]
    donors = [c for c in ok if c not in OTHER_INCIDENTS | set(TREATED) | {WIRRAL}]
    windows = {'acute Nov24-Mar25': ('2024-11-01', '2025-03-01'),
               'post-acute Apr-Jul25': ('2025-04-01', '2025-07-01'),
               'Nov24-Mar26': ('2024-11-01', '2026-03-01')}
    rows = []
    for outcome in ['waiting_list', 'new_rtt_periods', 'stops_admitted', 'stops_nonadmitted',
                    'stops_total', 'pct_within_18wk']:
        Y = a.pivot_table(index='date', columns='trust', values=outcome).sort_index()
        D = [c for c in donors if c in Y.columns and Y[c].notna().all()
             and (outcome == 'pct_within_18wk' or (Y[c] > 0).all())]
        Y = Y[D + [WIRRAL]]
        pre = np.where(Y.index < EV_W)[0]
        post = np.where(Y.index >= EV_W)[0]
        base = scm_unit(Y, WIRRAL, D, pre, post)
        placebo = []
        for d in D:
            r = scm_unit(Y, d, [c for c in D if c != d], pre, post)
            if r['pre_rmspe'] <= max_pre_ratio * base['pre_rmspe']:
                placebo.append(r)
        for lab, (s, e) in windows.items():
            w = np.where((Y.index >= s) & (Y.index <= e))[0]
            z = lambda r: float(np.sum(r['gap'][w]) / (r['pre_rmspe'] * np.sqrt(len(w))))
            zt = z(base)
            pv = p_values(zt, np.array([z(r) for r in placebo]))
            if outcome == 'pct_within_18wk':
                eff = float(np.mean(base['gap'][w]))           # mean gap, percentage points
            else:
                eff = 100 * float(np.sum(base['gap'][w]) / np.sum(base['synthetic'][w]))
            rows.append(dict(outcome=outcome, window=lab, donors=len(D), n_ref=len(placebo),
                             effect=round(eff, 2),
                             unit='percentage points' if outcome == 'pct_within_18wk' else '% of synthetic',
                             cumulative_gap=round(float(np.sum(base['gap'][w])), 1),
                             Z=round(zt, 2), p_two=round(pv['p_two_equal_tailed'], 4),
                             pre_rmspe=round(base['pre_rmspe'], 2),
                             pre_rmspe_pct=round(100 * base['pre_rmspe'] / float(np.mean(np.abs(Y[WIRRAL].iloc[pre]))), 2)))
        if outcome == 'waiting_list':
            pd.DataFrame({'observed': base['observed'], 'synthetic': base['synthetic'],
                          'gap': base['gap']}, index=Y.index).to_csv('out/results_E2_wirral_stock_series.csv')
    out = pd.DataFrame(rows)
    out.to_csv('out/results_E2_wirral_rtt.csv', index=False)
    return out


# ---------------------------------------------------------------------- E3

def _ri(d, outcome, log=True, tol=0.35, target_bin=12, controls=None, start=None, use_step=True):
    P = prepare(d, outcome, log=log, controls=controls, start=start)
    groups, _ = admissible_triplets(d, tol=tol)
    groups = [g for g in groups if all(t in P['ti'] for t in g)]
    obs = fit(P, TREATED, target_bin, use_step)
    null = np.array([fit(P, g, target_bin, use_step) for g in groups])
    null = null[np.isfinite(null)]
    pv = p_values(obs, null)
    conv = (lambda x: 100 * (np.exp(x) - 1)) if log else (lambda x: x)
    return dict(outcome=outcome, n_placebo=len(null), estimate=round(conv(obs), 2),
                scale='%' if log else 'percentage points',
                p_two=round(pv['p_two_equal_tailed'], 4), p_two_abs=round(pv['p_two_abs'], 4),
                p_lower=round(pv['p_lower'], 4),
                null_median=round(conv(float(np.median(null))), 2),
                null_p2_5=round(conv(float(np.quantile(null, .025))), 2),
                null_p97_5=round(conv(float(np.quantile(null, .975))), 2),
                trusts=P['I'], months=P['T'])


def supplier_composition():
    d = panel()
    rows = [_ri(d, 'pct_within_18wk', log=False), _ri(d, 'within_18wk'), _ri(d, 'over_18wk'),
            _ri(d, 'stops_admitted'), _ri(d, 'stops_nonadmitted')]
    out = pd.DataFrame(rows)
    out.to_csv('out/results_E3_supplier_composition.csv', index=False)
    frames = []
    for outcome in ['pct_within_18wk', 'within_18wk', 'over_18wk', 'stops_admitted', 'stops_nonadmitted']:
        if outcome == 'pct_within_18wk':
            dd = d.copy()
            dd['pct_lvl'] = np.exp(dd['pct_within_18wk'] / 100)   # event_study logs; exp/100 keeps levels
            tb, _ = event_study(dd, 'pct_lvl')
            tb['est'] = tb.coef
            tb['est_lo'], tb['est_hi'] = tb.lo, tb.hi
        else:
            tb, _ = event_study(d, outcome)
            for a, b in [('est', 'coef'), ('est_lo', 'lo'), ('est_hi', 'hi')]:
                tb[a] = 100 * (np.exp(tb[b] / 100) - 1)
        tb['outcome'] = outcome
        frames.append(tb[['outcome', 'bin', 'est', 'est_lo', 'est_hi']])
    pd.concat(frames).round(2).to_csv('out/results_E3_eventstudy.csv', index=False)
    return out


# ---------------------------------------------------------------------- E4

def supplier_sensitivity():
    d = panel()
    rows = []
    nhs = [t for t in d.trust.unique() if is_nhs_trust(t)]
    r = _ri(d, 'waiting_list', controls=nhs)
    r['variation'] = 'controls restricted to NHS trusts'
    rows.append(r)
    r = _ri(d, 'new_rtt_periods', controls=nhs)
    r['variation'] = 'controls restricted to NHS trusts'
    rows.append(r)
    r = _ri(d, 'waiting_list', use_step=False)
    r['variation'] = 'no October 2023 step indicator'
    rows.append(r)
    r = _ri(d, 'waiting_list', start='2023-10-01')
    r['variation'] = 'pre-period from October 2023'
    rows.append(r)
    # backdated placebo exposure: pretend the incident happened 12 months earlier and
    # use only data before the true incident (bins up to +9 months are observed)
    for lag, target in [(12, 9)]:
        dd = d[d.date < EV_S].copy()
        fake = EV_S - pd.DateOffset(months=lag)
        dd['rel'] = (dd.date.dt.year - fake.year) * 12 + (dd.date.dt.month - fake.month)
        dd['bin'] = (np.floor(dd.rel / 3) * 3).astype(int).clip(-18, 18)
        r = _ri(dd, 'waiting_list', target_bin=target)
        r['variation'] = f'backdated placebo exposure June 2023, {target}-month bin'
        rows.append(r)
        r_true = _ri(d, 'waiting_list', target_bin=target)
        r_true['variation'] = f'true exposure, {target}-month bin (for comparison)'
        rows.append(r_true)
    out = pd.DataFrame(rows)
    out.to_csv('out/results_E4_supplier_sensitivity.csv', index=False)
    return out


def london_and_icb():
    icb = icb_map()
    d = panel()
    london = london_codes()
    lon = sorted(t for t in d.trust.unique() if t in london and t not in TREATED)
    d2 = d[~d.trust.isin(TREATED)].copy()
    d2['treated'] = d2.trust.isin(lon).astype(int)
    tb, _ = event_study(d2, 'waiting_list')
    v = tb[tb.bin == 12].iloc[0]
    rows = [dict(analysis='exposure date assigned to other London providers', units=len(lon),
                 estimate=round(100 * (np.exp(v.coef / 100) - 1), 1),
                 lo=round(100 * (np.exp(v.lo / 100) - 1), 1), hi=round(100 * (np.exp(v.hi / 100) - 1), 1),
                 members=' '.join(lon))]
    # Wirral DM01: donors in the same ICB excluded
    dm = load_dm01()
    Y0 = dm.pivot_table(index='date', columns='Provider Org Code', values='diag_activity').sort_index()
    n = Y0.shape[0]
    ok = [c for c in Y0.columns if Y0[c].notna().sum() == n and (Y0[c] == 0).sum() == 0 and Y0[c].median() > 2500]
    donors = [c for c in ok if c not in OTHER_INCIDENTS | set(TREATED) | {WIRRAL}]
    same = [c for c in donors if icb.get(c) == icb.get(WIRRAL)]
    D = [c for c in donors if c not in same]
    Y = Y0[D + [WIRRAL]]
    pre = np.where(Y.index < EV_W)[0]
    w = np.where((Y.index >= EV_W) & (Y.index <= '2025-03-01'))[0]
    base = scm_unit(Y, WIRRAL, D, pre, w)
    ref = []
    for dn in D:
        r = scm_unit(Y, dn, [c for c in D if c != dn], pre, w)
        if r['pre_rmspe'] <= 5 * base['pre_rmspe']:
            ref.append(r)
    z = lambda r: float(np.sum(r['gap'][w]) / (r['pre_rmspe'] * np.sqrt(len(w))))
    pv = p_values(z(base), np.array([z(r) for r in ref]))
    rows.append(dict(analysis='Wirral DM01, same-ICB donors excluded', units=len(same),
                     estimate=round(float(np.sum(base['gap'][w]))), lo=np.nan, hi=np.nan,
                     rmspe_ratio=round(float(np.sqrt(np.mean(base['gap'][w] ** 2)) / base['pre_rmspe']), 2),
                     p_two=round(pv['p_two_equal_tailed'], 4), n_ref=len(ref), members=' '.join(same)))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_E4_london_icb.csv', index=False)
    return out


# ---------------------------------------------------------------------- E6

def prestep_levels():
    """Reported stock in the last six months (October 2025 to March 2026) against the
    April to September 2023 mean (before the October 2023 discontinuity) and against
    the February to May 2024 matching baseline; comparators are the event-study controls."""
    a = load_rtt()
    a = a[a.specialty == 'all']
    p = a.pivot_table(index='date', columns='Provider Org Code', values='waiting_list').sort_index()
    pre = p.loc['2023-04-01':'2023-09-01'].mean()
    base = p.loc['2024-02-01':'2024-05-01'].mean()
    end = p.loc['2025-10-01':'2026-03-01'].mean()
    rows = [dict(trust=t, step_pre_mean=round(pre[t]), base_FebMay24=round(base[t]), last6_mean=round(end[t]),
                 last6_vs_prestep_pct=round(100 * (end[t] / pre[t] - 1), 1),
                 last6_vs_base_pct=round(100 * (end[t] / base[t] - 1), 1)) for t in TREATED]
    ctrl = [c for c in panel().trust.unique() if c not in TREATED]
    rows.append(dict(trust='controls (median)',
                     last6_vs_prestep_pct=round(float((100 * (end[ctrl] / pre[ctrl] - 1)).median()), 1),
                     last6_vs_base_pct=round(float((100 * (end[ctrl] / base[ctrl] - 1)).median()), 1)))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_E6_prestep_levels.csv', index=False)
    return out


# ---------------------------------------------------------------------- E5

def october_step():
    """Segmented regression on log monthly values, April 2022 to May 2024, per trust:
    intercept, linear trend, month-of-year effects and a step from October 2023.
    Newey-West standard errors with three lags."""
    a = load_rtt()
    a = a[(a.specialty == 'all') & (a.date < EV_S)]
    rows = []
    for t in TREATED:
        s = a[a['Provider Org Code'] == t].sort_values('date')
        for v in ['waiting_list', 'new_rtt_periods', 'stops_admitted', 'stops_nonadmitted']:
            y = np.log(s[v].to_numpy(float))
            tt = np.arange(len(s))
            step = (s.date >= '2023-10-01').astype(float).to_numpy()
            X = pd.DataFrame({'const': 1.0, 'trend': tt, 'step': step})
            X = pd.concat([X, pd.get_dummies(s.date.dt.month.to_numpy(), prefix='m', drop_first=True)
                           .astype(float).set_axis(X.index)], axis=1)
            m = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': 3})
            b, se = m.params['step'], m.bse['step']
            rows.append(dict(trust=t, outcome=v, step_pct=round(100 * (np.exp(b) - 1), 1),
                             lo=round(100 * (np.exp(b - 1.96 * se) - 1), 1),
                             hi=round(100 * (np.exp(b + 1.96 * se) - 1), 1),
                             p=float(m.pvalues['step']), months=len(s)))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_E5_october_step.csv', index=False)
    return out


if __name__ == '__main__':
    for f in (fds_supplier, wirral_rtt, supplier_composition, supplier_sensitivity, london_and_icb, october_step,
              prestep_levels):
        print(f.__name__)
        print(f().to_string(index=False))
