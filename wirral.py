"""Hospital-system incident (Wirral University Teaching Hospital, November 2024):
checks on the diagnostic activity estimate.

W1  Synthetic control with endoscopy removed from Wirral and every donor.
W2  Absolute contribution of each diagnostic test to the change at Wirral.
W3  Calendar checks: November and December against October in earlier years.
W4  Held-out pre-period prediction for the main synthetic control.
W5  Site attribution: endoscopy at other providers in the same integrated care
    board, and the community diagnostic centre whose name refers to the trust's site.
Every function writes one table to out/ and returns it.
"""
import numpy as np
import pandas as pd

from scm import scm_unit
from results import CONTAM

WIRRAL = 'RBL'
EV = pd.Timestamp('2024-11-01')
WINDOWS = {'Nov to Dec 2024': ('2024-11-01', '2024-12-01'),
           'Nov 2024 to Mar 2025': ('2024-11-01', '2025-03-01'),
           'Apr to Jul 2025': ('2025-04-01', '2025-07-01'),
           'Nov 2024 to Jul 2025': ('2024-11-01', '2025-07-01'),
           'Dec 2024 alone': ('2024-12-01', '2024-12-01')}
ENDO = ['GASTROSCOPY', 'COLONOSCOPY', 'FLEXI_SIGMOIDOSCOPY']


def bytest():
    return pd.read_csv('out/dm01_bytest_panel.csv.gz', parse_dates=['date'])


def matrix(exclude=()):
    d = bytest()
    d = d[(d.test != 'TOTAL') & ~d.test.isin(exclude)]
    return d.groupby(['date', 'org']).activity.sum().unstack().sort_index()


def donors_for(Y0, thr=2500):
    n = Y0.shape[0]
    ok = [c for c in Y0.columns if Y0[c].notna().sum() == n and (Y0[c] == 0).sum() == 0 and Y0[c].median() > thr]
    return [c for c in ok if c not in CONTAM and c != WIRRAL]


def windows_table(Y, donors, label):
    pre = np.where(Y.index < EV)[0]
    post = np.where(Y.index >= EV)[0]
    base = scm_unit(Y, WIRRAL, donors, pre, post)
    plac = []
    for dn in donors:
        r = scm_unit(Y, dn, [c for c in donors if c != dn], pre, post)
        if r['pre_rmspe'] <= 5 * base['pre_rmspe']:
            plac.append(r)
    rows = []
    for lab, (s, e) in WINDOWS.items():
        w = np.where((Y.index >= s) & (Y.index <= e))[0]
        z = lambda r: float(np.sum(r['gap'][w]) / (r['pre_rmspe'] * np.sqrt(len(w))))
        zt = z(base); zr = np.array([z(r) for r in plac])
        lo = (1 + np.sum(zr <= zt)) / (1 + len(zr)); hi = (1 + np.sum(zr >= zt)) / (1 + len(zr))
        rows.append(dict(specification=label, window=lab, donors=len(donors), reference_units=len(zr),
                         gap=round(float(np.sum(base['gap'][w]))),
                         gap_pct=round(100 * float(np.sum(base['gap'][w]) / np.sum(base['synthetic'][w])), 1),
                         p_abs=round(float((1 + np.sum(np.abs(zr) >= abs(zt))) / (1 + len(zr))), 4),
                         p_equal_tailed=round(float(min(1, 2 * min(lo, hi))), 4),
                         pre_rmspe=round(base['pre_rmspe']),
                         pre_rmspe_pct=round(100 * base['pre_rmspe'] / float(np.mean(base['observed'][pre])), 1)))
    return rows, base


def endoscopy_excluded():
    rows = []
    Y0 = matrix()
    D = donors_for(Y0)
    r, _ = windows_table(Y0[D + [WIRRAL]], D, 'all tests (main)')
    rows += r
    for label, ex in [('gastroscopy and colonoscopy removed', ENDO[:2]),
                      ('all three endoscopy tests removed', ENDO),
                      ('endoscopy and cystoscopy removed', ENDO + ['CYSTOSCOPY'])]:
        Y = matrix(ex)
        r, _ = windows_table(Y[D + [WIRRAL]], D, label)
        rows += r
    out = pd.DataFrame(rows)
    out.to_csv('out/results_W1_endoscopy.csv', index=False)
    return out


def modality_contributions():
    d = bytest()
    w = d[(d.org == WIRRAL) & (d.test != 'TOTAL')].pivot(index='date', columns='test', values='activity').sort_index()
    base = w.loc['2023-11-01':'2024-10-01'].mean()
    rows = []
    for lab, (s, e) in [('Oct 2024', ('2024-10-01', '2024-10-01')),
                        ('Nov 2024 to Mar 2025', ('2024-11-01', '2025-03-01')),
                        ('Apr to Jul 2025', ('2025-04-01', '2025-07-01'))]:
        x = w.loc[s:e]
        diff = (x - base).sum()
        tot = diff.sum()
        for t in w.columns:
            rows.append(dict(window=lab, test=t, baseline_monthly=round(base[t]), change=round(diff[t]),
                             change_pct_of_baseline=round(100 * diff[t] / (base[t] * len(x)), 1) if base[t] > 0 else np.nan,
                             share_of_total_change=round(diff[t] / tot, 3) if tot != 0 else np.nan))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_W2_modality_contributions.csv', index=False)
    return out


def calendar_checks():
    Y0 = matrix()
    D = donors_for(Y0)
    rows = []
    for yr in [2021, 2022, 2023, 2024]:
        o, n, dc = (pd.Timestamp(f'{yr}-10-01'), pd.Timestamp(f'{yr}-11-01'), pd.Timestamp(f'{yr}-12-01'))
        w = Y0[WIRRAL]
        rn, rd = 100 * (w[n] / w[o] - 1), 100 * (w[dc] / w[o] - 1)
        dn = 100 * (Y0.loc[n, D] / Y0.loc[o, D] - 1); dd = 100 * (Y0.loc[dc, D] / Y0.loc[o, D] - 1)
        rows.append(dict(year=yr, wirral_nov_vs_oct_pct=round(rn, 1), wirral_dec_vs_oct_pct=round(rd, 1),
                         donor_median_nov_vs_oct_pct=round(dn.median(), 1),
                         donor_p2_5_nov=round(dn.quantile(.025), 1), donor_p97_5_nov=round(dn.quantile(.975), 1),
                         donor_median_dec_vs_oct_pct=round(dd.median(), 1),
                         donor_p2_5_dec=round(dd.quantile(.025), 1), donor_p97_5_dec=round(dd.quantile(.975), 1),
                         weekdays_nov=int(np.busday_count(f'{yr}-11-01', f'{yr}-12-01')),
                         weekdays_dec=int(np.busday_count(f'{yr}-12-01', f'{yr + 1}-01-01'))))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_W3_calendar.csv', index=False)
    return out


def held_out():
    """Fit on April 2021 to April 2024, predict May to October 2024 (no incident);
    compare held-out RMSPE with in-sample RMSPE for Wirral and for donors."""
    Y0 = matrix()
    D = donors_for(Y0)
    Y = Y0.loc[:'2024-10-01', D + [WIRRAL]]
    fit_idx = np.where(Y.index < '2024-05-01')[0]
    hold = np.where(Y.index >= '2024-05-01')[0]
    rows = []
    for u in [WIRRAL] + D:
        pool = [c for c in D if c != u]
        r = scm_unit(Y, u, pool, fit_idx, hold)
        rows.append(dict(unit=u, in_sample_rmspe=r['pre_rmspe'], held_out_rmspe=r['post_rmspe'],
                         ratio=r['ratio'], held_out_gap_pct=100 * float(np.sum(r['gap'][hold]) / np.sum(r['synthetic'][hold])),
                         mean=float(np.mean(r['observed'][fit_idx]))))
    t = pd.DataFrame(rows)
    w = t[t.unit == WIRRAL].iloc[0]
    ref = t[(t.unit != WIRRAL) & (t.in_sample_rmspe <= 5 * w.in_sample_rmspe)]
    out = pd.DataFrame([dict(fit_months=len(fit_idx), held_out_months=len(hold),
                             in_sample_rmspe=round(w.in_sample_rmspe), held_out_rmspe=round(w.held_out_rmspe),
                             in_sample_pct=round(100 * w.in_sample_rmspe / w['mean'], 1),
                             held_out_pct=round(100 * w.held_out_rmspe / w['mean'], 1),
                             held_out_gap_pct=round(w.held_out_gap_pct, 1),
                             ratio=round(w.ratio, 2),
                             donor_ratio_median=round(ref.ratio.median(), 2),
                             ratio_rank=int(1 + (ref.ratio > w.ratio).sum()), reference_units=len(ref))])
    out.to_csv('out/results_W4_heldout.csv', index=False)
    return out


def site_attribution():
    d = bytest()
    m = pd.read_csv('out/ods_icb_map.csv').set_index('code')
    names = pd.read_csv('out/dm01_org_names.csv').set_index('org').name
    codes = set(m.index[m.icb == m.loc[WIRRAL, 'icb']])
    endo = d[d.test.isin(ENDO) & d.org.isin(codes)].groupby(['org', 'date']).activity.sum().unstack(0)
    base = endo.loc['2023-11-01':'2024-10-01'].mean(); inc = endo.loc['2024-11-01':'2025-05-01'].mean()
    t = pd.DataFrame({'baseline_monthly': base.round(0), 'nov24_may25_monthly': inc.round(0)})
    t['change'] = t.nov24_may25_monthly - t.baseline_monthly
    t = t[(t.baseline_monthly > 0) | (t.nov24_may25_monthly > 0)].join(names).sort_values('change')
    t['analysis'] = 'endoscopy at providers in the same integrated care board'
    cdc = d[(d.org == 'P7A7A') & (d.test == 'TOTAL')].set_index('date').activity
    c = pd.DataFrame([dict(analysis='Clatterbridge Diagnostics CDC (P7A7A), all tests', name=names.get('P7A7A'),
                           baseline_monthly=round(cdc.loc['2023-11-01':'2024-10-01'].mean()),
                           nov24_may25_monthly=round(cdc.loc['2024-11-01':'2025-05-01'].mean()),
                           oct24=cdc.get(pd.Timestamp('2024-10-01')), nov24=cdc.get(pd.Timestamp('2024-11-01')),
                           dec24=cdc.get(pd.Timestamp('2024-12-01')))], index=['P7A7A'])
    c['change'] = c.nov24_may25_monthly - c.baseline_monthly
    out = pd.concat([t, c])
    out.index.name = 'org'
    out.to_csv('out/results_W5_site_attribution.csv')
    return out


if __name__ == '__main__':
    for f in [endoscopy_excluded, modality_contributions, calendar_checks, held_out, site_attribution]:
        print('==', f.__name__)
        print(f().to_string())
