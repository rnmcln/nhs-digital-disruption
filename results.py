"""Regenerate every quantity quoted in the manuscript into persisted result tables.

Each row carries an identifier used in the manuscript and supplement, so that any
number in the prose can be traced to a file rather than to a console log.
"""
import json
import re

import numpy as np
import pandas as pd

from util import load_dm01, load_rtt
from scm import scm_unit, permutation, permutation_cumulative, augmented_scm
from eventstudy import panel, event_study
from fastes import randomisation

TREATED = ['RJ1', 'RJZ', 'RJ2']
CONTAM = {'RBS', 'RRV', 'RHM', 'R1H', 'RJ1', 'RJZ', 'RJ2', 'RV5'}
WINDOWS = {'attack month Nov 2024': ('2024-11-01', '2024-11-01'),
           'immediate Nov-Dec 2024': ('2024-11-01', '2024-12-01'),
           'acute Nov24-Mar25': ('2024-11-01', '2025-03-01'),
           'post-acute excess Apr-Jul25': ('2025-04-01', '2025-07-01'),
           'net Nov24-Jul25': ('2024-11-01', '2025-07-01'),
           'full post to Mar26': ('2024-11-01', '2026-03-01')}


def wirral():
    """Fit each donor once, then evaluate every window from the cached gap matrix."""
    d = load_dm01()
    Y0 = d.pivot_table(index='date', columns='Provider Org Code', values='diag_activity').sort_index()
    n = Y0.shape[0]
    ok = [c for c in Y0.columns if Y0[c].notna().sum() == n and (Y0[c] == 0).sum() == 0 and Y0[c].median() > 2500]
    donors = [c for c in ok if c not in CONTAM and c != 'RBL']
    Y = Y0[donors + ['RBL']]
    pre = np.where(Y.index < '2024-11-01')[0]
    post_all = np.where(Y.index >= '2024-11-01')[0]
    base = scm_unit(Y, 'RBL', donors, pre, post_all)
    gap = pd.Series(base['gap'], index=Y.index)
    placebo = {}
    for dn in donors:
        others = [c for c in donors if c != dn]
        r = scm_unit(Y, dn, others, pre, post_all)
        if r['pre_rmspe'] <= 5 * base['pre_rmspe']:
            placebo[dn] = r
    rows = []
    for lab, (s, e) in WINDOWS.items():
        w = np.where((Y.index >= s) & (Y.index <= e))[0]
        def zstat(r):
            return float(np.sum(r['gap'][w]) / (r['pre_rmspe'] * np.sqrt(len(w))))
        def ratio(r):
            return float(np.sqrt(np.mean(r['gap'][w] ** 2)) / r['pre_rmspe'])
        zt, rt = zstat(base), ratio(base)
        zref = np.array([zstat(r) for r in placebo.values()])
        rref = np.array([ratio(r) for r in placebo.values()])
        rows.append(dict(analysis='A1', window=lab, donors=len(donors),
                         cumulative_gap=round(float(gap.iloc[w].sum())),
                         Z=round(zt, 2),
                         p_cumulative=round(float((1 + np.sum(np.abs(zref) >= abs(zt))) / (1 + len(zref))), 4),
                         rmspe_ratio=round(rt, 2),
                         rank=int(1 + np.sum(rref > rt)), units=len(rref) + 1,
                         p_rmspe_ratio=round(float((1 + np.sum(rref >= rt)) / (1 + len(rref))), 4),
                         pre_rmspe=round(base['pre_rmspe']),
                         max_weight=round(float(base['weights'].max()), 3)))
    acute = np.where((Y.index >= '2024-11-01') & (Y.index <= '2025-03-01'))[0]
    aug = augmented_scm(Y, 'RBL', donors, pre, acute)
    for lab, val in [('acute, ridge-augmented', float(aug['augmented'].sum())),
                     ('attack month gap', float(gap.loc['2024-11-01'])),
                     ('Aug25-Mar26 cumulative', float(gap.loc['2025-08-01':'2026-03-01'].sum()))]:
        rows.append(dict(analysis='A1', window=lab, donors=len(donors), cumulative_gap=round(val),
                         Z=np.nan, p_cumulative=np.nan, rmspe_ratio=np.nan, rank=np.nan,
                         units=np.nan, p_rmspe_ratio=np.nan, pre_rmspe=round(base['pre_rmspe']),
                         max_weight=np.nan))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_A1_wirral.csv', index=False)
    pd.DataFrame({'gap': base['gap'], 'observed': base['observed'],
                  'synthetic': base['synthetic']}, index=Y.index).to_csv('out/results_A1_series.csv')
    return out


def eventstudy_tables():
    d = panel()
    frames = []
    for outcome in ['waiting_list', 'new_rtt_periods']:
        tb, _ = event_study(d, outcome)
        tb['outcome'] = outcome
        tb['pct'] = 100 * (np.exp(tb.coef / 100) - 1)
        tb['pct_lo'] = 100 * (np.exp(tb.lo / 100) - 1)
        tb['pct_hi'] = 100 * (np.exp(tb.hi / 100) - 1)
        frames.append(tb)
    tab = pd.concat(frames, ignore_index=True).round(2)
    tab.to_csv('out/results_B3_eventstudy.csv', index=False)
    return tab


def randinf_tables():
    rows = []
    for outcome in ['waiting_list', 'new_rtt_periods']:
        for tol in (0.25, 0.35, 0.50):
            r = randomisation(outcome=outcome, tol=tol)
            rows.append(dict(analysis='B3', outcome=outcome, tolerance=tol,
                             placebo_groups=r['n_placebo'],
                             observed_pct=round(r['observed_pct'], 2),
                             p_two=round(r['p_two'], 4), p_two_abs=round(r['p_two_abs'], 4),
                             p_one=round(r['p_one'], 4),
                             null_median_pct=round(r['null_pct'][0.5], 2),
                             null_p2_5_pct=round(r['null_pct'][0.025], 2)))
    tab = pd.DataFrame(rows)
    tab.to_csv('out/results_B3_randinf.csv', index=False)
    return tab


if __name__ == '__main__':
    print(wirral().to_string(index=False))
    print()
    print(eventstudy_tables().query("outcome == 'waiting_list'")[['bin', 'pct', 'pct_lo', 'pct_hi']].to_string(index=False))
    print()
    print(randinf_tables().to_string(index=False))
