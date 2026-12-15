"""Executable data checks and analysis eligibility counts.

Run after the panels are built. Each check writes one row to out/checks_report.csv;
the script exits with a non-zero status if any check fails.

C1  RTT: the all-specialty row (C_999) equals the sum of treatment-function rows, for
    every provider, month and measure.
C2  RTT: week-band parsing. Incomplete pathways summed over week bands plus pathways
    with an unknown clock start equal the published Total All; pathways up to 18 weeks
    and over 52 weeks never exceed the total.
C3  RTT: national incomplete pathways for March 2024 equal the published England total.
C4  RTT: for the exposed trusts and Wirral, incomplete pathways summed over commissioners
    equal the provider total in every month.
C5  RTT: the all-specialty panel used in the analyses equals the C_999 rows.
C6  DM01: the TOTAL row equals the sum of test rows for every organisation and month, and
    the provider panel equals that sum.
C7  Source manifest: every file has a 64-character SHA-256 digest and a unique URL; if a
    download cache is present, cached files match their digests.
C8  WLMDS: provider waiting lists agree with RTT incomplete pathways (median ratio within
    2% in every month).
"""
import hashlib
import os
import sys

import pandas as pd

from util import load_rtt, load_dm01

NATIONAL_MAR24 = 7_568_737          # England incomplete pathways, March 2024 RTT extract


def run():
    rows = []

    def add(code, desc, ok, detail):
        rows.append(dict(check=code, description=desc, passed=bool(ok), detail=detail))

    t = pd.read_csv('out/rtt_tfc_panel.csv.gz', parse_dates=['date'])
    m = ['inc', 'u18', 'o52', 'incall', 'unk', 'new', 'adm', 'non', 'dta']
    c999 = t[t.tfc == 'C_999'].set_index(['date', 'org'])[m]
    rest = t[t.tfc != 'C_999'].groupby(['date', 'org'])[m].sum()
    d = (c999 - rest.reindex(c999.index).fillna(0)).abs().max().max()
    add('C1', 'C_999 equals sum of treatment functions', d == 0, f'max abs difference {d:.0f}; {len(c999)} provider-months')

    d2 = (t.inc + t.unk - t.incall).abs().max()
    bad = int(((t.u18 > t.inc) | (t.o52 > t.inc)).sum())
    add('C2', 'week bands plus unknown clock start equal Total All; sub-bands within total',
        d2 == 0 and bad == 0, f'max abs difference {d2:.0f}; rows with sub-band above total {bad}')

    nat = c999.loc['2024-03-01', 'inc'].sum()
    add('C3', 'national incomplete pathways, March 2024', nat == NATIONAL_MAR24, f'{nat:,.0f} against {NATIONAL_MAR24:,}')

    com = pd.read_csv('out/rtt_commissioner_treated.csv', parse_dates=['date'])
    cs = com.groupby(['date', 'org']).inc.sum()
    pv = c999.inc.reindex(cs.index)
    d4 = (cs - pv).abs().max()
    add('C4', 'commissioner rows sum to provider totals (exposed trusts and Wirral)', d4 == 0,
        f'max abs difference {d4:.0f}; {len(cs)} provider-months')

    r = load_rtt()
    r = r[r.specialty == 'all'].set_index(['date', 'Provider Org Code'])
    r.index.names = ['date', 'org']
    j = r[['waiting_list']].join(c999[['inc']], how='outer')
    d5 = (j.waiting_list - j.inc).abs().max()
    add('C5', 'analysis panel equals C_999 rows', d5 == 0 and j.isna().sum().sum() == 0,
        f'max abs difference {d5:.0f}; unmatched {int(j.isna().any(axis=1).sum())}')

    b = pd.read_csv('out/dm01_bytest_panel.csv.gz', parse_dates=['date'])
    tests = b[b.test != 'TOTAL'].groupby(['date', 'org']).activity.sum()
    tot = b[b.test == 'TOTAL'].groupby(['date', 'org']).activity.sum()
    d6 = (tests - tot.reindex(tests.index)).abs().max()
    p = load_dm01().set_index(['date', 'Provider Org Code']).diag_activity
    p.index.names = ['date', 'org']
    jj = tests.to_frame('t').join(p.rename('p'), how='outer')
    d6b = (jj.t - jj.p).abs().max()
    add('C6', 'DM01 TOTAL row equals sum of tests; provider panel equals that sum',
        d6 == 0 and d6b == 0 and jj.isna().sum().sum() == 0,
        f'max abs differences {d6:.0f} and {d6b:.0f}; unmatched {int(jj.isna().any(axis=1).sum())}')

    man = pd.read_csv('out/data_manifest.csv')
    okhash = man.sha256.astype(str).str.fullmatch(r'[0-9a-f]{64}').all()
    uniq = man.url.is_unique
    cache = os.environ.get('HARVEST_CACHE', 'cache')
    checked = mismatched = 0
    if os.path.isdir(cache):
        for _, x in man.iterrows():
            f = os.path.join(cache, hashlib.sha256(x.url.encode()).hexdigest()[:20])
            if os.path.exists(f):
                checked += 1
                mismatched += hashlib.sha256(open(f, 'rb').read()).hexdigest() != x.sha256
    add('C7', 'manifest digests well formed and unique; cached files match', okhash and uniq and mismatched == 0,
        f'{len(man)} files; {checked} cached files checked, {mismatched} mismatched')

    w = pd.read_csv('out/wlmds_provider.csv', parse_dates=['week_ending'])
    w['date'] = w.week_ending.dt.to_period('M').dt.to_timestamp()
    w = w.drop_duplicates(['date', 'org'])
    k = w.merge(c999.inc.reset_index(), on=['date', 'org'])
    k = k[k.inc > 5000]
    k['ratio'] = k.total_waiting_list / k.inc
    med = k.groupby('date').ratio.median()
    add('C8', 'WLMDS provider totals agree with RTT incomplete pathways', (med.sub(1).abs() < 0.02).all(),
        f'monthly median ratio {med.min():.3f} to {med.max():.3f} over {med.size} months')

    out = pd.DataFrame(rows)
    out.to_csv('out/checks_report.csv', index=False)
    return out


def eligibility():
    """Provider counts at each eligibility step for the main analyses."""
    from results import CONTAM
    from supplier import eligible, provider_measures, TREATED
    rows = []
    g = provider_measures()
    n = g.date.nunique()
    cnt = g.groupby('trust').date.nunique()
    med = g.groupby('trust').waiting_list.median()
    allp = g.trust.nunique(); comp = cnt[cnt == n].index
    big = [c for c in comp if med[c] > 5000]
    final = eligible()
    rows += [dict(analysis='RTT event study', step='providers in any RTT extract, Apr 2022 to Mar 2026', n=allp),
             dict(analysis='RTT event study', step='with a return in all 48 months', n=len(comp)),
             dict(analysis='RTT event study', step='median incomplete stock above 5,000', n=len(big)),
             dict(analysis='RTT event study', step='after excluding providers with other incidents '
                  '(' + ', '.join(sorted(c for c in big if c in CONTAM and c not in TREATED)) + ')', n=len(final))]
    b = pd.read_csv('out/dm01_bytest_panel.csv.gz', parse_dates=['date'])
    Y = b[b.test != 'TOTAL'].groupby(['date', 'org']).activity.sum().unstack()
    n = Y.shape[0]
    full = [c for c in Y.columns if Y[c].notna().sum() == n]
    nz = [c for c in full if (Y[c] == 0).sum() == 0]
    big = [c for c in nz if Y[c].median() > 2500]
    don = [c for c in big if c not in CONTAM and c != 'RBL']
    rows += [dict(analysis='Wirral DM01 synthetic control', step='organisations in any DM01 extract, Apr 2021 to Mar 2026', n=Y.shape[1]),
             dict(analysis='Wirral DM01 synthetic control', step='with a return in all 60 months', n=len(full)),
             dict(analysis='Wirral DM01 synthetic control', step='no month with zero activity', n=len(nz)),
             dict(analysis='Wirral DM01 synthetic control', step='median activity above 2,500 tests', n=len(big)),
             dict(analysis='Wirral DM01 synthetic control', step='donors after excluding Wirral and incident trusts', n=len(don))]
    from extensions import fds_matrix
    cw = pd.read_csv('out/cwt_panel.csv', parse_dates=['date'])
    a = cw[(cw.Standard_or_Item == 'FDS') & (cw.Cancer_Type == 'ALL CANCERS')]
    Yf = a.pivot_table(index='date', columns='Org_Code', values='Total')
    _, donors = fds_matrix()
    rows += [dict(analysis='Cancer FDS synthetic controls', step='organisations reporting FDS pathways, Apr 2022 to May 2026', n=Yf.shape[1]),
             dict(analysis='Cancer FDS synthetic controls', step='donors: complete series, no zero month, median above 300, no incident', n=len(donors))]
    out = pd.DataFrame(rows)
    out.to_csv('out/results_eligibility.csv', index=False)
    return out


if __name__ == '__main__':
    rep = run()
    print(rep.to_string(index=False))
    print(eligibility().to_string(index=False))
    if not rep.passed.all():
        sys.exit(1)
