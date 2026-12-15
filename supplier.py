"""Supplier incident (Synnovis, June 2024): analyses of the RTT waiting list,
cancer diagnostic timeliness and the timing of indicator changes.

The functions here supersede the earlier event-study helpers for this incident.
Every function writes one table to out/ and returns it.

Conventions
-----------
Event study: two-way fixed effects (provider and calendar month) on log outcomes,
treated-by-bin indicators for quarterly bins of months relative to June 2024
(bin b covers months b to b+2 after June 2024; bins are capped at -18 and +18),
reference bin -3 (March to May 2024) unless stated. The 12-month bin covers June
to August 2025. Estimation by double demeaning of a balanced panel.

Randomisation inference: placebo groups are triplets of distinct comparison
providers, one matched to each exposed trust on mean incomplete stock over
February to May 2024 (within 35%; 15 nearest on the log scale where fewer than
five qualify). Each unordered triplet is counted once. In the donor-only version
the three exposed trusts are removed from the panel before placebo groups are
fitted, so that placebo controls never include a genuinely exposed provider.
p values are equal-tailed: twice the smaller tail proportion, (1 + count)/(1 + n).
"""
import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm

from eventstudy import TREATED, BREAK_TRUSTS, BREAK_DATE, CONTAM
from extensions import icb_map, london_codes, is_nhs_trust, fds_matrix
from scm import scm_unit

EV = pd.Timestamp('2024-06-01')
EPIC = pd.Timestamp('2023-10-01')
BASE = ('2024-02-01', '2024-05-01')
SEL_ICB = 'QKK'          # NHS South East London ICB (ODS code)
NAMED = lambda tfc: str(tfc).startswith('C_') and tfc != 'C_999'


# ---------------------------------------------------------------- data

def tfc_panel():
    return pd.read_csv('out/rtt_tfc_panel.csv.gz', parse_dates=['date'])


def provider_measures(tfc_filter=None):
    """Provider-month measures: all treatment functions (C_999 rows) or the sum over
    treatment functions passing tfc_filter."""
    t = tfc_panel()
    if tfc_filter is None:
        t = t[t.tfc == 'C_999']
    else:
        t = t[t.tfc.map(tfc_filter)]
    g = t.groupby(['date', 'org'], as_index=False)[['inc', 'u18', 'new', 'adm', 'non']].sum()
    g = g.rename(columns={'org': 'trust', 'inc': 'waiting_list', 'u18': 'within_18wk',
                          'new': 'new_rtt_periods', 'adm': 'stops_admitted', 'non': 'stops_nonadmitted'})
    g = g.sort_values(['trust', 'date'])
    g['opening'] = g.groupby('trust').waiting_list.shift(1)
    g['removals'] = (g.opening + g.new_rtt_periods - g.stops_admitted - g.stops_nonadmitted
                     - g.waiting_list)                     # NHS England derived unreported removals
    g['removals_pct'] = 100 * g.removals / g.opening
    return g


def eligible(min_wl=5000):
    """Providers in the event-study panel: complete all-specialty series, median stock
    above min_wl, not affected by another incident (exposed trusts always kept)."""
    g = provider_measures()
    n = g.date.nunique()
    cnt = g.groupby('trust').date.nunique()
    med = g.groupby('trust').waiting_list.median()
    return sorted(c for c in cnt[cnt == n].index
                  if med[c] > min_wl and (c in TREATED or c not in CONTAM))


def es_frame(g, trusts, event=EV, start=None, end=None):
    d = g[g.trust.isin(trusts)].copy()
    if start is not None:
        d = d[d.date >= pd.Timestamp(start)]
    if end is not None:
        d = d[d.date <= pd.Timestamp(end)]
    d['rel'] = (d.date.dt.year - event.year) * 12 + (d.date.dt.month - event.month)
    d['bin'] = (np.floor(d.rel / 3) * 3).astype(int).clip(-18, 18)
    d['step'] = (d.trust.isin(BREAK_TRUSTS) & (d.date >= BREAK_DATE)).astype(float)
    return d


# ---------------------------------------------------------------- estimation

def _demean(X):
    return X - X.mean(axis=1, keepdims=True) - X.mean(axis=0, keepdims=True) + X.mean()


class Panel:
    """Balanced provider x month matrices for one outcome."""

    def __init__(self, d, outcome, log=True, ref=-3, step=True, trend_window=None):
        d = d.copy()
        if log:
            d = d[d[outcome] > 0]
            d['y'] = np.log(d[outcome])
        else:
            d = d[d[outcome].notna()]
            d['y'] = d[outcome].astype(float)
        n = d.date.nunique()
        cnt = d.groupby('trust').date.nunique()
        d = d[d.trust.isin(cnt[cnt == n].index)]
        self.trusts = sorted(d.trust.unique())
        self.dates = sorted(d.date.unique())
        self.ti = {t: i for i, t in enumerate(self.trusts)}
        di = {v: i for i, v in enumerate(self.dates)}
        I, T = len(self.trusts), len(self.dates)
        ii, jj = d.trust.map(self.ti).to_numpy(), d.date.map(di).to_numpy()
        self.Y = np.full((I, T), np.nan); self.Y[ii, jj] = d.y.to_numpy()
        self.B = np.zeros((I, T), dtype=int); self.B[ii, jj] = d.bin.to_numpy()
        self.S = np.zeros((I, T)); self.S[ii, jj] = d.step.to_numpy()
        self.bins_all = sorted(np.unique(self.B))
        self.ref, self.use_step = ref, step and self.S.any()
        self.trend_window = trend_window          # None: saturated pre-bins
        self.t = np.tile(np.arange(T, dtype=float), (I, 1))
        self.yd = _demean(self.Y).ravel()

    def fit(self, group):
        """Coefficients (log points) for every estimated bin, as a dict bin -> beta."""
        key = tuple(sorted(group))
        if not hasattr(self, '_cache'):
            self._cache = {}
        if key not in self._cache:
            self._cache[key] = self._fit(group)
        return self._cache[key]

    def _fit(self, group):
        idx = [self.ti[t] for t in group if t in self.ti]
        if not idx:
            return {}
        G = np.zeros(self.Y.shape); G[idx, :] = 1
        cols, names = [], []
        if self.use_step:
            cols.append(_demean(self.S)); names.append('step')
        if self.trend_window is None:
            bins = [b for b in self.bins_all if b != self.ref]
        else:                                     # treated-specific linear trend, post bins only
            cols.append(_demean(G * self.t)); names.append('trend')
            bins = [b for b in self.bins_all if b >= 0]
        for b in bins:
            cols.append(_demean(((self.B == b) & (G == 1)).astype(float))); names.append(b)
        X = np.column_stack([c.ravel() for c in cols])
        beta, *_ = np.linalg.lstsq(X, self.yd, rcond=None)
        return {n: float(v) for n, v in zip(names, beta) if not isinstance(n, str)}


def stat(coefs, kind):
    post = [coefs[b] for b in sorted(coefs) if b >= 0]
    if kind == 'avg':
        return float(np.mean(post))
    if kind == 'min':
        return float(np.min(post))
    return coefs.get(kind, np.nan)


def pvals(obs, null):
    null = np.asarray(null, dtype=float); null = null[np.isfinite(null)]
    lo = (1 + np.sum(null <= obs)) / (1 + len(null))
    hi = (1 + np.sum(null >= obs)) / (1 + len(null))
    return min(1.0, 2 * min(lo, hi)), float(lo), len(null)


def triplets(g, trusts, tol=0.35, window=BASE, exclude=()):
    w = g[(g.date >= window[0]) & (g.date <= window[1]) & g.trust.isin(trusts)]
    b = w.groupby('trust').waiting_list.mean()
    donors = [t for t in b.index if t not in TREATED and t not in exclude]
    pools = {}
    for t in TREATED:
        pool = [c for c in donors if abs(b[c] - b[t]) / b[t] <= tol]
        if len(pool) < 5:
            pool = sorted(donors, key=lambda c: abs(np.log(b[c] / b[t])))[:15]
        pools[t] = pool
    seen, groups, assignments = set(), [], 0
    for combo in itertools.product(*[pools[t] for t in TREATED]):
        if len(set(combo)) < 3:
            continue
        assignments += 1
        key = tuple(sorted(combo))
        if key not in seen:
            seen.add(key); groups.append(list(key))
    return groups, assignments


def pct(x):
    return 100 * (np.exp(x) - 1)


def ri_row(P, groups, kind=12, Pnull=None, log=True, **meta):
    obs = stat(P.fit(TREATED), kind)
    PN = Pnull if Pnull is not None else P
    null = np.array([stat(PN.fit(g), kind) for g in groups])
    p, plo, n = pvals(obs, null)
    conv = pct if log else (lambda x: x)
    return dict(**meta, statistic=str(kind), estimate=round(float(conv(obs)), 2),
                p_two=round(p, 4), p_lower=round(plo, 4), n_groups=n,
                null_median=round(float(conv(np.nanmedian(null))), 2),
                null_p2_5=round(float(conv(np.nanquantile(null, .025))), 2),
                null_p97_5=round(float(conv(np.nanquantile(null, .975))), 2),
                rank_from_lowest=int(1 + np.sum(null < obs)))


# ---------------------------------------------------------------- S1 main RTT inference

def rtt_inference():
    """Main estimates with shared-panel and donor-only placebo distributions, horizon-free
    statistics, reference-quarter sensitivity and a stable-specialty outcome."""
    g = provider_measures()
    trusts = eligible()
    d = es_frame(g, trusts)
    groups, assign = triplets(g, trusts)
    dn = d[~d.trust.isin(TREATED)]
    rows = []
    for outcome in ['waiting_list', 'new_rtt_periods', 'stops_admitted', 'stops_nonadmitted']:
        P = Panel(d, outcome); PD = Panel(dn, outcome)
        for kind in ([12, 'avg', 'min'] if outcome == 'waiting_list' else [12, 'avg']):
            rows.append(ri_row(P, groups, kind, outcome=outcome, reference='shared panel',
                               providers=len(P.trusts), assignments=assign))
            rows.append(ri_row(P, groups, kind, Pnull=PD, outcome=outcome, reference='donor-only',
                               providers=len(P.trusts), assignments=assign))
    # reference quarter December 2023 to February 2024
    P6 = Panel(d, 'waiting_list', ref=-6); PD6 = Panel(dn, 'waiting_list', ref=-6)
    rows.append(ri_row(P6, groups, 12, Pnull=PD6, outcome='waiting_list',
                       reference='donor-only, reference bin Dec 2023 to Feb 2024',
                       providers=len(P6.trusts), assignments=assign))
    # named treatment functions only (excluding the X02-X06 'other' groupings)
    gn = provider_measures(NAMED)
    dnm = es_frame(gn, trusts)
    PN = Panel(dnm, 'waiting_list'); PND = Panel(dnm[~dnm.trust.isin(TREATED)], 'waiting_list')
    rows.append(ri_row(PN, groups, 12, Pnull=PND, outcome='waiting_list, named treatment functions',
                       reference='donor-only', providers=len(PN.trusts), assignments=assign))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_R1_rtt_inference.csv', index=False)
    PD = Panel(dn, 'waiting_list')
    pd.DataFrame({'group': [' '.join(gp) for gp in groups],
                  'pct': [round(pct(stat(PD.fit(list(gp)), 12)), 3) for gp in groups]}).to_csv(
        'out/results_R1_null_donor_only.csv', index=False)
    coefs = []
    for outcome in ['waiting_list', 'new_rtt_periods', 'stops_admitted', 'stops_nonadmitted']:
        c = Panel(d, outcome).fit(TREATED)
        coefs += [dict(outcome=outcome, bin=b, pct=round(pct(v), 2)) for b, v in sorted(c.items())]
    pd.DataFrame(coefs).to_csv('out/results_R1_bins.csv', index=False)
    return out


# ---------------------------------------------------------------- S2 trajectories

def trajectories():
    """Treated-specific linear trend in log stock relative to comparators, estimated on
    pre-incident months and extrapolated; the 12-month bin is the deviation from that
    trend. Two estimation windows: post-Epic (November 2023 to May 2024) and the full
    pre-period (April 2022 to May 2024, with the trust-specific October 2023 step)."""
    g = provider_measures()
    trusts = eligible()
    groups, assign = triplets(g, trusts)
    rows = []
    for label, start, step in [('post-Epic trend, Nov 2023 to May 2024', '2023-11-01', False),
                               ('full pre-period trend with October 2023 step', None, True)]:
        d = es_frame(g, trusts, start=start)
        P = Panel(d, 'waiting_list', step=step, trend_window=True)
        PD = Panel(d[~d.trust.isin(TREATED)], 'waiting_list', step=step, trend_window=True)
        rows.append(ri_row(P, groups, 12, Pnull=PD, outcome='waiting_list', reference='donor-only',
                           specification=label, providers=len(P.trusts), assignments=assign))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_R2_trajectory.csv', index=False)
    return out


def segmented():
    """Per-trust and paired series of log(trust stock / comparator stock): level and
    slope changes at October 2023 (pre-incident months only) and, over the full series,
    at October 2023 and June 2024. OLS with Newey-West standard errors (three lags)."""
    g = provider_measures()
    trusts = eligible()
    ctrl = g[g.trust.isin([t for t in trusts if t not in TREATED])].groupby('date').waiting_list.sum()
    units = {'RJ1': ['RJ1'], 'RJZ': ['RJZ'], 'RJ2': ['RJ2'], 'RJ1+RJZ': ['RJ1', 'RJZ'],
             'all three': TREATED}
    rows = []
    for name, mem in units.items():
        s = g[g.trust.isin(mem)].groupby('date').waiting_list.sum()
        y = np.log(s / ctrl).dropna()
        t = np.arange(len(y), dtype=float)
        for model, end in [('Epic break, Apr 2022 to May 2024', EV - pd.DateOffset(months=1)),
                           ('two breaks, Apr 2022 to Mar 2026', y.index.max())]:
            yy = y[y.index <= end]; tt = t[:len(yy)]
            X = {'const': np.ones(len(yy)), 'trend': tt,
                 'level_oct23': (yy.index >= EPIC).astype(float),
                 'slope_oct23': np.where(yy.index >= EPIC, tt - tt[yy.index >= EPIC][0], 0)}
            if 'two' in model:
                X['level_jun24'] = (yy.index >= EV).astype(float)
                X['slope_jun24'] = np.where(yy.index >= EV, tt - tt[yy.index >= EV][0], 0)
            X = pd.DataFrame(X, index=yy.index)
            m = sm.OLS(yy.values, X).fit(cov_type='HAC', cov_kwds={'maxlags': 3})
            for k in X.columns[1:]:
                v, se = m.params[k], m.bse[k]
                rows.append(dict(unit=name, model=model, term=k, months=len(yy),
                                 pct=round(pct(v), 2), lo=round(pct(v - 1.96 * se), 2),
                                 hi=round(pct(v + 1.96 * se), 2)))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_R2_segmented.csv', index=False)
    return out


# ---------------------------------------------------------------- S3 falsification

def falsification(horizon=9):
    """Placebo exposure dates before the incident. Matching on mean stock in the four
    months before each placebo date, data restricted to months before June 2024, the
    horizon-month bin as statistic, donor-only reference distributions. Run with and
    without the trust-specific October 2023 step."""
    g = provider_measures()
    trusts = eligible()
    rows = []
    for fake in ['2022-10-01', '2023-01-01', '2023-04-01', '2023-06-01']:
        F = pd.Timestamp(fake)
        win = ((F - pd.DateOffset(months=4)).strftime('%Y-%m-%d'),
               (F - pd.DateOffset(months=1)).strftime('%Y-%m-%d'))
        gg = g[g.date < EV]
        groups, assign = triplets(gg, trusts, window=win)
        d = es_frame(gg, trusts, event=F)
        for step in (False, True):
            P = Panel(d, 'waiting_list', step=step)
            PD = Panel(d[~d.trust.isin(TREATED)], 'waiting_list', step=step)
            if horizon not in P.bins_all:
                continue
            rows.append(ri_row(P, groups, horizon, Pnull=PD, outcome='waiting_list',
                               reference='donor-only', placebo_date=fake, matching_window=f'{win[0]} to {win[1]}',
                               step=step, providers=len(P.trusts), assignments=assign))
    d = es_frame(g, trusts)
    groups, assign = triplets(g, trusts)
    P = Panel(d, 'waiting_list'); PD = Panel(d[~d.trust.isin(TREATED)], 'waiting_list')
    rows.append(ri_row(P, groups, horizon, Pnull=PD, outcome='waiting_list', reference='donor-only',
                       placebo_date='2024-06-01 (true date)', matching_window='2024-02-01 to 2024-05-01',
                       step=True, providers=len(P.trusts), assignments=assign))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_R3_falsification.csv', index=False)
    return out


# ---------------------------------------------------------------- S4 network comparators

def network_groups():
    """Triplets of eligible NHS trusts within the same integrated care board (outside
    South East London), fitted with the exposed trusts removed. Benchmarks the exposed
    group against providers that share commissioning and local service networks."""
    g = provider_measures()
    trusts = eligible()
    icb = icb_map()
    d = es_frame(g, trusts)
    P = Panel(d, 'waiting_list')
    PD = Panel(d[~d.trust.isin(TREATED)], 'waiting_list')
    by = {}
    for t in trusts:
        if t in TREATED or not is_nhs_trust(t):
            continue
        k = icb.get(t)
        if isinstance(k, str) and k != SEL_ICB:
            by.setdefault(k, []).append(t)
    groups = [list(c) for k, v in sorted(by.items()) if len(v) >= 3 for c in itertools.combinations(sorted(v), 3)]
    obs = stat(P.fit(TREATED), 12)
    null = np.array([stat(PD.fit(gp), 12) for gp in groups])
    p, plo, n = pvals(obs, null)
    out = pd.DataFrame([dict(statistic='12', estimate=round(pct(obs), 2), n_groups=n,
                             icbs=sum(1 for v in by.values() if len(v) >= 3),
                             rank_from_lowest=int(1 + np.sum(null < obs)),
                             p_two=round(p, 4), p_lower=round(plo, 4),
                             null_min=round(pct(null.min()), 2), null_median=round(pct(np.median(null)), 2),
                             null_max=round(pct(null.max()), 2),
                             smallest_attainable_p=round(2 / (n + 1), 4))])
    out.to_csv('out/results_R4_network.csv', index=False)
    pd.DataFrame({'group': [' '.join(gp) for gp in groups], 'pct': pct(null)}).to_csv(
        'out/results_R4_network_groups.csv', index=False)
    return out


# ---------------------------------------------------------------- S5 volume-weighted

def volume_weighted():
    """The three trusts summed into one unit (each placebo triplet likewise), so the
    estimate is the change in their combined waiting list. No step term: the summed
    series has no single discontinuity date relevant to bins after March 2024."""
    g = provider_measures()
    trusts = eligible()
    groups, assign = triplets(g, trusts)
    d = es_frame(g, trusts)
    controls = [t for t in trusts if t not in TREATED]

    def agg(members, pool):
        x = d[d.trust.isin(pool)].copy()
        s = d[d.trust.isin(members)].groupby(['date', 'rel', 'bin'], as_index=False).waiting_list.sum()
        s['trust'] = 'AGG'; s['step'] = 0.0
        return pd.concat([x[~x.trust.isin(members)], s], ignore_index=True)

    P = Panel(agg(TREATED, trusts), 'waiting_list', step=False)
    obs = stat(P.fit(['AGG']), 12)
    null = []
    for gp in groups:
        Pg = Panel(agg(gp, controls), 'waiting_list', step=False)
        null.append(stat(Pg.fit(['AGG']), 12))
    p, plo, n = pvals(obs, np.array(null))
    raw = d[d.trust.isin(TREATED)].groupby('date').waiting_list.sum()
    base = raw.loc[BASE[0]:BASE[1]].mean(); b12 = raw.loc['2025-06-01':'2025-08-01'].mean()
    out = pd.DataFrame([dict(estimate=round(pct(obs), 2), p_two=round(p, 4), n_groups=n,
                             combined_stock_FebMay24=round(base), combined_stock_JunAug25=round(b12),
                             raw_change=round(b12 - base), raw_change_pct=round(100 * (b12 / base - 1), 2))])
    out.to_csv('out/results_R5_volume_weighted.csv', index=False)
    return out


# ---------------------------------------------------------------- S6 stock and flow

def stockflow():
    """Derived unreported removals (NHS England convention: opening stock + clock starts
    - clock stops - closing stock; positive values remove pathways) normalised by opening
    stock, with the event study on that rate (percentage points), and an accounting
    decomposition of the cumulative change in stock from end-May 2024 to end-August 2025
    for each exposed trust and for comparators, as a share of end-May 2024 stock."""
    rows = []
    for label, filt in [('all treatment functions', None), ('named treatment functions', NAMED)]:
        g = provider_measures(filt)
        trusts = eligible()
        groups, assign = triplets(provider_measures(), trusts)
        d = es_frame(g, trusts, start='2022-05-01')
        P = Panel(d, 'removals_pct', log=False); PD = Panel(d[~d.trust.isin(TREATED)], 'removals_pct', log=False)
        for kind in [12, 'avg']:
            rows.append(ri_row(P, groups, kind, Pnull=PD, log=False, outcome='removals_pct',
                               scope=label, reference='donor-only', providers=len(P.trusts)))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_R6_removals_es.csv', index=False)

    g = provider_measures()
    trusts = eligible()
    ctrl = [t for t in trusts if t not in TREATED]
    units = {'RJ1': ['RJ1'], 'RJZ': ['RJZ'], 'RJ2': ['RJ2'], 'exposed (sum)': TREATED,
             'comparators (sum)': ctrl}
    dec = []
    for period, s0, s1 in [('Jun 2024 to Aug 2025', '2024-05-01', '2025-08-01'),
                           ('Mar 2023 to May 2024 (pre-incident)', '2023-02-01', '2024-05-01')]:
        for name, mem in units.items():
            x = g[g.trust.isin(mem)].groupby('date')[['waiting_list', 'new_rtt_periods', 'stops_admitted',
                                                       'stops_nonadmitted', 'removals']].sum()
            open_ = x.loc[s0, 'waiting_list']
            w = x.loc[pd.Timestamp(s0) + pd.DateOffset(months=1):s1]
            dec.append(dict(period=period, unit=name, opening_stock=round(open_),
                            closing_stock=round(x.loc[s1, 'waiting_list']),
                            change_pct=round(100 * (x.loc[s1, 'waiting_list'] - open_) / open_, 2),
                            starts_pct=round(100 * w.new_rtt_periods.sum() / open_, 2),
                            admitted_stops_pct=round(-100 * w.stops_admitted.sum() / open_, 2),
                            nonadmitted_stops_pct=round(-100 * w.stops_nonadmitted.sum() / open_, 2),
                            removals_pct=round(-100 * w.removals.sum() / open_, 2), months=len(w)))
    dec = pd.DataFrame(dec)
    dec.to_csv('out/results_R6_decomposition.csv', index=False)
    m = g[g.trust.isin(trusts)].copy()
    m['group'] = np.where(m.trust.isin(TREATED), m.trust, 'comparator')
    q = m[m.group == 'comparator'].groupby('date').removals_pct.quantile([.1, .5, .9]).unstack()
    q.columns = ['comp_p10', 'comp_median', 'comp_p90']
    tr = m[m.trust.isin(TREATED)].pivot(index='date', columns='trust', values='removals_pct')
    tr.join(q).to_csv('out/results_R6_removals_monthly.csv')
    return out, dec


# ---------------------------------------------------------------- S7 cancer timeliness

def fds_timeliness(sample=300, seed=20240603, max_pre_ratio=5.0):
    """Pooled synthetic control for cancer FDS diagnostic pathway completions in total,
    within 28 days and after 28 days, the percentage within 28 days, and urgent
    suspected cancer referrals. Pre-period April 2022 to May 2024; windows June to
    November 2024 and June 2024 to March 2026 (before the April 2026 standard change).

    Reference distribution: unique unordered placebo triplets (one donor within 35% of
    each exposed trust's pre-period mean). 'refit' rows use a fixed-seed sample of
    unique triplets in which each member's synthetic control is refitted with the other
    two members removed from its donor pool."""
    cw = pd.read_csv('out/cwt_panel.csv', parse_dates=['date'])
    cw = cw[cw.date <= '2026-03-01']
    a = cw[(cw.Cancer_Type == 'ALL CANCERS')]
    fds = a[a.Standard_or_Item == 'FDS'].pivot_table(index='date', columns='Org_Code', values=['Total', 'Within'])
    usc = a[a.Standard_or_Item == 'Urgent Suspected Cancer referral'].pivot_table(index='date', columns='Org_Code', values='Total')
    mats = {'FDS completions': fds['Total'], 'within 28 days': fds['Within'],
            'after 28 days': fds['Total'] - fds['Within'],
            'percentage within 28 days': 100 * fds['Within'] / fds['Total'],
            'urgent suspected cancer referrals': usc}
    _, donors_all = fds_matrix()
    rng = np.random.default_rng(seed)
    rows = []
    for name, Y in mats.items():
        Y = Y.sort_index()
        n = Y.shape[0]
        ok = [c for c in Y.columns if Y[c].notna().sum() == n and (Y[c] > 0).all()]
        donors = [c for c in donors_all if c in ok]
        if not all(t in ok for t in TREATED):
            continue
        pre = np.where(Y.index < EV)[0]
        wins = {'Jun to Nov 2024': np.where((Y.index >= EV) & (Y.index <= '2024-11-01'))[0],
                'Jun 2024 to Mar 2026': np.where(Y.index >= EV)[0]}
        rate = name.startswith('percentage')
        fits = {}
        for u in list(TREATED) + donors:
            pool = [c for c in donors if c != u]
            r = scm_unit(Y[pool + [u]], u, pool, pre, wins['Jun 2024 to Mar 2026'])
            r['pre_mean'] = float(Y[u].iloc[pre].mean()); fits[u] = r
        premean = {u: fits[u]['pre_mean'] for u in fits}
        pools = {t: [c for c in donors if abs(premean[c] - premean[t]) / premean[t] <= 0.35] for t in TREATED}
        uniq = sorted({tuple(sorted(c)) for c in itertools.product(*[pools[t] for t in TREATED]) if len(set(c)) == 3})
        for wl, idx in wins.items():
            def pooled(fs):
                if rate:      # mean gap in percentage points
                    return float(np.mean([np.mean(f['gap'][idx]) for f in fs]))
                return 100 * sum(np.sum(f['gap'][idx]) for f in fs) / sum(np.sum(f['synthetic'][idx]) for f in fs)
            obs = pooled([fits[t] for t in TREATED])
            null = np.array([pooled([fits[u] for u in trio]) for trio in uniq])
            p, plo, nn = pvals(obs, null)
            rows.append(dict(outcome=name, window=wl, estimate=round(obs, 2),
                             scale='percentage points' if rate else '% of synthetic',
                             reference='unique triplets', n_groups=nn, p_two=round(p, 4),
                             null_p2_5=round(float(np.quantile(null, .025)), 2),
                             null_p97_5=round(float(np.quantile(null, .975)), 2),
                             pre_rmspe_pct=' / '.join(f"{100 * fits[t]['pre_rmspe'] / fits[t]['pre_mean']:.1f}"
                                                      for t in TREATED)))
        # refitted sample with mutual exclusion (computed once per outcome, both windows)
        pick = [uniq[i] for i in rng.choice(len(uniq), size=min(sample, len(uniq)), replace=False)]
        refit = []
        for trio in pick:
            fs = []
            for u in trio:
                pool = [c for c in donors if c not in trio]
                fs.append(scm_unit(Y[pool + [u]], u, pool, pre, wins['Jun 2024 to Mar 2026']))
            refit.append(fs)
        for wl, idx in wins.items():
            def pooled(fs):
                if rate:
                    return float(np.mean([np.mean(f['gap'][idx]) for f in fs]))
                return 100 * sum(np.sum(f['gap'][idx]) for f in fs) / sum(np.sum(f['synthetic'][idx]) for f in fs)
            obs = pooled([fits[t] for t in TREATED])
            null = np.array([pooled(fs) for fs in refit])
            p, plo, nn = pvals(obs, null)
            rows.append(dict(outcome=name, window=wl, estimate=round(obs, 2),
                             scale='percentage points' if rate else '% of synthetic',
                             reference=f'refitted sample, members excluded from each other (seed {seed})',
                             n_groups=nn, p_two=round(p, 4),
                             null_p2_5=round(float(np.quantile(null, .025)), 2),
                             null_p97_5=round(float(np.quantile(null, .975)), 2)))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_R7_fds_timeliness.csv', index=False)
    return out


# ---------------------------------------------------------------- S8 indicator timing

def indicator_timing():
    """For each routine indicator, the monthly change at the exposed trusts relative to
    February to May 2024, against the central 95% of the same change among comparators.
    Reports the direction and the first month outside that range, June 2024 onwards."""
    g = provider_measures()
    trusts = eligible()
    series = {}
    for col, lab in [('waiting_list', 'RTT incomplete pathways'), ('new_rtt_periods', 'RTT clock starts'),
                     ('stops_admitted', 'RTT admitted clock stops'), ('stops_nonadmitted', 'RTT non-admitted clock stops')]:
        series[lab] = g[g.trust.isin(trusts)].pivot(index='date', columns='trust', values=col)
    cw = pd.read_csv('out/cwt_panel.csv', parse_dates=['date'])
    a = cw[cw.Cancer_Type == 'ALL CANCERS']
    f = a[a.Standard_or_Item == 'FDS'].pivot_table(index='date', columns='Org_Code', values=['Total', 'Within'])
    series['Cancer FDS completions'] = f['Total']
    series['Cancer FDS completions within 28 days'] = f['Within']
    series['Urgent suspected cancer referrals'] = a[a.Standard_or_Item == 'Urgent Suspected Cancer referral'].pivot_table(
        index='date', columns='Org_Code', values='Total')
    dm = pd.read_csv('out/dm01_bytest_panel.csv.gz', parse_dates=['date'])
    series['DM01 diagnostic activity'] = dm[dm.test == 'TOTAL'].pivot(index='date', columns='org', values='activity')
    rows, monthly = [], []
    for lab, Y in series.items():
        # a zero month is a missing return (RJ1 reported no DM01 activity in February
        # and March 2024); the baseline is the mean of the reported base months
        Y = Y.sort_index().loc['2023-01-01':'2026-03-01'].replace(0, np.nan)
        base = Y.loc[BASE[0]:BASE[1]]
        cols = [c for c in Y.columns if is_nhs_trust(c) and base[c].notna().sum() >= 2
                and (c in TREATED or (Y[c].notna().all() and c not in CONTAM))]
        if not all(t in cols for t in TREATED):
            continue
        R = np.log(Y[cols] / base[cols].mean())
        comp = R[[c for c in cols if c not in TREATED]]
        lo, hi = comp.quantile(.025, axis=1), comp.quantile(.975, axis=1)
        for unit, mem in [('RJ1+RJZ', ['RJ1', 'RJZ']), ('RJ2', ['RJ2'])]:
            tot = Y[mem].sum(axis=1, min_count=len(mem))
            s = np.log(tot / tot.loc[BASE[0]:BASE[1]].mean()).dropna()
            post = s.loc['2024-06-01':]
            out = post[(post < lo.loc[post.index]) | (post > hi.loc[post.index])]
            first = out.index.min()
            rows.append(dict(indicator=lab, unit=unit, comparators=len(comp.columns),
                             first_month_outside=first.strftime('%Y-%m') if pd.notna(first) else 'none',
                             direction=('below' if out.iloc[0] < lo.loc[first] else 'above') if pd.notna(first) else '',
                             months_outside_JunDec24=int(((post.loc[:'2024-12-01'] < lo.loc['2024-06-01':'2024-12-01']) |
                                                          (post.loc[:'2024-12-01'] > hi.loc['2024-06-01':'2024-12-01'])).sum()),
                             months_outside_total=len(out),
                             change_JunAug24_pct=round(pct(s.loc['2024-06-01':'2024-08-01'].mean()), 1),
                             comparator_median_JunAug24_pct=round(pct(comp.loc['2024-06-01':'2024-08-01'].mean().median()), 1),
                             change_JunAug25_pct=round(pct(s.loc['2025-06-01':'2025-08-01'].mean()), 1),
                             comparator_median_JunAug25_pct=round(pct(comp.loc['2025-06-01':'2025-08-01'].mean().median()), 1)))
            for dt in s.index:
                monthly.append(dict(indicator=lab, unit=unit, date=dt.date(), change_pct=round(pct(s[dt]), 2),
                                    comp_p2_5=round(pct(lo[dt]), 2), comp_p97_5=round(pct(hi[dt]), 2)))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_R8_indicator_timing.csv', index=False)
    pd.DataFrame(monthly).to_csv('out/results_R8_indicator_monthly.csv', index=False)
    return out


# ---------------------------------------------------------------- S9 discontinuity

def discontinuity():
    """September to October 2023 month-on-month changes and six-month means for the
    exposed trusts and comparators; share of each trust's October change in named
    treatment functions and in the X02-X06 groupings; original versus revised releases."""
    g = provider_measures()
    trusts = eligible()
    t = tfc_panel()
    rows = []
    for unit, mem in [('RJ1', ['RJ1']), ('RJZ', ['RJZ']), ('RJ2', ['RJ2']),
                      ('comparators (sum)', [c for c in trusts if c not in TREATED])]:
        x = g[g.trust.isin(mem)].groupby('date')[['waiting_list', 'new_rtt_periods', 'stops_admitted', 'stops_nonadmitted']].sum()
        for col in x.columns:
            sep, oct_ = x.loc['2023-09-01', col], x.loc['2023-10-01', col]
            m1, m2 = x.loc['2023-04-01':'2023-09-01', col].mean(), x.loc['2023-10-01':'2024-03-01', col].mean()
            rows.append(dict(unit=unit, measure=col, sep23=round(sep), oct23=round(oct_),
                             month_on_month_pct=round(100 * (oct_ / sep - 1), 1),
                             mean_AprSep23=round(m1), mean_Oct23Mar24=round(m2),
                             six_month_means_pct=round(100 * (m2 / m1 - 1), 1)))
    tab = pd.DataFrame(rows)
    tab.to_csv('out/results_R9_discontinuity.csv', index=False)
    sh = []
    for org in ['RJ1', 'RJZ', 'RJ2']:
        x = t[(t.org == org) & t.date.isin([pd.Timestamp('2023-09-01'), pd.Timestamp('2023-10-01')])]
        x = x[x.tfc != 'C_999'].pivot_table(index='tfc', columns='date', values='inc', aggfunc='sum').fillna(0)
        dlt = x.iloc[:, 1] - x.iloc[:, 0]
        named = dlt[[c for c in dlt.index if NAMED(c)]].sum(); other = dlt[[c for c in dlt.index if c.startswith('X')]].sum()
        up = (dlt > 0).sum()
        sh.append(dict(org=org, change=round(dlt.sum()), named_change=round(named), other_change=round(other),
                       functions_increasing=int(up), functions_reported=int((x.sum(axis=1) > 0).sum()),
                       largest_single_function_share=round(float(dlt.max() / dlt.sum()), 3) if dlt.sum() > 0 else np.nan))
    o = pd.read_csv('out/rtt_tfc_original_release_oct23_mar24.csv.gz', parse_dates=['date'])
    rev = t[(t.tfc == 'C_999') & (t.date >= '2023-10-01') & (t.date <= '2024-03-01')].set_index(['date', 'org'])
    org_ = o[o.tfc == 'C_999'].set_index(['date', 'org'])
    j = rev[['inc', 'new', 'adm', 'non']].join(org_[['inc', 'new', 'adm', 'non']], rsuffix='_orig', how='outer').fillna(0)
    diff = (j[['inc', 'new', 'adm', 'non']].values != j[['inc_orig', 'new_orig', 'adm_orig', 'non_orig']].values).any(axis=1)
    revised = j[diff]
    sh = pd.DataFrame(sh)
    sh['provider_months_revised_oct23_mar24_all_providers'] = len(revised)
    sh['providers_revised'] = revised.index.get_level_values(1).nunique()
    sh['exposed_trust_rows_revised'] = int(revised.index.get_level_values(1).isin(TREATED).sum())
    sh.to_csv('out/results_R9_discontinuity_tfc.csv', index=False)
    c = pd.read_csv('out/rtt_commissioner_treated.csv', parse_dates=['date'])
    cs = []
    for org in ['RJ1', 'RJZ']:
        x = c[c.org == org].pivot_table(index='commissioner', columns='date', values='inc', aggfunc='sum').fillna(0)
        s, o2 = x[pd.Timestamp('2023-09-01')], x[pd.Timestamp('2023-10-01')]
        top = s.sort_values(ascending=False).index[:3]
        for k in top:
            cs.append(dict(org=org, commissioner=k, share_of_sep_stock=round(float(s[k] / s.sum()), 3),
                           share_of_change=round(float((o2[k] - s[k]) / (o2.sum() - s.sum())), 3)))
    pd.DataFrame(cs).to_csv('out/results_R9_discontinuity_commissioner.csv', index=False)
    return tab, sh


# ---------------------------------------------------------------- S10 receiving providers

def receiving_providers():
    """Independent-sector and NHS providers in London outside the exposed trusts: change
    in clock stops, clock starts and stock from February to May 2024 to June 2024 to
    August 2025, against the same change elsewhere in England."""
    g = provider_measures()
    m = pd.read_csv('out/ods_icb_map.csv')
    icb = m.set_index('code').icb
    lon = london_codes()
    g = g[~g.trust.isin(TREATED)].copy()
    g['sector'] = np.where(g.trust.map(is_nhs_trust), 'NHS', 'independent')
    g['area'] = np.where(g.trust.map(icb) == SEL_ICB, 'South East London',
                         np.where(g.trust.isin(lon), 'other London', 'rest of England'))
    rows = []
    for (sec, area), x in g.groupby(['sector', 'area']):
        s = x.groupby('date')[['waiting_list', 'new_rtt_periods', 'stops_admitted', 'stops_nonadmitted']].sum()
        b, p = s.loc[BASE[0]:BASE[1]].mean(), s.loc['2024-06-01':'2025-08-01'].mean()
        rows.append(dict(sector=sec, area=area, providers=x.trust.nunique(),
                         **{f'{c}_base': round(b[c]) for c in s.columns},
                         **{f'{c}_change_pct': round(100 * (p[c] / b[c] - 1), 1) for c in s.columns}))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_R10_receiving.csv', index=False)
    return out


def bins_calendar():
    """Calendar months in each quarterly bin of the supplier event study."""
    d = es_frame(provider_measures(), ['RJ1'])
    t = d.groupby('bin').date.agg(['min', 'max', 'count']).reset_index()
    t['min'] = t['min'].dt.strftime('%b %Y'); t['max'] = t['max'].dt.strftime('%b %Y')
    t.to_csv('out/results_R0_bins.csv', index=False)
    return t


# ---------------------------------------------------------------- S11 other Epic transitions

EPIC_GOLIVES = {'RDU': ('Frimley Health', '2022-06-01'), 'R0A': ('Manchester University', '2022-09-01'),
                'RJ1': ("Guy's and St Thomas'", '2023-10-01'), 'RJZ': ("King's College Hospital", '2023-10-01')}


def epr_comparison(horizon=30):
    """Incomplete stock relative to all other eligible providers, in months from the
    month of an Epic go-live, indexed to the month before go-live (log points, shown
    as percentages). Frimley Health (11 June 2022) and Manchester University
    (8 September 2022) had no cyber incident in the period; Manchester submitted no
    RTT return for October to December 2022."""
    g = provider_measures()
    trusts = eligible()
    allp = g.pivot(index='date', columns='trust', values='waiting_list')
    rows = []
    for org, (name, gl) in EPIC_GOLIVES.items():
        ctrl = [c for c in trusts if c not in TREATED and c != org]
        comp = allp[ctrl].dropna(axis=1).sum(axis=1)
        r = np.log(allp[org] / comp)
        gl = pd.Timestamp(gl)
        ref = r.get(gl - pd.DateOffset(months=1), np.nan)
        for k in range(-2, horizon + 1):
            dt = gl + pd.DateOffset(months=k)
            if dt in r.index and pd.notna(r[dt]) and pd.notna(ref):
                rows.append(dict(org=org, name=name, go_live=gl.date(), month=k, date=dt.date(),
                                 relative_pct=round(pct(r[dt] - ref), 2)))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_R11_epr_comparison.csv', index=False)
    summ = out.groupby(['org', 'name']).apply(lambda x: pd.Series(dict(
        peak_pct=x.relative_pct.max(), peak_month=int(x.loc[x.relative_pct.idxmax(), 'month']),
        month_20_pct=x.loc[x.month == 20, 'relative_pct'].squeeze() if (x.month == 20).any() else np.nan,
        last_month=int(x.month.max()), last_pct=x.loc[x.month.idxmax(), 'relative_pct']))).reset_index()
    summ.to_csv('out/results_R11_epr_summary.csv', index=False)
    return summ


# ---------------------------------------------------------------- S12 trusts and pair

def subgroups(tol=0.35):
    """Each exposed trust alone and the two Epic trusts as a pair, each against matched
    placebo sets of the same size (donor-only panels), 12-month bin and post-incident mean."""
    g = provider_measures()
    trusts = eligible()
    d = es_frame(g, trusts)
    w = g[(g.date >= BASE[0]) & (g.date <= BASE[1]) & g.trust.isin(trusts)]
    b = w.groupby('trust').waiting_list.mean()
    donors = [t for t in b.index if t not in TREATED]
    pools = {t: [c for c in donors if abs(b[c] - b[t]) / b[t] <= tol] for t in TREATED}
    rows = []
    for name, mem in [('RJ1', ['RJ1']), ('RJZ', ['RJZ']), ('RJ2', ['RJ2']), ('RJ1+RJZ', ['RJ1', 'RJZ'])]:
        P = Panel(d, 'waiting_list')
        PD = Panel(d[~d.trust.isin(TREATED)], 'waiting_list')
        sets = sorted({tuple(sorted(c)) for c in itertools.product(*[pools[t] for t in mem]) if len(set(c)) == len(mem)})
        for kind in [12, 'avg']:
            obs = stat(P.fit(mem), kind)
            null = np.array([stat(PD.fit(list(s)), kind) for s in sets])
            p, plo, n = pvals(obs, null)
            rows.append(dict(unit=name, statistic=str(kind), estimate=round(pct(obs), 2), n_groups=n,
                             p_two=round(p, 4), p_lower=round(plo, 4), rank_from_lowest=int(1 + np.sum(null < obs)),
                             null_p2_5=round(pct(np.quantile(null, .025)), 2),
                             null_p97_5=round(pct(np.quantile(null, .975)), 2)))
    out = pd.DataFrame(rows)
    out.to_csv('out/results_R12_subgroups.csv', index=False)
    return out


if __name__ == '__main__':
    for f in [bins_calendar, discontinuity, rtt_inference, trajectories, segmented, falsification,
              network_groups, volume_weighted, stockflow, indicator_timing, receiving_providers,
              epr_comparison, subgroups, fds_timeliness]:
        print('==', f.__name__)
        r = f()
        print(r if isinstance(r, pd.DataFrame) else r[0])
