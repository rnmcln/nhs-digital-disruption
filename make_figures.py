"""Figures for the manuscript (fig1 to fig3) and the supplement (figS1 to figS5).

Style is set in plotstyle.py. Result tables are read from out/ where they exist;
synthetic-control fits and placebo distributions are recomputed here.
"""
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from plotstyle import (INK, GREY, LIGHT, FAINT, ACCENT, FULL, MM, letter, vline, zero,
                       years, save)
from util import load_dm01, load_rtt
from scm import scm_unit
from eventstudy import panel
from fastes import randomisation
from extensions import fds_matrix, london_codes

TREATED = ['RJ1', 'RJZ', 'RJ2']
OTHER = {'RBS', 'RRV', 'RHM', 'R1H', 'RV5'}
EV_W = pd.Timestamp('2024-11-01')
EV_S = pd.Timestamp('2024-06-01')
NAMES = {'RJ1': "Guy's and St Thomas'", 'RJZ': "King's College", 'RJ2': 'Lewisham and Greenwich'}


def wirral_fit():
    d = load_dm01()
    Y0 = d.pivot_table(index='date', columns='Provider Org Code', values='diag_activity').sort_index()
    n = Y0.shape[0]
    ok = [c for c in Y0.columns if Y0[c].notna().sum() == n and (Y0[c] == 0).sum() == 0 and Y0[c].median() > 2500]
    donors = [c for c in ok if c not in OTHER | set(TREATED) and c != 'RBL']
    Y = Y0[donors + ['RBL']]
    pre = np.where(Y.index < EV_W)[0]
    post = np.where(Y.index >= EV_W)[0]
    base = scm_unit(Y, 'RBL', donors, pre, post)
    placebo = []
    for dn in donors:
        r = scm_unit(Y, dn, [c for c in donors if c != dn], pre, post)
        if r['pre_rmspe'] <= 5 * base['pre_rmspe']:
            placebo.append(r['gap'] / r['pre_rmspe'])
    return Y.index, base, np.array(placebo), Y0


def es_panel(ax, tb, ylim, ylabel):
    tb = tb.sort_values('bin')
    pre = tb.bin < 0
    ax.vlines(tb.bin, tb.lo, tb.hi, color=GREY, lw=0.6)
    ax.plot(tb.bin[pre], tb.est[pre], 'o', ms=3, mfc='white', mec=INK, mew=0.6, zorder=3)
    ax.plot(tb.bin[~pre], tb.est[~pre], 'o', ms=3, color=INK, zorder=3)
    zero(ax)
    ax.axvline(-1.5, color=GREY, lw=0.5, ls=(0, (1.5, 1.5)))
    ax.set_xticks([-18, -12, -6, 0, 6, 12, 18])
    ax.set_xlim(-20, 20)
    ax.set_ylim(*ylim)
    ax.set_xlabel('Months relative to incident (quarterly bins)')
    ax.set_ylabel(ylabel)


def b3_table(outcome):
    t = pd.read_csv('out/results_B3_eventstudy.csv')
    t = t[t.outcome == outcome].drop(columns=['coef', 'lo', 'hi'])
    return t.rename(columns={'pct': 'est', 'pct_lo': 'lo', 'pct_hi': 'hi'})


def e3_table(outcome):
    t = pd.read_csv('out/results_E3_eventstudy.csv')
    t = t[t.outcome == outcome]
    return t.rename(columns={'est_lo': 'lo', 'est_hi': 'hi'})


# ----------------------------------------------------------------------------- Figure 1

def figure1(keep=False):
    idx, base, placebo, _ = wirral_fit()
    obs, syn, gap, pre = base['observed'], base['synthetic'], base['gap'], base['pre_rmspe']
    t = pd.read_csv('out/wirral_dm01_bytest.csv', parse_dates=['date'])
    p = t.pivot_table(index='date', columns='Diagnostic Tests', values='Total Activity', aggfunc='sum').sort_index()
    ref = p.loc['2023-11-01':'2024-10-01'].mean()

    fig, ax = plt.subplots(2, 2, figsize=(FULL, 118 * MM))
    a = ax[0, 0]
    a.plot(idx, obs / 1000, color=INK, lw=0.8)
    a.plot(idx, syn / 1000, color=ACCENT, lw=0.8, ls=(0, (3, 1.5)))
    vline(a, EV_W)
    a.set_ylim(8, 18)
    a.set_ylabel('Tests per month (thousands)')
    a.text(pd.Timestamp('2021-05-01'), 10.3, 'Recorded', color=INK)
    a.text(pd.Timestamp('2021-05-01'), 15.6, 'Synthetic control', color=ACCENT)
    years(a)

    b = ax[0, 1]
    for g in placebo:
        b.plot(idx, g, color=LIGHT, lw=0.3, zorder=1)
    b.plot(idx, gap / pre, color=INK, lw=0.9, zorder=3)
    zero(b)
    vline(b, EV_W)
    b.set_ylim(-14, 12)
    b.set_ylabel('Gap / pre-period RMSPE')
    b.text(pd.Timestamp('2024-09-15'), -11.5, 'Wirral', color=INK, ha='right')
    b.text(pd.Timestamp('2021-05-01'), 9.4, f'{len(placebo)} placebo trusts', color=GREY)
    years(b)

    c = ax[1, 0]
    cum = pd.Series(gap, index=idx).where(idx >= EV_W, 0).cumsum() / 1000
    c.axvspan(EV_W, pd.Timestamp('2025-03-31'), color=FAINT, lw=0, zorder=0)
    c.axvspan(pd.Timestamp('2025-04-01'), pd.Timestamp('2025-07-31'), color=FAINT, alpha=0.45, lw=0, zorder=0)
    c.plot(idx[idx >= '2024-06-01'], cum[idx >= '2024-06-01'], color=INK, lw=0.9)
    zero(c)
    c.set_xlim(pd.Timestamp('2024-06-01'), pd.Timestamp('2026-04-15'))
    c.set_ylim(-14, 3)
    c.set_ylabel('Cumulative gap (thousand tests)')
    c.text(pd.Timestamp('2024-11-20'), 1.6, 'Acute', color=GREY)
    c.text(pd.Timestamp('2025-04-08'), 1.6, 'Post-acute', color=GREY)
    years(c)

    d = ax[1, 1]
    series = [('NON_OBSTETRIC_ULTRASOUND', 'Ultrasound', INK, '-'),
              ('CT', 'CT', GREY, '-'),
              ('MRI', 'MRI', GREY, (0, (3, 1.5))),
              ('ECHOCARDIOGRAPHY', 'Echocardiography', GREY, (0, (1, 1))),
              ('GASTROSCOPY', 'Gastroscopy', ACCENT, '-')]
    sub = p.loc['2023-11-01':]
    ends = []
    for col, lab, colour, ls in series:
        y = 100 * (sub[col] / ref[col] - 1)
        d.plot(y.index, y.values, color=colour, lw=0.7, ls=ls)
        ends.append([lab, colour, ls, float(y.iloc[-1])])
    zero(d)
    vline(d, EV_W)
    d.set_xlim(pd.Timestamp('2023-11-01'), pd.Timestamp('2026-03-15'))
    d.set_ylim(-105, 55)
    d.set_ylabel('Change from reference mean (%)')
    # direct labels in the right margin, ordered by final value; each carries a
    # sample of its line style so that the three grey series can be told apart
    ends.sort(key=lambda e: e[3])
    ypos = []
    for lab, colour, ls, y in ends:
        y = max(y, ypos[-1] + 13) if ypos else y
        ypos.append(y)
    shift = max(0, ypos[-1] - 50)              # keep the stack inside the y range
    tr = d.get_yaxis_transform()               # x in axes fraction, y in data units
    for (lab, colour, ls, _), y in zip(ends, ypos):
        y -= shift
        d.plot([1.03, 1.11], [y, y], transform=tr, color=colour, lw=0.9, ls=ls, clip_on=False)
        d.text(1.13, y, lab, transform=tr, color=INK if colour == GREY else colour,
               va='center', fontsize=7, clip_on=False)
    years(d)

    for axx, l in zip(ax.flat, 'abcd'):
        letter(axx, l)
    fig.subplots_adjust(hspace=0.42, wspace=0.42)
    return save(fig, 'fig1_wirral', keep)


# ----------------------------------------------------------------------------- Figure 2

EPIC = pd.Timestamp('2023-10-01')
STAB = pd.Timestamp('2024-09-01')     # GSTT/KCH stabilisation phase closed (auditor's report)


def milestone(ax, when, label, y, ha='left', dx=8):
    vline(ax, when)
    ax.text(pd.Timestamp(when) + pd.Timedelta(days=dx if ha == 'left' else -dx), y, label,
            color=GREY, ha=ha, va='top', fontsize=6.5)


def figure2(keep=False):
    mi = pd.read_csv('out/synnovis_weekly_mi.csv', parse_dates=['week_start'])
    g = load_rtt()
    a = g[(g.specialty == 'all') & g['Provider Org Code'].isin(TREATED)]
    st = a.pivot_table(index='date', columns='Provider Org Code', values='waiting_list').sort_index()
    es = b3_table('waiting_list')
    null = pd.read_csv('out/results_R1_null_donor_only.csv').pct.to_numpy()
    net = pd.read_csv('out/results_R4_network_groups.csv').pct.to_numpy()
    ri = pd.read_csv('out/results_R1_rtt_inference.csv')
    obs = float(ri[(ri.outcome == 'waiting_list') & (ri.statistic == '12')].estimate.iloc[0])

    fig, ax = plt.subplots(2, 2, figsize=(FULL, 122 * MM))
    A = ax[0, 0]
    x = mi.week_start + pd.Timedelta(days=3)
    A.bar(x, mi.hospital_outpatient_appointments_postponed / 1000, width=5, color=LIGHT, lw=0)
    A.plot(x, mi.elective_procedures_postponed / 1000, 'o-', color=INK, ms=2.2, lw=0.8)
    A.set_ylabel('Postponements per week (thousands)')
    A.set_ylim(0, 1.7)
    A.text(pd.Timestamp('2024-07-08'), 1.62, 'Outpatient appointments (bars)', color=GREY, va='top')
    A.text(pd.Timestamp('2024-08-22'), 0.1, 'Elective procedures (line)', color=INK, va='bottom')
    cap = mi.dropna(subset=['pathology_capacity_pct_of_normal'])
    A.set_xlim(pd.Timestamp('2024-05-30'), pd.Timestamp('2024-09-25'))
    full = cap[cap.pathology_capacity_pct_of_normal >= 100].week_start.min()
    vline(A, full)
    A.text(full + pd.Timedelta(days=2), 1.2, 'Pathology at\nnormal capacity', color=GREY, va='top', fontsize=6.5)
    import matplotlib.dates as mdates
    A.xaxis.set_major_locator(mdates.MonthLocator())
    A.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

    B = ax[0, 1]
    sty = {'RJ1': (INK, '-'), 'RJZ': (ACCENT, '-'), 'RJ2': (GREY, (0, (3, 1.5)))}
    for t in TREATED:
        B.plot(st.index, st[t] / 1000, color=sty[t][0], ls=sty[t][1], lw=0.8)
        B.text(st.index[-1] + pd.Timedelta(days=25), st[t].iloc[-1] / 1000, NAMES[t].replace(' and ', ' & '),
               color=sty[t][0], va='center', fontsize=6.5)
    B.set_ylim(40, 160)
    B.set_ylabel('Incomplete pathways (thousands)')
    milestone(B, EPIC, 'Epic', 150, ha='right')
    milestone(B, EV_S, 'Synnovis', 158, ha='right')
    milestone(B, STAB, 'Stabilisation closed', 158)
    B.set_xlim(pd.Timestamp('2022-04-01'), pd.Timestamp('2026-04-01'))
    years(B)

    es_panel(ax[1, 0], es, (-25, 8), 'Incomplete pathways vs comparators (%)')

    D = ax[1, 1]
    bins = np.arange(-30, 52, 2)
    D.hist(null, bins=bins, color=LIGHT, edgecolor='white', linewidth=0.3)
    top = D.get_ylim()[1]
    D.plot(net, np.full(len(net), -0.05 * top), '|', color=GREY, ms=4, mew=0.4, clip_on=False)
    D.axvline(obs, color=ACCENT, lw=1.0)
    D.set_ylim(-0.1 * top, top)
    D.spines['left'].set_bounds(0, top)
    D.set_xlim(-42, 52)
    D.set_xlabel('Twelve-month estimate, incomplete pathways (%)')
    D.set_ylabel('Placebo groups')
    D.text(obs - 1.5, top * 0.95, f'Exposed trusts\n{obs:.1f}%', color=ACCENT, ha='right', va='top')
    D.text(10, top * 0.95, f'{len(null):,} size-matched groups\n(bars)\n{len(net)} network groups (ticks)',
           color=GREY, va='top')
    for axx, l in zip(ax.flat, 'abcd'):
        letter(axx, l)
    fig.subplots_adjust(hspace=0.5, wspace=0.42)
    return save(fig, 'fig2_supplier', keep)


# ----------------------------------------------------------------------------- Figure 3

def figure3(keep=False):
    m = pd.read_csv('out/results_R6_removals_monthly.csv', parse_dates=['date']).set_index('date')
    m = m.loc['2022-06-01':]
    r = m.rolling(3).mean().loc['2022-08-01':]
    dec = pd.read_csv('out/results_R6_decomposition.csv')
    fig = plt.figure(figsize=(FULL, 64 * MM))
    A = fig.add_axes([0.07, 0.17, 0.40, 0.75])
    A.fill_between(r.index, r.comp_p10, r.comp_p90, color=FAINT, lw=0)
    A.plot(r.index, r.comp_median, color=GREY, lw=0.6)
    sty = {'RJ1': (INK, '-'), 'RJZ': (ACCENT, '-'), 'RJ2': (GREY, (0, (3, 1.5)))}
    for t in TREATED:
        A.plot(r.index, r[t], color=sty[t][0], ls=sty[t][1], lw=0.8)
    zero(A)
    vline(A, EPIC); vline(A, EV_S)
    A.set_ylabel('Derived removals, % of opening stock\n(three-month mean)')
    A.set_ylim(-8, 16)
    A.text(pd.Timestamp('2022-09-01'), 15, 'Comparators: median and 10th to 90th centile', color=GREY, va='top', fontsize=6.5)
    for t, yy in zip(TREATED, [13.2, 11.6, 10.0]):
        A.plot([pd.Timestamp('2022-09-01'), pd.Timestamp('2022-11-15')], [yy, yy], color=sty[t][0], ls=sty[t][1], lw=0.8)
        A.text(pd.Timestamp('2022-12-01'), yy, NAMES[t], color=sty[t][0], va='center', fontsize=6.5)
    years(A)

    B = fig.add_axes([0.62, 0.17, 0.36, 0.75])
    p = dec[dec.period.str.startswith('Jun 2024')].set_index('unit')
    order = ['comparators (sum)', 'exposed (sum)', 'RJ1', 'RJZ', 'RJ2']
    lab = {'comparators (sum)': 'Comparators', 'exposed (sum)': 'Exposed trusts', 'RJ1': NAMES['RJ1'],
           'RJZ': NAMES['RJZ'], 'RJ2': NAMES['RJ2']}
    comps = [('starts_pct', 'Clock starts', INK), ('admitted_stops_pct', 'Admitted stops', GREY),
             ('nonadmitted_stops_pct', 'Non-admitted stops', LIGHT), ('removals_pct', 'Removals', ACCENT)]
    for i, u in enumerate(order):
        y = len(order) - 1 - i
        neg = 0
        for col, name, c in comps:
            v = p.loc[u, col]
            if v >= 0:
                B.barh(y, v, left=0, height=0.55, color=c, lw=0)
            else:
                B.barh(y, v, left=neg, height=0.55, color=c, lw=0)
                neg += v
        B.plot(p.loc[u, 'change_pct'], y, 'D', ms=3.2, mfc='white', mec=INK, mew=0.7, zorder=4)
        B.text(345, y, f'{p.loc[u, "change_pct"]:+.1f}%', va='center', fontsize=6.5, color=INK)
    B.set_yticks(range(len(order)))
    B.set_yticklabels([lab[u] for u in order[::-1]])
    B.axvline(0, color=GREY, lw=0.4)
    B.set_xlim(-380, 390)
    B.set_xlabel('June 2024 to August 2025, % of May 2024 stock')
    B.spines['left'].set_visible(False)
    B.tick_params(axis='y', length=0)
    xs = -375
    for (col, name, c), yy in zip(comps, [5.05, 4.75, 4.45, 4.15]):
        pass
    top = p.loc['comparators (sum)']
    neg = 0
    for col, name, c in comps:
        v = top[col]
        if v >= 0:
            xm = v / 2
        else:
            xm = neg + v / 2
            neg += v
        lab_ = {'Clock starts': 'Starts', 'Admitted stops': 'Admitted', 'Non-admitted stops': 'Non-admitted',
                'Removals': 'Removals'}[name]
        col_t = '#8C8C8C' if c == LIGHT else c
        pos = {'Starts': (xm, 4.62, 'center'), 'Admitted': (-6, 4.95, 'right'), 'Non-admitted': (xm, 4.62, 'center'),
               'Removals': (xm + 25, 4.95, 'right')}[lab_]
        B.text(pos[0], pos[1], lab_, color=col_t, ha=pos[2], va='bottom', fontsize=6.5)
    B.set_ylim(-0.5, 5.3)
    letter(A, 'a', dx=-0.16); letter(B, 'b', dx=-0.42)
    return save(fig, 'fig3_stockflow', keep)


# ----------------------------------------------------------------------------- Supplement

def figureS1(keep=False):
    r = load_rtt()
    a = r[r.specialty == 'all']
    VARS = [('waiting_list', 'Incomplete pathways'), ('new_rtt_periods', 'New RTT periods'),
            ('stops_admitted', 'Admitted stops'), ('stops_nonadmitted', 'Non-admitted stops')]
    fig, ax = plt.subplots(3, 4, figsize=(FULL, 115 * MM), sharex=True)
    for i, t in enumerate(TREATED):
        s = a[a['Provider Org Code'] == t].set_index('date').sort_index()
        for j, (v, lab) in enumerate(VARS):
            A = ax[i, j]
            A.plot(s.index, s[v] / 1000, color=INK, lw=0.7)
            vline(A, '2023-10-01', ls='-')
            vline(A, EV_S)
            A.set_ylim(0, None)
            if i == 0:
                A.set_title(lab, fontsize=7, loc='left', color=INK)
            if j == 0:
                A.set_ylabel(f'{NAMES[t]}\n(thousands)')
            years(A)
            A.tick_params(axis='x', labelsize=6.5)
    fig.subplots_adjust(hspace=0.35, wspace=0.40)
    return save(fig, 'figS1_discontinuity', keep)


def figureS2(keep=False):
    lon = london_codes()
    d = panel()
    d = d.assign(grp=np.where(d.trust.isin(TREATED), 'exposed',
                              np.where(d.trust.isin(lon), 'london', 'rest')))
    w = d.pivot_table(index='date', columns='grp', values='waiting_list', aggfunc='sum').sort_index()
    idx = 100 * w / w.loc['2024-02-01':'2024-05-01'].mean()
    fig, ax = plt.subplots(figsize=(120 * MM, 68 * MM))
    style = {'exposed': (INK, '-', 0.9, 'Exposed trusts'), 'london': (ACCENT, '-', 0.8, 'Other London providers'),
             'rest': (GREY, (0, (3, 1.5)), 0.8, 'Rest of England')}
    for k, (c, ls, lw, lab) in style.items():
        ax.plot(idx.index, idx[k], color=c, ls=ls, lw=lw)
        ax.text(idx.index[-1] + pd.Timedelta(days=20), idx[k].iloc[-1], lab, color=c, va='center')
    zero(ax, 100)
    vline(ax, EV_S)
    ax.set_xlim(pd.Timestamp('2022-04-01'), pd.Timestamp('2026-04-01'))
    ax.set_ylabel('Incomplete pathways (Feb to May 2024 = 100)')
    years(ax)
    return save(fig, 'figS2_regional', keep)


def figureS3(keep=False):
    rows = []
    idx, base, _, Y0 = wirral_fit()
    pre = np.where(Y0.index < EV_W)[0]
    m = Y0['RBL'].iloc[pre].mean()
    rows.append(('Wirral, diagnostic activity', 100 * base['pre_rmspe'] / m, 100 * base['gap'][np.where(idx < EV_W)[0]] / m))
    Y, donors = fds_matrix()
    p2 = np.where(Y.index < EV_S)[0]
    q2 = np.where(Y.index >= EV_S)[0]
    for t in TREATED:
        s = scm_unit(Y[donors + [t]], t, donors, p2, q2)
        mm = Y[t].iloc[p2].mean()
        rows.append((f'{NAMES[t]}, cancer FDS', 100 * s['pre_rmspe'] / mm, 100 * s['gap'][p2] / mm))
    fig, ax = plt.subplots(figsize=(120 * MM, 50 * MM))
    ypos = np.arange(len(rows))[::-1]
    for (lab, rm, gaps), y in zip(rows, ypos):
        ax.plot(gaps, np.full(len(gaps), y), 'o', ms=2.2, mfc='white', mec=GREY, mew=0.5, zorder=2)
        ax.plot([-rm, rm], [y, y], color=INK, lw=1.4, solid_capstyle='butt', zorder=3)
        ax.text(rm + 1.2, y + 0.18, f'{rm:.1f}%', color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in rows])
    ax.axvline(0, color=GREY, lw=0.4)
    ax.set_xlim(-30, 30)
    ax.set_xlabel('Pre-period monthly gap (% of mean monthly volume)')
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    return save(fig, 'figS3_prefit', keep)


def figureS4(keep=False):
    res = pd.read_csv('out/results_S3_residuals.csv')
    fig, ax = plt.subplots(figsize=(FULL, 64 * MM))
    ax.axis('off')

    def box(x, y, w, h, txt, ec=INK, ls='-', tc=INK):
        ax.add_patch(Rectangle((x, y), w, h, facecolor='white', edgecolor=ec, linewidth=0.6, linestyle=ls))
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', color=tc)

    def arrow(x1, y1, x2, y2, colour=INK, ls='-'):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=6,
                                     lw=0.6, color=colour, linestyle=ls, shrinkA=1, shrinkB=1))

    box(0.03, 0.42, 0.14, 0.18, 'Incomplete\npathways, t − 1')
    box(0.53, 0.42, 0.14, 0.18, 'Incomplete\npathways, t')
    box(0.25, 0.78, 0.20, 0.13, 'New RTT periods')
    box(0.20, 0.08, 0.13, 0.15, 'Admitted\nclock stops')
    box(0.36, 0.08, 0.13, 0.15, 'Non-admitted\nclock stops')
    for y, txt in [(0.70, 'Transfers'), (0.47, 'Validation and\ncorrections'), (0.24, 'Coverage and\nscope changes')]:
        box(0.77, y, 0.19, 0.15, txt, ec=GREY, ls=(0, (2, 1.5)), tc=GREY)
        arrow(0.77, y + 0.075, 0.67, 0.51, colour=GREY, ls=(0, (2, 1.5)))
    arrow(0.17, 0.51, 0.53, 0.51)
    arrow(0.35, 0.78, 0.35, 0.61)
    arrow(0.265, 0.42, 0.265, 0.235)
    arrow(0.425, 0.42, 0.425, 0.235)
    ax.text(0.35, 0.96, 'Published monthly', ha='center', color=INK)
    ax.text(0.865, 0.92, 'Not published', ha='center', color=GREY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return save(fig, 'figS4_stockflow', keep)


def figureS5(keep=False):
    s = pd.read_csv('out/results_E2_wirral_stock_series.csv', parse_dates=['date']).set_index('date')
    fig, ax = plt.subplots(figsize=(120 * MM, 66 * MM))
    ax.plot(s.index, s.observed / 1000, color=INK, lw=0.8)
    ax.plot(s.index, s.synthetic / 1000, color=ACCENT, lw=0.8, ls=(0, (3, 1.5)))
    vline(ax, EV_W)
    ax.set_ylabel('Incomplete pathways, Wirral (thousands)')
    ax.text(s.index[2], s.observed.iloc[:6].max() / 1000 + 2.5, 'Recorded', color=INK)
    ax.text(s.index[2], s.observed.iloc[:6].max() / 1000 + 5.0, 'Synthetic control', color=ACCENT)
    years(ax)
    return save(fig, 'figS5_wirral_rtt', keep)



def figureS6(keep=False):
    fig, ax = plt.subplots(2, 2, figsize=(FULL, 118 * MM), sharex=True)
    spec = [('within_18wk', 'Waiting up to 18 weeks (%)', (-40, 25)),
            ('over_18wk', 'Waiting over 18 weeks (%)', (-40, 25)),
            ('stops_admitted', 'Admitted clock stops (%)', (-45, 120)),
            ('stops_nonadmitted', 'Non-admitted clock stops (%)', (-45, 120))]
    for axx, (o, lab, yl) in zip(ax.flat, spec):
        es_panel(axx, e3_table(o), yl, lab)
    for axx in ax[0]:
        axx.set_xlabel('')
        axx.tick_params(labelbottom=True)
    for axx, l in zip(ax.flat, 'abcd'):
        letter(axx, l)
    fig.subplots_adjust(hspace=0.30, wspace=0.34)
    return save(fig, 'figS6_composition', keep)




def figureS7(keep=False):
    e = pd.read_csv('out/results_R11_epr_comparison.csv')
    fig, ax = plt.subplots(figsize=(120 * MM, 66 * MM))
    sty = {'RJ1': (INK, '-'), 'RJZ': (ACCENT, '-'), 'R0A': (GREY, '-'), 'RDU': (GREY, (0, (3, 1.5)))}
    lab = {'RJ1': "Guy's and St Thomas' (Oct 2023)", 'RJZ': "King's College (Oct 2023)",
           'R0A': 'Manchester University (Sep 2022)', 'RDU': 'Frimley Health (Jun 2022)'}
    for org in ['RJ1', 'RJZ', 'R0A', 'RDU']:
        x = e[e.org == org].sort_values('month')
        ax.plot(x.month, x.relative_pct, color=sty[org][0], ls=sty[org][1], lw=0.8, marker='o', ms=1.6)
        ax.text(x.month.iloc[-1] + 0.6, x.relative_pct.iloc[-1], lab[org], color=sty[org][0], va='center', fontsize=6.5)
    zero(ax)
    ax.axvline(0, color=GREY, lw=0.5, ls=(0, (1.5, 1.5)))
    ax.axvline(8, color=ACCENT, lw=0.5, ls=(0, (1.5, 1.5)))
    ax.text(8.4, 44, 'Synnovis incident (month 8\nafter the October 2023 go-lives)', color=ACCENT, va='top', fontsize=6.5)
    ax.set_xlim(-3, 31)
    ax.set_ylim(-14, 46)
    ax.set_xlabel('Months from Epic go-live')
    ax.set_ylabel('Incomplete pathways relative to\nother providers (% change from month -1)')
    return save(fig, 'figS7_epr_comparison', keep)


def figureS8(keep=False):
    m = pd.read_csv('out/results_R8_indicator_monthly.csv', parse_dates=['date'])
    m = m[m.date >= '2024-01-01']
    inds = list(dict.fromkeys(m.indicator))
    fig, ax = plt.subplots(len(inds), 2, figsize=(FULL, 26 * len(inds) * MM), sharex=True)
    for i, ind in enumerate(inds):
        for j, unit in enumerate(['RJ1+RJZ', 'RJ2']):
            A = ax[i, j]
            x = m[(m.indicator == ind) & (m.unit == unit)]
            A.fill_between(x.date, x.comp_p2_5, x.comp_p97_5, color=FAINT, lw=0)
            A.plot(x.date, x.change_pct, color=INK, lw=0.8)
            zero(A); vline(A, EV_S)
            if j == 0:
                short = {'RTT incomplete pathways': 'RTT stock', 'RTT clock starts': 'RTT starts',
                         'RTT admitted clock stops': 'Admitted stops', 'RTT non-admitted clock stops': 'Non-admitted stops',
                         'Cancer FDS completions': 'FDS completions', 'Cancer FDS completions within 28 days': 'FDS within 28 days',
                         'Urgent suspected cancer referrals': 'Urgent referrals', 'DM01 diagnostic activity': 'DM01 tests'}
                A.set_ylabel(short.get(ind, ind), fontsize=6.5)
            if i == 0:
                A.text(0, 1.12, "Guy's and St Thomas' with King's College" if j == 0 else 'Lewisham and Greenwich',
                       transform=A.transAxes, fontsize=7, color=INK)
            years(A)
    fig.text(0.0, 0.5, 'Change from February to May 2024 mean (%)', rotation=90, va='center', fontsize=7)
    fig.subplots_adjust(hspace=0.35, wspace=0.25, left=0.13)
    return save(fig, 'figS8_indicator_timing', keep)


def figureS9(keep=False):
    w = pd.read_csv('out/wlmds_provider.csv', parse_dates=['week_ending'])
    w['date'] = w.week_ending.dt.to_period('M').dt.to_timestamp()
    w = w.sort_values('week_ending').drop_duplicates(['date', 'org'], keep='first')
    r = load_rtt()
    r = r[r.specialty == 'all'][['date', 'Provider Org Code', 'waiting_list']].rename(columns={'Provider Org Code': 'org'})
    k = w.merge(r, on=['date', 'org'])
    k = k[k.waiting_list > 5000]
    k['ratio'] = k.total_waiting_list / k.waiting_list
    q = k.groupby('date').ratio.quantile([.1, .5, .9]).unstack()
    fig, ax = plt.subplots(figsize=(120 * MM, 62 * MM))
    ax.fill_between(q.index, q[0.1], q[0.9], color=FAINT, lw=0)
    ax.plot(q.index, q[0.5], color=GREY, lw=0.6)
    sty = {'RJ1': (INK, '-'), 'RJZ': (ACCENT, '-'), 'RJ2': (GREY, (0, (3, 1.5)))}
    ends = []
    for t in TREATED:
        x = k[k.org == t].set_index('date').ratio
        ax.plot(x.index, x, color=sty[t][0], ls=sty[t][1], lw=0.8)
        ends.append([x.iloc[-1], t, x.index[-1]])
    ends.sort()
    ypos = []
    for y, t, d in ends:
        y = max(y, ypos[-1] + 0.015) if ypos else y
        ypos.append(y)
        ax.text(d + pd.Timedelta(days=20), y, NAMES[t], color=sty[t][0], va='center', fontsize=6.5)
    ax.set_ylim(0.85, 1.15)
    ax.set_ylabel('WLMDS waiting list / RTT incomplete pathways')
    ax.text(q.index[0], 1.14, 'All other providers: median and 10th to 90th centile', color=GREY, va='top', fontsize=6.5)
    years(ax)
    return save(fig, 'figS9_wlmds_rtt', keep)


ALL = [figure1, figure2, figure3, figureS1, figureS2, figureS3, figureS4, figureS5, figureS6, figureS7,
       figureS8, figureS9]

if __name__ == '__main__':
    for f in ALL:
        f()
        print('wrote', f.__name__)
