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
        ends.append([lab, colour, float(y.iloc[-1])])
    zero(d)
    vline(d, EV_W)
    d.set_xlim(pd.Timestamp('2023-11-01'), pd.Timestamp('2026-03-15'))
    d.set_ylim(-105, 55)
    d.set_ylabel('Change from reference mean (%)')
    # end labels spaced to avoid overlap
    ends.sort(key=lambda e: e[2])
    ypos = []
    for lab, colour, y in ends:
        y = max(y, ypos[-1] + 11) if ypos else y
        ypos.append(y)
        d.text(pd.Timestamp('2026-03-25'), y, lab, color=colour, va='center', fontsize=7, clip_on=False)
    years(d)

    for axx, l in zip(ax.flat, 'abcd'):
        letter(axx, l)
    fig.subplots_adjust(hspace=0.42, wspace=0.42)
    return save(fig, 'fig1_wirral', keep)


# ----------------------------------------------------------------------------- Figure 2

def figure2(keep=False):
    Y, donors = fds_matrix()
    pre = np.where(Y.index < EV_S)[0]
    post = np.where(Y.index >= EV_S)[0]
    fds = {}
    for t in TREATED:
        r = scm_unit(Y[donors + [t]], t, donors, pre, post)
        fds[t] = pd.Series(100 * r['gap'] / r['synthetic'], index=Y.index)
    r = randomisation('waiting_list', tol=0.35)
    null = 100 * (np.exp(r['null_raw']) - 1)
    obs = 100 * (np.exp(r['observed_raw']) - 1)

    fig, ax = plt.subplots(2, 2, figsize=(FULL, 118 * MM))
    a = ax[0, 0]
    styles = {'RJ1': (GREY, '-'), 'RJZ': (GREY, (0, (3, 1.5))), 'RJ2': (INK, '-')}
    for t in TREATED:
        a.plot(fds[t].index, fds[t].values, color=styles[t][0], ls=styles[t][1], lw=0.7)
    zero(a)
    vline(a, EV_S)
    a.set_ylim(-35, 48)
    a.set_ylabel('Gap from synthetic control (%)')
    years(a)
    a.text(pd.Timestamp('2022-05-01'), 42, "Guy's and St Thomas' (solid grey)", color=GREY)
    a.text(pd.Timestamp('2022-05-01'), 35, "King's College (dashed grey)", color=GREY)
    a.text(pd.Timestamp('2022-05-01'), 28, 'Lewisham and Greenwich (black)', color=INK)

    es_panel(ax[0, 1], b3_table('new_rtt_periods'), (-25, 25), 'New RTT periods (%)')
    es_panel(ax[1, 0], b3_table('waiting_list'), (-25, 10), 'Incomplete pathways (%)')

    d = ax[1, 1]
    bins = np.arange(-40, 41, 2)
    d.hist(null, bins=bins, color=LIGHT, edgecolor='white', linewidth=0.3)
    d.axvline(obs, color=ACCENT, lw=1.0)
    d.set_xlim(-50, 40)
    d.set_xlabel('Twelve-month estimate, incomplete pathways (%)')
    d.set_ylabel('Placebo groups')
    top = d.get_ylim()[1]
    d.text(obs - 1.5, top * 0.92, f'Exposed trusts\n{obs:.1f}%', color=ACCENT, ha='right', va='top')
    d.text(12, top * 0.92, f'{r["n_placebo"]:,} placebo groups\nmedian {np.median(null):.1f}%',
           color=GREY, va='top')

    for axx, l in zip(ax.flat, 'abcd'):
        letter(axx, l)
    fig.subplots_adjust(hspace=0.48, wspace=0.34)
    return save(fig, 'fig2_supplier', keep)


# ----------------------------------------------------------------------------- Figure 3

def figure3(keep=False):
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
    return save(fig, 'fig3_composition', keep)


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


ALL = [figure1, figure2, figure3, figureS1, figureS2, figureS3, figureS4, figureS5]

if __name__ == '__main__':
    for f in ALL:
        f()
        print('wrote', f.__name__)
