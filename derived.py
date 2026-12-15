"""Derived quantities quoted in the text, computed from the result tables and panels.

Writes out/results_derived.csv.
"""
import pandas as pd

from util import load_dm01

WINDOWS = {
    'immediate': ('2024-11-01', '2024-12-01'),
    'acute': ('2024-11-01', '2025-03-01'),
    'post-acute': ('2025-04-01', '2025-07-01'),
    'net': ('2024-11-01', '2025-07-01'),
    'full': ('2024-11-01', '2026-03-01'),
}


def main():
    s = pd.read_csv('out/results_A1_series.csv', parse_dates=['date']).set_index('date')
    a = pd.read_csv('out/results_A1_wirral.csv')
    pre = s.loc[:'2024-10-01']
    rows = [('A1 pre-period mean monthly tests', round(pre.observed.mean(), 0)),
            ('A1 pre-RMSPE as % of pre mean', round(100 * a.pre_rmspe.iloc[0] / pre.observed.mean(), 1))]
    gaps = {}
    for k, (lo, hi) in WINDOWS.items():
        w = s.loc[lo:hi]
        gaps[k] = w.gap.sum()
        rows.append((f'A1 {k} gap as % of synthetic', round(100 * w.gap.sum() / w.synthetic.sum(), 1)))
    rows.append(('A1 post-acute excess as % of acute deficit', round(100 * gaps['post-acute'] / -gaps['acute'], 1)))
    ref = s.loc['2023-11-01':'2024-10-01', 'observed'].mean()
    rows.append(('Wirral Nov 2024 vs preceding 12-month mean (%)', round(100 * (s.loc['2024-11-01', 'observed'] / ref - 1), 1)))
    late = 100 * (s.loc['2025-08-01':'2026-03-01', 'observed'] / ref - 1)
    rows.append(('Wirral own activity Aug25-Mar26 vs reference, min (%)', round(late.min(), 1)))
    rows.append(('Wirral own activity Aug25-Mar26 vs reference, max (%)', round(late.max(), 1)))
    d = load_dm01()
    ah = d[d['Provider Org Code'] == 'RBS'].set_index('date')['diag_activity']
    rows.append(('Alder Hey DM01 Nov 2024', float(ah.loc['2024-11-01'])))
    rows.append(('Alder Hey DM01 Dec 2024', float(ah.loc['2024-12-01'])))
    out = pd.DataFrame(rows, columns=['quantity', 'value'])
    out.to_csv('out/results_derived.csv', index=False)
    return out


if __name__ == '__main__':
    print(main().to_string(index=False))
