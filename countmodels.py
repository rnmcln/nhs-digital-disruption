"""Negative binomial difference-in-differences for cancer pathway counts.

Pooled descriptive summary of cancer FDS pathway counts. Reports the incidence rate ratio, cluster-robust
confidence interval, and the minimum detectable effect at 80% power.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

TREATED = ['RJ1', 'RJZ', 'RJ2']
CONTAM = {'RBS', 'RRV', 'RHM', 'R1H', 'RV5', 'RBL'}


def build(cancer_type, min_median, event='2024-06-01', path='out/cwt_panel.csv'):
    g = pd.read_csv(path, parse_dates=['date'])
    g = g[(g.Standard_or_Item == 'FDS') & (g.Cancer_Type == cancer_type)]
    Y = g.pivot_table(index='date', columns='Org_Code', values='Total').sort_index()
    n = Y.shape[0]
    ok = [c for c in Y.columns
          if Y[c].notna().sum() == n and Y[c].median() >= min_median
          and (c in TREATED or c not in CONTAM)]
    d = (Y[ok].stack().rename('count').reset_index()
         .rename(columns={'Org_Code': 'trust'}))
    d['treated'] = d.trust.isin(TREATED).astype(int)
    d['post'] = (d.date >= pd.Timestamp(event)).astype(int)
    d['did'] = d.treated * d.post
    d['month'] = d.date.dt.month
    d['t'] = (d.date - d.date.min()).dt.days / 30.44
    return d


def fit(d, label):
    m = smf.glm('count ~ did + C(trust) + C(month) + t',
                data=d, family=sm.families.NegativeBinomial(alpha=0.1)).fit(
                    cov_type='cluster', cov_kwds={'groups': d.trust})
    b, se = m.params['did'], m.bse['did']
    mde = 2.80 * se                      # 80% power, two-sided alpha 0.05
    print(f"\n{label}")
    print(f"  trusts {d.trust.nunique():3d}  months {d.date.nunique():3d}  "
          f"treated monthly mean {d[d.treated == 1].groupby('date')['count'].sum().mean():.0f}")
    print(f"  IRR {np.exp(b):.3f}  95% CI {np.exp(b - 1.96 * se):.3f} to {np.exp(b + 1.96 * se):.3f}  "
          f"p = {m.pvalues['did']:.3f}")
    print(f"  minimum detectable effect at 80% power: IRR {np.exp(mde):.3f} "
          f"(a {100 * (np.exp(mde) - 1):.1f}% change)")
    return m


if __name__ == '__main__':
    CNS = 'Suspected brain/central nervous system tumours'
    fit(build(CNS, 20), 'CNS pathways, FDS')
    fit(build('ALL CANCERS', 300), 'All cancers, FDS')
    fit(build(CNS, 20, event='2024-11-01').query("trust != 'RJ1' or True"), 'CNS pathways, placebo event Nov 2024')
