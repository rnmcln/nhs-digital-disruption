"""Blood-sciences dependency gradient in the Synnovis cancer pathway analysis.

Pre-specified ordering: pathways whose diagnosis is defined by laboratory
analysis of blood or marrow, pathways whose referral or triage is triggered by
a laboratory test, and pathways led by imaging and tissue histology. Synnovis
was a pathology failure, so if the attack affected diagnostic volume at all the
effect should be graded along this axis.
"""
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf

TREATED = ['RJ1', 'RJZ', 'RJ2']
CONTAM = {'RBS', 'RRV', 'RHM', 'R1H', 'RV5', 'RBL'}
EVENT = pd.Timestamp('2024-06-01')

TIERS = {
    'laboratory-defined': ['Suspected haematological malignancies (excluding acute leukaemia)'],
    'laboratory-triggered': ['Suspected urological malignancies (excluding testicular)',
                             'Suspected lower gastrointestinal cancer',
                             'Suspected cancer - non-specific symptoms'],
    'imaging and tissue led': ['Suspected brain/central nervous system tumours',
                               'Suspected lung cancer',
                               'Suspected breast cancer',
                               'Suspected skin cancer',
                               'Suspected head & neck cancer',
                               'Suspected gynaecological cancer',
                               'Suspected upper gastrointestinal cancer'],
    'reference': ['ALL CANCERS'],
}


def fit(g, ctype, min_median):
    Y = (g[g.Cancer_Type == ctype]
         .pivot_table(index='date', columns='Org_Code', values='Total').sort_index())
    n = Y.shape[0]
    ok = [c for c in Y.columns if Y[c].notna().sum() == n and Y[c].median() >= min_median
          and (c in TREATED or c not in CONTAM)]
    if len([c for c in TREATED if c in ok]) < 2 or len(ok) < 12:
        return None
    d = Y[ok].stack().rename('count').reset_index().rename(columns={'Org_Code': 'trust'})
    d['treated'] = d.trust.isin(TREATED).astype(int)
    d['did'] = d.treated * (d.date >= EVENT).astype(int)
    d['month'] = d.date.dt.month
    d['t'] = (d.date - d.date.min()).dt.days / 30.44
    m = smf.glm('count ~ did + C(trust) + C(month) + t', data=d,
                family=sm.families.NegativeBinomial(alpha=0.1)).fit(
                    cov_type='cluster', cov_kwds={'groups': d.trust})
    b, se = m.params['did'], m.bse['did']
    return {'type': ctype, 'trusts': d.trust.nunique(),
            'treated_per_month': d[d.treated == 1].groupby('date')['count'].sum().mean(),
            'IRR': np.exp(b), 'lo': np.exp(b - 1.96 * se), 'hi': np.exp(b + 1.96 * se),
            'p': m.pvalues['did'],
            'MDE_lower': np.exp(-2.80 * se), 'MDE_upper': np.exp(2.80 * se)}


if __name__ == '__main__':
    g = pd.read_csv('out/cwt_fds_bytype.csv', parse_dates=['date'])
    rows = []
    for tier, types in TIERS.items():
        for ct in types:
            thr = 300 if ct == 'ALL CANCERS' else 15
            r = fit(g, ct, thr)
            if r:
                r['tier'] = tier
                rows.append(r)
    out = pd.DataFrame(rows)[['tier', 'type', 'trusts', 'treated_per_month',
                              'IRR', 'lo', 'hi', 'p', 'MDE_lower', 'MDE_upper']]
    out['type'] = out['type'].str.replace('Suspected ', '', regex=False)
    out.to_csv('out/dependency_gradient.csv', index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
