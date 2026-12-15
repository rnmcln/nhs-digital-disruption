"""Build the cancer waiting times provider panel.

The financial-year publication pages for 2023-24 and 2024-25 expose no data
files; the data are published as annual combined CSVs linked from the collection
landing page. This module discovers those links, downloads them into the shared
cache, normalises the two date formats and the two standard-code vocabularies,
and writes two panels:

    out/cwt_panel.csv        all cancers and CNS, FDS / 62D / urgent referrals
    out/cwt_fds_bytype.csv   FDS by every tumour type
"""
import io
import json
import os
import re

import pandas as pd

from harvest import fetch

LANDING = 'https://www.england.nhs.uk/statistics/statistical-work-areas/cancer-waiting-times/'
CNS = 'Suspected brain/central nervous system tumours'
STANDARDS = {'FDS', '62D', '62-day', '31D', '31-day', 'Urgent Suspected Cancer referral'}


def annual_urls(refresh=False):
    path = 'out/cwt_annual_urls.json'
    if os.path.exists(path) and not refresh:
        return json.load(open(path))
    html = fetch(LANDING).decode('utf-8', 'ignore')
    urls = sorted(set(re.findall(r'https://[^"\']+?Monthly-Combined-CSV[^"\']*\.csv', html)))
    json.dump(urls, open(path, 'w'), indent=1)
    return urls


def parse_period(s):
    """Releases use ISO in some years and day-first in others."""
    iso = pd.to_datetime(s, format='%Y-%m-%d', errors='coerce')
    return iso.fillna(pd.to_datetime(s, format='%d/%m/%Y', errors='coerce'))


def normalise_standard(s):
    return s.replace({'31-day': '31D', '62-day': '62D'})


def build():
    frames = []
    for url in annual_urls():
        df = pd.read_csv(io.BytesIO(fetch(url)), low_memory=False)
        df = df[df['Basis'] == 'Provider'].copy()
        df['Standard_or_Item'] = normalise_standard(df['Standard_or_Item'])
        frames.append(df[['Period', 'Org_Code', 'Org_Name', 'Standard_or_Item',
                          'Cancer_Type', 'Total', 'Within']])
    d = pd.concat(frames, ignore_index=True)
    d['date'] = parse_period(d['Period'])
    d = d.dropna(subset=['date'])

    core = d[d.Cancer_Type.isin(['ALL CANCERS', CNS])
             & d.Standard_or_Item.isin({'FDS', '62D', 'Urgent Suspected Cancer referral'})]
    (core.groupby(['date', 'Org_Code', 'Org_Name', 'Standard_or_Item', 'Cancer_Type'], dropna=False,
                  as_index=False)[['Total', 'Within']].sum()
     .to_csv('out/cwt_panel.csv', index=False))

    fds = d[d.Standard_or_Item == 'FDS']
    (fds.groupby(['date', 'Org_Code', 'Cancer_Type'], as_index=False)[['Total', 'Within']].sum()
     .to_csv('out/cwt_fds_bytype.csv', index=False))
    return len(d)


if __name__ == '__main__':
    n = build()
    p = pd.read_csv('out/cwt_panel.csv', parse_dates=['date'])
    print(f'{n:,} provider rows read; panel {len(p):,} rows, '
          f'{p.date.nunique()} months, {p.date.min().date()} to {p.date.max().date()}')
