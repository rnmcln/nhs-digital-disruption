"""Map every provider code in the panels to its integrated care board (ICB).

Uses the NHS Organisation Data Service ORD API. For an NHS trust the ICB is the
active RE5 relationship whose target has primary role RO261; for a site code the
lookup falls back to the parent organisation. Writes out/ods_icb_map.csv.
"""
import glob
import json
import time
import urllib.error
import urllib.request

import pandas as pd

API = 'https://directory.spineservices.nhs.uk/ORD/2-0-0/organisations/{}'


def get(code):
    for _ in range(3):
        try:
            return json.load(urllib.request.urlopen(API.format(code), timeout=30))['Organisation']
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2)
        except Exception:
            time.sleep(2)
    return None


def _active(org, rel_ids, role=None):
    rels = (org.get('Rels') or {}).get('Rel', [])
    out = [r for r in rels if r['Status'] == 'Active' and r['id'] in rel_ids
           and (role is None or r['Target']['PrimaryRoleId']['id'] == role)]
    return out[0]['Target']['OrgId']['extension'] if out else None


def build():
    codes = set()
    for f in glob.glob('out/rtt_panel_20*.csv') + glob.glob('out/dm01_panel_*.csv'):
        codes |= set(pd.read_csv(f, usecols=['Provider Org Code'])['Provider Org Code'])
    codes |= set(pd.read_csv('out/cwt_panel.csv', usecols=['Org_Code']).Org_Code.astype(str))
    codes = sorted(c for c in codes if isinstance(c, str) and c.isalnum())
    rows, parents = [], {}
    for c in codes:
        o = get(c)
        if o is None:
            rows.append(dict(code=c, name=None, icb=None, parent=None, postcode=None))
            continue
        icb = _active(o, {'RE5'}, 'RO261')
        par = _active(o, {'RE6', 'RE4'})
        if icb is None and par:
            if par not in parents:
                parents[par] = get(par)
            if parents[par]:
                icb = _active(parents[par], {'RE5'}, 'RO261')
        rows.append(dict(code=c, name=o['Name'], icb=icb, parent=par,
                         postcode=o.get('GeoLoc', {}).get('Location', {}).get('PostCode')))
    m = pd.DataFrame(rows)
    names = {q: (get(q) or {}).get('Name') for q in sorted(set(m.icb.dropna()))}
    m['icb_name'] = m.icb.map(names)
    m.to_csv('out/ods_icb_map.csv', index=False)
    return m


if __name__ == '__main__':
    m = build()
    print(f'{len(m)} codes, {m.icb.notna().sum()} mapped to an ICB')
