"""Write a manifest of every source file used, with SHA-256 digests.

NHS England revises published files in place and reissues provisional releases
as final, so an analysis is only reproducible against a pinned snapshot.
"""
import hashlib
import json
import os
import datetime as dt

import pandas as pd

from harvest import links, CACHE

DATASETS = {
    "rtt": ["2022-23", "2023-24", "2024-25", "2025-26"],
    "dm01": ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"],
}


def cache_path(url):
    return os.path.join(CACHE, hashlib.sha256(url.encode()).hexdigest()[:20])


def entry(url, dataset):
    p = cache_path(url)
    if not os.path.exists(p):
        return {"dataset": dataset, "url": url, "status": "not cached"}
    b = open(p, "rb").read()
    return {"dataset": dataset, "url": url, "status": "cached",
            "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}


def build():
    rows = []
    for ds, fys in DATASETS.items():
        for fy in fys:
            for u in links(ds, fy):
                rows.append(entry(u, ds))
    cwt = json.load(open("out/cwt_annual_urls.json"))
    rows += [entry(u, "cwt") for u in cwt]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build()
    df.insert(0, "retrieved", dt.date.today().isoformat())
    # keep rows for sources not re-listed here (files saved through a browser, which
    # NHS England serves only to interactive sessions); their digests are checked by
    # harvest.py extended
    if os.path.exists("out/data_manifest.csv"):
        old = pd.read_csv("out/data_manifest.csv")
        df = pd.concat([df, old[~old.url.isin(df.url)]], ignore_index=True)
    df.to_csv("out/data_manifest.csv", index=False)
    ok = (df.status == "cached").sum()
    print(f"{len(df)} source files, {ok} cached and hashed, "
          f"{len(df) - ok} referenced but not retrieved")
    print(df.groupby(["dataset", "status"]).size().to_string())
    total = df.get("bytes", pd.Series(dtype=float)).sum()
    print(f"snapshot size: {total / 1e6:.0f} MB")
    print("manifest -> out/data_manifest.csv")
