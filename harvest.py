"""Harvest NHS England provider-level monthly statistics.

Builds a tidy trust-month panel from the published open files.
No credentials required. Everything cached to disk by URL hash.
"""
import hashlib, io, json, os, re, sys, time, zipfile
import urllib.request
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (academic research; NHS open statistics harvest)"}
CACHE = os.environ.get("HARVEST_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache"))
BASE = "https://www.england.nhs.uk/statistics/statistical-work-areas"

INDEX = {
    "rtt":  BASE + "/rtt-waiting-times/rtt-data-{fy}/",
    "dm01": BASE + "/diagnostics-waiting-times-and-activity/monthly-diagnostics-waiting-times-and-activity/monthly-diagnostics-data-{fy}/",
    "ae":   BASE + "/ae-waiting-times-and-activity/ae-attendances-and-emergency-admissions-{fy}/",
    "cwt":  BASE + "/cancer-waiting-times/monthly-data-and-summaries/{fy}-monthly-cancer-waiting-times-statistics/",
}

PATTERN = {
    "rtt":  re.compile(r'https://[^"\']*Full-CSV-data-file[^"\']*\.zip', re.I),
    "dm01": re.compile(r'https://[^"\']*full-extract[^"\']*\.zip', re.I),
    "ae":   re.compile(r'https://[^"\']*(?:Monthly-AE|Adjusted-Monthly-AE)[^"\']*\.xlsx?', re.I),
    "cwt":  re.compile(r'https://[^"\']*Monthly-Combined-CSV[^"\']*\.csv', re.I),
}


def fetch(url, timeout=240):
    key = os.path.join(CACHE, hashlib.sha256(url.encode()).hexdigest()[:20])
    if os.path.exists(key):
        return open(key, "rb").read()
    for attempt in range(3):
        try:
            b = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
            open(key, "wb").write(b)
            return b
        except Exception as e:
            if attempt == 2:
                raise
            time.sleep(4 * (attempt + 1))


def links(dataset, fy):
    html = fetch(INDEX[dataset].format(fy=fy)).decode("utf-8", "ignore")
    return sorted(set(PATTERN[dataset].findall(html)))


def read_zip_csv(url, **kw):
    z = zipfile.ZipFile(io.BytesIO(fetch(url)))
    name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
    return pd.read_csv(z.open(name), low_memory=False, **kw)


def rtt_month(url):
    """Trust-month RTT measures from one full extract.

    Only the all-specialty total rows (treatment function C_999) are used; the
    extract also carries one row per treatment function, which sum to the same
    totals, so including both would count every pathway twice. Week-band columns
    are coerced to numbers before summing.

    waiting_list       incomplete pathways (all week bands plus over 104 weeks)
    within_18wk        incomplete pathways waiting up to 18 weeks
    over_52wk          incomplete pathways waiting more than 52 weeks
    new_rtt_periods    new RTT periods (clock starts), Total All
    stops_admitted     completed pathways for admitted patients, Total All
    stops_nonadmitted  completed pathways for non-admitted patients, Total All
    """
    df = read_zip_csv(url, dtype=str)
    df = df[df["Treatment Function Code"].astype(str).str.upper() == "C_999"].copy()
    wk = [c for c in df.columns if re.fullmatch(r"Gt \d+ To \d+ Weeks SUM \d+", c)]
    lo = {c: int(re.match(r"Gt (\d+)", c).group(1)) for c in wk}
    num = [*wk, "Gt 104 Weeks SUM 1", "Total All"]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce").fillna(0)
    df["_bands"] = df[wk].sum(axis=1) + df["Gt 104 Weeks SUM 1"]
    df["_u18"] = df[[c for c in wk if lo[c] < 18]].sum(axis=1)
    df["_o52"] = df[[c for c in wk if lo[c] >= 52]].sum(axis=1) + df["Gt 104 Weeks SUM 1"]
    part = df["RTT Part Description"]
    key = ["Period", "Provider Org Code"]
    inc = df[part == "Incomplete Pathways"].groupby(key)[["_bands", "_u18", "_o52"]].sum()
    inc.columns = ["waiting_list", "within_18wk", "over_52wk"]
    out = [inc]
    for label, name in (("New RTT Periods", "new_rtt_periods"),
                        ("Completed Pathways For Admitted Patients", "stops_admitted"),
                        ("Completed Pathways For Non-Admitted Patients", "stops_nonadmitted")):
        out.append(df[part.str.startswith(label)].groupby(key)["Total All"].sum().rename(name))
    r = pd.concat(out, axis=1).reset_index()
    names = df.dropna(subset=["Provider Org Name"]).groupby("Provider Org Code")["Provider Org Name"].first()
    r.insert(2, "Provider Org Name", r["Provider Org Code"].map(names))
    r["specialty"] = "all"
    r["pct_within_18wk"] = 100 * r["within_18wk"] / r["waiting_list"].where(r["waiting_list"] > 0)
    return r


def dm01_month(url):
    """Provider totals. The extract carries one row per diagnostic test plus a TOTAL
    row per provider and commissioner; the TOTAL row is dropped before summing so
    that activity is not counted twice."""
    df = read_zip_csv(url)
    df = df[df["Diagnostic Tests"].astype(str).str.upper() != "TOTAL"]
    # group by code only: a missing organisation name must not drop the row
    g = df.groupby(["Period", "Provider Org Code"], as_index=False)[
        ["Total Activity", "Total WL", "13+ Weeks"]].sum()
    names = df.dropna(subset=["Provider Org Name"]).groupby("Provider Org Code")["Provider Org Name"].first()
    g.insert(2, "Provider Org Name", g["Provider Org Code"].map(names))
    return g.rename(columns={"Total Activity": "diag_activity", "Total WL": "diag_waiting_list",
                             "13+ Weeks": "diag_wait_13plus"})


def dm01_bytest(url, org="RBL"):
    """One provider's DM01 activity by diagnostic test and activity type."""
    df = read_zip_csv(url)
    df = df[df["Provider Org Code"] == org]
    cols = ["Total Activity", "Waiting List Activity", "Planned Activity", "Unscheduled Activity"]
    return df.groupby(["Period", "Diagnostic Tests"], as_index=False)[cols].sum()


def cwt_month(url):
    """Provider-level cancer waiting times: pathway counts and performance."""
    import io as _io
    df = pd.read_csv(_io.BytesIO(fetch(url)), low_memory=False)
    df = df[df["Basis"] == "Provider"].copy()
    m = re.search(r'/([A-Za-z]+)-(\d{4})-Monthly-Combined-CSV', url)
    df["Period"] = f"{m.group(1)}-{m.group(2)}" if m else url.split("/")[-1]
    keep = df["Cancer_Type"].isin(["ALL CANCERS", "Suspected brain/central nervous system tumours"])
    df = df[keep & df["Standard_or_Item"].isin(["FDS", "Urgent Suspected Cancer referral", "31-day", "62-day"])]
    g = df.groupby(["Period", "Org_Code", "Org_Name", "Standard_or_Item", "Cancer_Type"], dropna=False,
                   as_index=False)[["Total", "Within", "After"]].sum()
    g["performance"] = 100 * g["Within"] / g["Total"].replace(0, pd.NA)
    return g


def build_bytest(org="RBL"):
    from util import MON
    urls = [u for fy in ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"] for u in links("dm01", fy)]
    t = pd.concat([dm01_bytest(u, org) for u in urls], ignore_index=True)
    m = t["Period"].str.extract(r"DM01-([A-Za-z]+)-(\d{4})")
    t["date"] = pd.to_datetime(m[1] + "-" + m[0].str.upper().map(MON).astype(str) + "-01")
    t = t.sort_values("date").drop_duplicates(["date", "Diagnostic Tests"], keep="last")
    t.drop(columns="Period").to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out",
                                                 "wirral_dm01_bytest.csv"), index=False)


# ---------------------------------------------------------------------------
# Extended extractions (treatment function, commissioner, test, WLMDS)
# ---------------------------------------------------------------------------
RTT_MEASURES = ["inc", "u18", "o52", "incall", "unk", "new", "adm", "non", "dta"]
TREATED_ORGS = {"RJ1", "RJZ", "RJ2", "RBL"}


def _rtt_frame(url):
    df = read_zip_csv(url, dtype=str)
    df["Treatment Function Code"] = df["Treatment Function Code"].astype(str).str.upper()
    wk = [c for c in df.columns if re.fullmatch(r"Gt \d+ To \d+ Weeks SUM \d+", c)]
    lo = {c: int(re.match(r"Gt (\d+)", c).group(1)) for c in wk}
    numc = [*wk, "Gt 104 Weeks SUM 1", "Total All", "Patients with unknown clock start date"]
    df[numc] = df[numc].apply(pd.to_numeric, errors="coerce").fillna(0)
    df = df.copy()
    df["_bands"] = df[wk].sum(axis=1) + df["Gt 104 Weeks SUM 1"]
    df["_u18"] = df[[c for c in wk if lo[c] < 18]].sum(axis=1)
    df["_o52"] = df[[c for c in wk if lo[c] >= 52]].sum(axis=1) + df["Gt 104 Weeks SUM 1"]
    return df


def rtt_tfc_month(url):
    """Provider x treatment function measures from one RTT full extract.

    inc, u18, o52   incomplete pathways in week bands (all, up to 18, over 52 weeks)
    incall, unk     incomplete pathways Total All, and those with unknown clock start
    new, adm, non   new RTT periods, admitted and non-admitted completed pathways (Total All)
    dta             incomplete pathways with a decision to admit (Total All)
    C_999 rows are retained; for every provider they equal the sum of the other rows.
    """
    df = _rtt_frame(url)
    part = df["RTT Part Description"].astype(str)
    key = ["Period", "Provider Org Code", "Treatment Function Code"]
    inc = df[part == "Incomplete Pathways"].groupby(key).agg(
        inc=("_bands", "sum"), u18=("_u18", "sum"), o52=("_o52", "sum"),
        incall=("Total All", "sum"), unk=("Patients with unknown clock start date", "sum"))
    out = [inc]
    for label, name in (("New RTT Periods", "new"), ("Completed Pathways For Admitted", "adm"),
                        ("Completed Pathways For Non-Admitted", "non")):
        out.append(df[part.str.startswith(label)].groupby(key)["Total All"].sum().rename(name))
    out.append(df[part == "Incomplete Pathways with DTA"].groupby(key)["Total All"].sum().rename("dta"))
    r = pd.concat(out, axis=1).fillna(0).reset_index()
    return r.rename(columns={"Provider Org Code": "org", "Treatment Function Code": "tfc"})


def rtt_commissioner_month(url, orgs=TREATED_ORGS):
    """Incomplete pathways (week-band total) by commissioner for selected providers."""
    df = _rtt_frame(url)
    df = df[(df["RTT Part Description"] == "Incomplete Pathways") & (df["Treatment Function Code"] == "C_999")
            & df["Provider Org Code"].isin(orgs)]
    return (df.groupby(["Period", "Provider Org Code", "Commissioner Org Code"])["_bands"].sum()
              .rename("inc").reset_index()
              .rename(columns={"Provider Org Code": "org", "Commissioner Org Code": "commissioner"}))


def dm01_bytest_all(url):
    """Every organisation's DM01 activity by test, including the TOTAL row."""
    df = read_zip_csv(url)
    df["Diagnostic Tests"] = df["Diagnostic Tests"].astype(str).str.upper().str.strip()
    g = df.groupby(["Period", "Provider Org Code", "Diagnostic Tests"], as_index=False)["Total Activity"].sum()
    return g.rename(columns={"Provider Org Code": "org", "Diagnostic Tests": "test", "Total Activity": "activity"})


def wlmds_provider(url):
    """Provider rows (total waiting list, up to 18 weeks) from a WLMDS summary workbook."""
    xl = pd.ExcelFile(io.BytesIO(fetch(url)))
    sheet = [s for s in xl.sheet_names if s.lower().startswith("provider")][0]
    raw = xl.parse(sheet, header=None, dtype=str)
    period = raw[raw[1] == "Period:"][2].iloc[0]
    rows = raw[raw[1].astype(str).str.fullmatch(r"[A-Z0-9]{3,5}") & raw[4].astype(str).str.fullmatch(r"\d+")]
    out = pd.DataFrame({"period": period, "org": rows[1], "orgtype": rows[3],
                        "total_waiting_list": rows[4].astype(int), "up_to_18": rows[5].astype(int)})
    out.insert(0, "file", url.split("/")[-1])
    return out.reset_index(drop=True)


def build_extended():
    """Treatment-function, commissioner, by-test, original-release and WLMDS panels,
    from the files listed in out/data_manifest.csv (digests checked)."""
    import hashlib as _h
    from util import MON
    here = os.path.dirname(os.path.abspath(__file__))
    man = pd.read_csv(os.path.join(here, "out", "data_manifest.csv"))

    def checked(url, sha):
        b = fetch(url)
        if _h.sha256(b).hexdigest() != sha:
            raise ValueError(f"digest mismatch (upstream revision?): {url}")
        return url

    def rdate(p, prefix):
        m = re.match(prefix + r"-([A-Za-z]+)-(\d{4})", str(p))
        return pd.Timestamp(int(m.group(2)), MON[m.group(1).upper()], 1)

    cols = ["date", "org", "tfc", *RTT_MEASURES]
    for ds, name in (("rtt", "rtt_tfc_panel.csv.gz"), ("rtt_original_release", "rtt_tfc_original_release_oct23_mar24.csv.gz")):
        rows = man[man.dataset == ds]
        t = pd.concat([rtt_tfc_month(checked(u, s)) for u, s in zip(rows.url, rows.sha256)], ignore_index=True)
        t["date"] = t.Period.map(lambda p: rdate(p, "RTT"))
        t[cols].sort_values(["date", "org", "tfc"]).to_csv(os.path.join(here, "out", name), index=False)
    rows = man[man.dataset == "rtt"]
    c = pd.concat([rtt_commissioner_month(checked(u, s)) for u, s in zip(rows.url, rows.sha256)], ignore_index=True)
    c["date"] = c.Period.map(lambda p: rdate(p, "RTT"))
    c[["date", "org", "commissioner", "inc"]].sort_values(["org", "date", "commissioner"]).to_csv(
        os.path.join(here, "out", "rtt_commissioner_treated.csv"), index=False)
    rows = man[man.dataset == "dm01"]
    d = pd.concat([dm01_bytest_all(checked(u, s)) for u, s in zip(rows.url, rows.sha256)], ignore_index=True)
    d["date"] = d.Period.map(lambda p: rdate(p, "DM01"))
    d[["date", "org", "test", "activity"]].sort_values(["date", "org", "test"]).to_csv(
        os.path.join(here, "out", "dm01_bytest_panel.csv.gz"), index=False)
    rows = man[man.dataset == "wlmds_summary"]
    w = pd.concat([wlmds_provider(checked(u, s)) for u, s in zip(rows.url, rows.sha256)], ignore_index=True)
    w["week_ending"] = pd.to_datetime(w.period.str.replace("Week ending ", "", regex=False)
                                      .str.replace(r"\bSept\b", "Sep", regex=True), format="mixed", dayfirst=True).dt.date
    w[["file", "week_ending", "org", "orgtype", "total_waiting_list", "up_to_18"]].to_csv(
        os.path.join(here, "out", "wlmds_provider.csv"), index=False)


if __name__ == "__main__":
    if sys.argv[1] == "extended":
        build_extended()
        sys.exit(0)
    if sys.argv[1] == "dm01_bytest":
        build_bytest(sys.argv[2] if len(sys.argv) > 2 else "RBL")
        sys.exit(0)
    dataset = sys.argv[1]
    fys = sys.argv[2].split(",")
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    urls = [u for fy in fys for u in links(dataset, fy)]
    if limit:
        urls = urls[:limit]
    fn = {"rtt": rtt_month, "dm01": dm01_month, "cwt": cwt_month}[dataset]
    frames = []
    for i, u in enumerate(urls, 1):
        t0 = time.time()
        frames.append(fn(u))
        print(f"[{i}/{len(urls)}] {os.path.basename(u)[:55]:55s} {time.time()-t0:5.1f}s", flush=True)
    panel = pd.concat(frames, ignore_index=True)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", f"{dataset}_panel_{fys[0]}.csv")
    panel.to_csv(path, index=False)
    print("rows:", len(panel), "->", path)

