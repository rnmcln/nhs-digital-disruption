# Data sources, panels and checks

## Sources

| Collection | Publisher | Coverage | Files |
|---|---|---|---|
| Referral to treatment (RTT), full CSV extract | NHS England | April 2022 to March 2026 | 48 |
| Diagnostics (DM01), full extract | NHS England | April 2021 to March 2026 | 85 |
| Cancer waiting times, provider level, annual combined CSV | NHS England | April 2022 to May 2026 | 6 |
| Organisation reference data (ORD API) | NHS Organisation Data Service | retrieved December 2026 | n/a |

`out/data_manifest.csv` lists every source file with URL, size and SHA-256 digest.
NHS England revises files in place, so the digests identify the snapshot analysed.

## Panel construction

**RTT** (`harvest.py rtt_month`). One row per provider and month, from the rows for
treatment function `C_999` (all specialties). The extract also contains one row per
treatment function; these sum exactly to the `C_999` row, so only one set is used.
Week-band columns are read as text and converted to numbers before summing.

- `waiting_list`: incomplete pathways, sum of all week bands and the over-104-week column
- `within_18wk`: incomplete pathways waiting up to 18 weeks
- `over_52wk`: incomplete pathways waiting more than 52 weeks
- `new_rtt_periods`, `stops_admitted`, `stops_nonadmitted`: `Total All` of the corresponding parts

**DM01** (`harvest.py dm01_month`). Total activity, total waiting list and 13+ week waits
per provider and month. The extract carries one row per diagnostic test and a `TOTAL`
row; the `TOTAL` row is excluded before summing. The "-CDC" extracts contain community
diagnostic centre sites only and do not overlap with trust rows.

**Cancer waiting times** (`cwt_build.py`). Provider-basis rows, Faster Diagnosis Standard
and other standards, summed over routes. The national summary row (organisation code
`Total`) is excluded by the three-character organisation code filter; provider totals
sum exactly to it in every month.

## Checks against published figures

- RTT, March 2024: 7,568,737 incomplete pathways across providers, equal to the national
  total in the source file; new RTT periods and completed pathways match the
  `C_999` rows exactly.
- RTT: for every provider-month the `C_999` incomplete total equals the sum over
  treatment functions.
- DM01: the `TOTAL` row equals the sum of the 15 test rows in every provider-month.
- DM01, Wirral University Teaching Hospital: panel totals equal the sum of the
  by-test file (`out/wirral_dm01_bytest.csv`) in all 60 months.

## Corrections relative to earlier panel versions

Earlier panel versions summed the DM01 `TOTAL` row together with the test rows, which
doubled every DM01 count, and summed RTT `C_999` rows together with treatment-function
rows while parsing some week-band columns inconsistently, so that RTT values were
doubled for most provider-months and single or partly counted for others. Both panels
were rebuilt from the pinned source files (all digests verified). DM01 proportional
results, weights, test statistics and p-values are unchanged by the DM01 correction;
absolute DM01 counts are halved. RTT results were re-estimated on the rebuilt panel.

## Licence

Open Government Licence v3.0. Contains public sector information licensed under the
Open Government Licence v3.0.
