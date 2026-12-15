# Data sources, panels and checks

## Sources

| Collection | Publisher | Coverage | Files |
|---|---|---|---|
| Referral to treatment (RTT), full CSV extract | NHS England | April 2022 to March 2026 | 48 |
| RTT, original releases later revised | NHS England | October 2023 to March 2024 | 6 |
| Diagnostics (DM01), full extract | NHS England | April 2021 to March 2026 | 85 |
| Cancer waiting times, provider level, annual combined CSV | NHS England | April 2022 to May 2026 | 6 |
| Waiting List Minimum Data Set, summary workbooks | NHS England | April 2024 to September 2026 | 30 |
| Synnovis incident weekly management information (transcribed) | NHS England London | June to September 2024 | 1 page |
| Organisation reference data (ORD API) | NHS Organisation Data Service | retrieved December 2026 | n/a |

`out/data_manifest.csv` lists every source file with URL, size and SHA-256 digest.

## Panels

| File | Content |
|---|---|
| `rtt_panel_*.csv` | provider-month RTT measures from the all-specialty (`C_999`) rows |
| `rtt_tfc_panel.csv.gz` | provider by treatment function by month: incomplete pathways (`inc`, `u18`, `o52`, `incall`, `unk`), new periods (`new`), admitted (`adm`) and non-admitted (`non`) stops, decisions to admit (`dta`) |
| `rtt_tfc_original_release_oct23_mar24.csv.gz` | the same, from the original releases for October 2023 to March 2024 |
| `rtt_commissioner_treated.csv` | commissioner rows for the exposed trusts and Wirral |
| `dm01_panel_*.csv` | provider-month DM01 activity and waiting list |
| `dm01_bytest_panel.csv.gz` | provider by test by month, including the `TOTAL` row |
| `cwt_panel.csv` | provider-month cancer waiting times by standard and cancer type |
| `wlmds_provider.csv` | provider waiting list from each WLMDS summary workbook |
| `synnovis_weekly_mi.csv` | weekly postponements and pathology capacity, Synnovis incident |

**RTT.** Incomplete pathways are the sum of all week bands and the over-104-week column
(`inc`); `incall` is the `Total All` column, which adds pathways with an unknown clock
start (`unk`). New periods and stops use `Total All`. Week-band columns are read as text
and converted before summing.

**DM01.** Activity is the sum of the 15 test rows; the `TOTAL` row is kept separately.
The "-CDC" extracts contain community diagnostic centre sites only and do not overlap
with trust rows. Rows with a blank provider name are kept (an earlier version dropped
10 such provider-months). A zero month is treated as a missing return.

**Cancer waiting times.** Provider-basis rows summed over routes. The national summary
row is excluded; provider totals sum exactly to it.

**WLMDS.** Provider sheet of each summary workbook: total waiting list and pathways up
to 18 weeks for the week reported.

## Checks

`checks.py` runs the following and writes `out/checks_report.csv`:

- RTT `C_999` rows equal the sum of treatment-function rows for every provider, month and measure
- week bands plus unknown clock start equal `Total All`; sub-bands never exceed the total
- RTT incomplete pathways, March 2024: 7,568,737, the national total in the extract
- commissioner rows sum to the provider totals
- the analysis panel equals the `C_999` rows
- DM01 `TOTAL` equals the sum of tests, and the provider panel equals that sum
- manifest digests are well formed and unique, and cached files match them
- WLMDS provider totals agree with RTT incomplete pathways (monthly median ratio within 2%)

## Licence

Open Government Licence v3.0. Contains public sector information licensed under the
Open Government Licence v3.0.
