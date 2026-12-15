# Routine NHS indicators during two cyber disruptions

Analysis code and derived panels for a study of how routinely published NHS England
statistics behaved around two cyber incidents: the attack on the main clinical system
of Wirral University Teaching Hospital (25 November 2024) and the ransomware attack on
the Synnovis pathology partnership serving south-east London (3 June 2024). Outcomes
are monthly provider-level diagnostic activity (DM01), cancer Faster Diagnosis Standard
pathways, referral to treatment (RTT) starts, stops, incomplete pathways and derived
unreported removals, and the weekly Waiting List Minimum Data Set (WLMDS).

The manuscript is not part of this repository.

## Contents

| Path | Role |
|---|---|
| `harvest.py` | retrieval and parsing of RTT, DM01 and WLMDS files; trust-month and treatment-function panels (`harvest.py extended`) |
| `cwt_build.py` | cancer waiting times panel from the annual combined CSV files |
| `ods_map.py` | provider to integrated care board mapping (NHS Organisation Data Service) |
| `manifest.py` | source-file manifest with SHA-256 digests |
| `util.py` | panel loading and date handling |
| `scm.py` | synthetic control, permutation inference, ridge-augmented estimator |
| `eventstudy.py`, `fastes.py` | two-way fixed-effects event study and exhaustive randomisation inference |
| `supplier.py` | Synnovis analyses: donor-only randomisation inference, horizon-free statistics, trajectory adjustment, placebo dates, network groups, removals and decomposition, indicator timing, cancer timeliness, October 2023 discontinuity, receiving providers, other Epic go-lives, trust-level estimates |
| `wirral.py` | Wirral analyses: endoscopy exclusion, modality contributions, calendar checks, held-out fit, site attribution |
| `results.py`, `results2.py`, `extensions.py`, `dependency.py`, `countmodels.py`, `derived.py` | further result tables (`out/results_*.csv`) |
| `checks.py` | executable data checks and eligibility counts; the pipeline stops if a check fails |
| `make_figures.py`, `plotstyle.py` | figures |
| `run_all.sh` | full pipeline |
| `out/` | panels, source manifest, ICB map, transcribed weekly management information and result tables |
| `DATA.md` | sources, panel construction and checks |

## Running

```bash
python3 -m pip install -r requirements.txt
./run_all.sh            # from the panels in out/; figures are written to figures/
./run_all.sh --harvest  # rebuild the panels from the source files first
```

Rebuilding downloads the files listed in `out/data_manifest.csv` from england.nhs.uk.
Rows with status `browser` (original RTT releases and WLMDS summaries) are files that
england.nhs.uk serves only to interactive browser sessions; save them into the cache
(`HARVEST_CACHE`, default `cache/`) under the name given by `manifest.cache_path(url)`
before running `harvest.py extended`, which verifies each digest. NHS England revises
files in place; a rebuilt panel that differs from the one supplied indicates an
upstream revision.

Randomisation inference enumerates every admissible placebo group and is
deterministic; sampled steps use fixed seeds. Synthetic control weights are found by
projected gradient descent from a uniform start.

## Data

All inputs are open statistics published by NHS England and organisation reference
data from the NHS Organisation Data Service, available under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
The files in `out/` are aggregate provider-month tables derived from those
publications and contain no patient-level data. `out/synnovis_weekly_mi.csv` is
transcribed from the NHS England London weekly data page for the Synnovis incident.
Contains public sector information licensed under the Open Government Licence v3.0.

## Licence

Code: MIT (see `LICENSE`). Derived data in `out/`: Open Government Licence v3.0.

## Citation

See `CITATION.cff`. Archived releases: https://doi.org/10.5281/zenodo.25217126 (all versions).
