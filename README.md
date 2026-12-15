# Digital service disruption in routine NHS statistics

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25217126.svg)](https://doi.org/10.5281/zenodo.25217126)

Analysis code for a controlled case study of two cyber incidents in the English NHS:
the attack on the main clinical system of Wirral University Teaching Hospital
(25 November 2024) and the attack on the Synnovis pathology partnership serving
south-east London (3 June 2024). The analyses examine how each incident appears in
monthly provider-level statistics published by NHS England: diagnostic activity
(DM01), cancer Faster Diagnosis Standard pathway counts, and referral to treatment
(RTT) pathway starts, stops and incomplete pathways.

The manuscript is not part of this repository.

## Contents

| Path | Role |
|---|---|
| `harvest.py` | retrieval of the RTT and DM01 full extracts and construction of trust-month panels |
| `cwt_build.py` | cancer waiting times panel from the annual combined CSV files |
| `ods_map.py` | provider to integrated care board mapping from the NHS Organisation Data Service API |
| `manifest.py` | source-file manifest with SHA-256 digests |
| `util.py` | panel loading and date handling |
| `scm.py` | synthetic control, permutation inference, ridge-augmented estimator |
| `eventstudy.py` | two-way fixed-effects event study (reference implementation) |
| `fastes.py` | within-transformed event study and exhaustive randomisation inference |
| `countmodels.py`, `dependency.py` | negative binomial summaries of cancer pathway counts |
| `results.py`, `results2.py`, `extensions.py`, `derived.py` | regenerate every reported quantity into `out/results_*.csv` |
| `make_figures.py`, `plotstyle.py` | figures |
| `run_all.sh` | full pipeline |
| `out/` | constructed panels, source manifest, ICB map and result tables |
| `DATA.md` | sources, panel construction, checks against published totals |

## Running

```bash
python3 -m pip install -r requirements.txt
./run_all.sh            # from the panels in out/: about 25 minutes; figures are written to figures/
./run_all.sh --harvest  # rebuild the panels from the source files first
```

Rebuilding the panels downloads 139 files (509 MB) listed in `out/data_manifest.csv`
from england.nhs.uk. NHS England revises published files in place, so the manifest
records the URL, size and SHA-256 digest of every file used; a rebuilt panel that
differs from the one supplied here indicates an upstream revision. Downloads are
cached under `cache/` (not distributed).

Randomisation inference enumerates every admissible placebo group and is therefore
deterministic. The synthetic control weights are found by projected gradient descent
from a uniform start and are also deterministic.

## Data

All inputs are open statistics published by NHS England and organisation reference
data from the NHS Organisation Data Service, both available under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
The files in `out/` are aggregate trust-month tables derived from those publications.
They contain no patient-level data. Contains public sector information licensed under
the Open Government Licence v3.0.

## Licence

Code: MIT (see `LICENSE`). Derived data in `out/`: Open Government Licence v3.0.

## Citation

Lawson McLean A. Digital service disruption in routine NHS statistics: analysis code. Zenodo; 2026. https://doi.org/10.5281/zenodo.25217126

This concept DOI resolves to the latest version; each release also has its own version DOI on Zenodo. See also `CITATION.cff`.
