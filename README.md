# Property Price Estimation Service with MLOps

Price estimates for houses and flats in England and Wales, built from HM Land Registry Price Paid Data, with fixed time-based evaluation, experiment tracking in MLflow, and a service to follow.

**Status:** in development. Data staging and baselines are in place; models, the API and deployment are next.

## Data

HM Land Registry Price Paid Data, yearly files for 2023 to 2026 (2026 to September), downloaded by `python -m property_price download`. File sizes and SHA-256 hashes of the snapshot used are in [outputs/data_manifest.csv](outputs/data_manifest.csv). Raw files are not stored in the repository.

Kept: standard sales (category A) of detached, semi-detached and terraced houses and flats with a postcode and a price of at least £10,000. Every excluded row is counted by reason in [outputs/exclusions.csv](outputs/exclusions.csv), and the checks on the staged data are in [outputs/data_checks.csv](outputs/data_checks.csv). Street addresses are not kept; locations are used at postcode-area level.

## Evaluation windows

Fixed before any model was trained, by sale date:

| Window | Dates | Use |
|---|---|---|
| Train | Jan 2023 to Dec 2024 | Fitting |
| Validation | Jan 2025 to Jun 2025 | Model choice |
| Test | Jul 2025 to Dec 2025 | Reported result |
| Final | Jan 2026 to Sep 2026 | One last check, and monitoring |

Baseline results on validation and test are in [outputs/baseline_results.csv](outputs/baseline_results.csv).

## Run it

Windows PowerShell, Python 3.13:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m property_price all     # download, build, baselines
pytest
```

## Licence and attribution

Code: MIT licence. Contains HM Land Registry data © Crown copyright and database right 2021. This data is licensed under the Open Government Licence v3.0.
