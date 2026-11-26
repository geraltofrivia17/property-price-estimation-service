# Property Price Estimation Service with MLOps

Price estimates for houses and flats in England and Wales from HM Land Registry Price Paid Data: a LightGBM model on postcode-area price levels, tested on later sales than it learned from, tracked in MLflow and served through a FastAPI service that gives an estimate, an 80% range, or a reasoned refusal.

**Status:** model, evaluation and local service complete; container and cloud deployment in progress.

## Results

Fitted on sales from January 2023 to June 2025 (1,871,459 sales) and scored once on the held-out test period, July 2025 to December 2025 (423,552 sales).

| Test period | Median absolute % error | Within 10% | Within 20% | Mean absolute error |
|---|---:|---:|---:|---:|
| Area-median baseline (postcode area and type) | 17.9% | 30.2% | 54.6% | £99,102 |
| LightGBM | **16.6%** | **32.2%** | **57.9%** | **£92,100** |
| LightGBM, South Yorkshire | 17.3% | 31.1% | 56.5% | £54,794 |

- **Price range:** 78.9% of test sales fell inside the 80% range (validation 79.3%). The range is wide (median width 65.3% of the price) because the data holds no floor area, rooms or condition.
- **Refusals:** the service declines postcode areas with fewer than 5 sales of the property type; that affected 0.1% of test sales.
- **Bias:** median signed error -2.5%: prices in the test period were slightly higher than the fitting period suggests.
- Model choice used the validation period only (Jan to Jun 2025): LightGBM 16.3%, ridge regression 16.9%, area-median baseline 17.7%. Results by property type are in [outputs/model_results.csv](outputs/model_results.csv).

## How it works

```
gov.uk yearly CSVs -> download (SHA-256 manifest) -> DuckDB staging (exclusion log, data checks)
  -> area price levels (out-of-fold for fitting rows) -> baselines, ridge, LightGBM, quantile models
  -> MLflow (parameters, metrics, model bundle) -> FastAPI service (/estimate, /model-info, web page)
```

- **No leakage:** time windows were fixed before modelling. Area price levels for fitting rows are computed out of fold, so a sale never sees its own price; scored rows and service requests use the same `encode` function on fitting-window tables.
- **Location levels:** mean log price by property type, district, outward postcode and postcode sector, each shrunk towards the wider area when sales are few.
- **Ranges:** separate LightGBM quantile models for the 10th and 90th percentiles; coverage is measured, not assumed.

## Data

3,244,237 rows in the yearly files for 2023 to 2026 (2026 to September); 2,687,366 standard sales kept. Excluded: 556,285 category B sales, 565 without a postcode, 21 below £10,000. All 8 data checks pass ([outputs/data_checks.csv](outputs/data_checks.csv)). The snapshot's hashes are in [outputs/data_manifest.csv](outputs/data_manifest.csv). Street addresses are dropped at staging. The 2026 sales are held back for a final check and monitoring.

## Run it

Windows PowerShell, Python 3.13:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m property_price all       # download, build, baselines, train, report
python -m property_price serve     # http://127.0.0.1:8000
pytest
```

```http
POST /estimate  {"postcode": "S10 2TN", "property_type": "T", "tenure": "freehold", "new_build": false}
```

## Limitations

- Estimates use location, type, tenure, new build and month only; two neighbouring houses of different size get the same estimate.
- Evaluation uses today's published data, which includes later corrections; recent months are incomplete because sales are still being registered.
- Not a valuation and not suitable for lending or legal decisions.

## Licence and attribution

Code: MIT licence. Contains HM Land Registry data © Crown copyright and database right 2021. This data is licensed under the Open Government Licence v3.0.
