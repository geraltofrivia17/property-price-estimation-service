# Property Price Estimation Service with MLOps

[![ci](https://github.com/geraltofrivia17/property-price-estimation-service/actions/workflows/ci.yml/badge.svg)](https://github.com/geraltofrivia17/property-price-estimation-service/actions/workflows/ci.yml)

Sale-price estimates for houses and flats in England and Wales, built from every HM Land Registry sale since 1995 (29,804,281 standard sales), joined to 30,529,452 Energy Performance Certificates and ONS postcode geography. The model is tested the way it would be used: fitted on the past, scored on sales that happened afterwards, at 16 points in time from 2018-01 to 2025-07. It is tracked and registered in MLflow, promoted only through a gate, served by a FastAPI service with calibrated 80% ranges and per-request explanations, deployed to AWS Lambda as a container image with Terraform and a GitHub Actions workflow (OpenID Connect, no stored keys), and has a monitoring command for error and input drift on newly registered sales (run once so far, as a backfill).

**Status:** deployed on 2026-11-28 to AWS Lambda (eu-north-1, 3008 MB, container image): https://jfcpjqiftcr62a4kgyxzm5hl5e0tkmeg.lambda-url.eu-north-1.on.aws/ (bundle `2026-10-20261128T110418Z`). Measured on 2026-11-28: estimates took 1.7 to 3.3 s on a warm instance (most of it the explanation); a new instance took 8 to 29 s to start and load the model, of which fetching and loading the bundle from S3 took 5.4 to 11.4 s. Last deployed on 2026-12-12 (deploy run 14, commit f7e6e87), with the same model bundle. Since 12 December 2026 a scheduled call every 5 minutes keeps one instance loaded. Single first-estimate requests (one observation each, not averages): 13.27 s on 12 December before the warm-up, 3.03 s on 12 December after it, and 3.25 s on a check on 13 December. Simultaneous visitors can still start new instances: in the same tests, two of four estimates sent at once took 16 to 31 s.

## Results

Rolling-origin backtest: at each origin the models are fitted on the five years of sales before it and score every sale in the six months after it, using only what was known at the origin (house price index, area price levels and previous sales). Pooled over 6,763,460 scored sales:

| Model | Median absolute % error | Within 10% | Within 20% | Median signed error |
|---|---:|---:|---:|---:|
| Area median by outward postcode and type, index-adjusted (B1) | 18.3% | 29.5% | 53.6% | 0.0% |
| Ridge regression, same features as LightGBM | 10.5% | 47.9% | 76.9% | -0.8% |
| **LightGBM** | **7.7%** | **60.3%** | **85.1%** | -0.5% |

![Line chart of median absolute percentage error at each backtest origin from 2018 to 2025: LightGBM is lowest throughout, ridge regression next and the area median highest, and all three lines stay nearly flat](docs/images/backtest_by_origin.png)

- **Across time:** LightGBM's error ranged from 7.4% to 8.2% by origin (worst: 2022-01).
- **80% price range:** 79.0% of sales fell inside it (9.9% below, 11.1% above; 77.4% to 80.2% by origin); median width 32.0% of the estimate. Raw LightGBM quantile models covered 76.2%; conformal calibration over time (CQR) closes the gap.
- **Groups (LightGBM):** South Yorkshire 8.5% (149,057 sales); flats 9.1%; new builds 5.8%; sales with a previous sale of the same property 7.2%; sales with no matched energy certificate 16.0% (308,181 sales). Full tables: [outputs/backtest_headline_pooled.csv](outputs/backtest_headline_pooled.csv), by origin and region in [outputs/backtest_headline_results.csv](outputs/backtest_headline_results.csv).
- **Model settings** were chosen with Optuna (16 trials) on the 2017-07 tuning origin, then checked on all four tuning origins before the headline period, never on the results above: median absolute error on those four origins 8.34% with the starting settings, 8.20% tuned (927 leaves, 3995 trees).
- **Publication delay:** the backtest above uses today's data. As a check it was rerun at each of the 16 origins on a simulation of the data available on that date: which sales HM Land Registry would have published by then, using publication delays estimated from two dated releases (archived past releases were not used). Error rose from 7.72% (all sales as published today, same sales) to 8.01%, and to 8.08% with the delays doubled; range coverage fell from 79.0% to 78.5%. Hiding only the month before each origin, which no release had covered yet, gave 7.87%. New builds changed most (5.8% to 7.2%), because they take 9 to 12 months to appear. Full tables: [outputs/replay_summary.csv](outputs/replay_summary.csv).
- **Final check:** Scored once after everything above was fixed: sales from January to June 2026 (282,630 sales), median absolute error 7.5%, 85.5% within 20%, range coverage 79.1%.
- **Model registry:** Bundle `2026-10-20261128T110418Z` is registered version 1 and the current **champion**.
- **Monitoring:** A bundle trained on sales before 2026-04 scored 244,489 later sales over 6 months: median absolute error 7.3%, range coverage 79.2%, status **alert**. Every flag is the share of new builds among registered sales (0.2% in 2026-04, 0.0% in 2026-09, against 5.3% in the bundle's last 12 months of fitting sales): new builds are registered later than other sales, so the newest months under-count them. Error and coverage stayed on target, so it reflects data timing, not model decay.

## How it works

```mermaid
flowchart LR
  A[HM Land Registry<br/>Price Paid, 1995-] --> S[DuckDB staging<br/>exclusion log, checks]
  B[EPC certificates] --> M[Address matching<br/>certificate before sale]
  C[ONS Postcode Directory] --> G[Postcode geography]
  S --> M --> T[Modelling table]
  G --> T
  T --> H[Repeat-sales<br/>price index]
  T --> F[Feature frames<br/>per origin]
  H --> F
  F --> BT[Rolling backtest<br/>B1, ridge, LightGBM, CQR]
  BT --> R[MLflow runs]
  F --> P[Production bundle]
  P --> RG[Registry + gate]
  RG --> D[Container image<br/>GitHub Actions]
  D --> L[AWS Lambda<br/>function URL]
  RG --> S3[(Bundle in S3)]
  S3 --> L
  P --> MO[Monitoring<br/>error and PSI]
```

- **Market movement:** a repeat-sales house price index (Case-Shiller weighting, smoothness penalty) is refitted at each origin from pairs completed before it, by region. The model predicts the price in real terms and converts back at the last month before the origin, so it never sees the future of the market. Checked against the official UK House Price Index: correlation of 12-month changes 0.97 to 0.99 by region, mean difference 0.6 to 1.6 points.
- **Location:** shrunken mean real prices for district, outward postcode, sector, MSOA, LSOA and postcode, overall and by property type, plus price per square metre, all computed out of fold for fitting rows (folds grouped by property) so a sale never informs its own level.
- **The property:** floor area, rooms, age band, built form, energy rating and floor level from the latest certificate lodged on or before the sale; the previous sale of the same property in real terms.
- **One feature path:** the service builds features with the same functions as the backtest; a test checks that served area features equal the training tables.

![Three panels, London, Yorkshire and The Humber, and Wales, each plotting the 12-month price change from this project's repeat-sales index and from the official UK House Price Index since 1996; the two lines follow each other closely through the 2008-09 fall and the 2021 rise](docs/images/hpi_check.png)

## Data

| Source | Use | Measured |
|---|---|---|
| [HM Land Registry Price Paid Data](https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads), complete file | sales and prices | 31,702,685 rows, 1995 to 2026; 29,804,281 kept after excluding 1,859,636 category B sales, 24,697 below £10,000 and 14,071 without a postcode; 9 data checks pass |
| [Energy Performance Certificates](https://get-energy-performance-data.communities.gov.uk/), domestic | property attributes | 30,529,452 certificates; certificate lodged before the sale found for 95-97% of sales from 2019; property type agrees for 96.7% of flats and 98.9-99.8% of houses |
| [ONS Postcode Directory](https://geoportal.statistics.gov.uk/), August 2026 | geography, deprivation | at least 99.99% of sale postcodes found in every year |
| [UK House Price Index](https://www.gov.uk/government/collections/uk-house-price-index-reports) | check of the index only | 10 regions, 1995 to 2026 |

15,798,723 distinct properties. Addresses from Price Paid and EPC data are used only for matching inside the ignored warehouse and never published; outputs hold aggregates only. File hashes are recorded at download.

## Service

```http
POST /estimate
{"postcode": "S10 2TN", "property_type": "T", "tenure": "freehold", "floor_area": 92, "energy_rating": "D"}
```

Returns the estimate, an 80% range, the effect of each group of inputs against a baseline (a multiplicative breakdown from LightGBM's SHAP values), the number of sales in the postcode sector, whether the postcode has been retired, and the model version; or a reasoned refusal (unknown postcode, no local sales, or a previous sale that is incomplete, before 1995 or after the model's data ends). Also `/health`, `/ready`, `/model-info`, `/metrics` (Prometheus text) and a web form at `/`. Requests are logged as JSON lines with the outward postcode only.

## MLOps

- **Tracking:** every backtest is an MLflow parent run with one nested run per origin; tuning trials are logged too.
- **Registry and gate:** `register` adds the bundle as a new version of `property-price-estimator` and makes it the champion only if its backtested error is no worse than the current champion's (0.1 point tolerance), range coverage is 77-83%, and a smoke test passes in every region; otherwise it stays a challenger.
- **CI:** lint, format and tests on every push, then a job that trains a bundle on simulated data, builds the container image and calls the running service.
- **Deployment:** [infra/terraform](infra/terraform) (ECR, S3, Lambda function URL, IAM role for GitHub OpenID Connect, alarms, a cost budget); the deploy workflow builds an image that names the champion bundle (each new Lambda instance fetches the bundle from S3), updates the function, checks the live service and rolls back if the check fails.
- **Monitoring:** `monitor` scores sales registered after a bundle's origin; it reports error and range coverage by month against the backtest, and population stability of key inputs and of the prediction. See [docs/runbook.md](docs/runbook.md).

## Run it

Windows PowerShell, Python 3.13, about 16 GB of RAM for the full data:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[train,dev]"
python -m property_price download; python -m property_price build
python -m property_price epc; python -m property_price match
python -m property_price geo; python -m property_price base
python -m property_price backtest --stage headline
python -m property_price train; python -m property_price register
python -m property_price serve        # http://127.0.0.1:8000
pytest
```

The EPC bulk file needs a free GOV.UK One Login account; the ONS Postcode Directory is a direct download. Decisions and the alternatives considered are in [docs/decisions.md](docs/decisions.md).

## Limitations

- Not a valuation: condition, renovation, plot size and views are not in the data, and certificates can be years old.
- Estimates are at the price level of the latest complete month; the newest months are still being registered by HM Land Registry, so the latest index values carry more uncertainty.
- Category B sales (repossessions, buy-to-let and company sales) are excluded; estimates describe standard open-market sales.
- The headline evaluation uses today's published data. The publication-delay replay above estimates the effect of sales registered late; later corrections to published records (1,147 of 1,537,197 records in the 2025 and 2026 files changed between the two dated releases) are not replayed.

## Licence and attribution

Code: MIT.

- Contains HM Land Registry data © Crown copyright and database right 2021. This data is licensed under the Open Government Licence v3.0.
- Contains OS data © Crown copyright and database right 2026. Contains Royal Mail data © Royal Mail copyright and database right 2026. Source: Office for National Statistics licensed under the Open Government Licence v.3.0.
- Energy Performance of Buildings Data, England and Wales: certificate data used under the Open Government Licence v3.0. Address and postcode fields, which that licence does not cover, are used only for matching on the author's machine and are not published.
