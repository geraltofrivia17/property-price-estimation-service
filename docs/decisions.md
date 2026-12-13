# Decision log

Each decision with the main alternative considered and the reason. Numbers are measured in this
repository's outputs. Earlier choices that were replaced are listed at the end.

## Data

| # | Decision | Alternative | Reason |
|---|---|---|---|
| 1 | England and Wales, standard (category A) sales of detached, semi-detached, terraced houses and flats | One region; include category B | Category B covers repossessions, buy-to-lets identified by a mortgage, transfers to non-private buyers and property type "Other"; these are not comparable open-market sales (1,859,636 excluded) |
| 2 | Complete Price Paid file, 1995 to present | Yearly files for recent years | Longest history for backtests across market phases; the 2023-2026 counts match the yearly files exactly |
| 3 | Exclude prices below £10,000, a fixed floor | A floor relative to each year's median | 24,697 sales removed, 3,817 of them in 1995 and under 50 a year after 2005; the earliest fitting window starts in 2011, so a moving floor would change only the oldest index pairs |
| 4 | DuckDB for staging and matching | pandas only | 31.7 million sales and 30.5 million certificates processed with plain SQL on one PC |
| 5 | Price Paid address fields kept only in a private warehouse table | Keep them with the sales | Needed only to match certificates; outputs and the model bundle hold no addresses |
| 6 | Energy Performance Certificates for floor area, rooms, built form, age band, energy rating and floor level | Location-only model | Size and condition drive price within a street; the certificates are the public source |
| 7 | EPC address and postcode fields kept only in the ignored warehouse | Store them with outputs | They are not released under the Open Government Licence; they are needed only for matching |
| 8 | Match within the postcode on identical house and flat numbers plus word overlap; certificates grouped by UPRN; ties left unmatched | Fuzzy match on whole address strings | Numbers separate flats in the same building; leaving ties unmatched favours precision. Property type agrees for 96.7% of matched flats and 98.9-99.8% of houses |
| 9 | Use the latest certificate lodged on or before the sale date | Latest certificate overall | A later certificate did not exist at the time of the sale |
| 10 | ONS Postcode Directory for coordinates, LSOA/MSOA, rural-urban class and deprivation (ranked within each country) | Postcode text only | Fine-grained areas and position; 99.99-100% of sale postcodes found |

## Model and evaluation

| # | Decision | Alternative | Reason |
|---|---|---|---|
| 11 | Repeat-sales house price index by region (Wales as one region), two-stage weighted, with a smoothness penalty, refitted at each origin from pairs completed before it | Official UK House Price Index | The official index is revised after publication; refitting from earlier pairs uses only what was known at the origin. 12-month changes correlate 0.97-0.99 with the official index by region |
| 12 | Target is log price minus the regional log index in the sale month; scored sales are converted back with the last month before the origin | Nominal price with a time feature | Trees cannot extrapolate a trend; removing the index lets five years of sales be pooled, and no market change after the origin is forecast |
| 13 | Shrunken area price levels from district down to postcode, overall and by property type, and price per square metre | One-hot areas | 2.4 million postcodes in England and Wales; shrinkage towards the wider area keeps small areas stable |
| 14 | Out-of-fold area levels for fitting rows, folds grouped by property | Levels from all fitting rows; folds by sale | A row's own price, or another sale of the same property, inside its area level leaks the target |
| 15 | Previous sale of the same property as a feature, in real terms, only when it is before the origin (scored sales) or before the sale (fitting sales) | Ignore sale history | Strong local evidence for repeat sales; the cut-off keeps it to what was known |
| 16 | A scored sale's own energy certificate may be lodged after the origin (but on or before the sale) | Only certificates lodged before the origin | The certificate describes the property being valued, which the service receives as input; area levels, index and previous sales still stop at the origin |
| 17 | LightGBM with L1 loss on the real log price | L2 or Huber loss | L1 on log price targets the median percentage error; it was best when compared in the first version of the project |
| 18 | Median absolute % error and share within 10% and 20% as headline measures | MAPE | MAPE is dominated by a few very low recorded prices; it is still reported |
| 19 | Rolling origins every six months: tuning 2016-01 to 2017-07, headline 2018-01 to 2025-07, final 2026-01 scored once | One fixed test window | Error is measured across market phases, including the 2020-21 stamp duty holiday and the 2022-23 rise in mortgage rates; the order of periods is enforced when settings load, and the final stage refuses to run twice |
| 20 | Index-adjusted area median (B1) and ridge regression fitted in every backtest | LightGBM alone | Shows what the tree model adds over a local median and over a linear model on the same features |
| 21 | LightGBM settings chosen with Optuna (TPE, seeded) on the last tuning origin, trees by early stopping; the hand-set defaults are the first trial | Tune on the headline origins | Headline results stay untouched by the choice; pooled over the four tuning origins, error fell from 8.34% to 8.20%, and it fell at each of the three origins not used in the search (2016-01: 8.78% to 8.64%; 2016-07: 8.37% to 8.23%; 2017-01: 8.23% to 8.06%) |
| 22 | 80% ranges by conformalised quantile regression, calibrated on the six months before each origin against the index of the month before them, separately by property type | Raw LightGBM quantile models | Raw quantiles covered 76.2% in the headline backtest; calibration on recent sales, as if from an earlier origin, includes the market movement that scored sales face (79.0%) |
| 23 | Decline only for an unknown postcode or an outward postcode with no sales in five years | Refuse when the postcode sector has few sales | Sales in sectors with no sales in the previous five years (0.02% of headline sales) had 12.2% median absolute error and 77.5% range coverage, against 7.6% and 79.1% for sectors with 300 or more; the range stays honest |
| 33 | Publication-delay replay as a separate check, at all 16 headline origins: sales hidden as HM Land Registry had not yet published them, with delays measured by comparing two dated downloads of the Price Paid files (22 November and 12 December 2026, holding sales to September and October 2026), plus a version with the delays doubled; the headline table stays the as-published backtest | Replace the headline with the replay, or model one fixed delay | One comparison of two releases gives the delay profile, not its history, so the headline keeps the method it was chosen with, and the replay brackets it. The replay reproduced the headline on the same sales (7.72% median absolute error, 79.0% coverage); with measured delays 8.01% and 78.5%, doubled 8.08%. New builds, which take 9 to 12 months to appear, moved most: 5.75% to 7.18% |

## Operations

| # | Decision | Alternative | Reason |
|---|---|---|---|
| 24 | MLflow with a local SQLite store: one parent run per backtest stage, a nested run per origin | File store | All runs in one queryable file, ignored by git |
| 25 | Serving bundle of point and range models, a DuckDB lookup file and metadata; features built by the same functions as the backtest | Re-implement the features in the service | One code path; a test checks that served area features equal the training tables. Lookups query the file instead of loading every table |
| 26 | Promotion gate: backtested error no worse than the champion's plus 0.1 points, range coverage 77-83%, smoke test in every region | Deploy every retrained model | A retrain that is worse, or whose ranges are badly calibrated, cannot reach the service unnoticed |
| 27 | AWS Lambda container image with a function URL, through the Lambda Web Adapter | EC2, ECS or App Runner | Scales to zero, so an idle demo uses no compute; the same image runs locally and in CI |
| 28 | GitHub Actions deploys through OpenID Connect to a role limited to this repository's production environment, matched on the immutable owner and repository IDs in the token subject | Access keys stored as secrets | No long-lived credentials exist to leak; a deleted and re-created repository with the same name cannot assume the role |
| 29 | Monitoring on newly registered sales: error and range coverage against the backtest, and PSI of key inputs and the prediction, by month | Input drift only | Sale prices arrive with a lag, so the true error can be measured; drift explains why it moved. The first run flagged the new-build share, which falls because new builds are registered later |
| 30 | The deploy build takes the Lambda Web Adapter through an ECR pull-through cache for public ECR | Pull from public ECR on every build | GitHub's shared runners hit public ECR's anonymous download limit (HTTP 429) on the first deploy build; the cache fetches the image once from inside AWS |
| 31 | The explanation (TreeSHAP over 3,995 trees) is computed over chunks of trees in parallel threads and summed; Lambda memory set to 3008 MB, the cap for a new account, for 2 vCPUs | One whole-model call per request | For one request the explanation took 2.4 s of a 2.5 s estimate on a desktop CPU. SHAP values add up over trees, so the split result is the same up to rounding (largest difference 2.5e-14), and it took 1.27 s on 2 cores and 0.53 s on 6. On a newly loaded model the first parallel call came out wrong (on Lambda, each new instance's first explanation showed a baseline of £0), so each chunk is run once in turn before threads are used, and a split result that does not add up to the prediction is replaced by a whole-model call |
| 32 | The deployed image carries the code and the bundle version only; each new Lambda instance downloads the packed bundle from S3 into /tmp | The bundle inside the image | Reading the 560 MB bundle from the container image took 16.7 to 67.0 s per new instance on Lambda (the image is fetched lazily), against under 2 s to load the same files from a local disk |

## Replaced

| Earlier choice | Replaced by |
|---|---|
| Yearly files 2023-2026 with fixed train, validation and test windows | 2, 19 |
| Area levels at district, outward and sector only; no property attributes | 6, 13 |
| No market adjustment (prices were nearly flat in 2023-2025) | 11, 12 |
| Raw quantile ranges | 22 |
| Decline when the outward postcode has fewer than 5 sales of the type | 23 |
