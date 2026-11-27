# Decision log

| # | Decision | Alternative | Reason |
|---|---|---|---|
| 1 | England and Wales, standard (category A) sales of D, S, T and F | One region; include category B | Category B covers repossessions, buy-to-lets identified by a mortgage, transfers to non-private buyers and type O; these are not comparable open-market sales |
| 2 | Exclude prices below £10,000 | Keep every price | 21 such sales in the data, down to £1; not plausible open-market prices for a house or flat |
| 3 | Fixed time windows by sale date, set before modelling | Random split | A random split lets a model learn from later sales of the same area and overstates accuracy |
| 4 | Final window (2026) held back until the chosen model is fixed | Score it alongside test | Keeps one untouched check; recent months are also incomplete because sales are still being registered |
| 5 | Median absolute % error and share within 10% and 20% as headline measures | MAPE | MAPE is dominated by a few very low recorded prices |
| 6 | Address fields dropped at staging | Keep full addresses | Not needed at postcode-area level, and the address data carries its own licence conditions |
| 7 | DuckDB for staging | pandas only | Three million rows staged in seconds with plain SQL |
| 8 | MLflow with a local SQLite store | File store | All runs in one queryable file in the repository folder, ignored by git |
| 9 | Area price levels at type, district, outward postcode and sector, each shrunk towards the wider area | One-hot postcodes | About 11,000 sectors; shrinkage keeps small areas stable |
| 10 | Out-of-fold area levels for fitting rows | Levels from all fitting rows | A row's own price inside its area level leaks the target, worst in small sectors |
| 11 | LightGBM with L1 loss on log price | L2 or Huber loss; ridge | Best on validation (16.3% against 16.6% for L2 and Huber, 16.9% for ridge); L1 on log price targets the median percentage error |
| 12 | No market-trend adjustment | Linear trend from the fitting window | Prices were nearly flat over the fitting window (+0.29% a year); the adjustment did not change validation error |
| 13 | Refit on training plus validation before scoring the test period | Keep the training-only fit | Uses the most recent data; settings were fixed on validation first, and the baseline is refitted the same way |
| 14 | District and county from a postcode lookup for scored rows | Use the recorded district | The service only receives a postcode, so evaluation uses the same lookup to avoid a gap between test and service |
| 15 | 80% range from LightGBM quantile models (10th, 90th percentiles) | Fixed percentage band | Width adapts to the area and type; coverage is measured on validation and test |
| 16 | Decline when the outward postcode has fewer than 5 sales of the type, or is unknown | Always estimate | Few local sales means the estimate rests on wider areas only; 0.1% of test sales affected |
| 17 | Complete Price Paid file, 1995 to present | Yearly files for recent years | Longest history for backtests across market phases; the 2023-2026 counts match the yearly files exactly |
| 18 | Energy Performance Certificates for floor area, rooms, built form, age band and energy rating | Location-only model | Size and condition drive price within a street; the certificate attributes are the public source for them |
| 19 | EPC address and postcode fields kept only in the ignored warehouse | Store them with outputs | They are not released under the Open Government Licence; they are needed only to match certificates to sales |
| 20 | Match within the postcode on identical house and flat numbers plus word overlap; certificates grouped by UPRN; ties left unmatched | Fuzzy match on whole address strings | Numbers separate flats in the same building; leaving ties unmatched favours precision. Property type agrees for 96.7% of matched flats and 98.9-99.8% of houses |
| 21 | Use the latest certificate lodged on or before the sale date | Latest certificate overall | A later certificate did not exist at the time of sale; using it would leak information |
| 22 | Review the fixed £10,000 price floor in week 2 | Keep it | It removes 3,817 sales in 1995 but under 50 a year after 2005; a floor that moves with prices may suit 30 years better |
| 23 | Repeat-sales house price index by region (Wales as one region), two-stage weighted, with a smoothness penalty, refitted at each origin from pairs completed before it | Official UK House Price Index | The official index is revised after publication; refitting from earlier pairs uses only what was known at the origin |
| 24 | Target is log price minus the regional log index in the sale month; scored sales are converted back with the last month before the origin | Nominal price with a time feature | Trees cannot extrapolate a trend; removing the index lets five years of sales be pooled, and no market change after the origin is forecast |
| 25 | Out-of-fold area levels with folds grouped by property | Folds by sale | Otherwise another sale of the same property, in another fold, feeds the row's own area level |
| 26 | Previous sale of the same property as a feature, in real terms, only when it is before the origin (scored sales) or before the sale (fitting sales) | Ignore sale history | A repeat sale's earlier price is strong local evidence; the cut-off keeps it to what was known |
| 27 | Rolling origins every six months: tuning 2016-01 to 2017-07, headline 2018-01 to 2025-07, final 2026-01 scored once | One fixed test window | Error is measured across market phases, including the 2020-21 stamp duty holiday and the 2022-23 rise in mortgage rates; model settings are chosen on tuning origins only |
| 28 | Index-adjusted area median (B1) and ridge regression fitted in every backtest | LightGBM alone | Shows what the tree model adds over a local median and over a linear model on the same features |
