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
