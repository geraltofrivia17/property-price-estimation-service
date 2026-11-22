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
