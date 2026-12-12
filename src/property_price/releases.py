"""Compare two dated HM Land Registry releases to measure publication delay and revisions.

Each release folder (data/raw/releases/<download date>/) holds yearly Price Paid files as they
stood on that date. Comparing two releases gives:
- the records added, deleted and changed between them, and which fields changed;
- how complete each sale month was in the earlier release (`completeness.csv`), by age in months
  since the latest sale month that release covered, for existing homes and new builds.

Only standard sales (category A) of houses and flats are counted, as in the model base.

Two estimates of completeness are reported, because each has a weakness:
- ratio: count in the earlier release divided by count in the later one. The later release is
  itself incomplete for recent months, so this overstates completeness where both are far from
  final, which is the case for new builds.
- share: a month's new-build share in the later release divided by the typical share in months
  13 or more months old (treated as complete). It assumes the new-build share of sales is stable.
The profile used by the replay takes `ratio` for existing homes and `share` for new builds.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

PPD_COLUMNS = [
    "transaction_id",
    "price",
    "date_of_transfer",
    "postcode",
    "property_type",
    "old_new",
    "duration",
    "paon",
    "saon",
    "street",
    "locality",
    "town",
    "district",
    "county",
    "ppd_category",
    "record_status",
]
COMPARED = PPD_COLUMNS[1:14]
MATURE_AGE = 13


def _files(folder: Path) -> list[str]:
    files = sorted(str(p) for p in Path(folder).glob("pp-[0-9][0-9][0-9][0-9].csv"))
    if not files:
        raise FileNotFoundError(f"no yearly Price Paid files in {folder}")
    return files


def _relation(con: duckdb.DuckDBPyConnection, name: str, folder: Path) -> None:
    cols = ", ".join(f"'{c}': 'VARCHAR'" for c in PPD_COLUMNS)
    con.execute(
        f"""CREATE TABLE {name} AS
        SELECT *, strftime(CAST(date_of_transfer AS TIMESTAMP), '%Y-%m') AS sale_month
        FROM read_csv(?, header = false, columns = {{{cols}}})""",
        [_files(folder)],
    )


def month_index(month: str) -> int:
    year, m = month.split("-")
    return int(year) * 12 + int(m) - 1


def compare(old: Path, new: Path) -> dict[str, pd.DataFrame]:
    con = duckdb.connect()
    _relation(con, "old", old)
    _relation(con, "new", new)
    diff = " OR ".join(f"o.{c} IS DISTINCT FROM n.{c}" for c in COMPARED)
    summary = con.execute(
        f"""SELECT
            (SELECT count(*) FROM old) AS old_records,
            (SELECT count(*) FROM new) AS new_records,
            (SELECT count(*) FROM new n ANTI JOIN old o USING (transaction_id)) AS added,
            (SELECT count(*) FROM old o ANTI JOIN new n USING (transaction_id)) AS removed,
            (SELECT count(*) FROM old o JOIN new n USING (transaction_id) WHERE {diff}) AS changed,
            (SELECT max(sale_month) FROM old) AS old_latest_month,
            (SELECT max(sale_month) FROM new) AS new_latest_month"""
    ).df()
    fields = con.execute(
        " UNION ALL ".join(
            f"""SELECT '{c}' AS field, count(*) AS records FROM old o JOIN new n
            USING (transaction_id) WHERE o.{c} IS DISTINCT FROM n.{c}"""
            for c in COMPARED
        )
    ).df()
    fields = fields[fields["records"] > 0].sort_values("records", ascending=False)
    eligible = "ppd_category = 'A' AND property_type IN ('D', 'S', 'T', 'F')"
    counts = con.execute(
        f"""WITH o AS (SELECT sale_month, old_new, count(*) AS n FROM old WHERE {eligible}
                       GROUP BY ALL),
                 n AS (SELECT sale_month, old_new, count(*) AS n FROM new WHERE {eligible}
                       GROUP BY ALL)
        SELECT n.sale_month, n.old_new, coalesce(o.n, 0) AS old_count, n.n AS new_count
        FROM n LEFT JOIN o USING (sale_month, old_new) ORDER BY 1, 2"""
    ).df()
    con.close()
    old_latest = month_index(summary.loc[0, "old_latest_month"])
    new_latest = month_index(summary.loc[0, "new_latest_month"])
    counts["month"] = counts["sale_month"].map(month_index)
    return {
        "summary": summary,
        "fields": fields.reset_index(drop=True),
        "completeness": completeness(counts, old_latest, new_latest),
    }


def completeness(counts: pd.DataFrame, old_latest: int, new_latest: int) -> pd.DataFrame:
    """Completeness by age and group, with both estimates (see the module notes)."""
    wide = counts.pivot_table(
        index="month", columns="old_new", values=["old_count", "new_count"], fill_value=0
    )
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    for c in ("old_count_N", "old_count_Y", "new_count_N", "new_count_Y"):
        if c not in wide:
            wide[c] = 0
    wide = wide.reset_index()
    wide["age_old"] = old_latest - wide["month"]
    wide["age_new"] = new_latest - wide["month"]
    share = wide["new_count_Y"] / (wide["new_count_Y"] + wide["new_count_N"])
    mature = share[wide["age_new"] >= MATURE_AGE].mean()
    rows = []
    for _, r in wide.iterrows():
        for group, key in (("existing", "N"), ("new_build", "Y")):
            new_n, old_n = r[f"new_count_{key}"], r[f"old_count_{key}"]
            rows.append(
                {
                    "sale_month": int(r["month"]),
                    "group": group,
                    "age_old": int(r["age_old"]),
                    "age_new": int(r["age_new"]),
                    "old_count": int(old_n),
                    "new_count": int(new_n),
                    "ratio": old_n / new_n if new_n else float("nan"),
                    "share": (share.loc[_] / mature) if group == "new_build" else float("nan"),
                }
            )
    out = pd.DataFrame(rows)
    out["mature_new_build_share"] = mature
    return out


def profile(table: pd.DataFrame, max_age: int = 24) -> pd.DataFrame:
    """Share of a month's sales published by each age (0 = the latest month in a release):
    `ratio` for existing homes (ages of the earlier release) and `share` for new builds (ages of
    the later release). Values are capped at 1; ages not observed after the measured ones are 1."""
    existing = (
        table[(table["group"] == "existing") & (table["age_old"] >= 0)]
        .set_index("age_old")["ratio"]
        .rename_axis("age")
    )
    new_build = (
        table[(table["group"] == "new_build") & (table["age_new"] >= 0)]
        .set_index("age_new")["share"]
        .rename_axis("age")
    )
    rows = []
    for group, s in (("existing", existing), ("new_build", new_build)):
        last = int(s.index.max())
        for age in range(max_age + 1):
            value = float(s.get(age, 1.0)) if age <= last else 1.0
            rows.append({"group": group, "age": age, "published": min(max(value, 0.0), 1.0)})
    return pd.DataFrame(rows)


def run(old: Path, new: Path, outputs: Path) -> dict[str, pd.DataFrame]:
    out = compare(old, new)
    out["summary"].insert(0, "new_release", Path(new).name)
    out["summary"].insert(0, "old_release", Path(old).name)
    outputs.mkdir(parents=True, exist_ok=True)
    out["summary"].to_csv(outputs / "release_changes.csv", index=False)
    out["fields"].to_csv(outputs / "release_changed_fields.csv", index=False)
    out["completeness"].to_csv(outputs / "release_completeness.csv", index=False)
    out["profile"] = profile(out["completeness"])
    out["profile"].to_csv(outputs / "release_profile.csv", index=False)
    return out
