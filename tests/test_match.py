"""Matching on hand-written addresses in the formats seen in both datasets."""

import duckdb
import pandas as pd

from property_price import match, staging
from property_price.epc import paths as epc_paths


def _sale(tid, day, postcode, saon, paon, street, ptype="F"):
    fields = [
        f"{{{tid}}}",
        "150000",
        f"{day} 00:00",
        postcode,
        ptype,
        "N",
        "L",
        paon,
        saon,
        street,
        "",
        "SHEFFIELD",
        "SHEFFIELD",
        "SOUTH YORKSHIRE",
        "A",
        "A",
    ]
    return ",".join(f'"{f}"' for f in fields)


def _certs(path):
    base = {
        "uprn": None,
        "address3": None,
        "property_type": "Flat",
        "built_form": "Mid-Terrace",
        "total_floor_area": "50",
        "number_habitable_rooms": "2",
    }
    rows = [
        # Same flat, two address layouts, same UPRN; one certificate before and one after sale.
        {
            **base,
            "certificate_number": "c1",
            "postcode": "S11 8AA",
            "uprn": "200",
            "address1": "Apartment 12 Wisteria Gardens",
            "address2": "10, Sharrow Lane",
            "lodgement_date": "2014-09-11",
            "total_floor_area": "47",
        },
        {
            **base,
            "certificate_number": "c2",
            "postcode": "S11 8AA",
            "uprn": "200",
            "address1": "Apartment 12",
            "address2": "Wisteria Gardens",
            "address3": "10 Sharrow Lane",
            "lodgement_date": "2024-10-13",
            "total_floor_area": "43",
        },
        # Another flat in the building.
        {
            **base,
            "certificate_number": "c3",
            "postcode": "S11 8AA",
            "uprn": "201",
            "address1": "Apartment 11 Wisteria Gardens",
            "address2": "10, Sharrow Lane",
            "lodgement_date": "2012-08-16",
        },
        # Two different properties that look the same to the sale address: ambiguous.
        {
            **base,
            "certificate_number": "c4",
            "postcode": "S11 8AB",
            "uprn": "300",
            "address1": "5 Hill Street",
            "address2": None,
            "lodgement_date": "2010-01-01",
            "property_type": "House",
        },
        {
            **base,
            "certificate_number": "c5",
            "postcode": "S11 8AB",
            "uprn": "301",
            "address1": "5, Hill Street",
            "address2": None,
            "lodgement_date": "2010-01-01",
            "property_type": "House",
        },
    ]
    cols = [
        "certificate_number",
        "lodgement_date",
        "uprn",
        "postcode",
        "address1",
        "address2",
        "address3",
        "property_type",
        "built_form",
        "total_floor_area",
        "number_habitable_rooms",
        "construction_age_band",
        "current_energy_rating",
        "floor_level",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).reindex(columns=cols).astype("string").to_parquet(path, index=False)


def test_matching_rules(project):
    raw = project.raw_dir / "pp-complete.csv"
    raw.write_text(
        "\n".join(
            [
                _sale(
                    "M1",
                    "2020-03-01",
                    "S11 8AA",
                    "APARTMENT 12",
                    "WISTERIA GARDENS, 10",
                    "SHARROW LANE",
                ),
                _sale(
                    "M2",
                    "2012-01-01",
                    "S11 8AA",
                    "APARTMENT 12",
                    "WISTERIA GARDENS, 10",
                    "SHARROW LANE",
                ),
                _sale(
                    "M3",
                    "2015-01-01",
                    "S11 8AA",
                    "APARTMENT 99",
                    "WISTERIA GARDENS, 10",
                    "SHARROW LANE",
                ),
                _sale("M4", "2015-01-01", "S11 8AB", "", "5", "HILL STREET", ptype="T"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    staging.build(project)
    _certs(epc_paths(project)["table"])
    out = match.run(project)
    con = duckdb.connect(str(project.warehouse), read_only=True)
    res = (
        con.execute("""SELECT transaction_id, match_status, epc_floor_area
        FROM sale_epc ORDER BY 1""")
        .df()
        .set_index("transaction_id")
    )
    con.close()
    # Latest certificate on or before the sale: 2014 (47 m2), not the 2024 one.
    assert res.loc["{M1}", "match_status"] == "matched"
    assert res.loc["{M1}", "epc_floor_area"] == 47
    # Property found, but its first certificate is after the sale.
    assert res.loc["{M2}", "match_status"] == "no certificate before sale"
    # Flat 99 does not exist in the certificates: numbers must agree exactly.
    assert res.loc["{M3}", "match_status"] == "no matching property"
    # Two UPRNs fit equally well: not matched.
    assert res.loc["{M4}", "match_status"] == "ambiguous"
    assert set(out["by_year"]["year"]) == {2012, 2015, 2020}
