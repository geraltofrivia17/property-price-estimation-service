import csv
import io
import zipfile

import duckdb

from property_price import base, geo, staging

HEADER = [
    "pcds",
    "gridind",
    "lat",
    "long",
    "east1m",
    "north1m",
    "lsoa21cd",
    "msoa21cd",
    "lad26cd",
    "rgn26cd",
    "ctry26cd",
    "ruc21ind",
    "oac21ind",
    "imd25ind",
    "doterm",
]


def _onspd_zip(path):
    rows = [
        [
            "S10 1AA",
            "1",
            "53.38",
            "-1.50",
            "432000",
            "387000",
            "E01",
            "E02",
            "E08000019",
            "E12000003",
            "E92000001",
            "UN1",
            "1a1",
            "100",
            "",
        ],
        [
            "S11 1AA",
            "1",
            "53.37",
            "-1.49",
            "433000",
            "386000",
            "E01b",
            "E02",
            "E08000019",
            "E12000003",
            "E92000001",
            "UN1",
            "1a1",
            "200",
            "201001",
        ],
        [
            "S99 9ZZ",
            "9",
            "99.999999",
            "0.000000",
            "",
            "",
            "",
            "",
            "",
            "",
            "E92000001",
            "",
            "",
            "0",
            "",
        ],
        [
            "CF10 1AA",
            "1",
            "51.48",
            "-3.18",
            "318000",
            "176000",
            "W01",
            "W02",
            "W06000015",
            "W99999999",
            "W92000004",
            "UN1",
            "2a1",
            "50",
            "",
        ],
        [
            "AB1 0AA",
            "1",
            "57.10",
            "-2.24",
            "385386",
            "801193",
            "S01",
            "S02",
            "S12000033",
            "S99999999",
            "S92000003",
            "1",
            "2c1",
            "0",
            "199606",
        ],
    ]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(HEADER)
    w.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(geo.ONSPD_MEMBER, buf.getvalue())


def test_geo_keeps_england_and_wales_and_blanks_missing_coordinates(project):
    _onspd_zip(geo.paths(project)["zip"])
    summary = geo.stage(project, geo.extract(project)).set_index("country")
    assert set(summary.index) == {"E92000001", "W92000004"}
    assert summary.loc["E92000001", "no_coordinates"] == 1
    t = duckdb.sql(f"SELECT * FROM '{geo.paths(project)['table'].as_posix()}'").df()
    t = t.set_index("postcode")
    assert t.loc["S10 1AA", "imd_percentile"] == 0.5  # 100 of 200 in England
    assert t.loc["CF10 1AA", "imd_percentile"] == 1.0  # ranked within Wales


def test_base_has_no_address_fields_and_links_repeat_sales(project):
    staging.build(project)
    _onspd_zip(geo.paths(project)["zip"])
    geo.stage(project, geo.extract(project))
    con = duckdb.connect(str(project.warehouse))
    con.execute("""CREATE TABLE sale_epc AS SELECT transaction_id, 'no matching property'
        AS match_status, NULL::DOUBLE AS epc_floor_area, NULL::DOUBLE AS epc_rooms,
        NULL AS epc_age_band, NULL AS epc_built_form, NULL AS epc_property_type,
        NULL AS epc_energy_rating, NULL AS epc_floor_level, NULL AS epc_lodgement_date
        FROM sales""")
    con.close()
    summary = base.build(project)
    t = duckdb.sql(f"SELECT * FROM '{base.paths(project)['table'].as_posix()}'").df()
    assert summary["sales"].iloc[0] == len(t) == 12
    assert not set(t.columns) & {"paon", "saon", "street", "locality"}
    # Every fixture sale is number 1, A STREET, so sales in one postcode are one property.
    same = t[t["postcode"] == "S10 1AA"]["property_id"].nunique()
    assert same == 1
    assert t.loc[t["postcode"] == "S10 1AA", "lat"].notna().all()
