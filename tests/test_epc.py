import csv
import io
import zipfile

import duckdb

from property_price import epc


def _write_zip(path):
    cols = epc.ATTRIBUTE_COLUMNS + epc.ADDRESS_COLUMNS + ["walls_description"]
    rows = [
        {
            **{c: "" for c in cols},
            "certificate_number": "1",
            "lodgement_date": "2020-05-01",
            "total_floor_area": "85.5",
            "number_habitable_rooms": "4",
            "uprn": "100",
            "postcode": "S10 1AA",
            "address1": "1 A Street",
        },
        {
            **{c: "" for c in cols},
            "certificate_number": "2",
            "lodgement_date": "2021-02-01",
            "total_floor_area": "",
            "postcode": "S10 1AB",
            "address1": "Flat 2, 3 B Road",
        },
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("certificates-2020.csv", buf.getvalue())
        z.writestr("recommendations-2020.csv", "certificate_number,improvement\n1,loft\n")


def test_extract_unpacks_certificates_only_and_stage_profiles(project):
    p = epc.paths(project)
    p["zip"].parent.mkdir(parents=True)
    _write_zip(p["zip"])
    files = epc.extract(project)
    assert [f.name for f in files] == ["certificates-2020.csv"]
    profile = epc.stage(project, files)
    assert profile["certificates"].sum() == 2
    assert set(profile["year"]) == {"2020", "2021"}
    cols = {
        r[0] for r in duckdb.sql(f"DESCRIBE SELECT * FROM '{p['table'].as_posix()}'").fetchall()
    }
    assert "walls_description" not in cols and "total_floor_area" in cols


def test_extract_skips_files_already_unpacked(project, capsys):
    p = epc.paths(project)
    p["zip"].parent.mkdir(parents=True)
    _write_zip(p["zip"])
    epc.extract(project)
    capsys.readouterr()
    epc.extract(project)
    assert "unpacked" not in capsys.readouterr().out
