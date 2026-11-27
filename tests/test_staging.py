import duckdb

from property_price import staging


def test_each_excluded_row_gets_one_reason(project):
    out = staging.build(project)
    reasons = dict(zip(out["exclusions"]["reason"], out["exclusions"]["sales"], strict=True))
    assert reasons == {
        "category B sale": 1,
        "property type other": 1,
        "no postcode": 1,
        "price below 10000": 1,
    }


def test_all_checks_pass_and_rows_balance(project):
    out = staging.build(project)
    assert set(out["checks"]["result"]) == {"pass"}
    assert out["summary"]["rows_read"].sum() == 16
    assert out["summary"]["eligible"].sum() == 12


def test_sales_table_keeps_no_street_address(project):
    staging.build(project)
    con = duckdb.connect(str(project.warehouse), read_only=True)
    cols = {r[0] for r in con.execute("DESCRIBE sales").fetchall()}
    con.close()
    assert not cols & {"paon", "saon", "street", "locality"}
    assert {"outward", "postcode", "price", "sale_date"} <= cols


def test_addresses_go_to_a_separate_table_for_eligible_sales_only(project):
    staging.build(project)
    con = duckdb.connect(str(project.warehouse), read_only=True)
    n_sales = con.execute("SELECT count(*) FROM sales").fetchall()[0][0]
    n_addr, street = con.execute("SELECT count(*), min(street) FROM sale_addresses").fetchall()[0]
    con.close()
    assert n_addr == n_sales == 12
    assert street == "A STREET"
