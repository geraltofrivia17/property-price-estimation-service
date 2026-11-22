from property_price import baselines, staging


def _pred(project):
    import duckdb

    staging.build(project)
    con = duckdb.connect(str(project.warehouse), read_only=True)
    try:
        return baselines.predict(con, project).set_index("transaction_id")
    finally:
        con.close()


def test_area_median_comes_from_training_sales_only(project):
    pred = _pred(project)
    # S10 terraced has five training sales: 90k, 100k, 110k, 120k, 130k.
    assert pred.loc["{V1}", "b1"] == 110000
    assert pred.loc["{V1}", "b1_level"] == "outward"
    assert pred.loc["{T1}", "window"] == "test"


def test_fallback_to_district_then_type(project):
    pred = _pred(project)
    # S11 detached has two training sales, fewer than five, so district and type is used,
    # which also has two; the type median (400k, 105k) is used.
    assert pred.loc["{V2}", "b1_level"] == "type"
    assert pred.loc["{V2}", "b1"] == 252500


def test_types_without_training_sales_are_not_predicted(project):
    pred = _pred(project)
    assert "{V3}" not in pred.index  # no flats in training


def test_final_window_is_not_scored(project):
    pred = _pred(project)
    assert "{F1}" not in pred.index
    assert set(pred["window"]) == {"validation", "test"}
