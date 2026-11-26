"""Fill the README from the measured output files, so every number comes from a run."""

from __future__ import annotations

from string import Template

import pandas as pd

from property_price.config import Settings


def _pct(v: float) -> str:
    return f"{v:.1f}%"


def _gbp(v: float) -> str:
    return f"£{v:,.0f}"


def values(settings: Settings) -> dict[str, str]:
    out = settings.outputs
    res = pd.read_csv(out / "model_results.csv")
    cov = pd.read_csv(out / "range_coverage.csv")
    abst = pd.read_csv(out / "abstention.csv")
    summ = pd.read_csv(out / "staging_summary.csv")
    excl = pd.read_csv(out / "exclusions.csv").set_index("reason")["sales"]
    checks = pd.read_csv(out / "data_checks.csv")
    if (checks["result"] != "pass").any():
        raise SystemExit("a data check failed; README not written")

    def r(model, window, group="England and Wales"):
        q = res[(res["model"] == model) & (res["window"] == window) & (res["group"] == group)]
        return q.iloc[0]

    b1, lgb, sy = (
        r("b1_area_median", "test"),
        r("lightgbm", "test"),
        r("lightgbm", "test", "South Yorkshire"),
    )
    c_te = cov[(cov["window"] == "test") & (cov["group"] == "England and Wales")].iloc[0]
    c_va = cov[(cov["window"] == "validation") & (cov["group"] == "England and Wales")].iloc[0]
    w = settings.windows
    v = {
        "fit_start": w["train"][0].strftime("%B %Y"),
        "fit_end": w["validation"][1].strftime("%B %Y"),
        "test_start": w["test"][0].strftime("%B %Y"),
        "test_end": w["test"][1].strftime("%B %Y"),
        "test_sales": f"{int(lgb['n']):,}",
        "coverage": _pct(c_te["coverage_pct"]),
        "coverage_val": _pct(c_va["coverage_pct"]),
        "width": _pct(c_te["median_width_pct"]),
        "min_area": str(settings.min_area_sales),
        "abstain": _pct(
            abst[(abst["window"] == "test") & (abst["min_area_sales"] == settings.min_area_sales)][
                "abstain_pct"
            ].iloc[0]
        ),
        "bias": _pct(lgb["median_signed_pct_error"]),
        "val_lgb": _pct(r("lightgbm", "validation")["median_abs_pct_error"]),
        "val_ridge": _pct(r("ridge", "validation")["median_abs_pct_error"]),
        "val_b1": _pct(r("b1_area_median", "validation")["median_abs_pct_error"]),
        "rows_read": f"{int(summ['rows_read'].sum()):,}",
        "eligible": f"{int(summ['eligible'].sum()):,}",
        "excl_b": f"{int(excl.get('category B sale', 0)):,}",
        "excl_pc": f"{int(excl.get('no postcode', 0)):,}",
        "excl_price": f"{int(excl.get(f'price below {settings.min_price}', 0)):,}",
        "checks": str(len(checks)),
    }
    for prefix, row in (("b1", b1), ("lgb", lgb), ("sy", sy)):
        v[f"{prefix}_mdape"] = _pct(row["median_abs_pct_error"])
        v[f"{prefix}_w10"] = _pct(row["within_10_pct"])
        v[f"{prefix}_w20"] = _pct(row["within_20_pct"])
        v[f"{prefix}_mae"] = _gbp(row["mae"])
    return v


def render(settings: Settings) -> None:
    v = values(settings)
    meta = pd.read_json(settings.root / "models" / "current" / "metadata.json", typ="series")
    v["fit_sales"] = f"{int(meta['fitting_sales']):,}"
    template = (settings.root / "reports" / "templates" / "README.md.tmpl").read_text("utf-8")
    text = Template(template).substitute(v)
    (settings.root / "README.md").write_text(text, encoding="utf-8")
    pd.DataFrame(sorted(v.items()), columns=["placeholder", "value"]).to_csv(
        settings.outputs / "report_numbers.csv", index=False
    )
