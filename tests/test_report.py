"""The README is generated from output files; every placeholder must be filled."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from test_backtest import project  # noqa: F401  (fixture)

from property_price import backtest, report

REPO = Path(__file__).resolve().parents[1]


def _write(out: Path, name: str, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(out / name, index=False)


def test_readme_renders_from_outputs(project):  # noqa: F811
    settings, base = project
    out = settings.outputs
    backtest.run(settings, "tuning", base, log_to_mlflow=False, n_jobs=1)
    for f in out.glob("backtest_tuning_*.csv"):
        shutil.copy(f, out / f.name.replace("backtest_tuning_", "backtest_tuning_default_"))
    backtest.run(settings, "headline", base, log_to_mlflow=False, n_jobs=1)
    _write(
        out,
        "staging_summary.csv",
        [
            {
                "year": 1995,
                "rows_read": 10,
                "eligible": 9,
                "category_b": 1,
                "no_postcode": 0,
                "low_price": 0,
            }
        ],
    )
    _write(
        out,
        "exclusions.csv",
        [
            {"reason": r, "sales": 1}
            for r in ("category B sale", "price below 10000", "no postcode")
        ],
    )
    _write(out, "data_checks.csv", [{"check": "x", "result": "pass"}])
    _write(out, "epc_profile.csv", [{"year": 2020, "certificates": 5}])
    _write(out, "epc_match_by_year.csv", [{"year": 2020, "certificate_before_sale_pct": 95.0}])
    _write(
        out,
        "epc_match_agreement.csv",
        [{"property_type": t, "type_agrees_pct": 99.0} for t in "DSTF"],
    )
    _write(out, "model_base_summary.csv", [{"sales": 9, "properties": 5}])
    _write(out, "geo_coverage.csv", [{"year": 2020, "postcode_found_pct": 100.0}])
    _write(
        out, "hpi_comparison.csv", [{"corr_12m_change": 0.98, "mean_abs_diff_12m_change_pts": 1.0}]
    )
    months = [
        {"region_key": k, "month": m, "ours_12m": 1.0, "official_12m": 1.2}
        for k in ("E12000007", "E12000003", "Wales")
        for m in range(24)
    ]
    _write(out, "hpi_comparison_monthly.csv", months)
    _write(out, "tuning_trials.csv", [{"number": 0, "state": "COMPLETE"}])
    mon = out / "monitoring" / "b-test"
    mon.mkdir(parents=True)
    (mon / "report.json").write_text(
        json.dumps(
            {
                "bundle": "b-test",
                "origin": "2020-01-01",
                "months": 2,
                "scored_sales": 10,
                "median_abs_pct_error": 7.0,
                "range_coverage_pct": 80.0,
                "status": "alert",
                "alerts": ["2020-02: psi_new_build 0.3"],
                "watch": [],
            }
        )
    )
    _write(
        mon,
        "performance.csv",
        [
            {"month": "2020-01", "new_build_pct": 2.0},
            {"month": "2020-02", "new_build_pct": 0.5},
            {"month": "all", "new_build_pct": 1.2},
        ],
    )
    (settings.root / "models" / "b-test").mkdir(parents=True)
    (settings.root / "models" / "b-test" / "metadata.json").write_text(
        json.dumps({"drift_reference": {"categorical": {"new_build": {"0": 0.94, "1": 0.06}}}})
    )
    (settings.root / "reports" / "templates").mkdir(parents=True)
    shutil.copy(
        REPO / "reports" / "templates" / "README.md.tmpl", settings.root / "reports" / "templates"
    )
    text = report.render(settings).read_text(encoding="utf-8")
    assert "$" not in text.replace("$$", "")  # every placeholder filled
    assert "Not scored yet." in text
    assert "(2.0% in 2020-01, 0.5% in 2020-02, against 6.0% in the bundle's last 12" in text
    assert "not deployed yet" in text
    assert (settings.root / "docs" / "images" / "backtest_by_origin.png").stat().st_size > 1000


def test_deploy_status_reads_the_deployment_record(tmp_path):
    settings = SimpleNamespace(outputs=tmp_path)
    assert report.deploy_status(settings).startswith("not deployed yet")
    (tmp_path / "deployment.json").write_text(
        json.dumps(
            {
                "date": "2026-11-28",
                "platform": "AWS Lambda",
                "url": "https://example.invalid/",
                "bundle": "b-test",
                "measured": "about 3 s per estimate.",
            }
        )
    )
    assert report.deploy_status(settings) == (
        "deployed on 2026-11-28 to AWS Lambda: https://example.invalid/ (bundle `b-test`). "
        "Measured on 2026-11-28: about 3 s per estimate."
    )


def test_deploy_status_adds_the_warm_up_note(tmp_path):
    settings = SimpleNamespace(outputs=tmp_path)
    record = {
        "date": "2026-11-28",
        "platform": "AWS Lambda",
        "url": "u",
        "bundle": "b",
        "warm_up": "Warm.",
    }
    (tmp_path / "deployment.json").write_text(json.dumps(record))
    assert report.deploy_status(settings).endswith("(bundle `b`). Warm.")
