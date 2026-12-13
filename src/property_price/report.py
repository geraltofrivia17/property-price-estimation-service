"""README and charts generated from the measured output files, so every number comes from a run.

`python -m property_price report` reads outputs/*.csv (and the promotion and monitoring reports
when they exist), draws docs/images/*.png and writes README.md from reports/templates.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from string import Template

import pandas as pd

from property_price.config import Settings

SERIES = {"lightgbm": "#257de0", "ridge": "#f47230", "b1": "#00b894"}
LABELS = {"lightgbm": "LightGBM", "ridge": "Ridge regression", "b1": "Area median (B1)"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _pct(v: float, digits: int = 1) -> str:
    return f"{v:.{digits}f}%"


def _n(v: float) -> str:
    return f"{int(round(v)):,}"


def _row(df: pd.DataFrame, **match) -> pd.Series:
    q = df
    for k, v in match.items():
        q = q[q[k] == v]
    if q.empty:
        raise ValueError(f"no row for {match}")
    return q.iloc[0]


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_backtest(results: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = results[results["group"] == "England and Wales"]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    for model in ("b1", "ridge", "lightgbm"):
        part = main[main["model"] == model].sort_values("origin")
        x = pd.to_datetime(part["origin"])
        ax.plot(
            x,
            part["median_abs_pct_error"],
            color=SERIES[model],
            linewidth=2,
            marker="o",
            markersize=4,
            label=LABELS[model],
        )
        ax.annotate(
            LABELS[model],
            (x.iloc[-1], part["median_abs_pct_error"].iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    _style(ax)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_ylabel("Median absolute % error", color=TEXT, fontsize=9)
    origins = pd.to_datetime(main["origin"]).sort_values().unique()
    fig.suptitle(
        f"Median absolute % error on the six months after each of {len(origins)} origins, "
        f"{origins[0]:%Y-%m} to {origins[-1]:%Y-%m}",
        x=0.01,
        ha="left",
        fontsize=10,
        color=TEXT,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def chart_hpi(monthly: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    regions = [
        ("E12000007", "London"),
        ("E12000003", "Yorkshire and The Humber"),
        ("Wales", "Wales"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), dpi=150, sharey=True)
    for ax, (key, name) in zip(axes, regions, strict=True):
        part = monthly[monthly["region_key"] == key].dropna(subset=["ours_12m"])
        x = pd.to_datetime(
            {"year": 1995 + part["month"] // 12, "month": part["month"] % 12 + 1, "day": 1}
        )
        ax.plot(
            x, part["official_12m"], color=SERIES["ridge"], linewidth=1.6, label="Official UK HPI"
        )
        ax.plot(x, part["ours_12m"], color=SERIES["lightgbm"], linewidth=1.6, label="This project")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.xaxis.set_major_locator(mdates.YearLocator(10))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        _style(ax)
        ax.set_title(name, loc="left", fontsize=9, color=TEXT)
    axes[0].set_ylabel("12-month change, %", color=TEXT, fontsize=9)
    fig.suptitle(
        "12-month price change: this project's index against the official UK HPI",
        x=0.01,
        ha="left",
        fontsize=10,
        color=TEXT,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        frameon=False,
        fontsize=9,
        loc="upper right",
        ncols=2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def values(settings: Settings) -> dict[str, str]:
    out = settings.outputs
    staging = pd.read_csv(out / "staging_summary.csv")
    excl = pd.read_csv(out / "exclusions.csv").set_index("reason")["sales"]
    checks = pd.read_csv(out / "data_checks.csv")
    if (checks["result"] != "pass").any():
        raise SystemExit("a data check failed; README not written")
    epc = pd.read_csv(out / "epc_profile.csv")
    match = pd.read_csv(out / "epc_match_by_year.csv")
    agree = pd.read_csv(out / "epc_match_agreement.csv").set_index("property_type")
    base = pd.read_csv(out / "model_base_summary.csv").iloc[0]
    geo = pd.read_csv(out / "geo_coverage.csv")
    hpi = pd.read_csv(out / "hpi_comparison.csv")
    pooled = pd.read_csv(out / "backtest_headline_pooled.csv")
    results = pd.read_csv(out / "backtest_headline_results.csv")
    ranges = pd.read_csv(out / "backtest_headline_ranges.csv")
    tuned = pd.read_csv(out / "backtest_tuning_pooled.csv")
    default = pd.read_csv(out / "backtest_tuning_default_pooled.csv")
    trials = pd.read_csv(out / "tuning_trials.csv")

    v: dict[str, str] = {}
    v["rows_read"] = _n(staging["rows_read"].sum())
    v["eligible"] = _n(staging["eligible"].sum())
    v["first_year"], v["last_year"] = str(staging["year"].min()), str(staging["year"].max())
    v["excl_b"] = _n(excl["category B sale"])
    v["excl_price"] = _n(excl["price below 10000"])
    v["excl_postcode"] = _n(excl["no postcode"])
    v["checks"] = str(len(checks))
    v["certificates"] = _n(epc["certificates"].sum())
    recent = match[match["year"] >= 2019]["certificate_before_sale_pct"]
    v["match_recent"] = f"{recent.min():.0f}-{recent.max():.0f}%"
    v["agree_flat"] = _pct(agree.loc["F", "type_agrees_pct"])
    houses = agree.loc[["D", "S", "T"], "type_agrees_pct"]
    v["agree_house"] = f"{houses.min():.1f}-{houses.max():.1f}%"
    v["properties"] = _n(base["properties"])
    v["geo_found"] = _pct(geo["postcode_found_pct"].min(), 2)
    v["hpi_corr"] = f"{hpi['corr_12m_change'].min():.2f} to {hpi['corr_12m_change'].max():.2f}"
    v["hpi_diff"] = (
        f"{hpi['mean_abs_diff_12m_change_pts'].min():.1f} to "
        f"{hpi['mean_abs_diff_12m_change_pts'].max():.1f}"
    )

    origins = sorted(results["origin"].unique())
    v["origins"] = str(len(origins))
    v["origin_first"], v["origin_last"] = origins[0][:7], origins[-1][:7]
    for model in ("b1", "ridge", "lightgbm"):
        r = _row(pooled, model=model, group="England and Wales")
        v[f"{model}_mdape"] = _pct(r["median_abs_pct_error"])
        v[f"{model}_w10"] = _pct(r["within_10_pct"])
        v[f"{model}_w20"] = _pct(r["within_20_pct"])
        v[f"{model}_bias"] = _pct(r["median_signed_pct_error"])
        v["scored"] = _n(r["n"])
    by_origin = results[
        (results["model"] == "lightgbm") & (results["group"] == "England and Wales")
    ]
    v["lgb_best"] = _pct(by_origin["median_abs_pct_error"].min())
    v["lgb_worst"] = _pct(by_origin["median_abs_pct_error"].max())
    worst = by_origin.loc[by_origin["median_abs_pct_error"].idxmax(), "origin"]
    v["lgb_worst_origin"] = worst[:7]
    groups = {
        "sy": "South Yorkshire",
        "flat": "type: flat",
        "new": "new build",
        "unmatched": "EPC not matched",
        "prev": "previous sale known",
    }
    for key, group in groups.items():
        r = _row(pooled, model="lightgbm", group=group)
        v[f"{key}_mdape"] = _pct(r["median_abs_pct_error"])
        v[f"{key}_w20"] = _pct(r["within_20_pct"])
        v[f"{key}_n"] = _n(r["n"])
    conf = _row(ranges, origin="all", range="conformal", group="England and Wales")
    raw = _row(ranges, origin="all", range="quantile", group="England and Wales")
    v["cover"] = _pct(conf["coverage_pct"])
    v["cover_raw"] = _pct(raw["coverage_pct"])
    v["cover_below"], v["cover_above"] = _pct(conf["below_pct"]), _pct(conf["above_pct"])
    v["width"] = _pct(conf["median_width_pct"])
    per_origin = ranges[
        (ranges["origin"] != "all")
        & (ranges["range"] == "conformal")
        & (ranges["group"] == "England and Wales")
    ]["coverage_pct"]
    v["cover_min"], v["cover_max"] = _pct(per_origin.min()), _pct(per_origin.max())
    v["tune_default"] = _pct(
        _row(default, model="lightgbm", group="England and Wales")["median_abs_pct_error"], 2
    )
    v["tune_tuned"] = _pct(
        _row(tuned, model="lightgbm", group="England and Wales")["median_abs_pct_error"], 2
    )
    v["trials"] = str(int((trials["state"] == "COMPLETE").sum()))
    v["leaves"] = str(settings.model_params.get("num_leaves"))
    v["trees"] = str(settings.model_params.get("n_estimators"))

    final = out / "backtest_final_pooled.csv"
    b = settings.backtest
    k = b.final.year * 12 + b.final.month - 1 + b.horizon_months - 1
    last_final = date(k // 12, k % 12 + 1, 1)
    if final.exists():
        f = _row(pd.read_csv(final), model="lightgbm", group="England and Wales")
        fr = _row(
            pd.read_csv(out / "backtest_final_ranges.csv"),
            origin="all",
            range="conformal",
            group="England and Wales",
        )
        v["final"] = (
            f"Scored once after everything above was fixed: sales from "
            f"{settings.backtest.final:%B} to {last_final:%B %Y} ({_n(f['n'])} sales), median "
            f"absolute error {_pct(f['median_abs_pct_error'])}, "
            f"{_pct(f['within_20_pct'])} within 20%, range coverage "
            f"{_pct(fr['coverage_pct'])}."
        )
    else:
        v["final"] = "Not scored yet."
    promo = out / "promotion.json"
    if promo.exists():
        p = json.loads(promo.read_text(encoding="utf-8"))
        v["promotion"] = (
            f"Bundle `{p['bundle']}` is registered version "
            f"{p['registered_version']} and the current **{p['decision']}**."
        )
    else:
        v["promotion"] = "No bundle registered yet."
    mon = (
        sorted((out / "monitoring").glob("*/report.json")) if (out / "monitoring").exists() else []
    )
    if mon:
        m = json.loads(mon[-1].read_text(encoding="utf-8"))
        text = (
            f"A bundle trained on sales before {m['origin'][:7]} scored "
            f"{_n(m['scored_sales'])} later sales over {m['months']} months: median absolute "
            f"error {_pct(m['median_abs_pct_error'])}, range coverage "
            f"{_pct(m['range_coverage_pct'])}, status **{m['status']}**."
        )
        perf = pd.read_csv(mon[-1].parent / "performance.csv")
        months = perf[perf["month"] != "all"]
        flagged = m["alerts"] + m["watch"]
        if flagged and all("psi_new_build" in a for a in flagged) and "new_build_pct" in perf:
            first, last = months.iloc[0], months.iloc[-1]
            meta = settings.root / "models" / m["bundle"] / "metadata.json"
            ref = ""
            if meta.exists():
                drift_ref = json.loads(meta.read_text(encoding="utf-8"))["drift_reference"]
                share = drift_ref["categorical"]["new_build"].get("1", 0.0)
                ref = (
                    f", against {100 * share:.1f}% in the bundle's last 12 months of fitting sales"
                )
            text += (
                f" Every flag is the share of new builds among registered sales "
                f"({first['new_build_pct']:.1f}% in {first['month']}, "
                f"{last['new_build_pct']:.1f}% in {last['month']}{ref}): new builds are registered "
                f"later than other sales, so the newest months under-count them. Error and "
                f"coverage stayed on target, so it reflects data timing, not model decay."
            )
        v["monitoring"] = text
    else:
        v["monitoring"] = "No monitoring run yet."
    v["deploy_status"] = deploy_status(settings)
    v["replay"] = replay_text(out)
    return v


def replay_text(out: Path) -> str:
    """The publication-delay replay, from outputs/replay_summary.csv (see docs/decisions.md)."""
    path = out / "replay_summary.csv"
    if not path.exists():
        return "not run."
    table = pd.read_csv(path).set_index(["scenario", "group"])

    def row(scenario: str, group: str = "England and Wales") -> pd.Series:
        return table.loc[(scenario, group)]

    base, first = row("as_published"), row("first_release")
    seen, slow = row("measured"), row("measured_slow")
    new_base, new_seen = row("as_published", "new build"), row("measured", "new build")
    return (
        f"rerun at each of the {int(base['origins'])} origins on a simulation of the data "
        f"available on that date: which sales HM Land Registry would have published by then, "
        f"using publication delays estimated from two dated releases (archived past releases "
        f"were not used). Error rose from {_pct(base['median_abs_pct_error'], 2)} (all sales as "
        f"published today, same sales) to {_pct(seen['median_abs_pct_error'], 2)}, and to "
        f"{_pct(slow['median_abs_pct_error'], 2)} with the delays doubled; range coverage "
        f"fell from {_pct(base['coverage_pct'])} to {_pct(seen['coverage_pct'])}. "
        f"Hiding only the month before each origin, which no release had covered yet, gave "
        f"{_pct(first['median_abs_pct_error'], 2)}. New builds changed most "
        f"({_pct(new_base['median_abs_pct_error'])} to "
        f"{_pct(new_seen['median_abs_pct_error'])}), because they take 9 to 12 months to "
        f"appear. Full tables: [outputs/replay_summary.csv](outputs/replay_summary.csv)."
    )


def deploy_status(settings: Settings) -> str:
    """What has actually been deployed, from outputs/deployment.json (written by hand after a
    deploy workflow run passes its live check)."""
    path = settings.outputs / "deployment.json"
    if not path.exists():
        return (
            "not deployed yet. Everything above runs locally; the CI workflow builds the "
            "service image and calls it, and the AWS resources are defined but not created."
        )
    d = json.loads(path.read_text(encoding="utf-8"))
    text = f"deployed on {d['date']} to {d['platform']}: {d['url']} (bundle `{d['bundle']}`)."
    if "measured" in d:
        text += f" Measured on {d['date']}: {d['measured']}"
    if "last_deploy" in d:
        text += f" Last deployed {d['last_deploy']}."
    if "warm_up" in d:
        text += f" {d['warm_up']}"
    return text


def render(settings: Settings) -> Path:
    out = settings.outputs
    images = settings.root / "docs" / "images"
    chart_backtest(
        pd.read_csv(out / "backtest_headline_results.csv"), images / "backtest_by_origin.png"
    )
    chart_hpi(pd.read_csv(out / "hpi_comparison_monthly.csv"), images / "hpi_check.png")
    template = (settings.root / "reports" / "templates" / "README.md.tmpl").read_text(
        encoding="utf-8"
    )
    text = Template(template).substitute(values(settings))
    target = settings.root / "README.md"
    target.write_text(text, encoding="utf-8")
    return target
