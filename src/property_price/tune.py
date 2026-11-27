"""LightGBM settings chosen with Optuna on a tuning origin only.

The search uses the last tuning origin (by default 2017-07): models are fitted on its fitting
rows and judged by median absolute % error on its scored sales. Headline origins are never seen.
The learning rate is fixed; the number of trees is found by early stopping on the absolute error
of the real log price. The best settings are written to config/model_tuned.toml, which the
backtest and the final model then use. The study is kept in optuna.db so a run can be resumed.
"""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from property_price import dataset, hpi
from property_price.config import TUNED_FILE, Settings

LEARNING_RATE = 0.05
MAX_TREES = 5000
PATIENCE = 100
SEED = 20261127


def search_space(trial) -> dict:
    return {
        "num_leaves": trial.suggest_int("num_leaves", 31, 1023, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 500, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
    }


def _fixed(n_jobs: int) -> dict:
    return {
        "objective": "regression_l1",
        "learning_rate": LEARNING_RATE,
        "subsample_freq": 1,
        "seed": SEED,
        "num_threads": n_jobs,
        "verbose": -1,
    }


def write_tuned(
    settings: Settings, params: dict, n_estimators: int, value: float, origin: date, trials: int
) -> Path:
    path = settings.root / "config" / TUNED_FILE
    lines = [
        "# Written by `python -m property_price tune`; do not edit by hand.",
        f"# Chosen on the {origin.isoformat()} tuning origin over {trials} trials; median absolute",
        f"# % error on that origin's scored sales: {value:.2f}%.",
        "[model]",
        'objective = "regression_l1"',
        f"learning_rate = {LEARNING_RATE}",
        f"n_estimators = {n_estimators}",
        "subsample_freq = 1",
    ]
    for k, v in params.items():
        lines.append(f"{k} = {round(v, 6) if isinstance(v, float) else v}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run(
    settings: Settings,
    trials: int,
    timeout_minutes: int,
    base_path: Path | None = None,
    origin: date | None = None,
    n_jobs: int = -1,
    log_to_mlflow: bool = True,
) -> dict:
    import optuna

    b = settings.backtest
    origin = origin or b.tuning[1]
    if not b.tuning[0] <= origin <= b.tuning[1]:
        raise ValueError("tuning must use a tuning origin")
    base = str(base_path or settings.warehouse.parent / "model_base.parquet")
    t0 = time.time()
    history = dataset.load_history(base)
    frame = dataset.build(
        base, origin, b.window_years, b.horizon_months, hpi.repeat_pairs(history), history
    )
    del history
    fit, score, features = frame.fit, frame.score, frame.features
    price = score["price"].to_numpy(dtype=float)
    index_now = score["index_now"].to_numpy()
    real_score = np.log(price) - index_now
    dtrain = lgb.Dataset(
        fit[features], fit["real_y"], params={"feature_pre_filter": False}, free_raw_data=False
    )
    dvalid = lgb.Dataset(score[features], real_score, reference=dtrain, free_raw_data=False)
    print(
        f"tuning origin {origin}: fit {len(fit):,}, scored {len(score):,} "
        f"({time.time() - t0:.0f}s)",
        flush=True,
    )

    def objective(trial) -> float:
        params = {**_fixed(n_jobs), **search_space(trial)}
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=MAX_TREES,
            valid_sets=[dvalid],
            callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
        )
        pred = np.exp(
            model.predict(score[features], num_iteration=model.best_iteration) + index_now
        )
        value = float(100 * np.median(np.abs(pred - price) / price))
        trial.set_user_attr("best_iteration", int(model.best_iteration))
        print(
            f"trial {trial.number}: {value:.2f}% with {model.best_iteration} trees {trial.params}",
            flush=True,
        )
        return value

    storage = f"sqlite:///{(settings.root / 'optuna.db').as_posix()}"
    study = optuna.create_study(
        study_name=f"lightgbm-{origin.isoformat()}",
        storage=storage,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        load_if_exists=True,
    )
    if not study.trials:
        # Start from the hand-set defaults so the search can only match or improve on them.
        study.enqueue_trial(
            {
                k: settings.model_params[k]
                for k in (
                    "num_leaves",
                    "min_child_samples",
                    "subsample",
                    "colsample_bytree",
                    "reg_lambda",
                )
            }
        )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=trials, timeout=timeout_minutes * 60)

    done = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
    settings.outputs.mkdir(parents=True, exist_ok=True)
    done.round(4).to_csv(settings.outputs / "tuning_trials.csv", index=False)
    best = study.best_trial
    n_trees = int(best.user_attrs["best_iteration"])
    complete = int((done["state"] == "COMPLETE").sum())
    path = write_tuned(settings, best.params, n_trees, best.value, origin, complete)
    summary = {
        "origin": origin.isoformat(),
        "trials": complete,
        "best_value": best.value,
        "n_estimators": n_trees,
        **best.params,
    }
    if log_to_mlflow:
        from property_price import tracking

        tracking.log_tuning(settings, summary, done)
    print(f"best {best.value:.2f}% with {n_trees} trees; written to {path}", flush=True)
    return summary


def trials_table(settings: Settings) -> pd.DataFrame:
    return pd.read_csv(settings.outputs / "tuning_trials.csv")
