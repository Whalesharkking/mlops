"""Monitoring: live error of the deployed models and a drift warning.

Live MAE. Stored predictions are joined with the labels that became final since, per model
version and source (live or backfill), next to both baselines on the same rows.

Drift. For each weather feature and the label, the mean of the last DRIFT_WINDOW_DAYS is
compared with the same calendar days in the champion's training years, as a shift in
standard deviations of the reference (see config for why not PSI).
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from nectarflow.common.config import (
    DRIFT_FEATURES,
    DRIFT_WARNING,
    DRIFT_WATCH,
    DRIFT_WINDOW_DAYS,
    EVAL_TARGET,
)

PREDICTORS = ("prediction", "persistence", "climatology")
MAE_COLUMNS = ["model_version", "source", "n", *PREDICTORS]


def monitoring_path(day: date) -> str:
    return f"monitoring/date={day.isoformat()}.parquet"


def final_labels(labels: pd.DataFrame) -> pd.DataFrame:
    final = labels.loc[labels["is_final"] & labels[EVAL_TARGET].notna(), ["date", EVAL_TARGET]]
    return final.assign(date=pd.to_datetime(final["date"]).dt.date)


def live_mae(log: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """MAE per model version and source on predictions whose target day is final now."""
    if log.empty:
        return pd.DataFrame(columns=MAE_COLUMNS)
    scored = log.merge(final_labels(labels), left_on="target_date", right_on="date", how="inner")
    scored = scored.dropna(subset=list(PREDICTORS))  # all three on the same rows
    if scored.empty:
        return pd.DataFrame(columns=MAE_COLUMNS)
    errors = scored[["model_version", "source"]].copy()
    for name in PREDICTORS:
        errors[name] = (scored[name] - scored[EVAL_TARGET]).abs()
    table = errors.groupby(["model_version", "source"]).agg(
        n=("prediction", "size"), **{name: (name, "mean") for name in PREDICTORS}
    )
    return table.reset_index()[MAE_COLUMNS]


MIN_DAYS = 14  # fewer days in the window or the reference give no drift value


def shift(reference: np.ndarray, current: np.ndarray) -> float:
    """Mean of the current window minus the reference mean, in reference standard deviations."""
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(reference) < MIN_DAYS or len(current) < MIN_DAYS or reference.std() == 0:
        return float("nan")
    return float((current.mean() - reference.mean()) / reference.std())


def _same_days(days: pd.Series, centre: int, reach: int) -> np.ndarray:
    dist = np.abs(pd.to_datetime(days).dt.dayofyear.to_numpy() - centre)
    return np.minimum(dist, 366 - dist) <= reach


def drift(
    features: pd.DataFrame, labels: pd.DataFrame, today: date, train_start: date, train_end: date
) -> pd.DataFrame:
    """Shift per weather feature and for the label, last window against the training years.

    One value per day: the feature row with h = 1 (the forecast for its own issue day) and
    the final label. Both sides are selected by day, so they cover the same time of year.
    """
    start = today - timedelta(days=DRIFT_WINDOW_DAYS)
    centre = pd.Timestamp(start + timedelta(days=DRIFT_WINDOW_DAYS // 2)).dayofyear
    reach = DRIFT_WINDOW_DAYS // 2

    def split(days: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        current = ((days > start) & (days <= today)).to_numpy()
        reference = ((days >= train_start) & (days <= train_end) & _same_days(days, centre, reach)).to_numpy()
        return reference, current

    daily = features[features["h"] == 1]
    ref, cur = split(daily["target_date"])
    rows = [
        (name, shift(daily.loc[ref, name].to_numpy(float), daily.loc[cur, name].to_numpy(float)))
        for name in DRIFT_FEATURES
    ]
    final = final_labels(labels)
    ref, cur = split(final["date"])
    rows.append(
        (
            "label",
            shift(final.loc[ref, EVAL_TARGET].to_numpy(float), final.loc[cur, EVAL_TARGET].to_numpy(float)),
        )
    )

    table = pd.DataFrame(rows, columns=["name", "shift"])
    size = table["shift"].abs()
    table["status"] = np.select(
        [table["shift"].isna(), size > DRIFT_WARNING, size > DRIFT_WATCH],
        ["no data", "warning", "watch"],
        default="stable",
    )
    return table


def recent(log: pd.DataFrame, labels: pd.DataFrame, today: date, days: int = 30) -> pd.DataFrame:
    """The last ``days`` measured days: the forecast made that morning (h = 1) and the measurement.

    A live forecast wins over a backfilled one for the same day, then the newest prediction time.
    """
    columns = ["target_date", *PREDICTORS, "measured"]
    if log.empty:
        return pd.DataFrame(columns=columns)
    final = final_labels(labels).rename(columns={"date": "target_date", EVAL_TARGET: "measured"})
    same_day = log[log["h"] == 1].assign(live=lambda d: d["source"] == "live")
    same_day = same_day.sort_values(["live", "predicted_at"]).drop_duplicates("target_date", keep="last")
    rows = same_day.merge(final, on="target_date", how="inner")
    rows = rows[rows["target_date"] < today].sort_values("target_date").tail(days)
    return rows[columns].reset_index(drop=True)


def scale_count(n_scales: pd.DataFrame | None, today: date) -> dict:
    """Scales reporting today and DRIFT_WINDOW_DAYS ago (a monitoring signal, not a feature)."""
    if n_scales is None or n_scales.empty:
        return {"today": None, "before": None}
    counts = n_scales.dropna(subset=["n_scales"]).assign(day=lambda d: pd.to_datetime(d["poll_date"]).dt.date)
    counts = counts[counts["day"] <= today].sort_values("day")

    def at(day: date) -> int | None:
        known = counts[counts["day"] <= day]
        return None if known.empty else int(known["n_scales"].iloc[-1])

    return {"today": at(today), "before": at(today - timedelta(days=DRIFT_WINDOW_DAYS))}


def snapshot(day: date, mae: pd.DataFrame, drift_table: pd.DataFrame, scales: dict) -> pd.DataFrame:
    """One long table per day (metric, key, value), kept as a time series in the store."""
    rows = [("drift_shift", r.name, r.shift) for r in drift_table.itertuples()]
    if scales["today"] is not None:
        rows.append(("n_scales", "region", float(scales["today"])))
    for r in mae.itertuples():
        key = f"{r.model_version}/{r.source}"
        rows += [(f"mae_{name}", key, float(getattr(r, name))) for name in PREDICTORS]
        rows.append(("rows", key, float(r.n)))
    return pd.DataFrame(rows, columns=["metric", "key", "value"]).assign(date=day)
