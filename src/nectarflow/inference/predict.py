"""Batch prediction: the champion forecasts h = 1..10 from the stored feature rows of an issue date.

The model reads exactly the rows the feature pipeline wrote, with the code that also built
the training rows, so there is no training/serving skew. Every prediction carries the model
version, the dataset revision and a timestamp, and is kept in an append-only log in the store.
"""

from datetime import date, datetime
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from nectarflow.common.config import HORIZONS, TZ
from nectarflow.training.evaluate import baseline_predictions
from nectarflow.training.registry import MODEL_FILE, RegisteredModel
from nectarflow.training.train import predict as model_predict

# Plausible ranges of the weather inputs. A value outside means a broken source.
INPUT_RANGES = {
    "tmax": (-40.0, 45.0),
    "tmin": (-45.0, 40.0),
    "precip_sum": (0.0, 300.0),
    "shortwave_sum": (0.0, 40.0),
    "wind_max": (0.0, 200.0),
}


class InputError(ValueError):
    """The feature rows do not fit the model, nothing is predicted."""


def predictions_path(issue_date: date, model_version: str) -> str:
    """One file per issue date and model version, so a rollback never overwrites a forecast."""
    return f"predictions/issue_date={issue_date.isoformat()}_model={model_version}.parquet"


def backfill_path(model_version: str) -> str:
    return f"predictions/backfill_model={model_version}.parquet"


def load_features(root: Path) -> pd.DataFrame:
    files = sorted((root / "features").glob("issue_date=*.parquet"))
    if not files:
        return pd.DataFrame()
    frame = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    for col in ("issue_date", "target_date"):
        frame[col] = pd.to_datetime(frame[col]).dt.date
    return frame


def check_inputs(rows: pd.DataFrame, columns: list[str]) -> None:
    """One issue date must have h = 1..10, all model columns and plausible weather values."""
    missing = [c for c in columns if c not in rows.columns]
    if missing:
        raise InputError(f"feature columns missing: {missing}")
    if sorted(rows["h"]) != list(HORIZONS):
        raise InputError(f"expected horizons 1..10, got {sorted(rows['h'])}")
    for col, (low, high) in INPUT_RANGES.items():
        if rows[col].isna().any() or not rows[col].between(low, high).all():
            raise InputError(f"{col} is empty or outside {low}..{high}")


def predict_rows(
    rows: pd.DataFrame,
    champion: RegisteredModel,
    data_revision: str,
    source: str,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Forecast and both baselines, with everything needed to trace the prediction later."""
    columns = champion.meta["feature_columns"]
    booster = lgb.Booster(model_file=str(champion.path / MODEL_FILE))
    out = rows[["issue_date", "target_date", "h"]].reset_index(drop=True)
    out["prediction"] = model_predict(booster, rows, columns)  # the same call as in training
    for name, values in baseline_predictions(rows).items():
        out[name] = values
    # Momentum is empty when the label of t0 - 2 was missing. LightGBM handles it, the page says so.
    out["momentum_missing"] = rows[[c for c in columns if c.startswith("mom_")]].isna().any(axis=1).to_numpy()
    out["model_version"] = champion.version
    out["model_git_commit"] = champion.meta.get("git_commit")
    out["data_revision"] = data_revision
    out["predicted_at"] = (now or datetime.now(TZ)).isoformat(timespec="seconds")
    out["source"] = source
    return out


def predict_issue(
    features: pd.DataFrame, issue_date: date, champion: RegisteredModel, data_revision: str
) -> pd.DataFrame | None:
    """Today's forecast, or None if the feature pipeline wrote no rows for this issue date."""
    rows = features[features["issue_date"] == issue_date] if not features.empty else features
    if rows.empty:
        return None
    check_inputs(rows, champion.meta["feature_columns"])
    return predict_rows(rows.sort_values("h"), champion, data_revision, source="live")


def backfill(
    features: pd.DataFrame, last: date, champion: RegisteredModel, data_revision: str
) -> pd.DataFrame:
    """Predictions for every past issue date after the champion's training data (out of sample)."""
    train_end = date.fromisoformat(champion.meta["train_end"])
    rows = features[(features["issue_date"] > train_end) & (features["issue_date"] <= last)]
    if rows.empty:
        return pd.DataFrame()
    return predict_rows(rows, champion, data_revision, source="backfill")


def read_log(*roots: Path) -> pd.DataFrame:
    """All stored predictions. A later root wins for the same file (local writes over the Hub copy)."""
    files: dict[str, Path] = {}
    for root in roots:
        for f in sorted((root / "predictions").glob("*.parquet")):
            files[f.name] = f
    if not files:
        return pd.DataFrame()
    log = pd.concat([pd.read_parquet(f) for f in files.values()], ignore_index=True)
    for col in ("issue_date", "target_date"):
        log[col] = pd.to_datetime(log[col]).dt.date
    return log
