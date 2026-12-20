"""Inference pipeline: forecast with the champion, monitor, build the page.

    python -m nectarflow.inference.run                 # daily: today's forecast, monitoring, page
    python -m nectarflow.inference.run --backfill      # once: champion forecasts for past issue dates
    ... --offline                                      # local MLflow store in DATA_DIR
    ... --local                                        # write to DATA_DIR only, never to the Hub

It runs after the daily feature pipeline. It reads the newest dataset revision, loads the
model with the alias "champion" from the MLflow registry, forecasts today's ten horizons next
to both baselines and appends them to the prediction log in the store. Then it computes the
live error and the drift, stores both, logs them to MLflow and writes the page folder.
Deploying the folder is a separate step (``nectarflow.inference.deploy``).

Exit code 1 if today's features are missing or invalid. The page is still built and shows the
latest forecast as stale.
"""

import argparse
import logging
import sys
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from nectarflow.common.config import FEATURE_COLUMNS, MLFLOW_INFERENCE_EXPERIMENT, POLLING_END, TZ, Settings
from nectarflow.features import store as fs
from nectarflow.inference import monitor, predict, site
from nectarflow.training.registry import MlflowRegistry, RegisteredModel, connect

log = logging.getLogger("nectarflow.inference")

PATTERNS = ["features/*.parquet", fs.LABELS_PATH, fs.N_SCALES_PATH, "predictions/*.parquet"]


def daily(
    root: Path,
    revision: str,
    store: fs.FeatureStore,
    champion: RegisteredModel,
    today: date,
    site_dir: Path,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """One daily run. Returns the health document, the live MAE and the drift table."""
    features = predict.load_features(root)
    if today <= POLLING_END:
        try:
            rows = predict.predict_issue(features, today, champion, revision)
        except predict.InputError as err:
            log.error("no forecast for %s: %s", today, err)
            rows = None
        if rows is None:
            log.warning("no valid feature rows for %s, the page shows the latest forecast", today)
        else:
            store.write(predict.predictions_path(today, champion.version), rows)
            log.info("forecast %s with model %s", today, champion.version)
    else:
        log.info("polling ended on %s, only the page is rebuilt", POLLING_END)

    log_rows = predict.read_log(root, store.data_dir)
    labels = pd.read_parquet(root / fs.LABELS_PATH)
    mae = monitor.live_mae(log_rows, labels)
    meta = champion.meta
    train_start, train_end = (date.fromisoformat(meta[k]) for k in ("train_first_issue", "train_end"))
    drift_table = monitor.drift(features, labels, today, train_start, train_end)
    n_scales_path = root / fs.N_SCALES_PATH
    scales = monitor.scale_count(pd.read_parquet(n_scales_path) if n_scales_path.exists() else None, today)
    if today <= POLLING_END:
        # store first, so a page is only deployed if its forecast and monitoring are in the store
        store.write(monitor.monitoring_path(today), monitor.snapshot(today, mae, drift_table, scales))
        store.push(f"inference {today}: model {champion.version}")
    history = monitor.recent(log_rows, labels, today)
    health = site.build(site_dir, log_rows, mae, drift_table, scales, history, today)
    return health, mae, drift_table


def track(health: dict, mae: pd.DataFrame, drift_table: pd.DataFrame, revision: str) -> None:
    """One MLflow run per day: deployed version, status, live error and drift as a time series."""
    import mlflow

    mlflow.set_experiment(MLFLOW_INFERENCE_EXPERIMENT)
    with mlflow.start_run(run_name=f"inference-{health['built_on']}"):
        mlflow.set_tags(
            {
                k: str(health[k])
                for k in ("status", "model_version", "feature_time", "code_commit", "deploy_id")
            }
            | {"data_revision": revision}
        )
        metrics = {f"drift_{r.name}": r.shift for r in drift_table.itertuples()}
        for r in mae.itertuples():
            metrics |= {f"mae_{r.model_version}_{r.source}_{p}": getattr(r, p) for p in monitor.PREDICTORS}
            metrics[f"rows_{r.model_version}_{r.source}"] = r.n
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if pd.notna(v)})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backfill", action="store_true", help="forecasts for past issue dates after train_end")
    p.add_argument("--offline", action="store_true", help="local MLflow store in DATA_DIR/mlruns")
    p.add_argument("--local", action="store_true", help="write to DATA_DIR only, never to the Hub")
    p.add_argument("--site-dir", type=Path, default=Path("site"), help="output folder of the page")
    p.add_argument("--today", type=date.fromisoformat, help="run as if it were this day")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("nectarflow").setLevel(logging.INFO)
    args = parse_args(argv)
    settings = Settings.from_env()
    today = args.today or datetime.now(TZ).date()
    if not settings.hf_repo:
        log.error("HF_DATASET_REPO is not set")
        return 1
    if not connect(args.offline, settings.data_dir):
        log.error("MLFLOW_TRACKING_URI is not set (use --offline for a local run)")
        return 1
    if not args.local and not settings.hf_token:
        log.error("HF_TOKEN is required to write to %s (use --local)", settings.hf_repo)
        return 1

    root, revision = fs.download_revision(
        settings.hf_repo, "main", settings.data_dir / "hf-cache", PATTERNS, settings.hf_token
    )
    out = settings.data_dir / "out"
    store = fs.FeatureStore(out) if args.local else fs.FeatureStore(out, settings.hf_repo, settings.hf_token)
    log.info("dataset %s@%s", settings.hf_repo, revision)

    with tempfile.TemporaryDirectory() as tmp:
        champion = MlflowRegistry(Path(tmp)).champion()
        if champion is None:
            log.error("no champion in the registry, run the training evaluation first")
            return 1
        unknown = [c for c in champion.meta["feature_columns"] if c not in FEATURE_COLUMNS]
        if unknown:
            log.error(
                "champion %s needs feature columns this code does not build: %s", champion.version, unknown
            )
            return 1

        if args.backfill:
            rows = predict.backfill(
                predict.load_features(root), today - timedelta(days=1), champion, revision
            )
            if rows.empty:
                log.info(
                    "no issue dates after the training data of %s, nothing to backfill", champion.version
                )
                return 0
            store.write(predict.backfill_path(champion.version), rows)
            store.push(f"prediction backfill: model {champion.version}, {len(rows)} rows")
            log.info("backfilled %d forecasts with model %s", len(rows), champion.version)
            return 0

        health, mae, drift_table = daily(root, revision, store, champion, today, args.site_dir)
    if health["status"] != "polling_ended":
        track(health, mae, drift_table, revision)
    for r in drift_table.itertuples():
        log.info("drift %s: shift %+.2f sd (%s)", r.name, r.shift, r.status)
    log.info(
        "page written to %s, status %s, model %s", args.site_dir, health["status"], health["model_version"]
    )
    return 1 if health["status"] == "stale" else 0


if __name__ == "__main__":
    sys.exit(main())
