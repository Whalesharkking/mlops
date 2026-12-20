"""Inference pipeline on synthetic data: forecast, input checks, monitoring, page, deploy, rollback."""

import json
from datetime import date, timedelta
from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException

from nectarflow.common.config import POLLING_END
from nectarflow.features import pipeline
from nectarflow.features import store as fs
from nectarflow.inference import deploy, monitor, predict, run, site
from nectarflow.training import data, registry, train
from nectarflow.training.registry import LocalRegistry, MlflowRegistry
from tests.test_training import LAST, synthetic_store, tracking  # noqa: F401

TODAY = LAST  # last issue date of the synthetic store


@pytest.fixture(scope="module")
def store_root(tmp_path_factory):
    return synthetic_store(tmp_path_factory.mktemp("store"))


@pytest.fixture(scope="module")
def features(store_root):
    return predict.load_features(store_root)


@pytest.fixture(scope="module")
def model_dir(store_root, tmp_path_factory):
    """A model trained up to 2025, like the first champion of the evaluation protocol."""
    frame = data.split_by_issue(data.load_frame(store_root), last=date(2025, 12, 22))
    booster = train.fit(frame, {"num_leaves": 7, "learning_rate": 0.1}, 30, None, False)
    return train.save_model(booster, frame, tmp_path_factory.mktemp("model") / "m", data_revision="rev0")


@pytest.fixture(scope="module")
def champion(model_dir, tmp_path_factory):
    reg = LocalRegistry(tmp_path_factory.mktemp("registry"))
    reg.register(model_dir, promote=True)
    return reg.champion()


# --- forecast and input checks ---------------------------------------------------------


def test_forecast_carries_version_revision_and_baselines(features, champion):
    rows = predict.predict_issue(features, TODAY, champion, "rev1")
    assert list(rows["h"]) == list(range(1, 11)) and rows["prediction"].notna().all()
    assert set(rows["model_version"]) == {champion.version} and set(rows["data_revision"]) == {"rev1"}
    assert rows[["persistence", "climatology"]].notna().all().all() and set(rows["source"]) == {"live"}
    assert rows["predicted_at"].iloc[0].startswith(str(date.today().year))


def test_missing_feature_rows_give_no_forecast(features, champion):
    assert predict.predict_issue(features, date(2030, 1, 1), champion, "rev1") is None


def test_input_checks(features, champion):
    rows = features[features["issue_date"] == TODAY]
    cols = champion.meta["feature_columns"]
    predict.check_inputs(rows, cols)
    with pytest.raises(predict.InputError, match="horizons"):
        predict.check_inputs(rows.iloc[:9], cols)
    with pytest.raises(predict.InputError, match="missing"):
        predict.check_inputs(rows.drop(columns="tmax"), cols)
    with pytest.raises(predict.InputError, match="precip_sum"):
        predict.check_inputs(rows.assign(precip_sum=-1.0), cols)
    with pytest.raises(predict.InputError, match="wind_max"):
        predict.check_inputs(rows.assign(wind_max=np.nan), cols)


def test_backfill_is_out_of_sample(features, champion):
    assert predict.backfill(features, date(2025, 12, 31), champion, "rev1").empty  # nothing after train_end
    rows = predict.backfill(features, TODAY - timedelta(days=1), champion, "rev1")
    assert rows["issue_date"].min() > date.fromisoformat(champion.meta["train_end"])
    assert rows["issue_date"].max() == TODAY - timedelta(days=1) and set(rows["source"]) == {"backfill"}


# --- monitoring ------------------------------------------------------------------------


def test_live_mae_scores_only_final_labels_on_the_same_rows():
    d1, d2, d3 = date(2026, 6, 1), date(2026, 6, 2), date(2026, 6, 3)
    log = pd.DataFrame(
        {
            "target_date": [d1, d2, d3, d1],
            "model_version": ["v1", "v1", "v1", "v1"],
            "source": ["live", "live", "live", "backfill"],
            "prediction": [1.0, 2.0, 3.0, 0.0],
            "persistence": [0.0, np.nan, 0.0, 0.0],
            "climatology": [0.5, 0.5, 0.5, 0.5],
        }
    )
    labels = pd.DataFrame({"date": [d1, d2, d3], "label": [1.5, 2.0, 0.0], "is_final": [True, True, False]})
    mae = monitor.live_mae(log, labels).set_index("source")
    assert mae.loc["live", "n"] == 1  # d2 lacks persistence, d3 is not final
    assert mae.loc["live", "prediction"] == pytest.approx(0.5) and mae.loc["live", "persistence"] == 1.5
    assert mae.loc["backfill", "prediction"] == pytest.approx(1.5)
    assert monitor.live_mae(pd.DataFrame(), labels).empty


def test_shift_is_small_for_the_same_distribution_and_large_for_a_move():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 60)
    assert abs(monitor.shift(ref, rng.normal(0, 1, 28))) < 0.5
    assert monitor.shift(ref, rng.normal(2, 1, 28)) > 1.0
    assert np.isnan(monitor.shift(ref, np.ones(5)))  # too few days


def test_drift_warns_on_a_shift_in_the_current_window(store_root, features):
    labels = pd.read_parquet(store_root / fs.LABELS_PATH)
    train_end = date(2025, 12, 31)
    train_start = features["issue_date"].min()
    calm = monitor.drift(features, labels, TODAY, train_start, train_end).set_index("name")
    hot = features.copy()
    hot.loc[hot["issue_date"] > TODAY - timedelta(days=28), "tmax"] += 15
    shifted = monitor.drift(hot, labels, TODAY, train_start, train_end).set_index("name")
    assert calm.loc["tmax", "status"] != "warning" and shifted.loc["tmax", "status"] == "warning"
    assert set(calm.index) == {"tmax", "tmin", "precip_sum", "shortwave_sum", "wind_max", "label"}


def test_drift_reference_holds_only_the_training_years(store_root, features):
    labels = pd.read_parquet(store_root / fs.LABELS_PATH)
    train_start, train_end = features["issue_date"].min(), date(2025, 12, 31)
    shifted = (pd.to_datetime(labels["date"]) - pd.DateOffset(years=5)).dt.date
    older = labels.assign(date=shifted, label=labels["label"] + 50)  # same days, years before training
    plain = monitor.drift(features, labels, TODAY, train_start, train_end).set_index("name")
    both = pd.concat([older, labels])
    mixed = monitor.drift(features, both, TODAY, train_start, train_end).set_index("name")
    assert mixed.loc["label", "shift"] == pytest.approx(plain.loc["label", "shift"], nan_ok=True)
    assert not np.isnan(plain.loc["label", "shift"])


# --- page, daily run, end of polling ---------------------------------------------------


def test_page_shows_forecast_version_and_status(store_root, features, champion, tmp_path):
    log = predict.predict_issue(features, TODAY, champion, "rev1")
    labels = pd.read_parquet(store_root / fs.LABELS_PATH)
    mae = monitor.live_mae(log.assign(target_date=log["target_date"] - timedelta(days=30)), labels)
    drift_table = pd.DataFrame(
        {"name": ["tmax", "label"], "shift": [0.7, np.nan], "status": ["watch", "no data"]}
    )
    scales = {"today": 364, "before": 360}
    past = predict.backfill(features, TODAY - timedelta(days=1), champion, "rev1")
    history = monitor.recent(past, labels, TODAY)

    def build(day, folder="site"):
        return site.build(tmp_path / folder, log, mae, drift_table, scales, history, day)

    health = build(TODAY)
    assert health["status"] == "ok" and health["model_version"] == champion.version
    assert health["feature_time"] == str(TODAY) and health["data_revision"] == "rev1"
    page = (tmp_path / "site" / "index.html").read_text()
    assert f"Model {champion.version}" in page and "<svg" in page and "Up to date" in page
    assert "lower is better" in page and "Max. temperature" in page and "Scales reporting" in page
    assert "Typical error" in page and 'class="band"' in page and "<details>" in page
    assert "In the last 30 measured days" in page and page.count("<svg") == 2
    assert "$" not in page  # every template field is filled
    # strict JSON for every file, a missing drift value becomes null
    monitoring = json.loads((tmp_path / "site" / "monitoring.json").read_text())
    assert monitoring["drift"][1]["shift"] is None and monitoring["n_scales"]["today"] == 364
    assert json.loads((tmp_path / "site" / "predictions.json").read_text())[0]["issue_date"] == str(TODAY)
    stale = build(TODAY + timedelta(days=2), "stale")
    assert stale["status"] == "stale" and "2 days old" in (tmp_path / "stale" / "index.html").read_text()
    assert build(POLLING_END + timedelta(days=1), "end")["status"] == "polling_ended"


def test_page_handles_missing_persistence_and_outliers(features, champion, tmp_path, store_root):
    log = predict.predict_issue(features, TODAY, champion, "rev1").assign(persistence=np.nan)
    log.loc[0, "climatology"] = -15.0  # far outside the usual range
    labels = pd.read_parquet(store_root / fs.LABELS_PATH)
    empty = monitor.live_mae(pd.DataFrame(), labels)
    drift_table = pd.DataFrame(columns=["name", "shift", "status"])
    site.build(tmp_path, log, empty, drift_table, {"today": None}, pd.DataFrame(), TODAY)
    page = (tmp_path / "index.html").read_text()
    assert "n/a" in page and "nan" not in page.lower().replace("nectar", "")
    assert site.ticks(-15.0, 0.0)[0] <= -15.0 and site.ticks(0.0, 0.0) == [0.0]


def test_page_without_any_forecast(store_root, tmp_path):
    labels = pd.read_parquet(store_root / fs.LABELS_PATH)
    empty = monitor.live_mae(pd.DataFrame(), labels)
    drift_table = pd.DataFrame(columns=["name", "shift", "status"])
    health = site.build(
        tmp_path,
        pd.DataFrame(),
        empty,
        drift_table,
        {"today": None},
        monitor.recent(pd.DataFrame(), labels, TODAY),
        TODAY,
    )
    assert health["status"] == "stale" and health["model_version"] is None
    assert "No forecast yet" in (tmp_path / "index.html").read_text()


def test_the_newest_forecast_of_a_day_wins_after_a_rollback(features, champion):
    first = predict.predict_issue(features, TODAY, champion, "rev1").assign(
        predicted_at="2026-09-30T09:00:00+02:00"
    )
    again = first.assign(model_version="v0", predicted_at="2026-09-30T10:00:00+02:00")
    latest = site.latest_forecast(pd.concat([first, again]))
    assert len(latest) == 10 and set(latest["model_version"]) == {"v0"}


def test_recent_days_take_the_same_morning_forecast_and_prefer_live():
    d1, d2, d3 = date(2026, 6, 1), date(2026, 6, 2), date(2026, 6, 3)
    log = pd.DataFrame(
        {
            "target_date": [d1, d1, d1, d2, d3],
            "h": [1, 1, 2, 1, 1],
            "source": ["backfill", "live", "live", "backfill", "backfill"],
            "predicted_at": ["a", "b", "b", "a", "a"],
            "prediction": [0.0, 1.0, 9.0, 2.0, 3.0],
            "persistence": [0.0] * 5,
            "climatology": [0.5] * 5,
        }
    )
    labels = pd.DataFrame({"date": [d1, d2, d3], "label": [1.5, 2.5, 0.0], "is_final": [True, True, False]})
    rows = monitor.recent(log, labels, today=date(2026, 6, 10), days=30)
    assert list(rows["target_date"]) == [d1, d2]  # d3 is not measured yet
    assert list(rows["prediction"]) == [1.0, 2.0] and list(rows["measured"]) == [1.5, 2.5]
    assert len(monitor.recent(log, labels, today=date(2026, 6, 10), days=1)) == 1
    assert monitor.recent(pd.DataFrame(), labels, date(2026, 6, 10)).empty


def test_scale_count_today_and_four_weeks_ago():
    counts = pd.DataFrame(
        {
            "poll_date": [date(2026, 11, 1), date(2026, 11, 20), date(2026, 12, 1)],
            "n_scales": [360, None, 364],
        }
    )
    assert monitor.scale_count(counts, date(2026, 12, 2)) == {"today": 364, "before": 360}
    assert monitor.scale_count(None, date(2026, 12, 2)) == {"today": None, "before": None}


def test_daily_run_writes_forecast_monitoring_and_page(store_root, champion, tmp_path):
    store = fs.FeatureStore(tmp_path / "out")
    health, mae, _ = run.daily(store_root, "rev1", store, champion, TODAY, tmp_path / "site")
    assert health["status"] == "ok"
    assert (tmp_path / "out" / predict.predictions_path(TODAY, champion.version)).exists()
    assert (tmp_path / "out" / monitor.monitoring_path(TODAY)).exists()
    assert (tmp_path / "site" / "index.html").exists()
    # A day without features: nothing new is predicted, the page shows the latest forecast as stale.
    later = TODAY + timedelta(days=5)
    stale, _, _ = run.daily(store_root, "rev1", store, champion, later, tmp_path / "site2")
    assert stale["status"] == "stale" and stale["feature_time"] == str(TODAY)


def test_feature_pipeline_stops_after_the_polling_end(monkeypatch):
    class AfterEnd(pipeline.datetime):
        @classmethod
        def now(cls, tz=None):
            end = POLLING_END + pipeline.timedelta(days=1)
            return pipeline.datetime(end.year, end.month, end.day, 9, 0, tzinfo=tz)

    monkeypatch.setattr(pipeline, "datetime", AfterEnd)
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: pytest.fail("must not poll after the end"))
    assert pipeline.main(["--local"]) == 0


# --- deploy and smoke test -------------------------------------------------------------


def test_space_url():
    assert (
        deploy.space_url("Whalesharkking/nectarflow") == "https://whalesharkking-nectarflow.static.hf.space"
    )


def test_deploy_uploads_and_checks_this_build(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "77")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    info = site.health(pd.DataFrame(), "stale", TODAY)
    assert info["deploy_id"] == "77-2"  # a re-run never passes with the page of the first attempt
    (tmp_path / "health.json").write_text(json.dumps(info))
    calls = {}

    class FakeApi:
        def __init__(self, token):
            calls["token"] = token

        def create_repo(self, repo_id, **kwargs):
            calls["repo"] = (repo_id, kwargs["space_sdk"])

        def upload_folder(self, **kwargs):
            calls["folder"] = kwargs["folder_path"]
            return SimpleNamespace(oid="abcdef123456")

    monkeypatch.setattr(deploy, "HfApi", FakeApi)
    monkeypatch.setattr(deploy, "smoke_test", lambda url, expected: calls.update(url=url, expected=expected))
    monkeypatch.setenv("HF_SPACE_ID", "Whalesharkking/nectarflow")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    assert deploy.main([str(tmp_path)]) == 0
    assert calls["repo"] == ("Whalesharkking/nectarflow", "static") and calls["folder"] == tmp_path
    assert calls["expected"] == {"deploy_id": "77-2", "model_version": None, "status": "stale"}
    monkeypatch.delenv("HF_SPACE_ID")
    assert deploy.main([str(tmp_path)]) == 1


def test_smoke_test_accepts_only_this_build():
    build = {"deploy_id": "42", "model_version": "v1", "status": "ok"}

    def server(body):
        return SimpleNamespace(get=lambda *a, **k: SimpleNamespace(ok=True, json=lambda: body))

    assert deploy.smoke_test("https://x", build, http=server(build), timeout_s=0) == build
    with pytest.raises(RuntimeError, match="does not serve this build"):
        deploy.smoke_test("https://x", build, http=server({**build, "deploy_id": "41"}), timeout_s=0)
    with pytest.raises(RuntimeError, match="does not serve this build"):
        deploy.smoke_test("https://x", build, http=server(["not", "a", "dict"]), timeout_s=0)


# --- rollback and the CLI against a local MLflow store ---------------------------------


def test_rollback_moves_the_champion_alias(model_dir, tmp_path, tracking):  # noqa: F811
    reg = MlflowRegistry(tmp_path / "cache")
    for promote in (True, True):
        with mlflow.start_run():
            reg.register(model_dir, promote=promote)
    assert reg.champion().version == "v2"
    reg.set_champion("v1")
    assert reg.champion().version == "v1"
    with pytest.raises(MlflowException):
        reg.set_champion("v9")
    with pytest.raises(ValueError):
        reg.set_champion("latest")


def test_registry_cli_and_inference_main_offline(store_root, model_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("HF_DATASET_REPO", "user/features")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(fs, "download_revision", lambda *a, **k: (store_root, "rev-main"))
    before = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    try:
        assert run.main(["--local", "--today", str(TODAY)]) == 1  # no MLflow server configured
        registry.use_local_store(tmp_path / "data")
        mlflow.set_experiment("nectarflow")
        with mlflow.start_run():
            MlflowRegistry(tmp_path / "c").register(model_dir, promote=True)
        assert registry.main(["champion", "--offline"]) == 0
        assert "champion: v1" in capsys.readouterr().out
        assert registry.main(["set-champion", "--offline"]) == 2  # version missing

        site_dir = tmp_path / "site"
        assert run.main(["--offline", "--local", "--today", str(TODAY), "--site-dir", str(site_dir)]) == 0
        assert json.loads((site_dir / "health.json").read_text())["model_version"] == "v1"
        runs = mlflow.search_runs(experiment_names=["nectarflow-inference"], output_format="list")
        assert runs and runs[0].data.tags["model_version"] == "v1" and "drift_tmax" in runs[0].data.metrics
    finally:
        mlflow.end_run()
        mlflow.set_tracking_uri(before[0])
        mlflow.set_registry_uri(before[1])
