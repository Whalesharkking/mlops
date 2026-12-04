"""The forecast page for the Hugging Face Static Space.

Plain HTML rendered by the pipeline, with an inline SVG chart and no JavaScript, so it shows
at once, even after a night without visitors. Files: index.html, health.json (status, model
version, feature time), predictions.json, monitoring.json and README.md (Space configuration).
"""

import html
import json
import os
import uuid
from datetime import date
from pathlib import Path
from string import Template

import pandas as pd

from nectarflow.common.config import POLLING_END

SPACE_README = """---
title: Nectar-Flow Forecast
emoji: 🐝
colorFrom: yellow
colorTo: green
sdk: static
pinned: false
---

Daily forecast of the net hive weight change in the HiveWatch region Nordalpen (HSLU MLOps HS26).
Code: https://github.com/Whalesharkking/mlops.
Hive data: HiveWatch (www.hivewatch.ch). Weather: Open-Meteo.com (CC BY 4.0).
"""

PAGE = Template(Path(__file__).with_name("page.html").read_text())

SERIES = {
    "prediction": ("Model", "#b86e00"),
    "climatology": ("Climatology", "#2f6fc4"),
    "persistence": ("Persistence", "#808080"),
}
MAE_HEADERS = {
    "model_version": "model",
    "n": "rows",
    "prediction": "Model",
    "persistence": "Persistence",
    "climatology": "Climatology",
}
DRIFT_HEADERS = {"name": "input", "shift": "shift in sd"}
STATUS_TEXT = {
    "ok": "Today's forecast",
    "stale": "No forecast for today yet, this is the latest one",
    "polling_ended": "Polling ended on 10.01.2027, this is the last forecast",
}


def latest_forecast(log: pd.DataFrame) -> pd.DataFrame:
    """The newest live forecast: latest issue date, then latest prediction time."""
    live = log[log["source"] == "live"] if not log.empty else log
    if live.empty:
        return live
    newest = live[live["issue_date"] == live["issue_date"].max()]
    return newest[newest["predicted_at"] == newest["predicted_at"].max()].sort_values("h")


def page_status(latest: pd.DataFrame, today: date) -> str:
    if today > POLLING_END:
        return "polling_ended"
    return "ok" if not latest.empty and latest["issue_date"].iloc[0] == today else "stale"


def health(latest: pd.DataFrame, status: str, today: date) -> dict:
    """Deployed version and feature time, checked by the smoke test after every deploy."""
    first = latest.iloc[0] if not latest.empty else {}
    return {
        "status": status,
        "built_on": today.isoformat(),
        "model_version": first.get("model_version"),
        "model_git_commit": first.get("model_git_commit"),
        "feature_time": str(first["issue_date"]) if len(first) else None,
        "predicted_at": first.get("predicted_at"),
        "data_revision": first.get("data_revision"),
        "code_commit": os.environ.get("GITHUB_SHA", "local"),
        "deploy_id": os.environ.get("GITHUB_RUN_ID") or uuid.uuid4().hex[:12],
    }


def chart(latest: pd.DataFrame) -> str:
    """Line chart of the ten forecast days, model and both baselines."""
    w, h, pad = 640, 240, 40
    series = {k: latest[k].astype(float).to_numpy() for k in SERIES if latest[k].notna().any()}
    values = [v for s in series.values() for v in s if v == v]
    low, high = min([*values, 0.0]), max([*values, 0.0])
    span = (high - low) or 1.0
    low, high = low - 0.1 * span, high + 0.1 * span
    days = [d.strftime("%d.%m.") for d in latest["target_date"]]

    def x(i: int) -> float:
        return pad + i * (w - 2 * pad) / max(len(days) - 1, 1)

    def y(v: float) -> float:
        return h - pad + (v - low) / (high - low) * (2 * pad - h)

    parts = [f'<line x1="{pad}" x2="{w - pad}" y1="{y(0):.1f}" y2="{y(0):.1f}" class="zero"/>']
    for i, d in enumerate(days):
        parts.append(f'<text x="{x(i):.1f}" y="{h - pad + 18}" class="tick">{d}</text>')
    for v in (low, 0.0, high):
        parts.append(f'<text x="{pad - 6}" y="{y(v) + 4:.1f}" class="tick end">{v:+.2f}</text>')
    for key, vals in series.items():
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals) if v == v)
        width = 3 if key == "prediction" else 1.5
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{SERIES[key][1]}" stroke-width="{width}"/>'
        )
    legend = " ".join(
        f'<span><i style="background:{color}"></i>{name}</span>'
        for k, (name, color) in SERIES.items()
        if k in series
    )
    svg = f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Forecast chart">{"".join(parts)}</svg>'
    return f'<div class="legend">{legend}</div>{svg}'


def _table(df: pd.DataFrame) -> str:
    return df.to_html(index=False, border=0, float_format=lambda v: f"{v:.3f}", na_rep="", classes="t")


def render(latest: pd.DataFrame, mae: pd.DataFrame, drift_table: pd.DataFrame, info: dict) -> str:
    if latest.empty:
        forecast = "<p>No forecast yet.</p>"
    else:
        rows = latest[["target_date", "h", *SERIES]].rename(
            columns={"target_date": "day", **{k: v[0] for k, v in SERIES.items()}}
        )
        note = "<p class='note'>The label of two days ago was missing, so the momentum inputs are empty.</p>"
        forecast = chart(latest) + (note if latest["momentum_missing"].any() else "") + _table(rows)
    text = {k: html.escape(str(info[k])) for k in ("status", "feature_time", "predicted_at", "model_version")}
    return PAGE.substitute(
        text,
        status_text=html.escape(STATUS_TEXT[info["status"]]),
        data_revision=html.escape(str(info["data_revision"])[:7]),
        code_commit=html.escape(str(info["code_commit"])[:7]),
        forecast=forecast,
        live_error=_table(mae.rename(columns=MAE_HEADERS)) if not mae.empty else "<p>No final day yet.</p>",
        drift=_table(drift_table.rename(columns=DRIFT_HEADERS)),
    )


def build(
    site_dir: Path, log: pd.DataFrame, mae: pd.DataFrame, drift_table: pd.DataFrame, today: date
) -> dict:
    """Write the page folder. Returns the health document."""
    latest = latest_forecast(log)
    info = health(latest, page_status(latest, today), today)
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "index.html").write_text(render(latest, mae, drift_table, info))
    (site_dir / "health.json").write_text(json.dumps(info, indent=2, default=str))
    (site_dir / "predictions.json").write_text(latest.to_json(orient="records", date_format="iso", indent=2))
    monitoring = {"live_mae": mae.to_dict(orient="records"), "drift": drift_table.to_dict(orient="records")}
    (site_dir / "monitoring.json").write_text(json.dumps(monitoring, indent=2, default=str))
    (site_dir / "README.md").write_text(SPACE_README)
    return info
