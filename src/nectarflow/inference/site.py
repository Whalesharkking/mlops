"""The forecast page for the Hugging Face Static Space.

Plain HTML rendered by the pipeline, with an inline SVG chart and no JavaScript, so it shows
at once, even after a night without visitors. Files: index.html, health.json (status, model
version, feature time), predictions.json, monitoring.json and README.md (Space configuration).
"""

import html
import json
import math
import os
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from string import Template

import pandas as pd

from nectarflow.common.config import (
    DRIFT_WARNING,
    DRIFT_WATCH,
    DRIFT_WINDOW_DAYS,
    FINAL_LAG_DAYS,
    POLLING_END,
)

PAGE = Template(Path(__file__).with_name("page.html").read_text())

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

# name on the page, colour (CSS variable of page.html, light and dark, colour-blind safe), dashed line
SERIES = {
    "prediction": ("Model", "var(--c-model)", False),
    "climatology": ("Climatology", "var(--c-clim)", False),
    "persistence": ("Persistence", "var(--c-pers)", True),
}
INPUT_NAMES = {
    "tmax": "Max. temperature",
    "tmin": "Min. temperature",
    "precip_sum": "Precipitation",
    "shortwave_sum": "Solar radiation",
    "wind_max": "Max. wind",
    "label": "Hive weight change",
}
WEEKDAYS = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")
SOURCES = {"live": "live forecasts", "backfill": "past forecasts"}


def day_text(d: date) -> str:
    return f"{WEEKDAYS[d.weekday()]} {d:%d.%m.}"


def time_text(stamp: str | None) -> str:
    return datetime.fromisoformat(stamp).strftime("%d.%m.%Y, %H:%M") if stamp else "unknown"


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
    run_id = os.environ.get("GITHUB_RUN_ID")
    # a re-run of the same workflow run must not pass the smoke test with the old page
    deploy_id = f"{run_id}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}" if run_id else uuid.uuid4().hex[:12]
    return {
        "status": status,
        "built_on": today.isoformat(),
        "model_version": first.get("model_version"),
        "model_git_commit": first.get("model_git_commit"),
        "feature_time": str(first["issue_date"]) if len(first) else None,
        "predicted_at": first.get("predicted_at"),
        "data_revision": first.get("data_revision"),
        "code_commit": os.environ.get("GITHUB_SHA", "local"),
        "deploy_id": deploy_id,
    }


def status_text(status: str, latest: pd.DataFrame, info: dict, today: date) -> str:
    if latest.empty:
        return "No forecast yet"
    issued = latest["issue_date"].iloc[0]
    if status == "ok":
        return f"Up to date · {time_text(info['predicted_at'])}"
    if status == "polling_ended":
        return f"Data collection ended {POLLING_END:%d.%m.%Y} · last forecast {issued:%d.%m.%Y}"
    age = (today - issued).days
    return f"No forecast today · latest from {issued:%d.%m.%Y}, {age} day{'' if age == 1 else 's'} old"


def typical_error(mae: pd.DataFrame, version: str | None) -> float | None:
    """MAE of the deployed version, from its column with the most scored forecasts."""
    own = mae[mae["model_version"] == version]
    return None if own.empty else float(own.loc[own["n"].idxmax(), "prediction"])


def ticks(low: float, high: float) -> list[float]:
    """Round axis values, about four to six of them."""
    span = (high - low) or 0.01
    step = next((s for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0) if span / s <= 6), None)
    if step is None:  # an outlier far beyond the usual range
        step = 10.0 ** math.ceil(math.log10(span / 6))
    return [round(i * step, 2) for i in range(math.floor(low / step), math.ceil(high / step) + 1)]


MEASURED = ("Measured", "var(--c-measured)", False)


def line_chart(
    uid: str,
    title: str,
    desc: str,
    days: list[date],
    lines: list[tuple[str, str, bool, list[float]]],
    band: list[tuple[float, float]] | None = None,
    band_name: str = "",
    every: int = 1,
) -> str:
    """Inline SVG line chart in kg/day. ``lines`` are (name, colour, dashed, values), the first is
    drawn on top with dots. ``every`` labels only every n-th day on the x axis."""
    w, h, left, right, top, bottom = 640, 300, 74, 20, 12, 40
    band = band or []
    values = [v for *_, vals in lines for v in vals if not math.isnan(v)] + [b for p in band for b in p]
    grid = ticks(min([*values, 0.0]), max([*values, 0.0]))
    low, high = grid[0], grid[-1]

    def x(i: int) -> float:
        return left + i * (w - left - right) / max(len(days) - 1, 1)

    def y(v: float) -> float:
        return top + (high - v) / ((high - low) or 1) * (h - top - bottom)

    parts = []
    for v in grid:
        line = "zero" if v == 0 else "grid"
        parts.append(f'<line x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="{line}"/>')
        parts.append(f'<text x="{left - 8}" y="{y(v) + 4:.1f}" class="tick end">{v:+.2f}</text>')
    labelled = [i for i in range(len(days)) if (len(days) - 1 - i) % every == 0]  # the newest day always
    for n, i in enumerate(reversed(labelled)):
        odd = " odd" if n % 2 else ""
        parts.append(f'<text x="{x(i):.1f}" y="{h - 14}" class="tick{odd}">{days[i]:%d.%m.}</text>')
    if band:
        upper = [f"{x(i):.1f},{y(hi):.1f}" for i, (_, hi) in enumerate(band)]
        lower = [f"{x(i):.1f},{y(lo):.1f}" for i, (lo, _) in enumerate(band)]
        parts.append(f'<polygon points="{" ".join(upper + lower[::-1])}" class="band"/>')
    for n, (_, color, dashed, vals) in reversed(list(enumerate(lines))):
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals) if not math.isnan(v))
        style = (' stroke-dasharray="6 5"' if dashed else "") + f' stroke-width="{2.5 if n == 0 else 1.75}"'
        parts.append(f'<polyline points="{pts}" fill="none" style="stroke:{color}"{style}/>')
    if lines:
        color, vals = lines[0][1], lines[0][3]
        r = 3 if len(days) <= 12 else 2
        parts += [
            f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="{r}" style="fill:{color}"/>'
            for i, v in enumerate(vals)
        ]

    legend = [
        f'<span><i class="{"dash" if dashed else ""}" style="border-color:{color}"></i>{name}</span>'
        for name, color, dashed, _ in lines
    ]
    if band:
        legend.append(f'<span><i class="swatch"></i>{band_name}</span>')
    return (
        f'<div class="legend"><span class="unit">kg per day</span>{"".join(legend)}</div>'
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-labelledby="{uid}t {uid}d">'
        f'<title id="{uid}t">{html.escape(title)}</title><desc id="{uid}d">{html.escape(desc)}</desc>'
        f"{''.join(parts)}</svg>"
    )


def chart(latest: pd.DataFrame, error: float | None) -> str:
    """The ten forecast days: model with its typical error band, and both baselines."""
    lines = [
        (name, color, dashed, latest[key].astype(float).tolist())
        for key, (name, color, dashed) in SERIES.items()
        if latest[key].notna().any()
    ]
    model = latest["prediction"].astype(float).tolist()
    band = [(v - error, v + error) for v in model] if error else None
    days = list(latest["target_date"])
    desc = (
        f"Model forecast from {min(model):+.2f} to {max(model):+.2f} kg per day between "
        f"{days[0]:%d.%m.} and {days[-1]:%d.%m.}, shown with climatology and persistence."
    )
    band_name = f"Model ± typical error ({error:.2f})" if error else ""
    return line_chart("f", "Forecast of the next ten days", desc, days, lines, band, band_name)


def history_section(history: pd.DataFrame) -> str:
    """The last measured days: what the model said that morning, and what was measured."""
    if history.empty:
        return "<p>No measured day with a forecast yet.</p>"
    days = list(history["target_date"])
    lines = [
        (MEASURED[0], MEASURED[1], False, history["measured"].astype(float).tolist()),
        (
            SERIES["prediction"][0],
            SERIES["prediction"][1],
            False,
            history["prediction"].astype(float).tolist(),
        ),
        (
            SERIES["climatology"][0],
            SERIES["climatology"][1],
            False,
            history["climatology"].astype(float).tolist(),
        ),
    ]
    desc = f"Measured change and same-morning forecasts for {days[0]:%d.%m.} to {days[-1]:%d.%m.}."
    return line_chart("h", f"The last {len(days)} measured days", desc, days, lines, every=5)


def history_sentence(history: pd.DataFrame) -> str:
    model = (history["prediction"] - history["measured"]).abs().mean()
    clim = (history["climatology"] - history["measured"]).abs().mean()
    return (
        f"In the last {len(history)} measured days the forecast made that morning was off by "
        f"{model:.2f} kg per day on average, climatology by {clim:.2f}."
    )


def headline(latest: pd.DataFrame, error: float | None) -> str:
    model = latest["prediction"].astype(float)
    below, days = int((model < 0).sum()), len(model)
    if below * 2 == days:
        trend = "Gains and losses are balanced"
    else:
        trend = f"The colonies are likely to {'lose' if below * 2 > days else 'gain'} weight"
    text = f"{trend}, the forecast is below zero on {below} of {days} days."
    if error is not None and error > model.max() - model.min():
        text += " The differences between the days are smaller than the typical error."
    return text


def _signed(value: float) -> str:
    return "n/a" if pd.isna(value) else f"{value:+.2f}"


def forecast_table(latest: pd.DataFrame) -> str:
    rows = []
    for r in latest.itertuples():
        first = r.h == 1
        cells = "".join(f"<td>{_signed(getattr(r, k))}</td>" for k in SERIES)
        label = day_text(r.target_date) + (" · today" if first else "")
        rows.append(f"<tr{' class=today' if first else ''}><td>{label}</td>{cells}</tr>")
    head = "".join(f"<th>{name}</th>" for name, _, _ in SERIES.values())
    return (
        "<details><summary>Show the values</summary>"
        '<table class="t"><caption>Forecast in kg per day</caption>'
        f"<thead><tr><th>Day</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></details>"
    )


def persistence_day(latest: pd.DataFrame) -> str:
    """The day persistence repeats: the issue date minus FINAL_LAG_DAYS (``mom_1d``)."""
    if latest["persistence"].isna().all():
        return " (missing for this forecast)"
    return f" ({latest['issue_date'].iloc[0] - timedelta(days=FINAL_LAG_DAYS):%d.%m.})"


def live_error(mae: pd.DataFrame) -> tuple[str, str]:
    """Key sentence and the error table with its notes."""
    if mae.empty:
        return "No day with a forecast is measured yet.", ""
    names = {"prediction": "Model", "climatology": "Climatology", "persistence": "Persistence"}
    cols = list(mae.itertuples())
    head = "".join(
        f"<th>{html.escape(SOURCES.get(r.source, r.source))}<br>"
        f"<small>model {html.escape(r.model_version)}, {r.n} values</small></th>"
        for r in cols
    )
    body = "".join(
        f"<tr><td>{label}</td>" + "".join(f"<td>{getattr(r, key):.3f}</td>" for r in cols) + "</tr>"
        for key, label in names.items()
    )
    best = max(cols, key=lambda r: r.n)  # key sentence for the column with the most forecasts
    base_key = min(("climatology", "persistence"), key=lambda k: getattr(best, k))
    base = getattr(best, base_key)
    source = SOURCES.get(best.source, best.source)
    sentence = f"Over all {best.n} {source} the model is off by {best.prediction:.2f} kg per day"
    if base > 0:
        gain = (1 - best.prediction / base) * 100
        sentence += f", {abs(gain):.0f} % {'less' if gain >= 0 else 'more'} than {names[base_key].lower()}"
    sources = set(mae["source"])
    notes = ["One value is one day at one horizon."]
    if "live" not in sources:
        notes.append("No live forecast is measured yet, a day is measured two days after it.")
    if "backfill" in sources:
        notes.append("Past forecasts were made afterwards for days the model did not see in training.")
    notes.append("Errors are larger in spring and summer, when the colonies gain and lose more weight.")
    table = (
        '<table class="t"><caption>Mean absolute error in kg per day, lower is better</caption>'
        f"<thead><tr><th>Predictor</th>{head}</tr></thead><tbody>{body}</tbody></table>"
    )
    return f"{sentence}.", f"{table}<p class='meta'>{' '.join(notes)}</p>"


def quality_section(history: pd.DataFrame, mae: pd.DataFrame) -> str:
    """One lead with both numbers, the chart of the last measured days, the table folded away."""
    sentence, table = live_error(mae)
    lead = (history_sentence(history) + " " if not history.empty else "") + sentence
    details = f"<details><summary>Show the error table</summary>{table}</details>" if table else ""
    return f"<p class='lead'>{lead}</p>{history_section(history)}{details}"


def weather_summary(drift_table: pd.DataFrame) -> tuple[str, str]:
    """Text and status class of the weather tile."""
    counts = drift_table["status"].value_counts() if not drift_table.empty else pd.Series(dtype=int)
    if counts.get("warning", 0):
        return f"{counts['warning']} unusual", "warning"
    if counts.get("watch", 0):
        return f"Normal, {counts['watch']} to watch", "watch"
    if counts.get("stable", 0):
        return "Normal", "stable"
    return "No data", "no-data"


def drift_section(drift_table: pd.DataFrame) -> str:
    rows = []
    for r in drift_table.itertuples():
        value = "" if pd.isna(r.shift) else f"{r.shift:+.2f}"
        badge = f'<span class="badge {r.status.replace(" ", "-")}">{html.escape(r.status)}</span>'
        name = INPUT_NAMES.get(r.name, html.escape(r.name))
        rows.append(f"<tr><td>{name}</td><td>{value}</td><td>{badge}</td></tr>")
    return (
        '<table class="t"><thead><tr><th>Input</th><th>Shift</th><th>Status</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def kpis(latest: pd.DataFrame, error: float | None, drift_table: pd.DataFrame, scales: dict) -> str:
    """Four tiles at the top: today's forecast, typical error, weather, scales reporting."""
    weather, cls = weather_summary(drift_table)
    now, before = scales.get("today"), scales.get("before")
    tiles = [
        ("Today", "n/a" if latest.empty else _signed(latest["prediction"].iloc[0]), "kg per day, model"),
        ("Typical error", "n/a" if error is None else f"±{error:.2f}", "kg per day"),
        ("Weather", f'<span class="badge {cls}">{weather}</span>', f"last {DRIFT_WINDOW_DAYS} days"),
        (
            "Scales reporting",
            "n/a" if now is None else str(now),
            f"{now - before:+d} in {DRIFT_WINDOW_DAYS} days"
            if now is not None and before is not None
            else "in the region",
        ),
    ]
    return "".join(
        f'<div class="kpi"><span>{a}</span><b>{b}</b><small>{c}</small></div>' for a, b, c in tiles
    )


def render(
    latest: pd.DataFrame,
    mae: pd.DataFrame,
    drift_table: pd.DataFrame,
    scales: dict,
    history: pd.DataFrame,
    info: dict,
    today: date,
) -> str:
    error = typical_error(mae, info["model_version"])
    if latest.empty:
        summary, forecast, repeated = "", "<p>No forecast yet.</p>", ""
    else:
        note = (
            "<p class='note'>The measurement of two days ago is missing, "
            "so this forecast is less certain.</p>"
            if latest["momentum_missing"].any()
            else ""
        )
        summary = f"<p class='lead'>{headline(latest, error)}</p>"
        forecast = note + chart(latest, error) + forecast_table(latest)
        repeated = persistence_day(latest)
    text = {k: html.escape(str(v)) if v is not None else "unknown" for k, v in info.items()}
    commit = info["code_commit"]
    return PAGE.substitute(
        status=text["status"],
        status_text=html.escape(status_text(info["status"], latest, info, today)),
        model_version=text["model_version"],
        kpis=kpis(latest, error, drift_table, scales),
        summary=summary,
        forecast=forecast,
        persistence_day=repeated,
        quality=quality_section(history, mae),
        window=str(DRIFT_WINDOW_DAYS),
        watch=f"{DRIFT_WATCH:g}",
        warning=f"{DRIFT_WARNING:g}",
        drift=drift_section(drift_table),
        model_commit=text["model_git_commit"][:7],
        data_revision=text["data_revision"][:7],
        page_code="" if commit == "local" else f" · page <code>{html.escape(commit[:7])}</code>",
        deploy_id=text["deploy_id"],
    )


def _records(df: pd.DataFrame) -> list[dict]:
    """Strict JSON records: dates as ISO text, NaN as null."""
    dates = {c: str for c in ("issue_date", "target_date") if c in df}
    return json.loads(df.astype(dates).to_json(orient="records"))


def build(
    site_dir: Path,
    log: pd.DataFrame,
    mae: pd.DataFrame,
    drift_table: pd.DataFrame,
    scales: dict,
    history: pd.DataFrame,
    today: date,
) -> dict:
    """Write the page folder. Returns the health document."""
    latest = latest_forecast(log)
    info = health(latest, page_status(latest, today), today)
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "index.html").write_text(render(latest, mae, drift_table, scales, history, info, today))
    (site_dir / "health.json").write_text(json.dumps(info, indent=2, default=str))
    (site_dir / "predictions.json").write_text(json.dumps(_records(latest), indent=2))
    monitoring = {"live_mae": _records(mae), "drift": _records(drift_table), "n_scales": scales}
    (site_dir / "monitoring.json").write_text(json.dumps(monitoring, indent=2, allow_nan=False))
    (site_dir / "README.md").write_text(SPACE_README)
    return info
