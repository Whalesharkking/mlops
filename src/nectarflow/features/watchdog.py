"""Watchdog for the daily run (MS3 review E3).

    python -m nectarflow.features.watchdog        # in GitHub Actions, every day at 12:00 UTC

cron-job.org is the only trigger of the daily feature run. If it stops, no features arrive and
the static page keeps showing the last forecast. The watchdog checks whether today's feature
file is on the Hub. If it is missing and there is still time today, it starts the daily run
itself. In both cases it fails, so GitHub sends a mail and the missed trigger is seen.

GitHub starts scheduled runs late, once by 13 hours. A run before EXPECT_HOUR Zurich time is
such a late run of the day before, so it checks that day and only reports, it never starts a
daily run at night, before the weather run of the new day exists.
"""

import logging
import os
import sys
from collections.abc import Callable
from datetime import date, datetime, timedelta

import requests
from huggingface_hub import HfApi

from nectarflow.common.config import POLLING_END, TZ, Settings
from nectarflow.features import store as fs

log = logging.getLogger("nectarflow.watchdog")

# A run started later could end after midnight, when the new weather run of the next day
# exists and the features would belong to the wrong issue date.
LATEST_START_HOUR = 20
# The daily run starts 09:30 or 10:30 Zurich time and may wait two hours for the weather run.
EXPECT_HOUR = 12
DAILY_WORKFLOW = "feature-daily.yml"


def check(
    now: datetime,
    has_features: Callable[[date], bool],
    daily_run_active: Callable[[], bool],
    start_daily_run: Callable[[], None],
) -> int:
    """Exit code of the watchdog: 0 if the expected day has its features, a daily run for today
    is still queued or running, or polling has ended, else 1."""
    today = now.date()
    late = now.hour < EXPECT_HOUR  # a delayed run of yesterday's schedule
    day = today - timedelta(days=1) if late else today
    if day > POLLING_END:
        log.info("polling ended on %s, nothing to watch", POLLING_END)
        return 0
    if has_features(day):
        log.info("features of %s are in the store", day)
        return 0
    if late:
        log.error("no features for %s, found by a late watchdog run, too late to start it", day)
        return 1
    if daily_run_active():
        # the daily run waits up to two hours for a complete weather run, it reports its own failure
        log.info("no features for %s yet, but a daily run is queued or running", day)
        return 0
    if now.hour < LATEST_START_HOUR:
        start_daily_run()
        log.error("no features for %s, the trigger did not run, started the daily run as fallback", day)
    else:
        log.error("no features for %s and it is too late to start the daily run today", day)
    return 1


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    repo, token = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_TOKEN")
    if not settings.hf_repo or not repo or not token:
        log.error("HF_DATASET_REPO, GITHUB_REPOSITORY and GITHUB_TOKEN are required")
        return 1

    api = HfApi(token=settings.hf_token)
    if not api.repo_exists(settings.hf_repo, repo_type="dataset"):
        log.error("dataset %s not found, check HF_DATASET_REPO", settings.hf_repo)
        return 1
    actions = f"https://api.github.com/repos/{repo}/actions/workflows/{DAILY_WORKFLOW}"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}

    def has_features(day: date) -> bool:
        return api.file_exists(settings.hf_repo, fs.features_path(day), repo_type="dataset")

    def daily_run_active() -> bool:
        for status in ("queued", "in_progress"):
            resp = requests.get(f"{actions}/runs", headers=headers, params={"status": status}, timeout=30)
            resp.raise_for_status()
            if resp.json().get("total_count", 0):
                return True
        return False

    def start_daily_run() -> None:
        resp = requests.post(f"{actions}/dispatches", headers=headers, json={"ref": "main"}, timeout=30)
        resp.raise_for_status()

    return check(datetime.now(TZ), has_features, daily_run_active, start_daily_run)


if __name__ == "__main__":
    sys.exit(main())
