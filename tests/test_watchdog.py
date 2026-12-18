"""Watchdog of the daily run (MS3 review E3), without network."""

from datetime import datetime, timedelta

from nectarflow.common.config import POLLING_END, TZ
from nectarflow.features import watchdog

DAY = datetime(2026, 12, 18, 13, 0, tzinfo=TZ)


def run(now, present, active=False):
    started = []
    code = watchdog.check(now, lambda day: present, lambda: active, lambda: started.append(True))
    return code, bool(started)


def test_features_present_is_green_and_starts_nothing():
    assert run(DAY, present=True) == (0, False)


def test_missing_features_start_the_daily_run_and_report_it():
    assert run(DAY, present=False) == (1, True)


def test_too_late_to_start_today_only_reports():
    assert run(DAY.replace(hour=watchdog.LATEST_START_HOUR), present=False) == (1, False)


def test_nothing_to_watch_after_the_polling_end():
    after = datetime.combine(POLLING_END + timedelta(days=1), DAY.time(), tzinfo=TZ)
    assert run(after, present=False) == (0, False)


def test_a_queued_or_running_daily_run_is_not_started_twice():
    assert run(DAY, present=False, active=True) == (0, False)


def test_a_late_run_at_night_checks_yesterday_and_starts_nothing():
    night = DAY.replace(hour=2)
    seen = []
    code = watchdog.check(
        night, lambda day: seen.append(day) or False, lambda: False, lambda: seen.append("start")
    )
    assert code == 1 and seen == [night.date() - timedelta(days=1)]  # yesterday, no start
    assert watchdog.check(night, lambda day: True, lambda: False, lambda: None) == 0
