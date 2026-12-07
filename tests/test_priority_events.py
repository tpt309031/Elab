from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from research.priority_events import (
    BASELINE, MODEL_NAMES, SPECS, _grade, _live_brier, _predictions, _validated_threshold,
    build_priority_research, event_targets, maturity, oos_alert_evidence, priority_digest,
)


def _market(close: list[float], start: str = "2024-01-01") -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.date_range(start, periods=len(close)),
        "close": close, "open": [close[0], *close[:-1]],
    })


def test_pivot_is_forward_only_and_requires_entire_confirmation_window() -> None:
    start = pd.Timestamp("2024-01-07")
    spec = SPECS["pivot-high-3d"]
    market = _market([100.] * 6 + [125.] + [100.] * 7)
    labels = event_targets(market, spec)
    assert labels.at[start, "actual_event"] == 1
    assert labels.at[start, "event_date"] == start
    assert labels.at[start + pd.Timedelta(days=1), "actual_event"] != 1
    assert pd.isna(event_targets(market.iloc[:-1], spec).at[start, "actual_event"])
    assert pd.isna(event_targets(market.drop(index=9), spec).at[start, "actual_event"])
    market.loc[7, "close"] = 125
    assert event_targets(market, spec).at[start, "actual_event"] == 0


def test_pump_and_dump_are_distinct_and_trend_requires_path_efficiency() -> None:
    start = pd.Timestamp("2024-01-01")
    clean = _market([101, 102, 103, 105, 107, 108, 111])
    noisy = _market([101, 124, 90, 125, 92, 130, 111])
    pump = event_targets(clean, SPECS["move-up-5d"])
    assert pump.at[start, "actual_event"] == 0
    assert event_targets(clean, SPECS["move-down-5d"]).at[start, "actual_event"] == 0
    assert event_targets(clean, SPECS["trend-up-7d"]).at[start, "actual_event"] == 1
    assert event_targets(noisy, SPECS["trend-up-7d"]).at[start, "actual_event"] == 0
    assert event_targets(_market([100, 92]), SPECS["move-down-1d"]).iloc[1]["actual_event"] == 1


def test_grade_once_only_after_03_utc_and_keeps_frozen_payload() -> None:
    start = "2024-01-01"
    row = {"date": start, "task": "trend-up-7d", "alert": True, "probability": .5}
    row["digest"] = priority_digest(row)
    targets = event_targets(_market([100, 101, 102, 104, 106, 108, 110]), SPECS[row["task"]])
    ready = maturity(row)
    assert ready == pd.Timestamp("2024-01-08T03:00:00Z")
    assert not _grade(row, targets, ready - pd.Timedelta(seconds=1))
    assert _grade(row, targets, ready)
    assert row["status"] == "hit"
    assert row["digest"] == priority_digest(row)
    assert not _grade(row, targets, ready + pd.Timedelta(days=1))
    assert row["digest"] != priority_digest(dict(row, probability=.51))


def test_walk_forward_ignores_outcomes_not_mature_before_cutoff() -> None:
    origin = pd.Timestamp("2025-01-01")
    spec = SPECS["pivot-high-3d"]
    dates = pd.date_range("2022-01-01", "2025-01-31")
    values = np.arange(len(dates))
    history = pd.DataFrame({"x": np.sin(values / 7), "actual_event": (values % 7 == 0).astype(float)}, index=dates)
    target = history.loc[origin:origin + pd.Timedelta(days=1)]
    features = {"Technical": ["x"]}
    original = _predictions(history, target, origin, spec, features)
    changed = history.copy()
    unavailable = origin - pd.Timedelta(days=spec.label_days)
    changed.loc[unavailable:, "actual_event"] = 1 - changed.loc[unavailable:, "actual_event"]
    assert original == _predictions(changed, target, origin, spec, features)
    assert BASELINE in original[0]["candidates"]
    assert pd.Timestamp(original[0]["selection_end"]) == unavailable - pd.Timedelta(days=1)


def test_live_ranking_uses_only_graded_nonoverlapping_windows() -> None:
    spec = SPECS["trend-up-14d"]
    ledger = [
        {"task": spec.key, "date": date.strftime("%Y-%m-%d"), "actual_event": 1,
         "evaluated_at": (date + pd.Timedelta(days=15)).strftime("%Y-%m-%dT03:00:00Z"),
         "candidates": {model: .8 if model == "Technical" else .1 for model in MODEL_NAMES}}
        for date in pd.date_range("2024-01-01", periods=350)
    ]
    losses, n = _live_brier(ledger, pd.Timestamp("2024-07-01T04:00:00Z"), spec)
    assert n < 20 and not losses
    losses, n = _live_brier(ledger, pd.Timestamp("2025-01-01T04:00:00Z"), spec)
    assert n == 25
    assert losses["Technical"] < losses[BASELINE]


def test_alert_threshold_requires_lift_and_respects_budget() -> None:
    p = np.linspace(.02, .4, 150)
    y = np.zeros(150)
    y[-8:] = 1
    threshold = _validated_threshold(p, y, .06)
    assert threshold is not None
    assert 8 <= int((p >= threshold).sum()) <= 23
    assert _validated_threshold(np.full(150, .4), y, .06) is None
    assert _validated_threshold(p, y[::-1], .06) is None


def test_official_alert_needs_mature_nonoverlapping_oos_evidence() -> None:
    rows = [{
        "date": date.strftime("%Y-%m-%d"), "evaluated_at": "2024-12-01T04:00:00Z",
        "actual_event": int(i < 100), "candidates": {"Technical": .8 if i < 100 else .1},
        "candidate_thresholds": {"Technical": .5},
    } for i, date in enumerate(pd.date_range("2024-01-01", periods=200))]
    at = pd.Timestamp("2024-12-02T03:00:00Z")
    assert not oos_alert_evidence(rows, "Technical", at - pd.Timedelta(days=2), 5)["alert_allowed"]
    result = oos_alert_evidence(rows, "Technical", at, 5)
    assert result["oos_hits"] == result["oos_alerts"] == 20
    assert result["alert_allowed"]
    assert not oos_alert_evidence(rows, "Technical", at, 14)["alert_allowed"]


def test_publication_is_idempotent_and_refuses_tampered_forecast(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = SPECS["move-up-1d"]
    monkeypatch.setattr("research.priority_events.SPECS", {spec.key: spec})
    dates = pd.date_range("2021-01-01", "2024-01-08")
    market = _market([100 + (i % 7) * 2 for i in range(len(dates) - 2)], "2021-01-01")
    frame = pd.DataFrame({"date": dates, "rsi14": np.sin(np.arange(len(dates)))})
    state: dict = {}
    cutoff = pd.Timestamp("2024-01-07T04:00:00Z")
    first = build_priority_research(frame, {}, market, state, None, False, lambda: cutoff)
    assert len(first["next"]) == 1
    original = copy.deepcopy(first["next"])
    second = build_priority_research(frame, {}, market, state, first, True, lambda: cutoff)
    assert second["next"] == original
    assert len(second["official"]) == 1
    state["priority_event_forecasts"][0]["alert"] = not original[0]["alert"]
    with pytest.raises(ValueError, match="integrity"):
        build_priority_research(frame, {}, market, state, first, True, lambda: cutoff)
