"""Forward-only event research. Event alerts never change the daily trade decision."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from research.hybrid_core import FORECAST_LEAD_DAYS, OOS_START, utc_now
from research.large_moves import HORIZONS

VERSION = "forward-event-wf-v1"
BASELINE = "Base rate"
MODEL_NAMES = (BASELINE, "Technical", "Index + Astro", "Fusion")
PIVOT_RADIUS = 5


@dataclass(frozen=True)
class EventSpec:
    family: str
    direction: str
    window: int
    threshold: float = 0.0
    confirmation: int = 0

    @property
    def key(self) -> str:
        return f"{self.family}-{self.direction}-{self.window}d"

    @property
    def label_days(self) -> int:
        return self.window + self.confirmation


SPECS = {
    spec.key: spec for spec in [
        *(EventSpec("move", direction, window, threshold)
          for window, threshold in HORIZONS.items() for direction in ("up", "down")),
        EventSpec("pivot", "high", 3, confirmation=PIVOT_RADIUS),
        EventSpec("pivot", "low", 3, confirmation=PIVOT_RADIUS),
        *(EventSpec("trend", direction, window, threshold)
          for window, threshold in ((7, .08), (14, .12)) for direction in ("up", "down")),
    ]
}


def event_targets(market: pd.DataFrame, spec: EventSpec) -> pd.DataFrame:
    prices = market[["timestamp", "open", "close"]].copy()
    prices["date"] = pd.to_datetime(prices.pop("timestamp"), utc=True).dt.tz_convert(None).dt.normalize()
    prices = prices.drop_duplicates("date", keep="last").set_index("date").sort_index().asfreq("D")
    prices = prices.where(np.isfinite(prices) & prices.gt(0))
    close, open_ = prices["close"], prices["open"]
    valid = (open_.notna() & close.notna()).astype(int)
    if spec.family == "pivot":
        pivot_ok = valid.rolling(2 * PIVOT_RADIUS + 1, center=True).sum().eq(2 * PIVOT_RADIUS + 1)
        compare = close.gt if spec.direction == "high" else close.lt
        pivot = pivot_ok.copy()
        for offset in range(1, PIVOT_RADIUS + 1):
            pivot &= compare(close.shift(offset)) & compare(close.shift(-offset))
        flags = pd.concat([pivot.shift(-offset, fill_value=False) for offset in range(spec.window)], axis=1)
        ready = pivot_ok.astype(int).rolling(spec.window).sum().shift(1 - spec.window).eq(spec.window)
        event = flags.any(axis=1)
        offsets = flags.to_numpy().argmax(axis=1)
        outcome_date = (pd.Series(prices.index, index=prices.index) + pd.to_timedelta(offsets, unit="D")).where(event & ready)
        move = pd.Series(np.nan, index=prices.index)
    else:
        ready = valid.rolling(spec.window).sum().shift(1 - spec.window).eq(spec.window)
        move = close.shift(1 - spec.window) / open_ - 1
        signed = move if spec.direction == "up" else -move
        event = signed.gt(spec.threshold)
        if spec.family == "trend":
            # Compare the endpoint move with the total close-to-close path, including the first session.
            log_close = np.log(close)
            path = log_close.diff().abs().shift(-1).rolling(spec.window - 1).sum().shift(2 - spec.window)
            path = path + (log_close - np.log(open_)).abs()
            efficiency = np.log1p(move).abs() / path.replace(0, np.nan)
            event &= efficiency.ge(.50)
        outcome_date = pd.Series(prices.index + pd.Timedelta(days=spec.window - 1), index=prices.index).where(event & ready)
    return pd.DataFrame({
        "actual_event": event.astype(float).where(ready),
        "actual_move": move.where(ready),
        "event_date": outcome_date,
    })


def _features(groups: dict, frame: pd.DataFrame) -> dict[str, list[str]]:
    technical = [
        "market_return_1", "market_return_3", "market_return_7", "volatility_7",
        "volatility_21", "volatility_regime_z", "distance_ma20", "distance_ma50",
        "trend_regime_score", "rsi14", "atr14_pct", "spot_quote_z20",
        "intraday_realized_vol_1h", "intraday_realized_vol_4h",
    ]
    index = [
        "index_BTC", "index_me", "gap_index", "gap_index_change", "index_btc_change_1",
        "index_me_change_1", "index_btc_slope_3", "index_me_slope_3", "index_corr_5",
        "same_phase", "opposite_phase", "cross_count_6", "staggered_top_turn_3",
        "staggered_bottom_turn_3", "astro_composite_change_1", "astro_volatility_z30",
        "astro_index_alignment", "astro_index_tension", "astro_event", "dow_sin", "dow_cos",
    ]
    return {
        key: [column for column in dict.fromkeys(columns) if column in frame]
        for key, columns in (
            ("Technical", technical), ("Index + Astro", index),
            ("Fusion", [*technical, *index, *groups.get("etf", [])]),
        )
    }


def _live_brier(ledger: list[dict], cutoff: pd.Timestamp, spec: EventSpec) -> tuple[dict[str, float], int]:
    # One row per non-overlapping outcome window, only if it was graded before selection.
    candidates = sorted(
        (row for row in ledger if row["task"] == spec.key and row.get("evaluated_at")
         and pd.Timestamp(row["evaluated_at"]) <= cutoff
         and all(model in row["candidates"] for model in MODEL_NAMES)),
        key=lambda row: row["date"], reverse=True,
    )
    sample: list[dict] = []
    for row in candidates:
        if not sample or (pd.Timestamp(sample[-1]["date"]) - pd.Timestamp(row["date"])).days >= spec.label_days:
            sample.append(row)
        if len(sample) >= 60:
            break
    if len(sample) < 20:
        return {}, len(sample)
    return {
        model: float(np.mean([(row["candidates"][model] - row["actual_event"]) ** 2 for row in sample]))
        for model in MODEL_NAMES
    }, len(sample)


def _precision_lower(hits: int, n: int) -> float:
    if not n:
        return 0.
    precision = hits / n
    z = 1.645
    return float((precision + z*z/(2*n) - z*np.sqrt(precision*(1-precision)/n + z*z/(4*n*n))) / (1 + z*z/n))


def _validated_threshold(p: np.ndarray, y: np.ndarray, prior: float) -> float | None:
    """Fixed alert budget and positive validation lift; ties cannot evade the budget."""
    prevalence = max(prior, float(y.mean()))
    for quantile in (.85, .90, .95):
        threshold = float(np.quantile(p, quantile))
        flags = p >= threshold
        n = int(flags.sum())
        if n < 8 or n > np.ceil(.15 * len(p)):
            continue
        hits = int(y[flags].sum())
        if hits >= 3 and _precision_lower(hits, n) > prevalence:
            return threshold
    return None


def _predictions(history: pd.DataFrame, target: pd.DataFrame, origin: pd.Timestamp, spec: EventSpec,
                 features: dict[str, list[str]], ledger: list[dict] | None = None,
                 selection_at: pd.Timestamp | None = None) -> list[dict]:
    if target.empty:
        return []
    outcome_end = history.index + pd.Timedelta(days=spec.label_days - 1)
    available = history.loc[outcome_end <= origin - pd.Timedelta(days=FORECAST_LEAD_DAYS)]
    cal_start = origin - pd.Timedelta(days=330)
    val_start = origin - pd.Timedelta(days=180)
    purge = pd.Timedelta(days=spec.label_days + FORECAST_LEAD_DAYS - 1)
    train = available.loc[(available.index >= origin - pd.Timedelta(days=1460)) & (available.index <= cal_start - purge)]
    cal = available.loc[(available.index >= cal_start) & (available.index <= val_start - purge)]
    val = available.loc[available.index >= val_start]
    if len(train) < 365 or len(cal) < 60 or len(val) < 60:
        return []
    prior = float((train["actual_event"].sum() + 1) / (len(train) + 2))
    probabilities = {BASELINE: np.full(len(target), prior)}
    validation = {BASELINE: np.full(len(val), prior)}
    if train["actual_event"].value_counts().reindex([0, 1], fill_value=0).min() >= 15:
        for name, columns in features.items():
            if not columns:
                continue
            classifier = make_pipeline(
                SimpleImputer(keep_empty_features=True), StandardScaler(),
                LogisticRegression(C=.025, max_iter=300, random_state=42),
            ).fit(train[columns], train["actual_event"].astype(int))
            calibrator = None

            def logits(data: pd.DataFrame) -> np.ndarray:
                p = classifier.predict_proba(data[columns])[:, 1].clip(1e-5, 1 - 1e-5)
                return np.log(p / (1 - p)).reshape(-1, 1)

            if cal["actual_event"].value_counts().reindex([0, 1], fill_value=0).min() >= 5:
                calibrator = LogisticRegression(C=.1, random_state=42).fit(logits(cal), cal["actual_event"].astype(int))
            for output, data in ((probabilities, target), (validation, val)):
                output[name] = (
                    calibrator.predict_proba(logits(data))[:, 1] if calibrator is not None
                    else classifier.predict_proba(data[columns])[:, 1]
                )
    losses = {name: float(np.mean((p - val["actual_event"].to_numpy()) ** 2)) for name, p in validation.items()}
    # Official model selection is performed after today's allowed grading, not during the past cutoff.
    live, live_n = _live_brier(ledger, selection_at, spec) if ledger and selection_at is not None else ({}, 0)
    weight = live_n / (live_n + 100) if live else 0
    ranking = sorted(losses, key=lambda name: (1 - weight) * losses[name] + weight * live.get(name, losses[name]))
    champion = ranking[0]
    thresholds = {
        model: _validated_threshold(p, val["actual_event"].to_numpy(), prior) if model != BASELINE else None
        for model, p in validation.items()
    }
    threshold = thresholds[champion]
    rows = []
    for idx, date in enumerate(target.index):
        probability = float(probabilities[champion][idx])
        rows.append({
            "date": date.strftime("%Y-%m-%d"), "task": spec.key,
            "probability": probability, "base_probability": prior, "alert_threshold": threshold,
            "alert": threshold is not None and probability >= threshold,
            "model": champion, "candidates": {name: float(p[idx]) for name, p in probabilities.items()},
            "candidate_thresholds": {name: value for name, value in thresholds.items() if value is not None},
            "validation_brier": losses,
            "ranked_candidates": ranking, "live_selection_samples": live_n,
            "training_end": train.index[-1].strftime("%Y-%m-%d"),
            "selection_end": val.index[-1].strftime("%Y-%m-%d"),
            "information_cutoff": (date - pd.Timedelta(days=FORECAST_LEAD_DAYS - 1)).strftime("%Y-%m-%dT00:00:00Z"),
        })
    return rows


GRADE_FIELDS = {"actual_event", "actual_move", "event_date", "status", "evaluated_at"}


def priority_digest(row: dict) -> str:
    frozen = {key: value for key, value in row.items() if key not in GRADE_FIELDS and key != "digest"}
    return hashlib.sha256(json.dumps(frozen, sort_keys=True, allow_nan=False).encode()).hexdigest()


def maturity(row: dict) -> pd.Timestamp:
    return pd.Timestamp(row["date"], tz="UTC") + pd.Timedelta(days=SPECS[row["task"]].label_days, hours=3)


def _grade(row: dict, targets: pd.DataFrame, now: pd.Timestamp) -> bool:
    if row.get("evaluated_at") or now < maturity(row):
        return False
    date = pd.Timestamp(row["date"])
    if date not in targets.index or pd.isna(targets.at[date, "actual_event"]):
        return False
    actual = targets.loc[date]
    hit = int(actual["actual_event"])
    row.update(
        actual_event=hit,
        actual_move=float(actual["actual_move"]) if pd.notna(actual["actual_move"]) else None,
        event_date=actual["event_date"].strftime("%Y-%m-%d") if pd.notna(actual["event_date"]) else None,
        status=("hit" if hit else "false-alarm") if row["alert"] else ("missed" if hit else "quiet"),
        evaluated_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    return True


def _metric(rows: list[dict], model: str, source: str, task: str) -> dict:
    y = np.array([r["actual_event"] for r in rows], dtype=int)
    p = np.array([r["probability"] if model == "Selected" else r["candidates"][model] for r in rows])
    alert = np.array([r["alert"] if model == "Selected" else model in r["candidate_thresholds"]
                      and r["candidates"][model] >= r["candidate_thresholds"][model]
                      and (source != "official" or r["alert_evidence"][model]["alert_allowed"]) for r in rows])
    tp, fp, actual = int((alert & (y == 1)).sum()), int((alert & (y == 0)).sum()), int(y.sum())
    base_brier = float(np.mean((np.array([r["base_probability"] for r in rows]) - y) ** 2))
    brier = float(np.mean((p - y) ** 2))
    leads = [(pd.Timestamp(r["event_date"]) - pd.Timestamp(r["date"])).days + FORECAST_LEAD_DAYS - 1
             for r, flagged in zip(rows, alert) if flagged and r["event_date"] and source == "walk-forward"]
    if source == "official":
        leads = [(pd.Timestamp(r["event_date"], tz="UTC") - pd.Timestamp(r["issued_at"])).total_seconds() / 86400
                 for r, flagged in zip(rows, alert) if flagged and r["event_date"]]
    return dict(task=task, source=source, model=model, samples=len(rows), events=actual,
                hits=tp, false_alarms=fp, missed=actual - tp, precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / actual if actual else None, base_rate=float(y.mean()), brier=brier,
                brier_skill=1 - brier / base_brier if base_brier else None,
                average_precision=float(average_precision_score(y, p)) if actual else None,
                median_lead_days=float(np.median(leads)) if leads else None)


def priority_metrics(historical: list[dict], official: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for source, rows in (("walk-forward", historical), ("official", official)):
        for row in rows:
            if row.get("evaluated_at"):
                grouped.setdefault((source, row["task"]), []).append(row)
    return [
        _metric(rows, model, source, task)
        for (source, task), rows in grouped.items()
        for model in ("Selected", *MODEL_NAMES)
        if model == "Selected" or all(model in r["candidates"] for r in rows)
    ]


def oos_alert_evidence(rows: list[dict], model: str, selection_at: pd.Timestamp, spacing: int) -> dict:
    # Evaluate a date-spaced subsample independently of probabilities and outcomes.
    sampled = [row for row in rows
               if row.get("evaluated_at") and pd.Timestamp(row["evaluated_at"]) <= selection_at
               and model in row["candidates"] and (pd.Timestamp(row["date"]) - OOS_START).days % spacing == 0]
    alerted = [row for row in sampled if model in row["candidate_thresholds"]
               and row["candidates"][model] >= row["candidate_thresholds"][model]]
    count = len(alerted)
    hits = sum(row["actual_event"] for row in alerted)
    base = sum(row["actual_event"] for row in sampled) / len(sampled) if sampled else 0.
    return {"alert_allowed": count >= 12 and _precision_lower(hits, count) > base,
            "oos_alerts": count, "oos_hits": hits, "oos_base": base}


def build_priority_research(frame: pd.DataFrame, groups: dict, market: pd.DataFrame, state: dict,
                            previous: dict | None, fast: bool, clock: Callable[[], pd.Timestamp] = utc_now) -> dict:
    selection_at = clock()
    now = selection_at.strftime("%Y-%m-%dT%H:%M:%SZ")
    closed = pd.to_datetime(market["timestamp"], utc=True) < selection_at.normalize()
    market = market.loc[closed]
    latest = pd.to_datetime(market["timestamp"], utc=True).max().tz_convert(None).normalize()
    first = latest + pd.Timedelta(days=FORECAST_LEAD_DAYS)
    target_open = first.tz_localize("UTC")
    cutoff = target_open - pd.Timedelta(days=FORECAST_LEAD_DAYS - 1)
    features = _features(groups, frame)
    frame = frame.set_index("date").sort_index()
    ledger = state.setdefault("priority_event_forecasts", [])
    for row in ledger:
        if row.get("digest") != priority_digest(row):
            raise ValueError(f"Priority event integrity check failed: {row.get('id')}")
    reuse = bool(fast and previous and previous.get("version") == VERSION and previous.get("historical"))
    cached: dict[str, list[dict]] = {}
    if reuse:
        for row in previous["historical"]:
            cached.setdefault(row["task"], []).append(dict(row))
    evaluated = 0
    historical, new_rows = [], []
    for key, spec in SPECS.items():
        labels = event_targets(market, spec)
        for row in ledger:
            if row["task"] == key:
                evaluated += int(_grade(row, labels, selection_at))
        joined = frame.join(labels[["actual_event"]])
        history = joined.loc[joined["actual_event"].notna()]
        rows = cached.get(key, [])
        if not rows:
            for month in pd.date_range(OOS_START, latest, freq="MS"):
                test = joined.loc[(joined.index >= month) & (joined.index < month + pd.offsets.MonthBegin())
                                  & (joined.index <= latest)]
                rows.extend(_predictions(history, test, month, spec, features))
            for row in rows:
                for field in ("validation_brier", "ranked_candidates", "live_selection_samples"):
                    row.pop(field)
        for row in rows:
            _grade(row, labels, selection_at)
        historical.extend(rows)
        identity = f"{VERSION}|{key}|{first:%Y-%m-%d}"
        if cutoff + pd.Timedelta(hours=3) <= selection_at < target_open and not any(r["id"] == identity for r in ledger):
            target = joined.loc[joined.index == first]
            for row in _predictions(history, target, first, spec, features, ledger, selection_at):
                evidence = {
                    model: oos_alert_evidence(rows, model, selection_at, spec.label_days)
                    for model in row["candidates"]
                }
                row["alert_evidence"] = evidence
                row["alert"] = row["alert"] and evidence[row["model"]]["alert_allowed"]
                new_rows.append(dict(row, id=identity, version=VERSION, selection_at=now))
    issued = clock()
    if cutoff + pd.Timedelta(hours=3) <= issued < target_open:
        for row in new_rows:
            row.update(issued_at=issued.strftime("%Y-%m-%dT%H:%M:%SZ"), evaluated_at=None, status="pending")
            row["digest"] = priority_digest(row)
            ledger.append(row)
    if issued.normalize() > selection_at.normalize():
        # A long weekly run may cross maturity; don't publish overdue grades.
        for key, spec in SPECS.items():
            labels = event_targets(market, spec)
            for row in ledger:
                if row["task"] == key:
                    evaluated += int(_grade(row, labels, issued))
    return {
        "version": VERSION, "generated_at": issued.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tasks": [{"key": s.key, **vars(s), "label_days": s.label_days} for s in SPECS.values()],
        "next": [row for row in ledger if row["date"] == first.strftime("%Y-%m-%d")],
        "official": ledger, "historical": historical, "metrics": priority_metrics(historical, ledger),
        "evaluated_this_run": evaluated,
    }
