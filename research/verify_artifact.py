from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.hybrid_core import grade_forecast
from research.learning import load_learning_state, official_forecast_digest


def _merged_forecasts(*sources: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: dict[str, dict[str, object]] = {}
    for source in sources:
        for row in source:
            if not isinstance(row, dict):
                continue
            date = row.get("date") or row.get("target_date")
            if date:
                rows[str(date)[:10]] = row
    return [rows[key] for key in sorted(rows)]


def _monthly_forecast_counts(rows: list[dict[str, object]], forecast: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        date = row.get("date") or row.get("target_date")
        if not date or row.get("forecast") != forecast:
            continue
        month = str(date)[:7]
        counts[month] = counts.get(month, 0) + 1
    return counts


def _verify_monthly_policy_caps(artifact: dict[str, object]) -> None:
    meta = artifact.get("meta", {})
    validation = meta.get("validation", {}) if isinstance(meta, dict) else {}
    sideway_cap = validation.get("maximum_sideway_calls_per_month")
    no_call_cap = validation.get("maximum_no_calls_per_month")
    forecast_payload = artifact.get("forecast", {})
    learning = artifact.get("learning", {})
    if not isinstance(forecast_payload, dict) or not isinstance(learning, dict):
        return
    official = learning.get("official_forecast_ledger", [])
    if not isinstance(official, list):
        official = []
    official_calendar = [row for row in official if isinstance(row, dict) and row.get("lane") == "Calendar"]
    official_full = [row for row in official if isinstance(row, dict) and row.get("lane") == "Full Hybrid"]
    historical_calendar = forecast_payload.get("historical_calendar_oos", [])
    historical_full = forecast_payload.get("historical_full_hybrid_oos", [])
    calendar_future = forecast_payload.get("calendar", [])
    full_next = forecast_payload.get("full_hybrid_next_session", [])
    lanes = {
        "Calendar": (
            _merged_forecasts(historical_calendar, official_calendar),
            _merged_forecasts(historical_calendar, calendar_future, official_calendar),
        ),
        "Full Hybrid": (
            _merged_forecasts(historical_full, official_full),
            _merged_forecasts(historical_full, calendar_future, full_next, official_full),
        ),
    }
    for lane, (locked, visible) in lanes.items():
        configured_caps = (("sideway", sideway_cap), ("no-call", no_call_cap))
        for forecast, configured_cap in configured_caps:
            if configured_cap is None:
                continue
            configured_cap = int(configured_cap)
            locked_counts = _monthly_forecast_counts(locked, forecast)
            visible_counts = _monthly_forecast_counts(visible, forecast)
            for month, count in visible_counts.items():
                allowed = max(configured_cap, locked_counts.get(month, 0))
                if count > allowed:
                    raise AssertionError(
                        f"{lane} exceeds {forecast} capacity in {month}: {count} > {allowed}",
                    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify the published learning and forecast contract")
    parser.add_argument("--artifact", type=Path, default=ROOT / "public" / "data" / "hybrid_research.json")
    parser.add_argument("--state", type=Path, default=ROOT / "data" / "learning_state.json")
    parser.add_argument("--core", type=Path, default=ROOT / "public" / "data" / "hybrid_research_core.json")
    return parser.parse_args()


def verify(artifact: dict[str, object], state: dict[str, object]) -> dict[str, object]:
    meta = artifact.get("meta", {})
    if not isinstance(meta, dict) or int(meta.get("schema_version", 0)) < 3:
        raise AssertionError("artifact schema must include immutable learning state")
    latest_closed = pd.Timestamp(meta["latest_closed_utc"]).normalize()
    generated_at = pd.Timestamp(meta["generated_at"])
    if generated_at.tzinfo is not None:
        generated_at = generated_at.tz_convert("UTC").tz_localize(None)
    expected_closed = generated_at.normalize() - pd.Timedelta(days=1)
    if latest_closed < expected_closed:
        raise AssertionError(
            f"market artifact is stale: latest={latest_closed:%Y-%m-%d}, expected={expected_closed:%Y-%m-%d}",
        )
    if int(meta.get("schema_version", 0)) >= 4:
        health = artifact.get("health", {})
        market_health = health.get("market", {}) if isinstance(health, dict) else {}
        if not isinstance(market_health, dict) or bool(market_health.get("stale", True)):
            raise AssertionError("schema v4 artifact must contain a non-stale market health record")
        if str(market_health.get("actual_closed_utc")) != latest_closed.strftime("%Y-%m-%d"):
            raise AssertionError("market health actual date must match artifact latest closed date")
        lineage = meta.get("data_lineage", [])
        if not isinstance(lineage, list) or len(lineage) < 4:
            raise AssertionError("schema v4 artifact must contain source lineage")
        if any(not isinstance(item, dict) or not item.get("sha256") for item in lineage):
            raise AssertionError("every lineage source must include a SHA-256 digest")
    if int(meta.get("schema_version", 0)) >= 5:
        expected_target = (latest_closed + pd.Timedelta(days=2)).strftime("%Y-%m-%dT00:00:00Z")
        if meta.get("first_publishable_target_utc") != expected_target:
            raise AssertionError("schema v5 artifact must publish with a two-session lead")
        provenance = meta.get("provenance", {})
        if not isinstance(provenance, dict) or not provenance.get("revision_digest"):
            raise AssertionError("schema v5 artifact must include source revision provenance")
    forecasts = state.get("forecasts", [])
    if not isinstance(forecasts, list):
        raise AssertionError("learning forecasts must be a list")
    forecast_ids = [str(row.get("forecast_id")) for row in forecasts if isinstance(row, dict)]
    if len(forecast_ids) != len(set(forecast_ids)):
        raise AssertionError("official forecast IDs must be unique")

    evaluated = 0
    pending = 0
    for row in forecasts:
        if not isinstance(row, dict):
            raise AssertionError("ledger row must be an object")
        target = pd.Timestamp(row["target_date"]).normalize()
        if target <= pd.Timestamp(row["closed_through_at_issue"]).normalize():
            raise AssertionError(f"forecast was issued after its target closed: {row['forecast_id']}")
        if row.get("immutable_digest") != official_forecast_digest(row):
            raise AssertionError(f"published forecast was mutated: {row['forecast_id']}")
        if int(row.get("contract_version", 1)) >= 2:
            issued_at = pd.Timestamp(row["issued_at"])
            target_start = pd.Timestamp(row["target_start_utc"])
            if issued_at.tzinfo is None:
                issued_at = issued_at.tz_localize("UTC")
            if target_start.tzinfo is None:
                target_start = target_start.tz_localize("UTC")
            if issued_at >= target_start:
                raise AssertionError(f"forecast was not issued ex ante: {row['forecast_id']}")
            closed_at_issue = pd.Timestamp(row["closed_through_at_issue"]).normalize()
            if target < closed_at_issue + pd.Timedelta(days=2):
                raise AssertionError(f"forecast violates publication lead: {row['forecast_id']}")
        if target <= latest_closed and generated_at >= target + pd.Timedelta(days=1, hours=3) and not row.get("evaluated_at"):
            raise AssertionError(f"closed forecast was not evaluated: {row['forecast_id']}")
        if row.get("evaluated_at"):
            evaluated += 1
            if row.get("forecast") != "no-call":
                expected_status, expected_score = grade_forecast(str(row["forecast"]), float(row["actual_return"]))
                if row.get("status") != expected_status or float(row.get("score")) != expected_score:
                    raise AssertionError(f"invalid official grade: {row['forecast_id']}")
            for prediction in row.get("model_predictions", []):
                if prediction.get("forecast") == "no-call":
                    continue
                expected_status, expected_score = grade_forecast(
                    str(prediction["forecast"]), float(row["actual_return"]),
                )
                if prediction.get("status") != expected_status or float(prediction.get("score")) != expected_score:
                    raise AssertionError(f"invalid model grade: {row['forecast_id']} / {prediction.get('model')}")
            patterns = row.get("pattern_predictions") or ([row.get("pattern_evaluation")] if row.get("pattern_evaluation") else [])
            for prediction in patterns:
                expected_status, expected_score = grade_forecast(
                    str(prediction["direction"]), float(row["actual_return"]),
                )
                if prediction.get("status") != expected_status or float(prediction.get("score")) != expected_score:
                    raise AssertionError(
                        f"invalid pattern grade: {row['forecast_id']} / {prediction.get('pattern_id')}",
                    )
        elif row.get("status") == "pending":
            pending += 1

    events = state.get("event_evaluations", [])
    if not isinstance(events, list):
        raise AssertionError("event evaluation ledger must be a list")
    event_ids = [str(row.get("event_id")) for row in events if isinstance(row, dict)]
    if len(event_ids) != len(set(event_ids)):
        raise AssertionError("event evaluation IDs must be unique")
    for event in events:
        if not isinstance(event, dict):
            raise AssertionError("event evaluation row must be an object")
        maturity = pd.Timestamp(event["matures_after"]).normalize()
        if maturity <= latest_closed and not event.get("evaluated_at"):
            raise AssertionError(f"mature event was not evaluated: {event.get('event_id')}")
        if event.get("status") not in {"pending", "matched", "not-matched"}:
            raise AssertionError(f"invalid event status: {event.get('event_id')}")
        if event.get("evaluated_at") and float(event.get("score")) not in {0.0, 1.0}:
            raise AssertionError(f"invalid event score: {event.get('event_id')}")

    performance = artifact.get("performance", {})
    rankings = performance.get("model_rankings", []) if isinstance(performance, dict) else []
    models_payload = artifact.get("models", {})
    availability = models_payload.get("availability", []) if isinstance(models_payload, dict) else []
    required_oos_models = {
        str(row["model"])
        for row in availability
        if row.get("available") and row.get("cadence") == "daily" and not row.get("requires_etf")
    }
    for lane in ("Calendar", "Full Hybrid"):
        lane_rows = [row for row in rankings if row.get("lane") == lane]
        active = [row for row in lane_rows if row.get("status") == "active"]
        for row in active:
            if str(row.get("model", "")).startswith("Flow "):
                if int(row.get("observations", 0)) < 365 or int(row.get("live_samples", 0)) < 20:
                    raise AssertionError("Flow promotion needs 365 OOS and 20 immutable live observations")
        if len(active) > 4:
            raise AssertionError(f"{lane} must have no more than 4 active models")
        if any(float(row.get("expectancy_lcb", float("-inf"))) <= 0 for row in active):
            raise AssertionError(f"{lane} contains an active model without positive net expectancy")
        ranks = [int(row["rank"]) for row in lane_rows]
        if ranks != sorted(ranks):
            raise AssertionError(f"{lane} model rankings must be sorted")
        if any("weighted_lcb" not in row or "ece" not in row for row in lane_rows):
            raise AssertionError(f"{lane} rankings are missing uncertainty or calibration metrics")
        oos_by_model = {str(row["model"]): int(row.get("observations", 0)) for row in lane_rows}
        missing_oos = sorted(required_oos_models - set(oos_by_model))
        if missing_oos:
            raise AssertionError(f"{lane} is missing OOS predictions for: {', '.join(missing_oos)}")
        if any(oos_by_model[model] < 365 for model in required_oos_models):
            raise AssertionError(f"{lane} contains an available daily model without a sufficient OOS history")
    for fold_key in ("calendar_folds", "full_hybrid_folds"):
        for fold in performance.get(fold_key, []):
            train_end = pd.Timestamp(fold["train_end"])
            calibration_fit_end = pd.Timestamp(fold["calibration_fit_end"])
            policy_start = pd.Timestamp(fold["policy_start"])
            test_start = pd.Timestamp(fold["test_start"])
            if not (train_end < calibration_fit_end < policy_start < test_start):
                raise AssertionError(f"invalid nested walk-forward ordering in {fold_key}: {fold.get('fold')}")
            weights = [float(value) for value in fold.get("weights", [])]
            members = fold.get("members", [])
            if fold.get("stacking_method") != "nonnegative-simplex-oof":
                raise AssertionError(f"invalid stacking method in {fold_key}: {fold.get('fold')}")
            if not weights or len(weights) != len(members) or any(value < 0 for value in weights):
                raise AssertionError(f"invalid stacking weights in {fold_key}: {fold.get('fold')}")
            if abs(sum(weights) - 1.0) > 1e-6:
                raise AssertionError(f"stacking weights do not sum to one in {fold_key}: {fold.get('fold')}")

    patterns = artifact.get("patterns", {})
    if not isinstance(patterns, dict):
        raise AssertionError("patterns payload is missing")
    for key in ("calendar", "full_hybrid"):
        active = [row for row in patterns.get(key, []) if row.get("status") == "active"]
        if len(active) > 16:
            raise AssertionError(f"{key} has more than 16 active patterns")
        if any(not row.get("eligible") for row in active):
            raise AssertionError(f"{key} contains an ineligible active pattern")

    _verify_monthly_policy_caps(artifact)

    learning = artifact.get("learning", {})
    summary = learning.get("summary", {}) if isinstance(learning, dict) else {}
    if int(summary.get("official_forecasts", -1)) != len(forecasts):
        raise AssertionError("artifact learning summary is out of sync with state")
    artifact_ledger = learning.get("official_forecast_ledger", []) if isinstance(learning, dict) else []
    artifact_digests = {
        str(row.get("forecast_id")): official_forecast_digest(row)
        for row in artifact_ledger if isinstance(row, dict)
    }
    state_digests = {str(row["forecast_id"]): official_forecast_digest(row) for row in forecasts}
    if artifact_digests != state_digests:
        raise AssertionError("published artifact and production ledger disagree")
    artifact_events = learning.get("event_evaluation_ledger", []) if isinstance(learning, dict) else []
    if {str(row.get("event_id")) for row in artifact_events} != set(event_ids):
        raise AssertionError("published event ledger and production state disagree")
    selection_history = state.get("selection_history", [])
    magnitude = artifact.get("large_moves")
    if isinstance(magnitude, dict):
        from research.large_moves import _digest, event_metrics

        official_magnitude = state.get("large_move_forecasts", [])
        if magnitude.get("official") != official_magnitude:
            raise AssertionError("Large-move artifact and ledger disagree")
        seen = set()
        for row in official_magnitude:
            if row.get("id") in seen or row.get("digest") != _digest(row):
                raise AssertionError("Large-move forecast identity or digest mismatch")
            seen.add(row["id"])
            if pd.Timestamp(row["issued_at"]) >= pd.Timestamp(row["date"], tz="UTC"):
                raise AssertionError("Large-move forecast issued after target opened")
            if not 0 <= float(row["probability"]) <= 1:
                raise AssertionError("Invalid event probability")
            mature = pd.Timestamp(row["date"]) + pd.Timedelta(days=int(row["horizon"]), hours=3)
            if generated_at >= mature and row.get("evaluated_at") is None:
                raise AssertionError("Mature large-move forecast was not graded")
        for row in magnitude.get("historical", []):
            target = pd.Timestamp(row["date"])
            last_label = pd.Timestamp(row["selection_end"]) + pd.Timedelta(days=int(row["horizon"]) - 1)
            if last_label > target - pd.Timedelta(days=2):
                raise AssertionError("Event selection used an unavailable forward label")
        recalculated = event_metrics([*magnitude.get("historical", []), *official_magnitude])
        if recalculated != magnitude.get("metrics"):
            raise AssertionError("Large-move metrics disagree with stored predictions")
    priority = artifact.get("priority_events")
    if priority is not None:
        from research.hybrid_core import FORECAST_LEAD_DAYS
        from research.priority_events import SPECS, VERSION, maturity, priority_digest, priority_metrics

        official = state.get("priority_event_forecasts", [])
        historical = priority["historical"]
        if priority["version"] != VERSION or official != priority["official"]:
            raise AssertionError("Priority event artifact and ledger disagree")
        seen_ids = set()
        for row in official:
            if row["id"] in seen_ids or row["digest"] != priority_digest(row):
                raise AssertionError("Priority event identity or digest mismatch")
            seen_ids.add(row["id"])
            target = pd.Timestamp(row["date"], tz="UTC")
            issued, cutoff = pd.Timestamp(row["issued_at"]), pd.Timestamp(row["information_cutoff"])
            selected = pd.Timestamp(row["selection_at"])
            if not cutoff + pd.Timedelta(hours=3) <= selected <= issued < target:
                raise AssertionError("Priority event issued outside its UTC publication window")
            if (row.get("evaluated_at") and pd.Timestamp(row["evaluated_at"]) < maturity(row)
                    or not row.get("evaluated_at") and generated_at.tz_localize("UTC") >= maturity(row)):
                raise AssertionError("Invalid priority event grade maturity")
        for row in [*official, *historical]:
            target = pd.Timestamp(row["date"])
            last_label = pd.Timestamp(row["selection_end"]) + pd.Timedelta(days=SPECS[row["task"]].label_days - 1)
            if last_label > target - pd.Timedelta(days=FORECAST_LEAD_DAYS):
                raise AssertionError("Priority selection used an unavailable forward label")
            expected_cutoff = target + pd.Timedelta(days=1 - FORECAST_LEAD_DAYS)
            if pd.Timestamp(row["information_cutoff"]).tz_convert(None) != expected_cutoff:
                raise AssertionError("Priority event cutoff does not match forecast lead")
            if row["probability"] != row["candidates"][row["model"]] or any(
                not 0 <= p <= 1 for p in row["candidates"].values()
            ):
                raise AssertionError("Invalid priority candidate probabilities")
            threshold = row["candidate_thresholds"].get(row["model"])
            eligible = not row.get("issued_at") or row["alert_evidence"][row["model"]]["alert_allowed"]
            if row["alert_threshold"] != threshold or row["alert"] != (eligible and threshold is not None and row["probability"] >= threshold):
                raise AssertionError("Priority alert disagrees with its validated threshold")
        if priority_metrics(historical, official) != priority["metrics"]:
            raise AssertionError("Priority event scores disagree with predictions")
    if not selection_history or selection_history[-1].get("as_of_closed") != latest_closed.strftime("%Y-%m-%d"):
        raise AssertionError("daily selection snapshot is missing")
    return {
        "latest_closed_utc": latest_closed.strftime("%Y-%m-%d"),
        "official_forecasts": len(forecasts),
        "evaluated": evaluated,
        "pending": pending,
        "event_evaluations": len(events),
        "selection_snapshots": len(selection_history),
    }


def main() -> None:
    args = parse_args()
    artifact = json.loads(args.artifact.read_text(encoding="utf-8"))
    state = load_learning_state(args.state)
    result = verify(artifact, state)
    if args.core.exists():
        core = json.loads(args.core.read_text(encoding="utf-8"))
        if core.get("meta", {}).get("latest_closed_utc") != artifact.get("meta", {}).get("latest_closed_utc"):
            raise AssertionError("core and full artifacts have different market cutoffs")
        if args.core.stat().st_size >= args.artifact.stat().st_size:
            raise AssertionError("core artifact must be smaller than the detailed artifact")
        result["core_bytes"] = args.core.stat().st_size
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
