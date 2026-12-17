"""Shadow-mode helpers for timestamped traffic observations.

This module compares saved forecasts with later observations. It does not issue
traffic-signal commands or claim to be a production streaming ingestion service.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from flowai_core import forecast, validate_traffic_data

LEDGER_COLUMNS = [
    "road", "horizon_minutes", "issued_at", "target_timestamp",
    "predicted_vehicles",
]


def validate_live_batch(
    batch: pd.DataFrame,
    *,
    now=None,
    max_age_minutes: float = 30,
    future_tolerance_minutes: float = 2,
) -> pd.DataFrame:
    """Validate a small incoming observation batch and reject stale/future rows."""
    if max_age_minutes <= 0:
        raise ValueError("max_age_minutes must be positive.")
    if future_tolerance_minutes < 0:
        raise ValueError("future_tolerance_minutes cannot be negative.")
    clean = validate_traffic_data(batch, require_min_rows=1)
    timestamps = clean["timestamp"]
    clock = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if timestamps.dt.tz is None:
        if clock.tzinfo is not None:
            clock = clock.tz_localize(None)
    elif clock.tzinfo is None:
        clock = clock.tz_localize(timestamps.dt.tz)
    else:
        clock = clock.tz_convert(timestamps.dt.tz)
    age = (clock - timestamps).dt.total_seconds() / 60
    stale = age > max_age_minutes
    future = age < -future_tolerance_minutes
    if stale.any():
        raise ValueError(
            f"Stale traffic batch: {int(stale.sum())} row(s) exceed "
            f"the {max_age_minutes:g}-minute freshness limit."
        )
    if future.any():
        raise ValueError(
            f"Future-dated traffic batch: {int(future.sum())} row(s) exceed "
            f"the {future_tolerance_minutes:g}-minute clock-skew allowance."
        )
    return clean


def make_shadow_forecasts(raw: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Create a ledger entry for each road and forecast horizon."""
    clean = validate_traffic_data(raw, require_min_rows=1)
    latest = clean.groupby("road")["timestamp"].max().to_dict()
    rows = []
    for horizon in (15, 30):
        predictions = forecast(clean, models, horizon)
        for _, prediction in predictions.iterrows():
            road = prediction["Road"]
            issued_at = pd.Timestamp(latest[road])
            rows.append({
                "road": road,
                "horizon_minutes": horizon,
                "issued_at": issued_at,
                "target_timestamp": issued_at + pd.Timedelta(minutes=horizon),
                "predicted_vehicles": float(prediction["Predicted vehicles"]),
            })
    return pd.DataFrame(rows, columns=LEDGER_COLUMNS)


def score_shadow_observations(
    ledger: pd.DataFrame,
    actual_batch: pd.DataFrame,
    *,
    tolerance_minutes: float = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match actual observations to forecast targets and calculate errors."""
    if tolerance_minutes < 0:
        raise ValueError("tolerance_minutes cannot be negative.")
    missing = set(LEDGER_COLUMNS) - set(ledger.columns)
    if missing:
        raise ValueError("Forecast ledger missing columns: " + ", ".join(sorted(missing)))
    actuals = validate_traffic_data(actual_batch, require_min_rows=1)
    scored = ledger.copy()
    if scored.empty:
        raise ValueError("Forecast ledger is empty; record a forecast before scoring.")
    if scored[["road", "horizon_minutes", "issued_at", "target_timestamp", "predicted_vehicles"]].isna().any().any():
        raise ValueError("Forecast ledger contains missing required values.")
    if not scored["horizon_minutes"].isin([15, 30]).all():
        raise ValueError("Forecast ledger horizons must be 15 or 30 minutes.")
    if (pd.to_numeric(scored["predicted_vehicles"], errors="coerce").isna()
            | ~np.isfinite(pd.to_numeric(scored["predicted_vehicles"], errors="coerce"))
            | (pd.to_numeric(scored["predicted_vehicles"], errors="coerce") < 0)).any():
        raise ValueError("Forecast predictions must be finite, non-negative numbers.")
    if scored.duplicated(["road", "horizon_minutes", "issued_at"]).any():
        raise ValueError("Forecast ledger contains duplicate road/horizon/issue-time entries.")
    # Normalize timestamps before matching so UTC-aware and naive CSV timestamps
    # cannot trigger pandas timezone-comparison errors.
    scored["target_timestamp"] = pd.to_datetime(scored["target_timestamp"], utc=True, errors="coerce")
    if scored["target_timestamp"].isna().any():
        raise ValueError("Forecast ledger contains invalid target timestamps.")
    actuals["timestamp"] = pd.to_datetime(actuals["timestamp"], utc=True)
    scored["issued_at"] = pd.to_datetime(scored["issued_at"], utc=True, errors="coerce")
    # Keep previous observations when a later upload does not contain a match.
    # Streamlit stores this scored ledger in session state, so resetting these
    # columns here would silently erase earlier monitoring results.
    if "actual_vehicles" not in scored.columns:
        scored["actual_vehicles"] = np.nan
    else:
        scored["actual_vehicles"] = pd.to_numeric(
            scored["actual_vehicles"], errors="coerce"
        )
    if "actual_timestamp" not in scored.columns:
        scored["actual_timestamp"] = pd.Series(
            pd.NaT, index=scored.index, dtype="datetime64[ns, UTC]"
        )
    else:
        scored["actual_timestamp"] = pd.to_datetime(
            scored["actual_timestamp"], utc=True, errors="coerce"
        )

    tolerance = pd.Timedelta(minutes=tolerance_minutes)
    scored["predicted_vehicles"] = pd.to_numeric(
        scored["predicted_vehicles"], errors="raise"
    )

    for index, prediction in scored.iterrows():
        candidates = actuals[actuals["road"] == prediction["road"]].copy()
        if candidates.empty:
            continue
        candidates["time_delta"] = (
            candidates["timestamp"] - pd.Timestamp(prediction["target_timestamp"])
        ).abs()
        nearest = candidates.loc[candidates["time_delta"].idxmin()]
        if nearest["time_delta"] <= tolerance:
            scored.at[index, "actual_vehicles"] = float(nearest["vehicles"])
            scored.at[index, "actual_timestamp"] = nearest["timestamp"]

    matched = scored["actual_vehicles"].notna()
    scored["absolute_error"] = np.where(
        matched, (scored["predicted_vehicles"] - scored["actual_vehicles"]).abs(), np.nan
    )
    scored["signed_error"] = np.where(
        matched, scored["predicted_vehicles"] - scored["actual_vehicles"], np.nan
    )
    evaluated = scored.loc[matched].copy()
    if evaluated.empty:
        summary = pd.DataFrame(columns=[
            "horizon_minutes", "matched_forecasts", "MAE", "RMSE", "mean_bias"
        ])
    else:
        summary = evaluated.groupby("horizon_minutes").agg(
            matched_forecasts=("absolute_error", "count"),
            MAE=("absolute_error", "mean"),
            RMSE=("absolute_error", lambda values: float(np.sqrt(np.mean(np.square(values))))),
            mean_bias=("signed_error", "mean"),
        ).reset_index()
    return scored, summary
