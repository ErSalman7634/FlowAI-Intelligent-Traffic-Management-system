"""Leakage-aware forecasting and data validation for FlowAI."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROADS = ["North Gate", "South Avenue", "East Market", "West Bypass", "Central Junction", "River Road"]
COORDS = {
    "North Gate": (25.620, 85.145), "South Avenue": (25.595, 85.145),
    "East Market": (25.608, 85.170), "West Bypass": (25.608, 85.120),
    "Central Junction": (25.608, 85.145), "River Road": (25.625, 85.165),
}
CAPACITY = {"North Gate": 65, "South Avenue": 60, "East Market": 55,
            "West Bypass": 75, "Central Junction": 70, "River Road": 50}
FEATURES = ["road_id", "hour", "minute", "dayofweek", "is_weekend",
            "vehicles_current", "speed_current", "occupancy_current",
            "vehicles_lag1", "vehicles_lag2", "vehicles_lag3",
            "speed_lag1", "occupancy_lag1"]
REQUIRED_COLUMNS = {"timestamp", "road", "vehicles", "speed_kmh", "occupancy_pct"}


def validate_traffic_data(raw: pd.DataFrame, require_min_rows: int = 1) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError("CSV missing required columns: " + ", ".join(sorted(missing)))
    d = raw.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    d["road"] = d["road"].astype("string").str.strip()
    for col in ["vehicles", "speed_kmh", "occupancy_pct"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan)
    if d[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Traffic data contains missing or non-numeric required values.")
    if d["road"].eq("").any():
        raise ValueError("Road identifiers cannot be blank.")
    if (d["vehicles"] < 0).any() or (d["speed_kmh"] < 0).any():
        raise ValueError("Vehicle counts and speeds must be non-negative.")
    if ((d["occupancy_pct"] < 0) | (d["occupancy_pct"] > 100)).any():
        raise ValueError("occupancy_pct must be between 0 and 100.")
    if d.duplicated(["road", "timestamp"]).any():
        raise ValueError("Duplicate road/timestamp records found; deduplicate before training.")
    d = d.sort_values(["road", "timestamp"]).reset_index(drop=True)
    if len(d) < require_min_rows:
        raise ValueError(f"Need at least {require_min_rows} valid observations.")
    for road, group in d.groupby("road"):
        deltas = group["timestamp"].diff().dropna()
        if not deltas.empty and not (deltas == pd.Timedelta(minutes=15)).all():
            raise ValueError(
                f"Road {road!r} does not have continuous 15-minute intervals. "
                "Aggregate or repair missing intervals before forecasting."
            )
    return d


def make_synthetic(days=21, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2026-01-01 00:00")
    for rid, road in enumerate(ROADS):
        base = rng.uniform(18, 42)
        for t in pd.date_range(start, periods=days * 24 * 4, freq="15min"):
            h = t.hour + t.minute / 60
            rush = 1.0 + 1.05*np.exp(-((h-8.5)/1.8)**2) + 1.25*np.exp(-((h-18.0)/2.2)**2)
            weekend = 0.78 if t.dayofweek >= 5 else 1.0
            wave = 1 + 0.12*np.sin((t.day_of_year+rid)*0.7)
            vehicles = max(1, int(base*rush*weekend*wave+rng.normal(0, 5)))
            capacity = [65, 60, 55, 75, 70, 50][rid]
            occupancy = float(np.clip(vehicles/capacity*100+rng.normal(0, 4), 3, 100))
            speed = float(np.clip(58-0.48*occupancy+rng.normal(0, 3), 5, 65))
            rows.append([t, road, vehicles, speed, occupancy])
    return pd.DataFrame(rows, columns=["timestamp", "road", "vehicles", "speed_kmh", "occupancy_pct"])


def prepare(raw):
    d = validate_traffic_data(raw)
    d["road_id"] = pd.Categorical(d["road"], categories=sorted(d["road"].unique())).codes
    d["hour"] = d.timestamp.dt.hour
    d["minute"] = d.timestamp.dt.minute
    d["dayofweek"] = d.timestamp.dt.day_of_week
    d["is_weekend"] = (d.dayofweek >= 5).astype(int)
    d["vehicles_current"] = d["vehicles"]
    d["speed_current"] = d["speed_kmh"]
    d["occupancy_current"] = d["occupancy_pct"]
    for lag in [1, 2, 3]:
        d[f"vehicles_lag{lag}"] = d.groupby("road")["vehicles"].shift(lag)
    d["speed_lag1"] = d.groupby("road")["speed_kmh"].shift(1)
    d["occupancy_lag1"] = d.groupby("road")["occupancy_pct"].shift(1)
    return d.dropna().reset_index(drop=True)


def train_model(raw):
    d = prepare(raw)
    for horizon, steps in [(15, 1), (30, 2)]:
        d[f"target{horizon}"] = d.groupby("road")["vehicles"].shift(-steps)
        d[f"target_time{horizon}"] = d.groupby("road")["timestamp"].shift(-steps)
    d = d.dropna(subset=["target15", "target30", "target_time15", "target_time30"]).copy()
    times = sorted(d["timestamp"].unique())
    if len(times) < 8:
        raise ValueError("At least 8 usable timestamps per road are needed for a reliable holdout.")
    split_index = max(1, min(len(times)-1, int(len(times)*0.8)))
    cutoff = pd.Timestamp(times[split_index])
    models, metrics = {}, {}
    for horizon in [15, 30]:
        target_time = d[f"target_time{horizon}"]
        train = d[target_time < cutoff]
        test = d[target_time >= cutoff]
        if train.empty or test.empty:
            raise ValueError("Not enough observations on both sides of the chronological holdout.")
        # Choose the estimator on a later slice of training data only.
        # The final chronological test partition is never used for model selection.
        train_times = sorted(train[f"target_time{horizon}"].unique())
        validation_index = max(1, min(len(train_times)-1, int(len(train_times)*0.8)))
        validation_cutoff = pd.Timestamp(train_times[validation_index])
        fit_rows = train[train[f"target_time{horizon}"] < validation_cutoff]
        validation_rows = train[train[f"target_time{horizon}"] >= validation_cutoff]
        if fit_rows.empty or validation_rows.empty:
            raise ValueError("Not enough training history for chronological model selection.")
        candidates = {
            "RandomForest": RandomForestRegressor(
                n_estimators=160, max_depth=12, min_samples_leaf=2,
                random_state=42, n_jobs=-1,
            ),
            "ExtraTrees": ExtraTreesRegressor(
                n_estimators=200, min_samples_leaf=2, max_features=1.0,
                random_state=42, n_jobs=-1,
            ),
        }
        validation_scores = {}
        for name, candidate in candidates.items():
            candidate.fit(fit_rows[FEATURES], fit_rows[f"target{horizon}"])
            candidate_prediction = candidate.predict(validation_rows[FEATURES])
            validation_scores[name] = mean_absolute_error(
                validation_rows[f"target{horizon}"], candidate_prediction
            )
        selected_name = min(validation_scores, key=validation_scores.get)
        model = candidates[selected_name]
        model.fit(train[FEATURES], train[f"target{horizon}"])
        prediction = model.predict(test[FEATURES])
        actual = test[f"target{horizon}"]
        baseline = test["vehicles"].to_numpy()
        metrics[horizon] = {
            "MAE": mean_absolute_error(actual, prediction),
            "RMSE": mean_squared_error(actual, prediction) ** 0.5,
            "R2": r2_score(actual, prediction) if len(test) > 1 else float("nan"),
            "Baseline_MAE": mean_absolute_error(actual, baseline),
            "Baseline_RMSE": mean_squared_error(actual, baseline) ** 0.5,
            "selected_model": selected_name,
            "validation_MAE": validation_scores[selected_name],
            "test_rows": len(test),
        }
        models[horizon] = model
    return models, metrics, d, cutoff


def latest_features(raw):
    d = prepare(raw)
    return [(road, group.iloc[-1][FEATURES].to_frame().T)
            for road, group in d.groupby("road")]


def forecast(raw, models, horizon):
    if horizon not in (15, 30):
        raise ValueError("Forecast horizon must be 15 or 30 minutes.")
    result = []
    for road, features in latest_features(raw):
        value = max(0, float(models[horizon].predict(features)[0]))
        capacity = CAPACITY.get(road)
        if capacity is None:
            congestion, status = np.nan, "Uncalibrated"
        else:
            congestion = np.clip(value / capacity * 100, 0, 150)
            status = "High" if congestion >= 75 else ("Moderate" if congestion >= 45 else "Low")
        result.append({"Road": road, "Predicted vehicles": round(value, 1),
                       "Capacity": capacity,
                       "Congestion index (%)": round(float(congestion), 1) if np.isfinite(congestion) else np.nan,
                       "Status": status})
    return pd.DataFrame(result)


def simulate(counts, seed=7, duration=60, adaptive=True):
    if not counts or any(float(value) < 0 for value in counts.values()):
        raise ValueError("Simulation requires at least one road with non-negative vehicle counts.")
    if duration <= 0:
        raise ValueError("Simulation duration must be positive.")
    rng = np.random.default_rng(seed)
    roads = list(counts)
    queues = {road: 0.0 for road in roads}
    total_delay = 0.0
    total_served = 0.0
    trace = []
    for minute in range(duration):
        for road in roads:
            arrivals = max(0, rng.poisson(max(0, float(counts[road]) / 15)))
            queues[road] += arrivals
        if adaptive:
            weights = np.array([queues[road] + 3 for road in roads], dtype=float)
            shares = 0.15/len(roads) + 0.85*weights/weights.sum()
        else:
            shares = np.ones(len(roads))/len(roads)
        for i, road in enumerate(roads):
            served = min(queues[road], shares[i] * 45 * 0.55)
            queues[road] -= served
            total_served += served
            total_delay += queues[road]
        trace.append({"Minute": minute+1, "Total queued vehicles": sum(queues.values()),
                      "Cumulative delay (veh-min)": total_delay})
    return {"delay": total_delay, "served": total_served, "remaining": sum(queues.values()),
            "trace": pd.DataFrame(trace)}
