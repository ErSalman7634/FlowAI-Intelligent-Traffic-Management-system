import unittest

import numpy as np
import pandas as pd

from flowai_core import train_model
from shadow_monitor import (
    make_shadow_forecasts,
    score_shadow_observations,
    validate_live_batch,
)


def traffic_frame(periods=48, roads=("North Gate",)):
    times = pd.date_range("2026-01-01", periods=periods, freq="15min")
    rows = []
    for road_index, road in enumerate(roads):
        for index, timestamp in enumerate(times):
            vehicles = 24 + road_index * 4 + (index % 7) * 3
            rows.append([
                timestamp, road, vehicles, 50 - vehicles * 0.2,
                min(95, vehicles * 1.1),
            ])
    return pd.DataFrame(rows, columns=[
        "timestamp", "road", "vehicles", "speed_kmh", "occupancy_pct"
    ])


class ShadowMonitorTests(unittest.TestCase):
    def test_accepts_fresh_batch(self):
        now = pd.Timestamp("2026-01-01 12:00")
        batch = traffic_frame(periods=1)
        batch["timestamp"] = now
        result = validate_live_batch(batch, now=now, max_age_minutes=30)
        self.assertEqual(len(result), 1)

    def test_rejects_stale_batch(self):
        now = pd.Timestamp("2026-01-01 12:00")
        batch = traffic_frame(periods=1)
        batch["timestamp"] = now - pd.Timedelta(minutes=31)
        with self.assertRaisesRegex(ValueError, "Stale traffic batch"):
            validate_live_batch(batch, now=now, max_age_minutes=30)

    def test_rejects_future_dated_batch(self):
        now = pd.Timestamp("2026-01-01 12:00")
        batch = traffic_frame(periods=1)
        batch["timestamp"] = now + pd.Timedelta(minutes=3)
        with self.assertRaisesRegex(ValueError, "Future-dated"):
            validate_live_batch(batch, now=now)

    def test_forecast_ledger_and_actual_matching(self):
        history = traffic_frame()
        models, _, _, _ = train_model(history)
        ledger = make_shadow_forecasts(history, models)
        self.assertEqual(set(ledger["horizon_minutes"]), {15, 30})
        self.assertEqual(len(ledger), 2)

        actual_rows = []
        for _, forecast_row in ledger.iterrows():
            actual_rows.append([
                forecast_row["target_timestamp"],
                forecast_row["road"],
                35,
                40.0,
                45.0,
            ])
        actuals = pd.DataFrame(actual_rows, columns=[
            "timestamp", "road", "vehicles", "speed_kmh", "occupancy_pct"
        ])
        scored, summary = score_shadow_observations(ledger, actuals)
        self.assertEqual(int(scored["actual_vehicles"].notna().sum()), 2)
        self.assertEqual(set(summary["horizon_minutes"]), {15, 30})
        self.assertTrue((summary["MAE"] >= 0).all())
        self.assertTrue(np.isfinite(summary["RMSE"]).all())

    def test_timezone_aware_observations_match_naive_forecast_ledger(self):
        history = traffic_frame()
        models, _, _, _ = train_model(history)
        ledger = make_shadow_forecasts(history, models)
        actual_rows = []
        for _, forecast_row in ledger.iterrows():
            actual_rows.append([
                pd.Timestamp(forecast_row["target_timestamp"]).tz_localize("UTC"),
                forecast_row["road"], 35, 40.0, 45.0,
            ])
        actuals = pd.DataFrame(actual_rows, columns=[
            "timestamp", "road", "vehicles", "speed_kmh", "occupancy_pct"
        ])
        scored, summary = score_shadow_observations(ledger, actuals)
        self.assertEqual(int(scored["actual_vehicles"].notna().sum()), 2)
        self.assertEqual(len(summary), 2)

    def test_later_unmatched_batch_preserves_previous_scores(self):
        history = traffic_frame()
        models, _, _, _ = train_model(history)
        ledger = make_shadow_forecasts(history, models)
        actual_rows = []
        for _, forecast_row in ledger.iterrows():
            actual_rows.append([
                forecast_row["target_timestamp"], forecast_row["road"],
                35, 40.0, 45.0,
            ])
        matching = pd.DataFrame(actual_rows, columns=[
            "timestamp", "road", "vehicles", "speed_kmh", "occupancy_pct"
        ])
        scored, first_summary = score_shadow_observations(ledger, matching)
        self.assertEqual(int(scored["actual_vehicles"].notna().sum()), 2)
        self.assertEqual(len(first_summary), 2)

        # A subsequent upload for the same road but a distant timestamp has
        # no matching target; it must not erase the earlier successful scores.
        later = traffic_frame(periods=1)
        later["timestamp"] = pd.Timestamp("2026-01-03 12:00")
        rescored, second_summary = score_shadow_observations(scored, later)
        self.assertEqual(int(rescored["actual_vehicles"].notna().sum()), 2)
        self.assertEqual(int(rescored["actual_timestamp"].notna().sum()), 2)
        self.assertEqual(len(second_summary), 2)

    def test_rejects_duplicate_forecast_ledger_entries(self):
        history = traffic_frame()
        models, _, _, _ = train_model(history)
        ledger = make_shadow_forecasts(history, models)
        duplicate_ledger = pd.concat([ledger, ledger.iloc[[0]]], ignore_index=True)
        actuals = traffic_frame(periods=1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            score_shadow_observations(duplicate_ledger, actuals)

    def test_rejects_negative_forecast_values(self):
        history = traffic_frame()
        models, _, _, _ = train_model(history)
        ledger = make_shadow_forecasts(history, models)
        ledger.loc[0, "predicted_vehicles"] = -1
        actuals = traffic_frame(periods=1)
        with self.assertRaisesRegex(ValueError, "finite, non-negative"):
            score_shadow_observations(ledger, actuals)

    def test_no_match_when_actual_timestamp_outside_tolerance(self):
        history = traffic_frame()
        models, _, _, _ = train_model(history)
        ledger = make_shadow_forecasts(history, models)
        actuals = traffic_frame(periods=1)
        actuals["timestamp"] = ledger.iloc[0]["target_timestamp"] + pd.Timedelta(minutes=10)
        _, summary = score_shadow_observations(ledger, actuals, tolerance_minutes=2)
        self.assertTrue(summary.empty)


if __name__ == "__main__":
    unittest.main()
