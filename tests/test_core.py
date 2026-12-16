import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from tools.prepare_pems import convert_pems
from tools.prepare_pems_npz import convert_pems_npz

from flowai_core import (
    validate_traffic_data, prepare, train_model, forecast, simulate, make_synthetic,
)


def traffic_frame(periods=40, roads=("A", "B")):
    times = pd.date_range("2026-01-01", periods=periods, freq="15min")
    rows = []
    for rid, road in enumerate(roads):
        for i, timestamp in enumerate(times):
            vehicles = 20 + rid * 5 + (i % 8) * 3 + int(5 * np.sin(i / 3))
            rows.append([timestamp, road, vehicles, 55 - vehicles * 0.3,
                         min(95, vehicles * 1.2)])
    return pd.DataFrame(rows, columns=[
        "timestamp", "road", "vehicles", "speed_kmh", "occupancy_pct"
    ])


class TrafficDataValidationTests(unittest.TestCase):
    def test_missing_columns_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing required"):
            validate_traffic_data(pd.DataFrame({"timestamp": []}))

    def test_negative_counts_rejected(self):
        data = traffic_frame()
        data.loc[0, "vehicles"] = -1
        with self.assertRaisesRegex(ValueError, "non-negative"):
            validate_traffic_data(data)

    def test_occupancy_out_of_range_rejected(self):
        data = traffic_frame()
        data.loc[0, "occupancy_pct"] = 101
        with self.assertRaisesRegex(ValueError, "between 0 and 100"):
            validate_traffic_data(data)

    def test_duplicate_road_timestamp_rejected(self):
        data = traffic_frame()
        data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_traffic_data(data)

    def test_missing_15_minute_interval_rejected(self):
        data = traffic_frame()
        data = data.drop(index=4)
        with self.assertRaisesRegex(ValueError, "continuous 15-minute"):
            validate_traffic_data(data)

    def test_model_uses_chronological_holdout_and_baseline(self):
        data = traffic_frame(periods=48)
        models, metrics, prepared, cutoff = train_model(data)
        self.assertGreater(len(prepared), 0)
        self.assertIn(15, metrics)
        self.assertIn(30, metrics)
        self.assertIn("Baseline_MAE", metrics[15])
        self.assertIn(metrics[15]["selected_model"], {"RandomForest", "ExtraTrees"})
        self.assertGreaterEqual(metrics[15]["validation_MAE"], 0)
        self.assertGreater(metrics[15]["test_rows"], 0)
        self.assertIsNotNone(cutoff)
        self.assertEqual(len(forecast(data, models, 15)), 2)

    def test_forecast_rejects_unknown_horizon(self):
        data = traffic_frame(periods=48)
        models, _, _, _ = train_model(data)
        with self.assertRaisesRegex(ValueError, "15 or 30"):
            forecast(data, models, 10)

    def test_simulation_rejects_empty_or_negative_counts(self):
        with self.assertRaisesRegex(ValueError, "at least one road"):
            simulate({})
        with self.assertRaisesRegex(ValueError, "non-negative"):
            simulate({"A": -2})


    def test_unknown_station_capacity_is_not_fabricated(self):
        data = traffic_frame(periods=48, roads=("station-001",))
        models, _, _, _ = train_model(data)
        prediction = forecast(data, models, 15)
        self.assertEqual(prediction.loc[0, "Status"], "Uncalibrated")
        self.assertTrue(pd.isna(prediction.loc[0, "Congestion index (%)"]))

    def test_pems_5min_data_converts_to_15min_without_fabrication(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pems.csv"
            rows = []
            for station in [1001, 1002]:
                for t in pd.date_range("2026-01-01", periods=6, freq="5min"):
                    rows.append({
                        "Timestamp": t, "Station": station, "Total Flow": 10,
                        "Avg Occupancy": 0.25, "Avg Speed": 50,
                    })
            pd.DataFrame(rows).to_csv(path, index=False)
            converted = convert_pems(path)
            self.assertEqual(len(converted), 4)
            self.assertEqual(converted.loc[0, "vehicles"], 30)
            self.assertAlmostEqual(converted.loc[0, "speed_kmh"], 80.4672, places=3)
            self.assertAlmostEqual(converted.loc[0, "occupancy_pct"], 25.0)


    def test_pems08_npz_converts_to_real_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "pems08.npz"
            values = np.zeros((6, 2, 3), dtype=float)
            values[:, :, 0] = 10
            values[:, :, 1] = 0.25
            values[:, :, 2] = 50
            np.savez_compressed(source, data=values)
            converted = convert_pems_npz(source, sensors=2, days=1)
            self.assertEqual(len(converted), 4)
            self.assertEqual(converted.loc[0, "vehicles"], 30)
            self.assertAlmostEqual(converted.loc[0, "speed_kmh"], 80.4672, places=3)
            self.assertAlmostEqual(converted.loc[0, "occupancy_pct"], 25.0)

    def test_synthetic_data_passes_validation(self):
        data = make_synthetic(days=7)
        self.assertEqual(len(validate_traffic_data(data)), len(data))


if __name__ == "__main__":
    unittest.main()
