import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SOURCE = Path(__file__).resolve().parents[1] / "app_fixed.py"
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
wanted = {"make_synthetic", "prepare", "train_model", "latest_features", "forecast", "simulate"}
nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
roads_node = next(
    node for node in tree.body
    if isinstance(node, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "ROADS" for t in node.targets)
)
capacity_node = next(
    node for node in tree.body
    if isinstance(node, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "CAPACITY" for t in node.targets)
)
namespace = {
    "np": np, "pd": pd, "RandomForestRegressor": RandomForestRegressor,
    "mean_absolute_error": mean_absolute_error,
    "mean_squared_error": mean_squared_error, "r2_score": r2_score,
    "FEATURES": ["road_id", "hour", "minute", "dayofweek", "is_weekend",
                 "vehicles_lag1", "vehicles_lag2", "vehicles_lag3",
                 "speed_lag1", "occupancy_lag1"],
}
exec(compile(ast.Module(body=[roads_node, capacity_node, *nodes], type_ignores=[]), str(SOURCE), "exec"), namespace)


def test_synthetic_data_prepares_and_trains():
    raw = namespace["make_synthetic"](days=7, seed=42)
    prepared = namespace["prepare"](raw)
    assert not prepared.empty
    models, metrics, _, cutoff = namespace["train_model"](raw)
    assert set(models) == {15, 30}
    assert set(metrics) == {15, 30}
    assert cutoff is not None
    predictions = namespace["forecast"](raw, models, 15)
    assert len(predictions) == raw["road"].nunique()
    assert predictions["Predicted vehicles"].ge(0).all()


def test_prepare_rejects_duplicate_observations():
    raw = namespace["make_synthetic"](days=7, seed=7)
    invalid = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    try:
        namespace["prepare"](invalid)
    except ValueError as exc:
        assert "Duplicate" in str(exc)
    else:
        raise AssertionError("Duplicate road/timestamp row was accepted")


def test_simulation_returns_trace():
    result = namespace["simulate"]({"North Gate": 30, "South Avenue": 20}, duration=30)
    assert len(result["trace"]) == 30
    assert result["served"] >= 0
