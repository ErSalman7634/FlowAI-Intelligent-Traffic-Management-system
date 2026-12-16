"""Evaluate FlowAI against a real historical CSV in the documented schema."""
import argparse
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flowai_core import validate_traffic_data, train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    raw = pd.read_csv(args.csv)
    raw = validate_traffic_data(raw, require_min_rows=100)
    models, metrics, _, cutoff = train_model(raw)
    print(f"Dataset: {args.csv.name}")
    print(f"Rows: {len(raw):,}; roads: {raw.road.nunique()}; holdout begins: {cutoff}")
    for horizon, values in metrics.items():
        print(
            f"{horizon} min | model MAE={values['MAE']:.3f} "
            f"RMSE={values['RMSE']:.3f} R2={values['R2']:.3f} | "
            f"last-value baseline MAE={values['Baseline_MAE']:.3f} "
            f"RMSE={values['Baseline_RMSE']:.3f} | test rows={values['test_rows']}"
        )


if __name__ == "__main__":
    main()
