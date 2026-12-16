"""Convert the public PeMS08 benchmark NPZ (flow, occupancy, speed) to FlowAI CSV."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def convert_pems_npz(input_path: Path, sensors: int = 8, days: int = 14) -> pd.DataFrame:
    with np.load(input_path, allow_pickle=False) as archive:
        if "data" not in archive:
            raise ValueError("PeMS NPZ must contain a 'data' array.")
        values = archive["data"]
    if values.ndim != 3 or values.shape[2] < 3:
        raise ValueError("Expected PeMS array shape (time, sensors, 3+) with flow, occupancy, speed.")
    if sensors < 1 or sensors > values.shape[1]:
        raise ValueError(f"sensors must be between 1 and {values.shape[1]}.")
    if days < 1:
        raise ValueError("days must be positive.")
    steps = min(values.shape[0], days * 288)
    steps -= steps % 3
    values = np.asarray(values[:steps, :sensors, :3], dtype="float64")
    if not np.isfinite(values).all():
        raise ValueError("PeMS benchmark contains missing or non-finite values in selected data.")
    flow = values[:, :, 0]
    occupancy = values[:, :, 1]
    speed = values[:, :, 2]
    if (flow < 0).any() or (speed < 0).any():
        raise ValueError("PeMS flow and speed values must be non-negative.")
    if ((occupancy < 0) | (occupancy > 1)).any():
        raise ValueError("Expected occupancy fractions between 0 and 1.")
    # PeMS08 is 5-minute data. Aggregate each three-step block to 15 minutes.
    n_intervals = steps // 3
    flow_15 = flow.reshape(n_intervals, 3, sensors).sum(axis=1)
    occ_15 = occupancy.reshape(n_intervals, 3, sensors).mean(axis=1) * 100
    flow_blocks = flow.reshape(n_intervals, 3, sensors)
    speed_blocks = speed.reshape(n_intervals, 3, sensors)
    denominator = flow_blocks.sum(axis=1)
    speed_15 = np.divide(
        (flow_blocks * speed_blocks).sum(axis=1),
        denominator,
        out=speed_blocks.mean(axis=1),
        where=denominator > 0,
    )
    timestamps = pd.date_range("2016-07-01 00:00:00", periods=n_intervals, freq="15min")
    records = []
    for sensor in range(sensors):
        records.append(pd.DataFrame({
            "timestamp": timestamps,
            "road": f"PEMS08_{sensor:03d}",
            "vehicles": flow_15[:, sensor],
            "speed_kmh": speed_15[:, sensor] * 1.609344,
            "occupancy_pct": occ_15[:, sensor],
        }))
    return pd.concat(records, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sensors", type=int, default=8)
    parser.add_argument("--days", type=int, default=14)
    args = parser.parse_args()
    result = convert_pems_npz(args.input, sensors=args.sensors, days=args.days)
    result.to_csv(args.output, index=False)
    print(f"Converted {len(result):,} real PeMS08 station/interval rows to {args.output}")


if __name__ == "__main__":
    main()
