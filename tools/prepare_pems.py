"""Convert headered Caltrans PeMS 5-minute aggregate CSV to FlowAI's 15-minute schema."""
import argparse
from pathlib import Path
import pandas as pd


def convert_pems(input_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(input_path)
    # Normalize common PeMS field headings without guessing alternative measurements.
    normalized = {str(c).strip().casefold(): c for c in raw.columns}
    aliases = {
        "timestamp": ["timestamp", "time"],
        "station": ["station", "station id", "station_id"],
        "flow": ["total flow", "total_flow", "flow"],
        "occupancy": ["avg occupancy", "avg_occupancy", "occupancy"],
        "speed": ["avg speed", "avg_speed", "speed"],
    }
    selected = {}
    for target, options in aliases.items():
        match = next((normalized[name] for name in options if name in normalized), None)
        if match is None:
            raise ValueError(f"PeMS CSV is missing a recognized {target} field.")
        selected[target] = match
    d = pd.DataFrame({
        "timestamp": pd.to_datetime(raw[selected["timestamp"]], errors="coerce"),
        "road": raw[selected["station"]].astype("string").str.strip(),
        "flow_5m": pd.to_numeric(raw[selected["flow"]], errors="coerce"),
        "occupancy_fraction": pd.to_numeric(raw[selected["occupancy"]], errors="coerce"),
        "speed_mph": pd.to_numeric(raw[selected["speed"]], errors="coerce"),
    })
    if d.isna().any().any():
        raise ValueError("PeMS input contains missing or invalid required fields.")
    if (d["flow_5m"] < 0).any() or (d["speed_mph"] < 0).any():
        raise ValueError("PeMS flow and speed must be non-negative.")
    if ((d["occupancy_fraction"] < 0) | (d["occupancy_fraction"] > 1)).any():
        raise ValueError("PeMS occupancy must be a fraction between 0 and 1.")
    if d.duplicated(["road", "timestamp"]).any():
        raise ValueError("Duplicate PeMS station/timestamp records found.")
    d["interval"] = d["timestamp"].dt.floor("15min")
    rows = []
    for (road, interval), group in d.groupby(["road", "interval"], sort=True):
        if len(group) != 3:
            continue  # Require all three 5-minute readings; never fill missing readings.
        total_flow = group["flow_5m"].sum()
        weights = group["flow_5m"]
        if total_flow > 0:
            speed_mph = (group["speed_mph"] * weights).sum() / total_flow
        else:
            speed_mph = group["speed_mph"].mean()
        rows.append({
            "timestamp": interval,
            "road": str(road),
            "vehicles": total_flow,
            "speed_kmh": speed_mph * 1.609344,
            "occupancy_pct": group["occupancy_fraction"].mean() * 100,
        })
    result = pd.DataFrame(rows, columns=[
        "timestamp", "road", "vehicles", "speed_kmh", "occupancy_pct"
    ])
    if result.empty:
        raise ValueError("No complete 15-minute station intervals (three 5-minute records) found.")
    return result.sort_values(["road", "timestamp"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = convert_pems(args.input)
    result.to_csv(args.output, index=False)
    print(f"Wrote {len(result):,} complete 15-minute records to {args.output}")


if __name__ == "__main__":
    main()
