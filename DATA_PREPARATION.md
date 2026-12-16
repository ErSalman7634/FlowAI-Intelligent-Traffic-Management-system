# Real traffic data: PeMS and evaluation

FlowAI requires one row per road/station every **15 minutes**, with these exact columns:

`timestamp,road,vehicles,speed_kmh,occupancy_pct`

## Recommended public source: Caltrans PeMS

Caltrans PeMS publishes 5-minute station aggregates and field definitions:
https://pems.dot.ca.gov/

The public feed includes station ID, timestamp, total flow (vehicles/5 min), average occupancy (fraction 0–1), and average speed (mph). The station configuration file maps station IDs to roadway metadata. PeMS access and availability can vary; the currently exposed public feed may contain only a short recent time window.

### Convert a historical PeMS export

1. Download a historical 5-minute aggregate export and its station configuration metadata.
2. Keep stable station IDs as the `road` field, or map them to documented road-segment names.
3. Aggregate each station into non-overlapping 15-minute intervals:
   - `vehicles`: sum of the three 5-minute total-flow values.
   - `speed_kmh`: flow-weighted average speed after converting mph × 1.609344.
   - `occupancy_pct`: mean occupancy × 100 (PeMS documents the source value as a 0–1 fraction).
4. Keep intervals with all three measurements available. Do not fabricate missing speed or occupancy.
5. Export the required five columns and preserve the source, date range, station IDs, and transformation notes.

A single latest-feed snapshot is **not** enough to evaluate a 15-/30-minute forecast. Use at least several days of continuous historical data per station; longer coverage is better.

## Run an independent evaluation

```bash
pip install -r requirements.txt
python tools/evaluate_real_data.py --csv path/to/pems_15min.csv
```

The evaluator uses a chronological holdout based on target timestamps, reports MAE/RMSE/R² for both horizons, and compares the model with a last-observation baseline. If the model does not beat the baseline, report that honestly rather than claiming the model is useful.

## Limitations

- The built-in dashboard coordinates and road capacity values are illustrative, not calibrated PeMS metadata.
- PeMS stations are not interchangeable with Patna road segments. Do not label California measurements as Patna traffic.
- The traffic-light simulator remains a toy simulation and is not a real signal-control system.
