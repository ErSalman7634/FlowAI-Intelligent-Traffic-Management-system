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


### Recorded benchmark result

A completed GitHub Actions evaluation used 10,752 rows from eight PeMS08 sensors over 14 days. ExtraTrees was selected for both horizons using a training-only chronological validation slice (validation MAE 44.741 for 15 minutes and 53.445 for 30 minutes). The final chronological holdout began on 2016-07-12 04:30 and contained 2,152 test rows for the 15-minute horizon and 2,160 for the 30-minute horizon.

| Horizon | Model MAE | Baseline MAE | MAE improvement | Model RMSE | Baseline RMSE | RMSE improvement | R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| 15 min | 54.512 | 68.761 | 20.7% | 80.713 | 99.294 | 18.7% | 0.969 |
| 30 min | 64.959 | 99.790 | 34.9% | 98.640 | 145.493 | 32.2% | 0.953 |

The baseline is the last observed vehicle count. These metrics are from the selected model on this one benchmark subset; they are not a guarantee of performance on other regions, sensors, or dates. The data are historical California measurements, not Patna traffic.

[View the real-data evaluation run](https://github.com/ErSalman7634/FlowAI-Intelligent-Traffic-Management-system/actions/runs/49896027342).

## Limitations

- The built-in dashboard coordinates and road capacity values are illustrative, not calibrated PeMS metadata.
- PeMS stations are not interchangeable with Patna road segments. Do not label California measurements as Patna traffic.
- The traffic-light simulator remains a toy simulation and is not a real signal-control system.


## Reproducible real-data benchmark: PeMS08

The repository includes a workflow that downloads the public PeMS08 benchmark, converts it, and evaluates FlowAI on a chronological holdout:

- Source dataset: [ASTGNN PeMS08 NPZ](https://github.com/guoshnBJTU/ASTGNN/tree/main/data/PEMS08)
- Benchmark description: 5-minute Caltrans PeMS measurements with flow, occupancy, and speed channels; see the published dataset descriptions and source repository.
- The workflow uses the first 14 days and eight sensor series to keep CI resource use bounded.
- Three 5-minute readings are aggregated into one 15-minute record: flow is summed, occupancy is averaged and converted from fraction to percent, and speed is flow-weighted and converted from mph to km/h.
- The evaluation uses the final chronological portion as a holdout and compares Random Forest forecasts with a last-value baseline.

Run locally:

```bash
curl -L https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/main/data/PEMS08/PEMS08.npz -o PEMS08.npz
python tools/prepare_pems_npz.py --input PEMS08.npz --output pems08_15min.csv --sensors 8 --days 14
python tools/evaluate_real_data.py --csv pems08_15min.csv
```

This is a California benchmark from 2016, not live Patna traffic. The selected benchmark sensor IDs have no verified map coordinates or calibrated capacity values in this project, so FlowAI deliberately does not assign them demo coordinates or congestion classes.
