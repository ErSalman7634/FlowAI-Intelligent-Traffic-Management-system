# FlowAI — Intelligent Traffic Management

A Streamlit prototype for traffic forecasting, congestion hotspot detection, intervention recommendations and a simplified queue simulation.

## Features

- 15-minute and 30-minute vehicle-count forecasts using Random Forest regression.
- CSV upload for traffic data.
- Chronological train/test evaluation with MAE, RMSE and R².
- Congestion indicators and a map-style dashboard.
- Fixed-time versus adaptive toy queue simulation.

## Run locally

Requirements: Python 3.10 or newer.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
# Windows
.venv\\Scripts\\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The `app.py` entry point delegates to the current implementation in `app_fixed.py`.

## Input data

Upload a CSV with these columns:

```text
timestamp,road,vehicles,speed_kmh,occupancy_pct
```

Use consistent 15-minute intervals for each road for the intended forecast horizons. Clean timestamps and numeric values before upload.

## Important limitations

- The built-in sample data is synthetic and must not be presented as real traffic observations.
- The Patna-area coordinates in the demo are illustrative, not surveyed road locations.
- The adaptive controller is a simplified educational simulation. It is not a validated traffic-engineering model and must never control public traffic signals.
- Report evaluation metrics from your own run and identify the dataset, time range and split used. Do not invent performance or delay-reduction claims.

## Suggested demo

1. Launch with the built-in synthetic dataset.
2. Explore the traffic overview and forecast horizons.
3. Inspect hotspot recommendations.
4. Compare the two queue-simulation scenarios.
5. Explain the chronological hold-out metrics and limitations.

## Dataset preparation

See [DATA_PREPARATION.md](DATA_PREPARATION.md) for the expected schema and preparation notes.
