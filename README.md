# FlowAI — Intelligent Traffic Management

FlowAI is a **Streamlit-based demonstration prototype** for short-term traffic forecasting and congestion analysis. It explores 15- and 30-minute vehicle-count forecasts, hotspot identification, intervention suggestions, a map dashboard, and a simplified queue simulation.

> **Important:** This project is a prototype for learning and demonstration. Its built-in data is synthetic, map points are illustrative Patna-area coordinates, and its queue simulation is not a validated traffic-engineering model. Do not connect it to public traffic signals or use its outputs as operational traffic-control instructions.

## Features

- Synthetic traffic-data generator for an immediately runnable demo
- CSV upload for appropriately prepared traffic observations
- Random Forest forecasting for 15- and 30-minute horizons
- Congestion index and hotspot summaries
- Interactive map and charts
- Simplified fixed-time versus adaptive queue simulation
- Chronological hold-out evaluation using MAE, RMSE, and R²
- Manual shadow-mode forecast ledger, stale/future batch rejection, and forecast-versus-observation scoring

## Technology stack

- Python 3.10+
- Streamlit
- Pandas and NumPy
- Scikit-learn
- Plotly

## Repository contents

| File | Purpose |
|---|---|
| `app_fixed.py` | Streamlit application |\n| `flowai_core.py` | Validated data preparation, forecasting and simulation logic |\n| `tools/prepare_pems.py` | Converts headered PeMS 5-minute records into 15-minute FlowAI rows |\n| `tools/prepare_pems_npz.py` | Converts the public PeMS08 benchmark NPZ into FlowAI rows |\n| `.github/workflows/pems08-real-data-evaluation.yml` | Downloads and evaluates real PeMS08 data in GitHub Actions |\n| `tools/evaluate_real_data.py` | Evaluates a prepared historical traffic CSV against a last-value baseline |
| `requirements.txt` | Python dependencies |
| `DATA_PREPARATION.md` | CSV schema, data provenance, and quality checks |
| `DEMO_SCRIPT.md` | Suggested demonstration flow |
| `PRESENTATION_OUTLINE.md` | Presentation structure |

## Run locally

Clone the repository:

```bash
git clone https://github.com/ErSalman7634/FlowAI-Intelligent-Traffic-Management-system.git
cd FlowAI-Intelligent-Traffic-Management-system
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and launch the actual application file:

```bash
python -m pip install -r requirements.txt
streamlit run app_fixed.py
```

**Launch note:** The application in this repository is named `app_fixed.py`. Use that filename in the Streamlit command.

## Dataset options

### Built-in synthetic data

The app generates synthetic traffic observations so the dashboard can be explored without an external dataset. Synthetic values are for demonstration only and must not be described as measured traffic.

### Upload a CSV

The uploaded CSV should contain these columns:

| Column | Description |
|---|---|
| `timestamp` | Observation date and time |
| `road` | Stable road-segment name or identifier |
| `vehicles` | Vehicle count for the interval |
| `speed_kmh` | Mean speed in km/h |
| `occupancy_pct` | Detector occupancy from 0 to 100 |

Use consistent 15-minute observations for each road. See [DATA_PREPARATION.md](DATA_PREPARATION.md) for preparation guidance and data-quality checks.

A possible public-data source is [Caltrans PeMS](https://pems.dot.ca.gov/); access and use are subject to its terms. The repository does not include PeMS data.

## How the forecasting workflow works

The application builds time, day-of-week, and recent traffic lag features for each road. Random Forest and Extra Trees regressors are compared on a chronological validation slice within the training period; the selected tree ensemble estimates vehicle counts one and two 15-minute intervals ahead. Current observed vehicle count, speed, occupancy, time features, and recent lags are used as predictors. The code uses an earlier-time training partition and a later-time hold-out partition.

The evaluation tab reports MAE, RMSE, and R² for the held-out observations. Results depend on the input data and should be reported with the dataset source, date range, interval, road coverage, and preprocessing details.

### PeMS import and independent evaluation\n\nA reproducible real-data workflow also downloads the public PeMS08 benchmark (California, 2016), converts its flow/occupancy/speed channels to 15-minute rows, and evaluates on a chronological holdout. It uses eight sensors and 14 days to keep the CI run bounded. See [DATA_PREPARATION.md](DATA_PREPARATION.md) for the exact method and source. This benchmark is not Patna traffic.\n\nFor a separate headered Caltrans PeMS 5-minute aggregate CSV, convert complete three-sample intervals to FlowAI's 15-minute schema:\n\n```bash\npython tools/prepare_pems.py --input pems_5min.csv --output pems_15min.csv\npython tools/evaluate_real_data.py --csv pems_15min.csv\n```\n\nThe converter sums five-minute flow, converts mph to km/h, and converts occupancy fractions to percent. Incomplete 15-minute buckets are dropped rather than imputed. A single recent PeMS snapshot is not enough for forecasting evaluation; use a continuous historical export covering multiple days.\n\n
### Latest real-data benchmark result

The PeMS08 benchmark workflow evaluated 10,752 rows from eight sensors over 14 days, using a chronological holdout. ExtraTrees was selected using training-only validation. Compared with a last-observation baseline, it reduced MAE by **20.7% at 15 minutes** and **34.9% at 30 minutes**, and RMSE by **18.7%** and **32.2%**, respectively. Full MAE/RMSE/R² results and the holdout date are recorded in [DATA_PREPARATION.md](DATA_PREPARATION.md).

[View the PeMS08 real-data evaluation](https://github.com/ErSalman7634/FlowAI-Intelligent-Traffic-Management-system/actions/runs/49896285831).

## Shadow-mode monitoring

The **Shadow monitor** tab supports an observation-only validation loop: record 15-/30-minute forecast snapshots, upload later timestamped observation batches, reject stale or future-dated data, match observations to forecast targets within a two-minute tolerance, and report matched-count, MAE, RMSE, and mean bias. The forecast ledger can be exported as CSV. The ledger is held in the current Streamlit session; download it for retention between sessions.

This is a manual shadow-validation workflow, not a live sensor integration. No authenticated roadside feed, durable central database, alert delivery, uptime monitoring, or traffic-signal control is configured. Before any real deployment, connect an authorized source adapter, persist events and forecasts, monitor data latency and model drift, calibrate each road/sensor, complete security and privacy review, and obtain traffic-operator approval. Keep predictions advisory until independently validated; do not automate signal changes from this prototype.

## Map and simulation limitations

- Map coordinates are illustrative demo points, not verified road-segment locations.
- Road capacity values are assumptions used by the prototype.
- The adaptive queue controller is a simplified toy simulation with illustrative service rates.
- Any displayed difference between fixed-time and adaptive scenarios is a simulation output, not a measured real-world improvement.
- Recommendations are informational demo outputs, not instructions for live infrastructure.

## Suggested next steps

1. Validate the upload path with a documented, permitted real-world dataset.
2. Add explicit duplicate-timestamp and interval-consistency checks.
3. Compare forecasting baselines and retain reproducible evaluation results.
4. Replace illustrative map coordinates and capacity assumptions with verified, sourced values before making geographic or operational claims.
5. Add automated tests for data preparation, forecasting, and CSV validation.

## Demo flow

1. Launch the app with synthetic data.
2. Explore the current traffic map.
3. Compare the 15- and 30-minute forecasts.
4. Review predicted hotspots and intervention suggestions.
5. Run the comparative queue simulation.
6. Explain the hold-out metrics and the limitations above.
