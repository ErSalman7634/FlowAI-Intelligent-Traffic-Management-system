# FlowAI — HS25 AI-Based Traffic Congestion Management

A hackathon-ready Streamlit prototype covering 15/30-minute traffic forecasting, hotspot detection, intervention recommendations, a map dashboard, before/after queue simulation, and chronological hold-out evaluation.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:
   `pip install -r requirements.txt`
5. Start:
   `streamlit run app.py`

## Dataset options
- The app includes a clearly labelled synthetic dataset generator so the demo works immediately.
- To use public data, prepare a CSV with columns:
  `timestamp,road,vehicles,speed_kmh,occupancy_pct`
- Upload it in the sidebar. Use 15-minute intervals per road for the intended horizon semantics.
- Potential public source: Caltrans PeMS (registration/access terms may apply). Download a permitted detector-station extract, aggregate to 15-minute intervals, map detector IDs to road names, and derive vehicle count, mean speed and occupancy. Keep the original source and license/terms with your submission.
- Do not claim the included synthetic dataset is public or real-world data.

## What the model predicts
For each road, Random Forest models predict vehicle counts one and two 15-minute intervals ahead. Features include time-of-day, day-of-week, and recent vehicle/speed/occupancy lags. Data is split chronologically (first 80% for training, later 20% for testing), avoiding random time leakage.

## Map
The built-in map uses illustrative Patna-area coordinates for a demo network. These are not verified road-segment locations. Replace them with surveyed/verified coordinates for the actual city and network before claiming geographic accuracy.

## Simulation
The fixed-time and adaptive scenarios use the same random arrival seed. The adaptive toy controller allocates illustrative green-time shares according to current queue estimates with a minimum share to avoid starvation. The simulation is intentionally simplified and is for demonstration only. It is not a validated traffic-engineering model and must not be connected to public signals.

## Evaluation and honest reporting
Report MAE, RMSE and R² for each horizon on the chronological hold-out set. Record dataset source, dates, interval, roads, missing-data handling and split. Do not invent accuracy or real-world delay-reduction claims. The delay reduction displayed is only the output of this toy simulation.

## Suggested 24-hour build plan
- Hours 0–2: environment setup, dataset schema, run baseline app.
- Hours 2–6: public data preparation or synthetic baseline; validate timestamps and intervals.
- Hours 6–10: train/evaluate forecast models; inspect errors.
- Hours 10–14: map, hotspots and recommendation rules.
- Hours 14–18: simulation and before/after charts.
- Hours 18–21: test upload path, edge cases and demo flow.
- Hours 21–24: slides, report, demo recording and rehearsal.

## Demo flow
1. Launch app with synthetic data.
2. Show current traffic map.
3. Switch map to 15-minute and 30-minute forecasts.
4. Show predicted hotspots and recommendation panel.
5. Run fixed-time vs adaptive simulation.
6. Explain the chronological hold-out metrics and limitations.
7. Upload a real public dataset extract if prepared.
