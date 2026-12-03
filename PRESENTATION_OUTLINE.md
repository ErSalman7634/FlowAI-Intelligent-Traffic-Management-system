# FlowAI — 10-slide hackathon pitch

1. **Title:** FlowAI — AI-Based Traffic Congestion Management (HS25, Smart City & IoT)
2. **Problem:** Fixed-time traffic control cannot respond to changing demand; congestion creates delays and inefficient road use.
3. **Objective:** Forecast congestion 15–30 minutes ahead, identify hotspots, and compare interventions in simulation.
4. **Solution:** Data ingestion → time-series features → ML forecasts → hotspot ranking → recommendations → simulation.
5. **Architecture:** Python, Pandas, scikit-learn Random Forest, Streamlit, Plotly/Folium-style map visualization, simulation engine.
6. **Prediction:** Road-wise 15- and 30-minute vehicle-count forecasts using lagged counts, speed, occupancy and calendar features.
7. **Dashboard:** City map, forecast tables, hotspot indicators and recommended actions.
8. **Impact experiment:** Same simulated arrivals under fixed-time and adaptive policies; compare accumulated queue delay.
9. **Evaluation & limitations:** MAE/RMSE/R² on chronological hold-out; disclose synthetic vs public data, map assumptions and simplified simulator.
10. **Conclusion:** A decision-support prototype for smarter, anticipatory traffic operations; next steps include validated city data, richer network simulation and controlled field trials.
