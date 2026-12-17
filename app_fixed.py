import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="FlowAI | HS25", page_icon="🚦", layout="wide")
st.markdown("""
<style>
.stApp {background: #0b1020; color: #eef2ff;}
[data-testid="stMetric"] {background:#141c31; border:1px solid #293653; padding:14px; border-radius:12px;}
div[data-testid="stAlert"] {border-radius:10px;}
</style>
""", unsafe_allow_html=True)

from flowai_core import (ROADS, COORDS, CAPACITY, FEATURES, make_synthetic,
                         prepare, train_model, latest_features, forecast,
                         simulate, validate_traffic_data)
from shadow_monitor import (make_shadow_forecasts, score_shadow_observations,
                            validate_live_batch)

st.title("🚦 FlowAI — AI-Based Traffic Congestion Management")
st.caption("HS25 · Smart City & IoT | 15–30 minute forecasting · hotspot detection · intervention simulation")
with st.sidebar:
    st.header("Project controls")
    st.write("Use the built-in synthetic dataset or upload a CSV.")
    upload=st.file_uploader("Upload traffic CSV",type=["csv"])
    st.caption("Required columns: timestamp, road, vehicles, speed_kmh, occupancy_pct")
    seed=st.number_input("Synthetic data seed",min_value=1,max_value=9999,value=42)
    days=st.slider("Synthetic history (days)",7,60,21)
    st.divider()
    st.write("Demo settings")
    sim_minutes=st.slider("Simulation duration (minutes)",30,120,60,15)
    run=st.button("🔄 Rebuild model & refresh",use_container_width=True)

@st.cache_resource(show_spinner="Training traffic forecasting models...")
def get_trained_model(data):
    return train_model(data)

if upload is not None:
    try:
        raw=pd.read_csv(upload)
    except Exception as e:
        st.error(f"Could not read the uploaded CSV: {e}")
        st.stop()
    required={"timestamp","road","vehicles","speed_kmh","occupancy_pct"}
    missing=required-set(raw.columns)
    if missing: st.error("CSV missing columns: "+", ".join(sorted(missing))); st.stop()
    raw["timestamp"]=pd.to_datetime(raw["timestamp"],errors="coerce")
    raw["road"]=raw["road"].astype("string").str.strip()
    for col in ["vehicles","speed_kmh","occupancy_pct"]:
        raw[col]=pd.to_numeric(raw[col],errors="coerce")
    try:
        raw=validate_traffic_data(raw, require_min_rows=1)
    except ValueError as e:
        st.error(f"Invalid traffic dataset: {e}")
        st.stop()
    source="Uploaded public/open dataset"
else:
    raw=make_synthetic(days,seed)
    source="Synthetic demo dataset"

if raw.empty or raw["road"].nunique()<1 or len(raw)<80:
    st.error("Not enough valid data. Provide at least 80 valid rows and one road."); st.stop()
if (raw.groupby("road").size() < 6).any():
    st.error("Each road needs at least 6 valid observations to create lag features and forecast targets.")
    st.stop()
try:
    if run:
        get_trained_model.clear()
    models,metrics,prepared,cutoff=get_trained_model(raw)
except Exception as e:
    st.error(f"Could not train model: {e}"); st.stop()

st.success(f"Model trained using {source} · {len(raw):,} observations · chronological 80/20 hold-out")
c1,c2,c3,c4=st.columns(4)
c1.metric("Road segments",raw.road.nunique())
c2.metric("Observations",f"{len(raw):,}")
c3.metric("Forecast horizon","15 & 30 min")
c4.metric("Training split","80% / 20%")

tab1,tab2,tab3,tab4,tab5=st.tabs(["🗺️ City traffic map","🔮 Predictions & hotspots","🛠️ Interventions & simulation","📊 Model evaluation","🛰️ Shadow monitor"])
with tab1:
    st.subheader("Traffic network overview")
    horizon=st.radio("Map forecast",["Current observed","15 minutes","30 minutes"],horizontal=True,key="maph")
    if horizon=="Current observed":
        current=raw.sort_values("timestamp").groupby("road").tail(1)
        mapdf=current[["road","vehicles","speed_kmh","occupancy_pct"]].copy()
        mapdf["Congestion index (%)"]=mapdf.apply(lambda x: min(150,x.vehicles/CAPACITY[x.road]*100) if x.road in CAPACITY else np.nan,axis=1)
    else:
        f=forecast(raw,models,15 if horizon=="15 minutes" else 30)
        mapdf=f.rename(columns={"Road":"road","Predicted vehicles":"vehicles"}).copy()
        mapdf["speed_kmh"]=np.nan; mapdf["occupancy_pct"]=mapdf["Congestion index (%)"]
    unmapped = sorted(set(mapdf["road"]) - set(COORDS))
    if unmapped:
        st.warning("Map is hidden because this dataset contains road/station IDs without verified coordinates. Add verified coordinates before mapping real locations.")
    else:
        mapdf["lat"]=mapdf.road.map(lambda r:COORDS[r][0])
        mapdf["lon"]=mapdf.road.map(lambda r:COORDS[r][1])
        mapdf["Status"]=pd.cut(mapdf["Congestion index (%)"],[-1,45,75,200],labels=["Low","Moderate","High"]).astype(str)
        fig = px.scatter_map(
            mapdf, lat="lat", lon="lon", color="Status",
            size="Congestion index (%)", hover_name="road",
            hover_data={"vehicles": True, "Congestion index (%)": True, "lat": False, "lon": False},
            color_discrete_map={"Low": "#22c55e", "Moderate": "#f59e0b", "High": "#ef4444"},
            zoom=12, center={"lat": 25.608, "lon": 85.145},
            map_style="open-street-map", height=520
        )
        fig.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0})
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Coordinates are configured demo points. Verify and replace them with source station coordinates before deployment.")
with tab2:
    st.subheader("15–30 minute congestion forecast")
    f15=forecast(raw,models,15); f30=forecast(raw,models,30)
    left,right=st.columns(2)
    with left:
        st.markdown("**15-minute forecast**"); st.dataframe(f15,use_container_width=True,hide_index=True)
    with right:
        st.markdown("**30-minute forecast**"); st.dataframe(f30,use_container_width=True,hide_index=True)
    st.markdown("**Predicted hotspots**")
    hot=f30[f30["Status"]=="High"].sort_values("Congestion index (%)",ascending=False)
    if hot.empty: st.info("No high-congestion hotspot predicted in this sample. Moderate segments are still shown in the table.")
    else:
        for _,r in hot.iterrows():
            st.warning(f"{r['Road']}: predicted {r['Predicted vehicles']} vehicles · congestion index {r['Congestion index (%)']}%")
    chart=f30.sort_values("Congestion index (%)",ascending=True)
    st.plotly_chart(px.bar(chart,x="Congestion index (%)",y="Road",color="Status",orientation="h",
        color_discrete_map={"Low":"#22c55e","Moderate":"#f59e0b","High":"#ef4444"},
        title="30-minute predicted congestion index"),use_container_width=True)
with tab3:
    st.subheader("Recommended interventions")
    f=forecast(raw,models,15).sort_values("Congestion index (%)",ascending=False)
    for _,r in f.iterrows():
        if r["Status"]=="High":
            st.error(f"**{r['Road']}** — Consider a small increase in its green phase, review nearby junction coordination, and evaluate an alternate route.")
        elif r["Status"]=="Moderate":
            st.warning(f"**{r['Road']}** — Monitor queue growth and prepare coordinated signal timing.")
        else:
            st.success(f"**{r['Road']}** — Normal operation; preserve minimum green and pedestrian phases.")
    st.info("Recommendations are simulation-only. They are not commands to real traffic infrastructure.")
    counts=dict(zip(f["Road"],f["Predicted vehicles"]))
    a,b=st.columns(2)
    baseline=simulate(counts,seed=17,duration=sim_minutes,adaptive=False)
    improved=simulate(counts,seed=17,duration=sim_minutes,adaptive=True)
    reduction=(baseline["delay"]-improved["delay"])/max(baseline["delay"],1)*100
    a.metric("Fixed-time simulated delay",f"{baseline['delay']:.0f} veh-min")
    b.metric("Adaptive simulated delay",f"{improved['delay']:.0f} veh-min",f"{reduction:.1f}% vs fixed")
    traces=baseline["trace"].merge(improved["trace"],on="Minute",suffixes=(" · Fixed"," · Adaptive"))
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=traces.Minute,y=traces["Total queued vehicles · Fixed"],name="Fixed-time"))
    fig.add_trace(go.Scatter(x=traces.Minute,y=traces["Total queued vehicles · Adaptive"],name="Adaptive"))
    fig.update_layout(title="Queue size during simulation",xaxis_title="Minute",yaxis_title="Queued vehicles",paper_bgcolor="#0b1020",plot_bgcolor="#141c31",font_color="#eef2ff")
    st.plotly_chart(fig,use_container_width=True)
    st.caption("The simulator is a simplified comparative model with the same random arrivals in both scenarios. The displayed improvement is a simulation result, not a measured real-world impact.")
with tab4:
    st.subheader("Held-out model evaluation")
    rows=[]
    for h,m in metrics.items():
        rows.append({
            "Forecast horizon": f"{h} minutes",
            "Selected model": m["selected_model"],
            "Validation MAE": round(m["validation_MAE"], 2),
            "Model MAE": round(m["MAE"], 2),
            "Last-value baseline MAE": round(m["Baseline_MAE"], 2),
            "Model RMSE": round(m["RMSE"], 2),
            "Last-value baseline RMSE": round(m["Baseline_RMSE"], 2),
            "Model R²": round(m["R2"], 3),
        })
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    st.caption(f"Chronological holdout uses target timestamps from {cutoff} onward. Model metrics are compared with a simple last-observation baseline.")
    st.markdown("**Important interpretation**")
    st.write("MAE and RMSE are in vehicles per road/time interval. R² can be negative if the model performs worse than predicting the evaluation-set mean. For a fair public-dataset result, use consistent 15-minute intervals and report the dataset name, dates, road coverage and preprocessing.")
    imp=pd.Series(models[15].feature_importances_,index=FEATURES).sort_values()
    st.plotly_chart(px.bar(x=imp.values,y=imp.index,orientation="h",labels={"x":"Importance","y":"Feature"},title="15-minute model feature importance"),use_container_width=True)

with tab5:
    st.subheader("Shadow-mode forecast monitoring")
    st.info("Shadow mode records forecasts and compares them with later uploaded observations. It does not control traffic signals or connect to a live roadside feed.")
    if "flowai_shadow_ledger" not in st.session_state:
        st.session_state.flowai_shadow_ledger = pd.DataFrame(
            columns=["road", "horizon_minutes", "issued_at", "target_timestamp", "predicted_vehicles"]
        )
    st.markdown("**1. Record a forecast snapshot**")
    st.caption("A snapshot uses each road's latest observation as its issue time and stores 15- and 30-minute targets.")
    if st.button("Record current forecast snapshot", key="record_shadow_forecast"):
        snapshot = make_shadow_forecasts(raw, models)
        st.session_state.flowai_shadow_ledger = pd.concat(
            [st.session_state.flowai_shadow_ledger, snapshot], ignore_index=True
        ).drop_duplicates(
            subset=["road", "horizon_minutes", "issued_at"], keep="last"
        )
        st.success(f"Recorded {len(snapshot)} forecast rows.")
    ledger = st.session_state.flowai_shadow_ledger
    st.metric("Forecasts awaiting / available for scoring", len(ledger))
    if not ledger.empty:
        st.dataframe(ledger.sort_values("target_timestamp", ascending=False),
                     use_container_width=True, hide_index=True)
        st.download_button(
            "Download forecast ledger CSV",
            ledger.to_csv(index=False).encode("utf-8"),
            file_name="flowai_shadow_forecast_ledger.csv",
            mime="text/csv",
        )
    st.divider()
    st.markdown("**2. Upload a later observation batch**")
    st.caption("Upload CSV with timestamp, road, vehicles, speed_kmh and occupancy_pct. For this manual shadow workflow, keep each batch to the latest observation per road.")
    actual_upload = st.file_uploader("Upload shadow observation batch", type=["csv"], key="shadow_actual_upload")
    freshness_limit = st.number_input("Maximum observation age (minutes)", min_value=1, max_value=1440, value=30)
    if actual_upload is not None and st.button("Validate batch and score forecasts", key="score_shadow_batch"):
        try:
            actual_batch = pd.read_csv(actual_upload)
            actual_batch = validate_live_batch(
                actual_batch, max_age_minutes=float(freshness_limit)
            )
            scored, summary = score_shadow_observations(ledger, actual_batch)
            st.session_state.flowai_shadow_ledger = scored
            matched_count = int(scored["actual_vehicles"].notna().sum())
            st.success(f"Validated {len(actual_batch)} observations; matched {matched_count} forecast(s).")
            if summary.empty:
                st.warning("No forecast targets matched this batch within the 2-minute timestamp tolerance.")
            else:
                st.dataframe(summary, use_container_width=True, hide_index=True)
            st.dataframe(scored, use_container_width=True, hide_index=True)
        except Exception as e:
            st.error(f"Shadow batch rejected or could not be scored: {e}")
    st.warning("Deployment gate: before automated streaming, add an authenticated feed adapter, durable database, monitoring/alert delivery, source-specific calibration, and an operator-approved safety case. This dashboard is observation-only.")

with st.expander("Dataset format and methodology"):
    st.code("timestamp,road,vehicles,speed_kmh,occupancy_pct\\n2026-01-01 08:00:00,North Gate,42,24.5,78",language="csv")
    st.write("One row per road segment per 15-minute interval is recommended. The app creates lag features separately for each road. The demo's built-in data is synthetic; do not describe synthetic observations as real measured traffic.")
