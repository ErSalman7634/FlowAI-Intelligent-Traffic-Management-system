import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="FlowAI | HS25", page_icon="🚦", layout="wide")
st.markdown("""
<style>
.stApp {background: #0b1020; color: #eef2ff;}
[data-testid="stMetric"] {background:#141c31; border:1px solid #293653; padding:14px; border-radius:12px;}
div[data-testid="stAlert"] {border-radius:10px;}
</style>
""", unsafe_allow_html=True)

ROADS=["North Gate","South Avenue","East Market","West Bypass","Central Junction","River Road"]
COORDS={
 "North Gate":(25.620,85.145),"South Avenue":(25.595,85.145),
 "East Market":(25.608,85.170),"West Bypass":(25.608,85.120),
 "Central Junction":(25.608,85.145),"River Road":(25.625,85.165)
}
FEATURES=["road_id","hour","minute","dayofweek","is_weekend","vehicles_lag1","vehicles_lag2","vehicles_lag3","speed_lag1","occupancy_lag1"]

def make_synthetic(days=21, seed=42):
    rng=np.random.default_rng(seed)
    rows=[]
    start=pd.Timestamp("2026-01-01 00:00")
    for rid, road in enumerate(ROADS):
        base=rng.uniform(18,42)
        for t in pd.date_range(start, periods=days*24*4, freq="15min"):
            h=t.hour+t.minute/60
            rush=1.0+1.05*np.exp(-((h-8.5)/1.8)**2)+1.25*np.exp(-((h-18.0)/2.2)**2)
            weekend=0.78 if t.dayofweek>=5 else 1.0
            wave=1+0.12*np.sin((t.dayofyear+rid)*0.7)
            vehicles=max(1, int(base*rush*weekend*wave+rng.normal(0,5)))
            capacity=[65,60,55,75,70,50][rid]
            occupancy=float(np.clip(vehicles/capacity*100+rng.normal(0,4),3,100))
            speed=float(np.clip(58-0.48*occupancy+rng.normal(0,3),5,65))
            rows.append([t,road,vehicles,speed,occupancy])
    return pd.DataFrame(rows,columns=["timestamp","road","vehicles","speed_kmh","occupancy_pct"])

def prepare(df):
    required={"timestamp","road","vehicles","speed_kmh","occupancy_pct"}
    missing=required-set(df.columns)
    if missing:
        raise ValueError("Missing required columns: "+", ".join(sorted(missing)))
    d=df.copy()
    d["timestamp"]=pd.to_datetime(d["timestamp"],errors="coerce")
    d["road"]=d["road"].astype("string").str.strip()
    for col in ["vehicles","speed_kmh","occupancy_pct"]:
        d[col]=pd.to_numeric(d[col],errors="coerce")
    d=d.replace([np.inf,-np.inf],np.nan)
    if d[list(required)].isna().any().any():
        raise ValueError("Data contains missing or invalid required values.")
    if d["road"].eq("").any():
        raise ValueError("Road names cannot be blank.")
    if (d["vehicles"]<0).any() or (d["speed_kmh"]<0).any():
        raise ValueError("Vehicles and speed_kmh must be non-negative.")
    if ((d["occupancy_pct"]<0)|(d["occupancy_pct"]>100)).any():
        raise ValueError("occupancy_pct must be between 0 and 100.")
    if d.duplicated(["road","timestamp"]).any():
        raise ValueError("Duplicate road/timestamp rows found. Keep one observation per road per timestamp.")
    d=d.sort_values(["road","timestamp"]).reset_index(drop=True)
    for road, group in d.groupby("road"):
        gaps=group["timestamp"].diff().dropna()
        if not gaps.eq(pd.Timedelta(minutes=15)).all():
            raise ValueError(f"{road}: observations must be exactly 15 minutes apart with no gaps.")
    d["road_id"]=pd.Categorical(d["road"],categories=sorted(d["road"].unique())).codes
    d["hour"]=d.timestamp.dt.hour
    d["minute"]=d.timestamp.dt.minute
    d["dayofweek"]=d.timestamp.dt.dayofweek
    d["is_weekend"]=(d.dayofweek>=5).astype(int)
    for lag in [1,2,3]:
        d[f"vehicles_lag{lag}"]=d.groupby("road")["vehicles"].shift(lag)
    d["speed_lag1"]=d.groupby("road")["speed_kmh"].shift(1)
    d["occupancy_lag1"]=d.groupby("road")["occupancy_pct"].shift(1)
    d=d.dropna().reset_index(drop=True)
    return d

def train_model(raw):
    d=prepare(raw)
    # Predict 15 minutes ahead: target is next row for each road (15-min sampling).
    d["target15"]=d.groupby("road")["vehicles"].shift(-1)
    # 30-minute target is two intervals ahead.
    d["target30"]=d.groupby("road")["vehicles"].shift(-2)
    d=d.dropna().copy()
    # Chronological split per complete timestamp: avoid random leakage.
    times=sorted(d.timestamp.unique())
    if len(times) < 2:
        raise ValueError("At least two distinct timestamps are required after creating lag/forecast features.")
    split_index=max(1, min(len(times)-1, int(len(times)*0.8)))
    cutoff=times[split_index]
    tr=d[d.timestamp<cutoff]
    te=d[d.timestamp>=cutoff]
    if tr.empty or te.empty:
        raise ValueError("Not enough time points for a chronological 80/20 train/test split.")
    models={}; metrics={}
    for horizon in [15,30]:
        m=RandomForestRegressor(n_estimators=160,max_depth=12,min_samples_leaf=2,random_state=42,n_jobs=-1)
        m.fit(tr[FEATURES],tr[f"target{horizon}"])
        pred=m.predict(te[FEATURES])
        metrics[horizon]={"MAE":mean_absolute_error(te[f"target{horizon}"],pred),
                          "RMSE":mean_squared_error(te[f"target{horizon}"],pred)**0.5,
                          "R2":r2_score(te[f"target{horizon}"],pred) if len(te) > 1 else float("nan")}
        models[horizon]=m
    return models,metrics,d,cutoff

def latest_features(raw):
    d=prepare(raw)
    out=[]
    for road,g in d.groupby("road"):
        x=g.iloc[-1][FEATURES].to_frame().T
        out.append((road,x))
    return out

def forecast(raw, models, horizon):
    result=[]
    for road,x in latest_features(raw):
        value=max(0,float(models[horizon].predict(x)[0]))
        capacity=CAPACITY.get(road,65)
        congestion=np.clip(value/capacity*100,0,150)
        status="High" if congestion>=75 else ("Moderate" if congestion>=45 else "Low")
        result.append({"Road":road,"Predicted vehicles":round(value,1),"Capacity":capacity,
                       "Congestion index (%)":round(float(congestion),1),"Status":status})
    return pd.DataFrame(result)

CAPACITY={"North Gate":65,"South Avenue":60,"East Market":55,"West Bypass":75,"Central Junction":70,"River Road":50}

def simulate(counts, seed=7, duration=60, adaptive=True):
    """Toy queue simulation. Counts are vehicles arriving per 15-min interval.
    Each lane gets a bounded green share; this is a comparative demo, not field control."""
    rng=np.random.default_rng(seed)
    roads=list(counts)
    q={r:0.0 for r in roads}
    total_delay=0.0; total_served=0; trace=[]
    for minute in range(duration):
        for r in roads:
            # Convert 15-min forecast into per-minute arrivals, with small stochastic variation.
            arrivals=max(0,rng.poisson(max(0,counts[r]/15)))
            q[r]+=arrivals
        if adaptive:
            # Allocate a fixed 45-second cycle proportionally to current queue,
            # with a minimum share to avoid starvation.
            weights=np.array([q[r]+3 for r in roads],dtype=float)
            shares=0.15/len(roads)+0.85*weights/weights.sum()
        else:
            shares=np.ones(len(roads))/len(roads)
        for i,r in enumerate(roads):
            service=shares[i]*45*0.55 # illustrative discharge capacity
            served=min(q[r],service)
            q[r]-=served; total_served+=served
            total_delay+=q[r]
        trace.append({"Minute":minute+1,"Total queued vehicles":sum(q.values()),"Cumulative delay (veh-min)":total_delay})
    return {"delay":total_delay,"served":total_served,"remaining":sum(q.values()),"trace":pd.DataFrame(trace)}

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
    run=st.button("🔄 Train / refresh model",use_container_width=True)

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
    raw=raw.dropna(subset=["timestamp","road","vehicles","speed_kmh","occupancy_pct"])
    raw=raw[raw["road"].ne("")]
    raw=raw.replace([np.inf,-np.inf],np.nan).dropna()
    raw=raw.sort_values(["road","timestamp"]).reset_index(drop=True)
    source="Uploaded public/open dataset"
else:
    raw=make_synthetic(days,seed)
    source="Synthetic demo dataset"

if raw.empty or raw["road"].nunique()<1 or len(raw)<80:
    st.error("Not enough valid data. Provide at least 80 valid rows and one road."); st.stop()
if (raw.groupby("road").size() < 6).any():
    st.error("Each road needs at least 6 valid observations to create lag features and forecast targets.")
    st.stop()
dataset_key=str(pd.util.hash_pandas_object(raw, index=True).sum())+source
needs_training=(st.session_state.get("flowai_dataset_key")!=dataset_key or
                "flowai_models" not in st.session_state or run)
if needs_training:
    try:
        with st.spinner("Training forecasting models..."):
            models,metrics,prepared,cutoff=train_model(raw)
        st.session_state["flowai_models"]=models
        st.session_state["flowai_metrics"]=metrics
        st.session_state["flowai_prepared"]=prepared
        st.session_state["flowai_cutoff"]=cutoff
        st.session_state["flowai_dataset_key"]=dataset_key
    except Exception as e:
        st.error(f"Could not train model: {e}"); st.stop()
else:
    models=st.session_state["flowai_models"]
    metrics=st.session_state["flowai_metrics"]
    prepared=st.session_state["flowai_prepared"]
    cutoff=st.session_state["flowai_cutoff"]

st.success(f"Model ready using {source} · {len(raw):,} observations · chronological 80/20 hold-out")
c1,c2,c3,c4=st.columns(4)
c1.metric("Road segments",raw.road.nunique())
c2.metric("Observations",f"{len(raw):,}")
c3.metric("Forecast horizon","15 & 30 min")
c4.metric("Training split","80% / 20%")

tab1,tab2,tab3,tab4=st.tabs(["🗺️ City traffic map","🔮 Predictions & hotspots","🛠️ Interventions & simulation","📊 Model evaluation"])
with tab1:
    st.subheader("Traffic network overview")
    horizon=st.radio("Map forecast",["Current observed","15 minutes","30 minutes"],horizontal=True,key="maph")
    if horizon=="Current observed":
        current=raw.sort_values("timestamp").groupby("road").tail(1)
        mapdf=current[["road","vehicles","speed_kmh","occupancy_pct"]].copy()
        mapdf["Congestion index (%)"]=mapdf.apply(lambda x: min(150,x.vehicles/CAPACITY.get(x.road,65)*100),axis=1)
    else:
        f=forecast(raw,models,15 if horizon=="15 minutes" else 30)
        mapdf=f.rename(columns={"Road":"road","Predicted vehicles":"vehicles"}).copy()
        mapdf["speed_kmh"]=np.nan; mapdf["occupancy_pct"]=mapdf["Congestion index (%)"]
    mapdf["lat"]=mapdf.road.map(lambda r:COORDS.get(r,(25.608,85.145))[0])
    mapdf["lon"]=mapdf.road.map(lambda r:COORDS.get(r,(25.608,85.145))[1])
    mapdf["Status"]=pd.cut(mapdf["Congestion index (%)"],[-1,45,75,200],labels=["Low","Moderate","High"]).astype(str)
    fig = px.scatter_map(
    mapdf,
    lat="lat",
    lon="lon",
    color="Status",
    size="Congestion index (%)",
    hover_name="road",
    hover_data={
        "vehicles": True,
        "Congestion index (%)": True,
        "lat": False,
        "lon": False
    },
    color_discrete_map={
        "Low": "#22c55e",
        "Moderate": "#f59e0b",
        "High": "#ef4444"
    },
    zoom=12,
    center={"lat": 25.608, "lon": 85.145},
    map_style="open-street-map",
    height=520
)
fig.update_layout(
    margin={"r": 0, "t": 0, "l": 0, "b": 0}
)
st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Map coordinates are illustrative Patna-area demo points. "
    "Replace them with verified coordinates before real deployment."
)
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
        rows.append({"Forecast horizon":f"{h} minutes","MAE (vehicles)":round(m["MAE"],2),"RMSE (vehicles)":round(m["RMSE"],2),"R²":round(m["R2"],3)})
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    st.caption(f"Chronological hold-out begins at {cutoff}. Training uses earlier timestamps; evaluation uses later timestamps.")
    st.markdown("**Important interpretation**")
    st.write("MAE and RMSE are in vehicles per road/time interval. R² can be negative if the model performs worse than predicting the evaluation-set mean. For a fair public-dataset result, use consistent 15-minute intervals and report the dataset name, dates, road coverage and preprocessing.")
    imp=pd.Series(models[15].feature_importances_,index=FEATURES).sort_values()
    st.plotly_chart(px.bar(x=imp.values,y=imp.index,orientation="h",labels={"x":"Importance","y":"Feature"},title="15-minute model feature importance"),use_container_width=True)

with st.expander("Dataset format and methodology"):
    st.code("timestamp,road,vehicles,speed_kmh,occupancy_pct\\n2026-01-01 08:00:00,North Gate,42,24.5,78",language="csv")
    st.write("One row per road segment per 15-minute interval is recommended. The app creates lag features separately for each road. The demo's built-in data is synthetic; do not describe synthetic observations as real measured traffic.")
