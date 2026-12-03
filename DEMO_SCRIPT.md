# 3-minute demo script

**0:00–0:25 — Problem and objective**
"FlowAI forecasts road congestion 15 and 30 minutes ahead, identifies hotspots and evaluates possible interventions in a simulation."

**0:25–0:55 — Data and model**
"Here the app is running on the clearly labelled synthetic dataset. We can also upload a public traffic CSV. The Random Forest models use recent traffic history and time features. We use a chronological hold-out rather than randomly mixing time periods."

**0:55–1:30 — Map and predictions**
"Here is the traffic network. I can switch between current, 15-minute and 30-minute states. The hotspot panel ranks roads by predicted congestion index."

**1:30–2:10 — Recommendations and simulation**
"The app proposes monitoring, signal coordination or route review depending on predicted congestion. The simulation compares fixed-time and adaptive queue allocation under the same random arrival stream."

**2:10–2:40 — Evaluation**
"These are measured MAE, RMSE and R-squared values on the held-out portion of this dataset. The delay change is a toy simulation result, not a real-world claim."

**2:40–3:00 — Close**
"FlowAI is a decision-support prototype that demonstrates how forecasting can help cities act before congestion peaks."
