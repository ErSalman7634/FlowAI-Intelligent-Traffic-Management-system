# Production architecture and release gate

## Current status

FlowAI is a forecasting and decision-support prototype. The PeMS08 benchmark demonstrates useful offline forecasting performance, but the application has not been validated against a live sensor network and must not control real traffic signals. The Streamlit smoke test proves that the interface starts; it does not prove operational safety.

## Target deployment architecture

1. **Source adapters:** separate adapters for approved roadside sensors, loop detectors, cameras/edge gateways, and historical CSV imports. Every source must carry sensor ID, event timestamp, units, location ID, and quality flags.
2. **Ingestion boundary:** authenticated HTTPS or message-broker ingress, schema validation, rate limits, replay protection, and a dead-letter path for invalid/stale readings.
3. **Time-series store:** durable storage with retention limits, UTC timestamps, sensor metadata, and access controls. Keep raw and cleaned data distinguishable.
4. **Forecast service:** independent Python service using versioned model and feature artifacts. Validate missing sensors, stale windows, outliers, daylight-saving/time-zone boundaries, and sensor dropout.
5. **Decision-support policy:** translate forecasts into recommendations with explicit constraints and confidence. Never connect model output directly to signal controllers in the initial release.
6. **Operator interface:** authenticated dashboard, role-based access, visible data freshness, uncertainty, model version, recommendation rationale, and a manual override.
7. **Monitoring and operations:** metrics for ingestion lag, sensor availability, forecast error by horizon/location, drift, service latency, and failed jobs. Add alerting, backups, rollback, and runbooks.

## Safety boundary

The first field trial must run in **shadow mode**: ingest real sensor data and compare forecasts/recommendations without changing signal timings. Any later closed-loop control needs traffic-engineer approval, a validated controller interface, fail-safe fixed-time fallback, bounded timing changes, independent safety interlocks, emergency override, audit logs, and staged site-by-site approval.

## Required release evidence

- Real sensor data validation across representative locations, weather, holidays, incidents, and missing-data periods.
- Chronological and location-separated holdouts; compare against persistence and operational baselines for every horizon.
- MAE/RMSE and error distributions by sensor, horizon, time of day, and traffic regime; confidence intervals and drift checks.
- Load/soak tests, ingestion outage/recovery, duplicate/reordered events, stale data, sensor dropout, and queue back-pressure.
- Authentication, authorization, TLS, secret management, dependency audit, static analysis, and secure configuration.
- Operator acceptance, documented fallback/override, monitoring dashboards, backup/restore, and incident runbooks.

## Current blockers

- No verified live sensor ingestion or durable ingestion/forecast service.
- Dashboard synthetic-data/demo paths and intervention simulation must remain clearly labelled as simulations.
- No approved real signal-controller integration or field safety case.

Do not deploy as a live traffic-control system until all release evidence is complete and independently reviewed.
