# Public traffic data preparation

## Required schema
| Column | Meaning |
|---|---|
| timestamp | Observation time; consistent 15-minute intervals |
| road | Stable road-segment name/ID |
| vehicles | Vehicle count during the interval |
| speed_kmh | Mean speed in km/h |
| occupancy_pct | Detector occupancy from 0–100 |

## Practical source workflow
A suitable source for a real-data extension is Caltrans Performance Measurement System (PeMS). Access and download availability can require an account and is subject to its terms. Select a detector/station extract, preserve its provenance, aggregate observations into 15-minute bins, and map stations to road segments. The project does not bundle PeMS data.

If your chosen public dataset uses different field names, convert it to the schema above. If it contains only speed or volume, do not fabricate missing measurements: either omit the upload path until a suitable dataset is available or clearly label any derived/synthetic fields.

## Quality checks
- Sort by road and timestamp.
- Check duplicate road/timestamp pairs.
- Check missing intervals and missing values.
- Confirm vehicle count is nonnegative.
- Confirm speed is plausible and occupancy is 0–100.
- Use the same sampling interval across roads.
- Document all filters and transformations.
