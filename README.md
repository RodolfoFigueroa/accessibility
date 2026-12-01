# Accessibility metrics for Mexico

Calculate access to jobs, services and mapped public transport for polygons or Mexican
census areas (AGEBs). Results are pandas DataFrames, with one row per input.

## Data

The package reads the level-9 mesh, 2020 census and DENUE establishments
from PostGIS. Set `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_HOST`,
`POSTGRES_PORT` and `POSTGRES_DB`. Supported DENUE snapshots are November
2020–2024 and May 2025.

Supply a [Geofabrik Mexico extract](https://download.geofabrik.de/north-america/mexico.html)
at `data/mexico-261126.osm.pbf` relative to the working directory, or set
`ACCESSIBILITY_OSM_PBF` to its path. Roads and parks come from that
OpenStreetMap snapshot. First use builds a local index in
`.accessibility-work/osm/`. Later runs reuse it. Allow extra disk space and
time for the first run with a new extract.

## Usage

```python
from accessibility import calculate_job_accessibility_for_agebs

result = calculate_job_accessibility_for_agebs(
    ["1903900010673", "190390001018A"],
    year=2025,
    month=5,
    job_sector=["all", "commerce"],
)
```

For polygons, pass a GeoDataFrame to `calculate_job_accessibility` or
`calculate_service_accessibility`. For combined AGEB jobs and services,
pass an `AccessibilityRequest` to `calculate_accessibility_for_agebs`.

For walking access alone, call `calculate_public_transport_accessibility(polygons)`
or `calculate_public_transport_accessibility_for_agebs(cvegeos)`. Set
`include_public_transport=True` on a combined request to append the same percentage.

The indicator estimates the share of 2020 residents within a 10-minute walk of
a mapped bus stop or passenger rail station. It uses a walking speed of 4.8 km/h.
Mesh centroids and stops connect to the nearest walkable segment within 100 m.
Both connectors count toward the time limit. A populated area with no reachable
mapped stop scores 0%. Zero-population areas have a blank percentage. Coverage
depends on the stops and pedestrian paths mapped in the supplied OpenStreetMap
extract. The first transit request builds its own reusable index.

To write all categories to CSV, put one CVEGEO per line in a text file and run
`uv run --env-file .env python scratch.py agebs.txt`. Use `--work-dir PATH`
to change the index and batch cache location, `--no-resume` to ignore completed
batches, or `--refresh-network-cache` to rebuild local routing graphs.
