# STAR.VISION — Pune same-orbit Sentinel-1 time series

Runs the trained ONNX model across up to six Sentinel-1 RTC acquisitions covering a fixed 512 × 512 (about 5.12 km) window around Pune. All selected observations use descending relative orbit 136 to reduce viewing-geometry changes. Acquisition dates are evenly spaced across the available 12-month interval, and inference runs concurrently on a small CPU worker pool.

## Outputs
- `pune_water_timeseries.png` — predicted water area and percentage through time.
- `pune_mask_comparison.png` — side-by-side masks for each selected acquisition.
- `pune_timeseries.csv` — per-date metrics and changes relative to the first date.
- `pune_timeseries_summary.json` — scene IDs, metadata, temporal summary and limitations.
- `masks/*_water.tif` — one georeferenced water mask per date.

## Interpretation
Predicted water fraction and area are model outputs, not ground-truth measurements. There are no Pune ground-truth labels in this run, and RTC gamma-nought is not guaranteed to have identical radiometric normalization to the Sen1Floods11 GRD-derived training product. Report changes as *predicted water-extent signals*, not confirmed flooding.

Contains modified Copernicus Sentinel data, processed by Microsoft Planetary Computer (CC-BY-4.0).
