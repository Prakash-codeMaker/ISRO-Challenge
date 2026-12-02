# STAR.VISION — Pune same-orbit Sentinel-1 time series

Runs the trained ONNX model across Sentinel-1 RTC acquisitions covering a fixed 512 × 512 (about 5.12 km) window around Pune. All selected observations use descending relative orbit 136. Up to six dates are selected separately for each spacecraft, and all scene inferences run concurrently on a small CPU worker pool.

## Why spacecraft are separated

The 12-month archive returned 28 dual-polarization candidates for descending relative orbit 136: 17 Sentinel-1A and 11 Sentinel-1D. The resulting model predictions have a large offset between spacecraft groups. This workflow therefore computes *separate* time series for Sentinel-1A and Sentinel-1D. It does not calculate a single S1A-to-S1D trend or attribute that discontinuity to real water change.

## Outputs
- `pune_water_timeseries.png` — predicted water area over time, with spacecraft series separated.
- `pune_platform_comparison.png` — predicted water percentage per acquisition, grouped by spacecraft.
- `pune_mask_comparison.png` — side-by-side masks for all selected acquisitions.
- `pune_timeseries.csv` — per-date predictions and within-platform comparisons.
- `pune_timeseries_summary.json` — scene IDs, platform counts, per-platform summaries and limitations.
- `masks/*_water.tif` — one georeferenced water mask per date.

## Interpretation

Predicted water fraction and area are model outputs, not ground-truth measurements. There are no Pune ground-truth labels in this run. RTC gamma-nought is not guaranteed to have identical radiometric normalization to the Sen1Floods11 GRD-derived training product. Report changes as *model-predicted water-extent signals*, not confirmed flooding or verified hydrological change. The strong cross-platform offset is a domain/calibration warning that should be resolved before drawing such conclusions.

Contains modified Copernicus Sentinel data, processed by Microsoft Planetary Computer (CC-BY-4.0).
