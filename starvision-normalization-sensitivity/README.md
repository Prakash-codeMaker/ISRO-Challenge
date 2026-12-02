# STAR.VISION — validation-led normalization sensitivity

This experiment investigates whether the Pune transfer predictions are sensitive to input-distribution alignment. It deliberately does not force Sentinel-1A and Sentinel-1D to agree.

## What it compares

Three inference paths use the same fixed ONNX model:

1. **Baseline** — the original model preprocessing: clip VV/VH dB to [-50, 1], then scale to [0, 1].
2. **Median aligned** — add a per-band, per-scene dB offset so the scene median matches a reference median estimated from 64 evenly spaced chips in the official Sen1Floods11 training split.
3. **Robust range aligned** — apply a per-band, per-scene affine transform so the scene p05–p95 range matches the corresponding training-reference p05–p95 range.

The reference statistics are computed only from the official training split and only over pixels with valid hand-labelled classes (0 or 1). Candidate transforms are first evaluated against the official labelled validation split. The canonical test split is not used to select a variant.

## Why this is diagnostic, not automatic correction

Sen1Floods11 distributes Sentinel-1 GRD VV/VH inputs in dB. The Pune scenes use Microsoft Planetary Computer Sentinel-1 RTC, which stores gamma-nought in linear power and is converted to dB. A shared dB unit does not make these products physically identical. The transforms here test model sensitivity to marginal distributions; they do not constitute radiometric harmonization, terrain normalization, or proof of improved local accuracy.

ESA's Sentinel-1 Mission Performance Centre states that each spacecraft is calibrated independently and that products are not formally cross-calibrated across units. Therefore the script preserves separate Sentinel-1A and Sentinel-1D time series and never reports a cross-platform water-area delta.

## Pune acquisition controls

- Fixed 512 × 512 window centred at 73.8567° E, 18.5204° N.
- Approximate footprint 5.12 km × 5.12 km at 10 m.
- Descending relative orbit 136, with up to six dates selected separately for each spacecraft.
- Dual VV/VH, Sentinel-1 IW mode, same STAC collection and same local window.

## Run

The GitHub Actions workflow downloads the validated ONNX model from the original successful experiment run, retrieves public Sen1Floods11 training/validation chips and public Sentinel-1 RTC assets, and runs on CPU:

    python run_normalization_sensitivity.py

No credentials, paid GPU or user data are required.

## Outputs

- results/NORMALIZATION_SENSITIVITY_REPORT.md
- results/normalization_sensitivity_summary.json
- results/pune_normalization_sensitivity.csv
- results/validation_normalization_metrics.png
- results/pune_normalization_sensitivity.png
- results/pune_normalization_variant_bars.png
- results/masks/<variant>/*.tif — georeferenced masks for each variant and date.

## Interpretation boundaries

- A best-scoring validation variant is only a candidate preprocessing choice. It does not establish performance on the canonical test split or on RTC/Pune data.
- Pune masks are unlabelled model predictions. No local accuracy, precision, recall, F1 or IoU is claimed.
- Median/percentile matching can alter physically meaningful backscatter differences and must not be described as sensor calibration.
- Sentinel-1A and Sentinel-1D stay separate; no cross-platform trend is computed.
- The result is a local 5.12 km demonstration, not a city-wide flood map or operational warning product.

## Sources

- Sen1Floods11 dataset documentation: https://github.com/cloudtostreet/Sen1Floods11
- ESA Sentinel-1 Mission Performance Centre — product performance and cross-calibration: https://sar-mpc.eu/product-performances/
- Microsoft Planetary Computer Sentinel-1 RTC collection: https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc
