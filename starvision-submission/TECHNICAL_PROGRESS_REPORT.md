# Satellite Water Intelligence
## Technical progress report for STAR.VISION 2027 Winter Internship

**Prepared:** 2 December 2026  
**Study area:** Pune, Maharashtra, India  
**Code branch:** [starvision-water-intelligence](https://github.com/Prakash-codeMaker/ISRO-Challenge/tree/starvision-water-intelligence)

> **Status:** Reproducible research prototype. It is not a city-wide flood map, field-validated water inventory, or operational flood-warning system.

## Executive summary

This project trains a compact dual-polarization Sentinel-1 water-segmentation model on the Sen1Floods11 v1.1 hand-labelled benchmark, exports it to ONNX, runs it on public satellite imagery over a fixed Pune window, and investigates domain-transfer behaviour through labelled validation experiments and a time-matched Sentinel-2 optical cross-check.

The main outcome is a reproducible benchmark and geospatial inference pipeline. Pune outputs remain unverified model predictions because no independent, field-verified Pune water labels were available.

## 1. Dataset, model and benchmark protocol

Sen1Floods11 v1.1 provided 446 hand-labelled Sentinel-1 chips across 11 event groups. All 446 Sentinel-1/label pairs were audited without structural raster errors. The official split used was 252 training, 89 validation and 90 canonical test chips. No-data labels were excluded from scoring.

A compact U-Net used VV and VH inputs. The best checkpoint was selected at epoch 5 using validation performance. This is a short baseline experiment, not an extensive architecture or hyperparameter search.

| Evaluation | Pixel accuracy | Water precision | Water recall | Water F1 | Water IoU |
|---|---:|---:|---:|---:|---:|
| Canonical test (90 chips) | 0.9430 | 0.7999 | 0.7161 | **0.7556** | **0.6073** |
| Otsu VH threshold baseline | 0.6995 | 0.2512 | 0.7285 | 0.3736 | 0.2297 |
| Optional Bolivia holdout (15 chips) | 0.9404 | 0.8924 | 0.7133 | 0.7929 | 0.6568 |

The canonical test score is the primary benchmark result. The 15-chip Bolivia holdout is reported separately and is not a replacement for the canonical split.

## 2. ONNX export and inference portability

The model was exported to ONNX. The graph checker passed. Framework-vs-ONNX validation on seeded synthetic normalized input produced a maximum absolute logit difference of 1.19 × 10⁻⁶ and identical argmax masks. Model size was approximately 1.93 MB. CPU latency was 95.86 ms median and 101.38 ms p95 across 15 warmed synthetic-input runs. These timings are not STAR.VISION hardware or end-to-end satellite-throughput measurements.

## 3. Held-out India examples

The model was applied to three India-event chips from the canonical test split. These are north-east India scenes, not Pune imagery. The pooled result was F1 0.8135 and IoU 0.6857 across 784,436 valid labelled pixels. Per-chip F1 varied (0.5552, 0.8612 and 0.0000); the zero-score chip had no reference water and only 11 predicted water pixels. This small subset must not be presented as overall model performance.

## 4. Pune Sentinel-1 transfer demonstration

The public Microsoft Planetary Computer `sentinel-1-rtc` collection was queried for dual-polarization observations covering a fixed 512 × 512 window centred at 18.5204° N, 73.8567° E (approximately 5.12 km × 5.12 km at 10 m). Twenty-eight candidates matched descending relative orbit 136: 17 Sentinel-1A and 11 Sentinel-1D. Six dates per spacecraft were selected and processed with the same ONNX model. VV/VH RTC linear gamma-nought values were converted to dB before applying the benchmark preprocessing.

| Acquisition (UTC) | Platform | Model-predicted water area (km²) |
|---|---|---:|
| 2025-12-04 | S1A | 0.0070 |
| 2026-01-09 | S1A | 0.0236 |
| 2026-02-14 | S1A | 0.0468 |
| 2026-04-15 | S1A | 0.1513 |
| 2026-05-21 | S1A | 0.1404 |
| 2026-06-26 | S1A | 0.0022 |
| 2026-07-03 | S1D | 0.9130 |
| 2026-07-27 | S1D | 2.6645 |
| 2026-08-20 | S1D | 2.5428 |
| 2026-09-13 | S1D | 2.8594 |
| 2026-10-19 | S1D | 2.9014 |
| 2026-11-24 | S1D | 2.8929 |

These values are model predictions over one local window, not measured or verified water extents. The S1A observations cover December 2025–June 2026 and S1D cover July–November 2026, so spacecraft and season are confounded. No continuous cross-platform trend or causal explanation is claimed.

## 5. Preprocessing sensitivity

Two candidate input-distribution transformations were evaluated against the original preprocessing on the labelled validation split. Reference statistics were estimated using 64 evenly spaced training chips and valid hand-labelled pixels only. Three of the 89 validation chips had no usable ground-truth pixels, leaving 86 evaluated chips. The canonical test split was not used for candidate selection.

| Variant | Precision | Recall | Water F1 | Water IoU |
|---|---:|---:|---:|---:|
| Original baseline | 0.7774 | 0.6598 | **0.7138** | **0.5550** |
| Per-scene median alignment | 0.8498 | 0.4694 | 0.6047 | 0.4334 |
| Robust p05–p95 alignment | 0.4594 | 0.4647 | 0.4620 | 0.3004 |

Both alternatives reduced validation F1. The original preprocessing was therefore retained. The transformations are sensitivity experiments, not radiometric harmonization or sensor calibration.

## 6. Sentinel-2 optical cross-check

Pune Sentinel-1 predictions were compared with nearby Sentinel-2 L2A observations. The primary optical reference used SCL class 6 as water and clear SCL classes 4 and 5 as land. Cloud, shadow, no-data, unclassified and other ambiguous classes were ignored. SCL is natively 20 m; nearest-neighbour projection onto the SAR grid does not create 10 m reference detail. B03/B08 NDWI at threshold 0.2 was reported separately as a sensitivity diagnostic.

| Match category | Count |
|---|---:|
| Primary matches (0–5 days) | 9 |
| Extended match (6 days) | 1 |
| No usable optical match | 2 |
| Total Sentinel-1 acquisitions | 12 |

Platform-separated primary agreement:

| Sentinel-1 group | Scenes | Mean date gap | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|---:|---:|
| S1A primary | 6 | 1.33 days | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| S1D primary | 3 | 0.67 days | 0.9753 | 0.9856 | 0.9804 | 0.9616 |

The six S1A comparisons contained only 24 SCL water pixels in total; none overlapped the 2,732 SAR-predicted water pixels. This indicates that the available optical reference did not corroborate those scattered detections; it is not a broad, balanced error estimate. Three later S1D primary matches showed high agreement, but the seasons differ and SCL is not field truth. The data cannot establish a spacecraft effect or absolute water accuracy.

The extended 6-day S1D match had F1 0.7800 and IoU 0.6394. Two observations could not be assessed: one lacked a suitable Sentinel-2 match within 10 days, and one lacked sufficient clear pixels.

## 7. Findings and limitations

- The compact U-Net achieved water F1 0.7556 on the official 90-chip canonical test split and exceeded the Otsu VH threshold baseline (F1 0.3736).
- ONNX export reproduced framework argmax masks on the validation input; CPU timing is a prototype benchmark only.
- The Pune pipeline demonstrated repeatable retrieval, inference and georeferenced GeoTIFF export for 12 same-orbit acquisitions.
- Validation results favoured retaining the original preprocessing instead of forcing marginal distribution alignment.
- The Sentinel-2 cross-check was incomplete and is agreement with satellite scene-classification labels, not field-verified ground truth.
- The Pune study area is a local 5.12 km square, not a city-wide map. No local Pune accuracy metrics are claimed.

## 8. Recommended next research steps

1. Obtain dated independent Pune reference evidence: waterbody polygons, municipal/irrigation records, and targeted high-resolution imagery review.
2. Investigate the S1A/S1D shift with scene-level product metadata, calibration checks and matched-date controls; do not infer cause from the current time series.
3. Expand local validation across more Pune windows and acquisition dates, reporting per-scene and per-event results.
4. Consider a limited retrospective analyst-assisted pilot only after independent local validation.

## 9. Reproducibility

All work is stored on a dedicated branch; the repository's main branch was not changed.

- [Repository branch](https://github.com/Prakash-codeMaker/ISRO-Challenge/tree/starvision-water-intelligence)
- [Original benchmark and ONNX workflow](https://github.com/Prakash-codeMaker/ISRO-Challenge/actions/runs/46850470307)
- [India held-out chip inference](https://github.com/Prakash-codeMaker/ISRO-Challenge/actions/runs/46856098105)
- [Pune same-orbit time series](https://github.com/Prakash-codeMaker/ISRO-Challenge/actions/runs/46867423594)
- [Validation-led normalization sensitivity](https://github.com/Prakash-codeMaker/ISRO-Challenge/actions/runs/46870564870)
- [Sentinel-2 optical cross-check](https://github.com/Prakash-codeMaker/ISRO-Challenge/actions/runs/46872482606)
- [Optical cross-check source](https://github.com/Prakash-codeMaker/ISRO-Challenge/tree/starvision-water-intelligence/starvision-optical-reference)

**Data attribution:** Contains modified Copernicus Sentinel data, processed by Microsoft Planetary Computer (CC-BY-4.0).
