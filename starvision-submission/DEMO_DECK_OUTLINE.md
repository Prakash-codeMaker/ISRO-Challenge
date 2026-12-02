# STAR.VISION — 10-slide project demonstration outline

**Satellite Water Intelligence: a reproducible Sentinel-1 / Sentinel-2 research prototype**

1. **Title and scope** — Research prototype for the STAR.VISION 2027 Winter Internship; Pune, India; not an operational flood-warning service.
2. **Overview** — 90-chip canonical test F1 0.7556; ONNX model 1.93 MB; 12 Pune SAR scenes; 10/12 usable optical matches.
3. **Method** — 446-pair audit; Sen1Floods11 train/validation/test split; compact VV/VH U-Net; ONNX export; georeferenced Pune inference; Sentinel-2 cross-check.
4. **Benchmark** — Canonical test F1 0.7556 and IoU 0.6073, compared with Otsu baseline F1 0.3736 and IoU 0.2297. Optional Bolivia result is separate.
5. **India subset** — Three north-east India canonical-test chips; pooled F1 0.8135 and IoU 0.6857; per-chip variability means it is not an overall test score.
6. **Pune transfer** — Six S1A dates (0.002–0.151 km² predicted area) and six S1D dates (0.913–2.901 km²). The spacecraft groups cover different seasons and are not a continuous trend.
7. **Domain sensitivity** — Baseline validation F1 0.7138, median alignment 0.6047, robust-range alignment 0.4620; retain original preprocessing.
8. **Optical cross-check** — 9 near-date matches (0–5 days), 1 extended 6-day match, 2 no-match; primary S1D F1 0.9804 on three scenes; S1A F1 0 due to just 24 reference water pixels. SCL is not field ground truth.
9. **Research judgement** — Freeze baseline; acquire dated local reference data; review disagreements; do not claim operational accuracy or proven platform cause.
10. **Reproducibility and next steps** — Dedicated repository branch and successful GitHub Actions workflows; propose independent Pune validation before any pilot.

**Key message:** a credible, reproducible research prototype with transparent limitations and a clear validation plan is stronger than an overstated flood-detection claim.

[Repository branch](https://github.com/Prakash-codeMaker/ISRO-Challenge/tree/starvision-water-intelligence)
