# STAR.VISION — Satellite Water Intelligence

A reproducible Sentinel-1 water/flood segmentation research prototype for the STAR.VISION 2027 Winter Internship application.

## Execution

This branch contains a GitHub Actions workflow that runs on a standard GitHub-hosted Ubuntu runner. The repository is public; GitHub documents standard runner use on public repositories as free and unlimited. No paid Hugging Face job, cloud billing project, or user-supplied cloud credential is used.

Open the repository's **Actions** tab and select **STAR.VISION satellite water-intelligence experiment** to inspect its run. On a push to this branch, the workflow:

1. Installs CPU-only PyTorch and the geospatial dependencies.
2. Downloads the 446 hand-labelled Sentinel-1 chips and paired labels from the public Sen1Floods11 v1.1 bucket, plus the official split CSVs.
3. Audits raster dimensions, bands, CRS, affine alignment, label values, invalid pixels and class proportions.
4. Runs a VH/Otsu baseline on the canonical official test set.
5. Trains a compact U-Net for five epochs on the official train/validation splits.
6. Evaluates the canonical test split and, only if the separate CSV exists, the additional Bolivia holdout.
7. Exports ONNX and checks PyTorch/ONNX parity plus CPU latency on a seeded synthetic model-domain input.
8. Uploads a compact results ZIP. Raw satellite imagery is never committed or included in the artifact.

## Dataset and research integrity

Sen1Floods11 contains 446 hand-labelled 512 × 512 Sentinel-1 chips, paired with hand-labelled water/no-water/no-data masks. The canonical split files are read from the source bucket, rather than reconstructed or randomly re-sampled. Label values are interpreted as -1 = no-data, 0 = not water, 1 = water.

Dataset source: https://github.com/cloudtostreet/Sen1Floods11  
Dataset paper: Bonafilia et al. (2020), *Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1*, CVPR Workshops.

The separate 15-chip Bolivia split is optional and is only evaluated if the CSV is present in the bucket snapshot. It is not merged into train, validation or canonical test.

## Outputs

The GitHub Actions artifact contains:
- `summary.json`, `chip_audit.csv`, `event_audit.csv`, `preview.png`
- `otsu_baseline.json`
- `unet_metrics.json`, `training_history.csv`, `best_model.pt`
- `model.onnx`, `onnx_validation.json`
- `download_manifest.json` and the chip manifest

The ONNX runtime check uses synthetic normalized input solely for framework parity/latency. It is not a measure of satellite accuracy or STAR.VISION hardware performance.

## Limitations

This is a short CPU training run intended to establish a reproducible baseline, not a fully tuned model. The dataset's canonical splits may contain spatially correlated chips from the same flood events. A separate geographic holdout, if available, is small. Pune-area inference is not part of this run and no local ground-truth accuracy is claimed.

No results should be quoted until the GitHub Actions job completes and its artifact has been inspected.
