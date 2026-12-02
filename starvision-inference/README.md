# STAR.VISION — held-out India-chip inference demo

This companion workflow runs the already-trained model on up to three India-event chips from the official Sen1Floods11 canonical test split.

It does not train or tune the model and does not touch the original benchmark workflow. It downloads only the selected VV/VH chips and their hand labels from the public Sen1Floods11 bucket, applies the same dB normalization used by the training pipeline, and runs CPU ONNX inference.

## Outputs

- india_inference_gallery.png — VH backscatter, hand-labelled reference, and U-Net prediction overlays.
- india_chip_metrics.csv and india_inference_summary.json — per-chip and aggregate pixel metrics plus scene bounds and affine transforms.
- georeferenced_masks/*.tif — one-band GeoTIFF water masks preserving each source chip's CRS, affine transform, and nodata footprint (0 non-water, 1 water, 255 no-data).

## Provenance and limitations

- Model artifact: successful run 46850470307 of the original STAR.VISION benchmark workflow.
- Input split: the official canonical test CSV; only keys prefixed India_ are selected.
- No test chip is used for training or model selection.
- This is an India-event benchmark subset, not a Pune-area acquisition. The Sen1Floods11 chips are useful for checking end-to-end inference and geospatial export, but they do not establish performance around Pune.
- The sample is deliberately small (up to three chips). Use the full benchmark results for headline test metrics.
- The source labels are reference annotations; they are not a complete ground survey.

## Reproduce

Push this folder and .github/workflows/starvision-india-inference.yml to branch starvision-water-intelligence. The workflow downloads the saved model artifact from run 46850470307, executes this script on a standard GitHub-hosted CPU runner, and uploads a result artifact. No paid GPU or user cloud credentials are configured.
