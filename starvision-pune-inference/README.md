# STAR.VISION — Pune Sentinel-1 water-mask inference

This is a local-area inference demonstration over a 512 × 512 pixel window centred on Pune, Maharashtra, India. It searches the Microsoft Planetary Computer `sentinel-1-rtc` STAC collection, downloads only the VV/VH COG windows required for the test, and runs the already-trained ONNX model.

## Reproducibility
- No sign-in, personal credentials, paid GPU, or external cloud billing project is configured.
- Uses public Planetary Computer STAC metadata and public SAS-signed RTC assets.
- Selects the newest available item intersecting the Pune search box in the date range in the script.
- Produces a one-band GeoTIFF mask retaining the source RTC window's CRS and affine transform.

## Preprocessing compatibility
Sen1Floods11 stores Sentinel-1 VV/VH inputs in dB. The Planetary Computer RTC VV/VH assets contain gamma-nought linear power; this workflow converts them to dB using `10*log10(gamma0)` and applies the same clipping/scaling transformation used by the completed model pipeline. It also samples several original Sen1Floods11 training chips and compares per-band distributions.

The RTC product is terrain-normalized gamma-nought while Sen1Floods11 uses GRD-derived backscatter in dB. The units and polarizations match after conversion, but their radiometric normalization is not guaranteed identical. The output report surfaces this caveat and any measured distribution shift. It is not a calibrated performance evaluation.

## Outputs
- `results/pune_inference_gallery.png`
- `results/pune_water_prediction.tif`
- `results/pune_inference_summary.json`

The TIFF stores `0 = non-water, 1 = water, 255 = no-data`. No Pune ground-truth labels are used, so no accuracy metrics are claimed.

Attribution: Contains modified Copernicus Sentinel data, processed by Microsoft Planetary Computer (CC-BY-4.0).
