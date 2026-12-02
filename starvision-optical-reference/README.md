# STAR.VISION — Sentinel-2 optical reference cross-check

This workflow adds a time-matched optical cross-check for the existing Pune Sentinel-1 water-mask experiment. It uses public Microsoft Planetary Computer STAC data and the existing trained ONNX model.

## Acquisition strategy

- Recreates the 12 Sentinel-1 observations over a fixed 512 × 512 window centred at Pune (73.8567° E, 18.5204° N), descending relative orbit 136, with Sentinel-1A and Sentinel-1D selected separately.
- Searches the public sentinel-2-l2a collection for the nearest optical acquisition within ±5 days of each Sentinel-1 scene.
- If no usable primary match exists, tries an explicitly labelled fallback within ±10 days. Six-to-ten-day matches are reported separately from primary matches.
- Tie-breaks candidates by lower scene-level cloud cover, then records the actual time difference and the clear-pixel fraction over the local window.
- Reprojects Sentinel-2 assets onto the exact Sentinel-1 map grid. B03/B08 reflectance are bilinearly resampled; the categorical SCL layer is nearest-neighbour resampled.

## Optical reference definition

The primary comparison uses Sentinel-2 L2A Scene Classification Layer (SCL):
- Positive water: class 6.
- Negative land: classes 4 (vegetation) and 5 (not vegetated).
- Excluded: classes 0, 1, 2, 3, 7, 8, 9, 10 and 11, including no-data, dark terrain/shadow, cloud shadow, unclassified, clouds, cirrus and snow.

Only the clear SCL classes 4, 5 and 6 are scored. The SCL layer is natively 20 m; its nearest-neighbour projection onto a 10 m grid does not create 10 m reference detail.

B03 green and B08 near-infrared are used to calculate NDWI = (B03 - B08) / (B03 + B08). NDWI >= 0.2 is reported as a separate sensitivity comparison and is not merged into the primary SCL reference.

## Why this is an independent cross-check, not ground truth

Sentinel-2 is a different sensor modality from Sentinel-1 SAR, so the comparison provides an independent optical perspective. However, SCL is itself a satellite-derived scene-classification product, not field-verified local water truth. NDWI is calculated from the same Sentinel-2 image and is therefore a second diagnostic from the same sensor, not a second independent reference.

Primary matches are within five days; fallback matches may be six to ten days apart and are reported separately. In rapidly changing water conditions, real changes can occur between acquisitions. Cloud and shadow masking also removes some areas from evaluation. All scores must be described as agreement with time-matched Sentinel-2 optical reference classes, not absolute flood accuracy.

## Run

The GitHub Actions workflow downloads the previously validated ONNX artifact from run 46850470307, uses public STAC/COG assets and runs on CPU:

    python run_optical_crosscheck.py

No credentials, paid GPU or external storage account are required.

## Outputs

- results/OPTICAL_CROSSCHECK_REPORT.md
- results/optical_crosscheck_summary.json
- results/optical_crosscheck.csv
- results/s1_s2_water_fraction_comparison.png
- results/s1_s2_reference_agreement.png
- results/optical_reference_vs_sar_gallery.png
- results/optical_reference/*_scl_water_reference.tif
- results/optical_reference/*_ndwi.tif

## Sources

- Microsoft Planetary Computer Sentinel-2 L2A collection and STAC metadata: https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a
- Microsoft Planetary Computer Sentinel-2 collection reference example (B03, B08, SCL assets): https://github.com/stac-extensions/sentinel-2/blob/main/examples/item.json
- ESA Sentinel-2 Level-2A SCL class definitions: https://s2.pages.eopf.copernicus.eu/msi/s2msi/main/PDFS_ADFS/L2/PDFS_S2_MSI_L2.html
- Microsoft Planetary Computer data access guide: https://learn.microsoft.com/en-us/azure/planetary-computer/api-tutorial

Contains modified Copernicus Sentinel data, processed by Microsoft Planetary Computer (CC-BY-4.0).
