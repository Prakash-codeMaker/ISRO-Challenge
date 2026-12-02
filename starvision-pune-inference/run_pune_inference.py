from __future__ import annotations

import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import planetary_computer
import rasterio
import requests
from pyproj import Transformer
from pystac_client import Client
from rasterio.windows import Window, transform as window_transform

# Pune city-centre test window; deliberately a small, reproducible 5.12 km square.
PUNE_LON = 73.8567
PUNE_LAT = 18.5204
CHIP_SIZE = 512
TARGET_RESOLUTION_M = 10.0
BBOX = [73.70, 18.40, 74.00, 18.70]
DATE_RANGE = "2025-12-02/2026-12-02"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-1-rtc"
BUCKET = "sen1floods11"
SPLIT_OBJECT = "v1.1/splits/flood_handlabeled/flood_train_data.csv"
S1_PREFIX = "v1.1/data/flood_events/HandLabeled/S1Hand/"
OUT = Path("results")
DATA = Path("data")
MODEL = Path("models/model.onnx")


def fetch_public_object(object_name: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = (
        "https://storage.googleapis.com/download/storage/v1/b/"
        f"{BUCKET}/o/{quote(object_name, safe='')}?alt=media"
    )
    last_error = None
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                temporary = destination.with_suffix(destination.suffix + ".part")
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                if temporary.stat().st_size == 0:
                    raise RuntimeError(f"Empty public object: {object_name}")
                temporary.replace(destination)
                return
        except Exception as exc:
            last_error = exc
            time.sleep(min(2 ** attempt, 16))
    raise RuntimeError(f"Could not fetch public object {object_name}: {last_error}")


def search_pune_items():
    catalog = Client.open(STAC_URL)
    search = catalog.search(
        collections=[COLLECTION],
        bbox=BBOX,
        datetime=DATE_RANGE,
        max_items=200,
        method="GET",
    )
    items = list(search.items())
    eligible = []
    for item in items:
        asset_keys = {key.lower() for key in item.assets}
        if not {"vv", "vh"}.issubset(asset_keys):
            continue
        props = item.properties
        pols = [str(x).upper() for x in props.get("sar:polarizations", [])]
        if pols and not {"VV", "VH"}.issubset(set(pols)):
            continue
        if props.get("sar:instrument_mode") not in (None, "IW"):
            continue
        eligible.append(item)
    eligible.sort(
        key=lambda it: it.properties.get("datetime") or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    if not eligible:
        raise RuntimeError(
            "No dual-polarization Sentinel-1 RTC item intersected the Pune search box "
            f"for {DATE_RANGE}. Search returned {len(items)} raw items."
        )
    return eligible, len(items)


def item_summary(item) -> dict:
    p = item.properties
    return {
        "id": item.id,
        "datetime": p.get("datetime"),
        "platform": p.get("platform"),
        "instrument_mode": p.get("sar:instrument_mode"),
        "polarizations": p.get("sar:polarizations"),
        "orbit_state": p.get("sat:orbit_state"),
        "relative_orbit": p.get("sat:relative_orbit"),
        "product_type": p.get("sar:product_type"),
        "collection": item.collection_id,
        "assets": sorted(item.assets.keys()),
        "license": item.properties.get("license"),
    }


def read_asset_window(asset_href: str, longitude: float, latitude: float):
    with rasterio.Env(
        GDAL_HTTP_MAX_RETRY="5",
        GDAL_HTTP_RETRY_DELAY="2",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
    ):
        with rasterio.open(asset_href) as source:
            if source.crs is None:
                raise RuntimeError("RTC COG has no CRS.")
            resolution = tuple(abs(float(v)) for v in source.res)
            transformer = Transformer.from_crs("EPSG:4326", source.crs, always_xy=True)
            x, y = transformer.transform(longitude, latitude)
            centre_col, centre_row = source.index(x, y)
            window = Window(
                int(centre_col) - CHIP_SIZE // 2,
                int(centre_row) - CHIP_SIZE // 2,
                CHIP_SIZE,
                CHIP_SIZE,
            )
            raw = source.read(1, window=window, boundless=True, fill_value=source.nodata or 0)
            valid = source.read_masks(1, window=window, boundless=True) > 0
            scale = float(source.scales[0]) if source.scales else 1.0
            offset = float(source.offsets[0]) if source.offsets else 0.0
            nodata = source.nodata
            profile = source.profile.copy()
            out_transform = window_transform(window, source.transform)
            centre_inside = (
                source.bounds.left <= x <= source.bounds.right
                and source.bounds.bottom <= y <= source.bounds.top
            )
            details = {
                "crs": str(source.crs),
                "resolution": resolution,
                "nodata": nodata,
                "scale": scale,
                "offset": offset,
                "dtype": str(source.dtypes[0]),
                "asset_bounds": [float(v) for v in source.bounds],
                "centre_inside_asset": bool(centre_inside),
                "window": [int(window.col_off), int(window.row_off), CHIP_SIZE, CHIP_SIZE],
                "transform": [float(v) for v in out_transform[:6]],
            }
    if not details["centre_inside_asset"]:
        raise RuntimeError(
            "The selected RTC item intersects the broad Pune AOI but does not cover "
            "the Pune centre point; refusing to export a misleading clip."
        )
    if not 8.0 <= resolution[0] <= 12.0 or not 8.0 <= resolution[1] <= 12.0:
        raise RuntimeError(f"RTC pixel spacing is not approximately 10 m: {resolution}")
    values = raw.astype(np.float32) * scale + offset
    if nodata is not None:
        valid &= raw != nodata
    valid &= np.isfinite(values)
    # Planetary Computer Sentinel-1 RTC VV/VH assets represent gamma-nought in linear power.
    valid &= values > 0
    db = np.full(values.shape, np.nan, dtype=np.float32)
    db[valid] = 10.0 * np.log10(values[valid])
    return db, valid, profile, out_transform, details


def reference_training_statistics() -> dict:
    split_path = DATA / "flood_train_data.csv"
    fetch_public_object(SPLIT_OBJECT, split_path)
    names = []
    with split_path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if row and len(row) >= 2:
                name = Path(row[0].strip()).name
                if name.endswith("_S1Hand.tif"):
                    names.append(name)
            if len(names) >= 5:
                break
    if len(names) < 3:
        raise RuntimeError("Could not obtain at least three reference Sen1Floods11 training chips.")
    samples = [[], []]
    used = []
    for filename in names:
        path = DATA / filename
        fetch_public_object(S1_PREFIX + filename, path)
        with rasterio.open(path) as source:
            arr = source.read(out_dtype="float32")
        if arr.shape[0] != 2:
            raise RuntimeError(f"Unexpected training chip band count for {filename}")
        for band in (0, 1):
            good = arr[band][np.isfinite(arr[band])]
            if good.size:
                # Keep quantile calculations bounded while sampling all available chips.
                if good.size > 100000:
                    good = good[:: max(1, good.size // 100000)]
                samples[band].append(good)
        used.append(filename)
    result = {}
    for band, label in enumerate(("VV", "VH")):
        merged = np.concatenate(samples[band]).astype(np.float32)
        result[label] = {
            "p01_db": float(np.percentile(merged, 1)),
            "p05_db": float(np.percentile(merged, 5)),
            "p25_db": float(np.percentile(merged, 25)),
            "median_db": float(np.percentile(merged, 50)),
            "p75_db": float(np.percentile(merged, 75)),
            "p95_db": float(np.percentile(merged, 95)),
            "p99_db": float(np.percentile(merged, 99)),
            "sample_count": int(merged.size),
        }
    result["training_chips_sampled"] = used
    return result


def stats_for_scene(image: np.ndarray, valid: np.ndarray) -> dict:
    result = {}
    for band, label in enumerate(("VV", "VH")):
        arr = image[band][valid]
        if not arr.size:
            raise RuntimeError(f"No valid pixels in Pune {label} window.")
        result[label] = {
            "p01_db": float(np.percentile(arr, 1)),
            "p05_db": float(np.percentile(arr, 5)),
            "p25_db": float(np.percentile(arr, 25)),
            "median_db": float(np.percentile(arr, 50)),
            "p75_db": float(np.percentile(arr, 75)),
            "p95_db": float(np.percentile(arr, 95)),
            "p99_db": float(np.percentile(arr, 99)),
            "sample_count": int(arr.size),
        }
    return result


def compatibility_check(training: dict, scene: dict) -> dict:
    bands = {}
    warnings = []
    for band in ("VV", "VH"):
        train = training[band]
        local = scene[band]
        median_delta = local["median_db"] - train["median_db"]
        p05_delta = local["p05_db"] - train["p05_db"]
        p95_delta = local["p95_db"] - train["p95_db"]
        bands[band] = {
            "median_shift_db_vs_training_sample": median_delta,
            "p05_shift_db_vs_training_sample": p05_delta,
            "p95_shift_db_vs_training_sample": p95_delta,
        }
        if abs(median_delta) > 6:
            warnings.append(
                f"{band} median differs from sampled training chips by {median_delta:.1f} dB."
            )
    # RTC gamma0 is not numerically identical to the Sen1Floods11 GRD-derived dB inputs.
    warnings.append(
        "Source-domain caveat: Planetary Computer RTC is gamma-nought terrain-normalized "
        "backscatter converted to dB; Sen1Floods11 documents GRD backscatter in dB. "
        "They share units and polarization, but terrain/radiometric normalization may differ."
    )
    return {
        "bands": bands,
        "warnings": warnings,
        "inference_status": (
            "compatible_with_caveat" if all(
                abs(bands[b]["median_shift_db_vs_training_sample"]) <= 6 for b in ("VV", "VH")
            ) else "strong_distribution_shift"
        ),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not MODEL.exists() or MODEL.stat().st_size < 1000:
        raise FileNotFoundError(f"Trained ONNX model missing or too small: {MODEL}")

    candidates, raw_count = search_pune_items()
    selected = candidates[0]
    summary_scene = item_summary(selected)
    planetary_computer.sign_inplace(selected)

    assets = {key.lower(): value for key, value in selected.assets.items()}
    vv, vv_valid, vv_profile, out_transform, vv_details = read_asset_window(
        assets["vv"].href, PUNE_LON, PUNE_LAT
    )
    vh, vh_valid, _, vh_transform, vh_details = read_asset_window(
        assets["vh"].href, PUNE_LON, PUNE_LAT
    )
    if vv.shape != (CHIP_SIZE, CHIP_SIZE) or vh.shape != (CHIP_SIZE, CHIP_SIZE):
        raise RuntimeError("Pune RTC clip is not 512x512.")
    if out_transform != vh_transform:
        raise RuntimeError("VV and VH windows are not geospatially aligned.")
    valid = vv_valid & vh_valid & np.isfinite(vv) & np.isfinite(vh)
    if valid.mean() < 0.50:
        raise RuntimeError(f"Too few valid RTC pixels in the Pune window: {valid.mean():.1%}")
    image_db = np.stack([vv, vh], axis=0).astype(np.float32)
    training_stats = reference_training_statistics()
    scene_stats = stats_for_scene(image_db, valid)
    compat = compatibility_check(training_stats, scene_stats)

    # Same dB clipping and scaling transform as the completed Sen1Floods11 training pipeline.
    cleaned = np.nan_to_num(image_db, nan=-50.0, posinf=1.0, neginf=-50.0)
    model_input = (np.clip(cleaned, -50.0, 1.0) + 50.0) / 51.0
    model_input[:, ~valid] = 0.0
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    logits = session.run([output_name], {input_name: model_input[None].astype(np.float32)})[0]
    prediction = logits.argmax(axis=1)[0].astype(np.uint8)
    prediction[~valid] = 255

    out_profile = vv_profile.copy()
    out_profile.update(
        driver="GTiff",
        height=CHIP_SIZE,
        width=CHIP_SIZE,
        count=1,
        dtype="uint8",
        crs=rasterio.crs.CRS.from_user_input(vv_details["crs"]),
        transform=out_transform,
        nodata=255,
        compress="deflate",
        predictor=2,
    )
    mask_path = OUT / "pune_water_prediction.tif"
    with rasterio.open(mask_path, "w", **out_profile) as target:
        target.write(prediction, 1)
        target.set_band_description(1, "0=not water, 1=water, 255=no data")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    vv_good = image_db[0][valid]
    lo, hi = np.percentile(vv_good, [2, 98])
    axes[0].imshow(image_db[0], cmap="gray", vmin=lo, vmax=hi)
    axes[0].set_title("Pune Sentinel-1 RTC — VV (dB)")
    vh_good = image_db[1][valid]
    lo, hi = np.percentile(vh_good, [2, 98])
    axes[1].imshow(image_db[1], cmap="gray", vmin=lo, vmax=hi)
    axes[1].set_title("Pune Sentinel-1 RTC — VH (dB)")
    axes[2].imshow(image_db[0], cmap="gray", vmin=np.percentile(vv_good, 2), vmax=np.percentile(vv_good, 98))
    axes[2].imshow(np.ma.masked_where(~valid, prediction), cmap="Blues", vmin=0, vmax=1, alpha=0.65)
    axes[2].set_title("Model water mask overlay")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(
        f"{summary_scene['id']} | {summary_scene['datetime']} | "
        f"{summary_scene['orbit_state']} orbit {summary_scene['relative_orbit']}"
    )
    fig.tight_layout()
    fig.savefig(OUT / "pune_inference_gallery.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "status": "completed",
        "area": "Pune city-centre test window, Maharashtra, India",
        "centre_wgs84": [PUNE_LON, PUNE_LAT],
        "chip_size_pixels": CHIP_SIZE,
        "target_resolution_metres": TARGET_RESOLUTION_M,
        "ground_footprint_approx_km": CHIP_SIZE * TARGET_RESOLUTION_M / 1000,
        "catalog": STAC_URL,
        "collection": COLLECTION,
        "search_bbox_wgs84": BBOX,
        "search_datetime_utc": DATE_RANGE,
        "raw_items_returned": raw_count,
        "eligible_dual_pol_items": len(candidates),
        "selected_scene": summary_scene,
        "vv_asset": vv_details,
        "vh_asset": vh_details,
        "valid_pixel_fraction": float(valid.mean()),
        "training_reference_stats_sample": training_stats,
        "pune_scene_stats": scene_stats,
        "compatibility": compat,
        "prediction": {
            "mask_file": str(mask_path),
            "gallery_file": str(OUT / "pune_inference_gallery.png"),
            "predicted_water_fraction_of_valid_pixels": float(np.mean(prediction[valid] == 1)),
            "predicted_nonwater_fraction_of_valid_pixels": float(np.mean(prediction[valid] == 0)),
            "nodata_pixels": int(np.sum(~valid)),
        },
        "limitations": [
            "One 512x512 test window is a local demonstration, not a city-wide flood map.",
            "No Pune ground-truth water labels were available; no accuracy, precision, recall, F1 or IoU is claimed.",
            "RTC gamma-nought dB differs from Sen1Floods11 GRD-derived dB; distribution comparison is diagnostic, not proof of domain equivalence.",
            "Water-like dark radar returns can include smooth non-water surfaces and radar shadow; the mask requires human interpretation.",
            "The scene date may be older than the present date if the public RTC archive has a processing/update gap.",
        ],
        "attribution": "Contains modified Copernicus Sentinel data, processed by Microsoft Planetary Computer (CC-BY-4.0).",
    }
    (OUT / "pune_inference_summary.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
