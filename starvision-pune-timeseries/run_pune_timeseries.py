from __future__ import annotations

import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import planetary_computer
import rasterio
import requests
from pyproj import Transformer
from pystac_client import Client
from rasterio.windows import Window, transform as window_transform

PUNE_LON, PUNE_LAT = 73.8567, 18.5204
CHIP_SIZE = 512
PIXEL_AREA_KM2 = 0.0001  # 10 m x 10 m
BBOX = [73.70, 18.40, 74.00, 18.70]
DATE_RANGE = "2025-12-02/2026-12-02"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-1-rtc"
BUCKET = "sen1floods11"
TRAIN_SPLIT = "v1.1/splits/flood_handlabeled/flood_train_data.csv"
S1_PREFIX = "v1.1/data/flood_events/HandLabeled/S1Hand/"
TARGET_ORBIT_STATE = "descending"
TARGET_RELATIVE_ORBIT = 136
MAX_SCENES = 6
MAX_WORKERS = 3
OUT, DATA, MODEL = Path("results"), Path("data"), Path("models/model.onnx")


def download_public_object(object_name: str, destination: Path) -> None:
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
    raise RuntimeError(f"Could not fetch {object_name}: {last_error}")


def search_same_orbit_scenes():
    catalog = Client.open(STAC_URL)
    search = catalog.search(
        collections=[COLLECTION],
        bbox=BBOX,
        datetime=DATE_RANGE,
        max_items=300,
        method="GET",
    )
    raw_items = list(search.items())
    eligible = []
    for item in raw_items:
        asset_keys = {key.lower() for key in item.assets}
        props = item.properties
        pols = {str(value).upper() for value in props.get("sar:polarizations", [])}
        orbit_state = str(props.get("sat:orbit_state", "")).lower()
        orbit_number = props.get("sat:relative_orbit")
        if (
            {"vv", "vh"}.issubset(asset_keys)
            and (not pols or {"VV", "VH"}.issubset(pols))
            and props.get("sar:instrument_mode") in (None, "IW")
            and orbit_state == TARGET_ORBIT_STATE
            and int(orbit_number or -1) == TARGET_RELATIVE_ORBIT
        ):
            eligible.append(item)
    eligible.sort(
        key=lambda item: item.properties.get("datetime")
        or datetime.min.replace(tzinfo=timezone.utc)
    )
    if len(eligible) < 3:
        counts = {}
        for item in raw_items:
            p = item.properties
            key = (str(p.get("sat:orbit_state")), p.get("sat:relative_orbit"))
            counts[str(key)] = counts.get(str(key), 0) + 1
        raise RuntimeError(
            f"Only {len(eligible)} scenes for {TARGET_ORBIT_STATE} orbit "
            f"{TARGET_RELATIVE_ORBIT}; need at least 3 for a defensible time series. "
            f"Available orbit counts: {counts}"
        )
    # Pick evenly spaced dates across the available year, preserving the same orbit.
    indices = np.linspace(0, len(eligible) - 1, num=min(MAX_SCENES, len(eligible)))
    chosen_indices = sorted(set(int(round(value)) for value in indices))
    selected = [eligible[index] for index in chosen_indices]
    return raw_items, eligible, selected


def describe_item(item) -> dict:
    p = item.properties
    return {
        "id": item.id,
        "datetime": p.get("datetime"),
        "platform": p.get("platform"),
        "orbit_state": p.get("sat:orbit_state"),
        "relative_orbit": p.get("sat:relative_orbit"),
        "instrument_mode": p.get("sar:instrument_mode"),
        "polarizations": p.get("sar:polarizations"),
        "collection": item.collection_id,
    }


def read_rtc_window(asset_href: str):
    with rasterio.Env(
        GDAL_HTTP_MAX_RETRY="5",
        GDAL_HTTP_RETRY_DELAY="2",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
    ):
        with rasterio.open(asset_href) as source:
            if source.crs is None:
                raise RuntimeError("RTC asset has no CRS.")
            resolution = tuple(abs(float(value)) for value in source.res)
            transformer = Transformer.from_crs("EPSG:4326", source.crs, always_xy=True)
            x, y = transformer.transform(PUNE_LON, PUNE_LAT)
            centre_col, centre_row = source.index(x, y)
            window = Window(
                int(centre_col) - CHIP_SIZE // 2,
                int(centre_row) - CHIP_SIZE // 2,
                CHIP_SIZE,
                CHIP_SIZE,
            )
            raw = source.read(
                1,
                window=window,
                boundless=True,
                fill_value=source.nodata if source.nodata is not None else 0,
            )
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
                "resolution_m": [float(value) for value in resolution],
                "nodata": nodata,
                "scale": scale,
                "offset": offset,
                "centre_inside_asset": bool(centre_inside),
                "transform": [float(value) for value in out_transform[:6]],
                "window_pixels": CHIP_SIZE,
            }
    if not details["centre_inside_asset"]:
        raise RuntimeError("Selected RTC item does not cover the Pune centre point.")
    if not (8 <= resolution[0] <= 12 and 8 <= resolution[1] <= 12):
        raise RuntimeError(f"Expected ~10 m pixels, got {resolution}")
    values = raw.astype(np.float32) * scale + offset
    if nodata is not None:
        valid &= raw != nodata
    valid &= np.isfinite(values) & (values > 0)
    db = np.full(values.shape, np.nan, dtype=np.float32)
    db[valid] = 10.0 * np.log10(values[valid])
    return db, valid, profile, out_transform, details


def download_training_reference_stats():
    split_path = DATA / "flood_train_data.csv"
    download_public_object(TRAIN_SPLIT, split_path)
    names = []
    with split_path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if row and len(row) >= 2:
                filename = Path(row[0].strip()).name
                if filename.endswith("_S1Hand.tif"):
                    names.append(filename)
            if len(names) == 5:
                break
    if len(names) < 3:
        raise RuntimeError("Could not sample at least three training chips.")
    samples = [[], []]
    for filename in names:
        path = DATA / filename
        download_public_object(S1_PREFIX + filename, path)
        with rasterio.open(path) as source:
            image = source.read(out_dtype="float32")
        for band in (0, 1):
            values = image[band][np.isfinite(image[band])]
            if values.size > 100000:
                values = values[:: max(1, values.size // 100000)]
            samples[band].append(values)
    result = {}
    for band, name in enumerate(("VV", "VH")):
        merged = np.concatenate(samples[band])
        result[name] = {
            "p05_db": float(np.percentile(merged, 5)),
            "median_db": float(np.percentile(merged, 50)),
            "p95_db": float(np.percentile(merged, 95)),
            "sample_count": int(merged.size),
        }
    result["sampled_training_chips"] = names
    return result


def robust_band_stats(image: np.ndarray, valid: np.ndarray) -> dict:
    result = {}
    for band, name in enumerate(("VV", "VH")):
        values = image[band][valid]
        result[name] = {
            "p05_db": float(np.percentile(values, 5)),
            "median_db": float(np.percentile(values, 50)),
            "p95_db": float(np.percentile(values, 95)),
        }
    return result


def infer_one(item, session, input_name, output_name) -> dict:
    planetary_computer.sign_inplace(item)
    assets = {key.lower(): value for key, value in item.assets.items()}
    vv, vv_valid, vv_profile, vv_transform, vv_meta = read_rtc_window(assets["vv"].href)
    vh, vh_valid, _, vh_transform, vh_meta = read_rtc_window(assets["vh"].href)
    if vv_transform != vh_transform or vv.shape != vh.shape:
        raise RuntimeError(f"VV/VH misalignment for {item.id}")
    valid = vv_valid & vh_valid & np.isfinite(vv) & np.isfinite(vh)
    if valid.mean() < 0.98:
        raise RuntimeError(f"Only {valid.mean():.1%} valid pixels for {item.id}")
    image_db = np.stack([vv, vh], axis=0).astype(np.float32)
    clean = np.nan_to_num(image_db, nan=-50.0, posinf=1.0, neginf=-50.0)
    model_input = (np.clip(clean, -50.0, 1.0) + 50.0) / 51.0
    model_input[:, ~valid] = 0.0
    logits = session.run(
        [output_name],
        {input_name: model_input[None].astype(np.float32)},
    )[0]
    prediction = logits.argmax(axis=1)[0].astype(np.uint8)
    prediction[~valid] = 255
    water_pixels = int(np.sum((prediction == 1) & valid))
    valid_pixels = int(valid.sum())
    water_fraction = water_pixels / valid_pixels
    area_km2 = water_pixels * PIXEL_AREA_KM2
    scene = describe_item(item)
    date_label = scene["datetime"][:10]
    geotiff = OUT / "masks" / f"{date_label}_orbit{TARGET_RELATIVE_ORBIT}_water.tif"
    geotiff.parent.mkdir(parents=True, exist_ok=True)
    profile = vv_profile.copy()
    profile.update(
        driver="GTiff",
        height=CHIP_SIZE,
        width=CHIP_SIZE,
        count=1,
        dtype="uint8",
        crs=rasterio.crs.CRS.from_user_input(vv_meta["crs"]),
        transform=vv_transform,
        nodata=255,
        compress="deflate",
        predictor=2,
    )
    with rasterio.open(geotiff, "w", **profile) as destination:
        destination.write(prediction, 1)
        destination.set_band_description(1, "0=non-water, 1=water, 255=no-data")
    return {
        "scene": scene,
        "date": date_label,
        "water_pixels": water_pixels,
        "valid_pixels": valid_pixels,
        "predicted_water_fraction": water_fraction,
        "predicted_water_percent": water_fraction * 100,
        "predicted_water_area_km2": area_km2,
        "valid_fraction": float(valid.mean()),
        "band_stats": robust_band_stats(image_db, valid),
        "vv_metadata": vv_meta,
        "vh_metadata": vh_meta,
        "transform": [float(value) for value in vv_transform[:6]],
        "crs": vv_meta["crs"],
        "mask_path": str(geotiff),
        "_mask": prediction,
    }


def run_parallel_inference(items):
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    input_name, output_name = session.get_inputs()[0].name, session.get_outputs()[0].name
    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {
            executor.submit(infer_one, item, session, input_name, output_name): item
            for item in items
        }
        for future in as_completed(future_map):
            results.append(future.result())
            print(
                f"Finished {results[-1]['date']} | water={results[-1]['predicted_water_percent']:.2f}% "
                f"| {results[-1]['scene']['id']}",
                flush=True,
            )
    results.sort(key=lambda value: value["date"])
    return results


def add_temporal_comparisons(results):
    baseline = results[0]
    base_mask = baseline["_mask"]
    base_valid = base_mask != 255
    base_water = base_mask == 1
    for result in results:
        mask = result["_mask"]
        valid = (mask != 255) & base_valid
        water = mask == 1
        count = int(valid.sum())
        base_count = int(np.sum(base_water & valid))
        current_count = int(np.sum(water & valid))
        gain = int(np.sum(water & ~base_water & valid))
        loss = int(np.sum(base_water & ~water & valid))
        union = int(np.sum((water | base_water) & valid))
        intersection = int(np.sum(water & base_water & valid))
        result["change_vs_first_date"] = {
            "reference_date": baseline["date"],
            "water_area_delta_km2": (current_count - base_count) * PIXEL_AREA_KM2,
            "water_area_percent_change": (
                (current_count - base_count) / base_count * 100 if base_count else None
            ),
            "newly_predicted_water_pixels": gain,
            "no_longer_predicted_water_pixels": loss,
            "mask_intersection_over_union_vs_first_date": intersection / union if union else 1.0,
            "common_valid_pixels": count,
        }
    return results


def make_outputs(results, training_stats, raw_count, orbit_count):
    dates = [datetime.fromisoformat(result["date"]) for result in results]
    areas = [result["predicted_water_area_km2"] for result in results]
    percents = [result["predicted_water_percent"] for result in results]

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(dates, areas, marker="o", linewidth=2)
    axes[0].set_ylabel("Predicted water area (km²)")
    axes[0].set_title("Pune — same-orbit Sentinel-1 water prediction time series")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(dates, percents, marker="o", linewidth=2)
    axes[1].set_ylabel("Predicted water (%)")
    axes[1].set_xlabel("Acquisition date (UTC)")
    axes[1].grid(True, alpha=0.3)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "pune_water_timeseries.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(4.1 * n, 8), squeeze=False)
    for index, result in enumerate(results):
        with rasterio.open(result["mask_path"]) as source:
            mask = source.read(1)
        axes[0, index].imshow(mask, cmap="Blues", vmin=0, vmax=1)
        axes[0, index].set_title(f"{result['date']}\n{result['predicted_water_percent']:.1f}% water")
        axes[1, index].bar(
            ["Water", "Non-water"],
            [result["predicted_water_area_km2"],
             (512 * 512 * PIXEL_AREA_KM2) - result["predicted_water_area_km2"]],
        )
        axes[1, index].set_title(f"{result['predicted_water_area_km2']:.3f} km²")
        axes[1, index].set_ylabel("Area (km²)")
        axes[1, index].tick_params(axis="x", labelrotation=30)
        for axis in axes[:, index]:
            axis.grid(False)
    fig.suptitle(
        f"Pune 5.12 km window | descending relative orbit {TARGET_RELATIVE_ORBIT}"
    )
    fig.tight_layout()
    fig.savefig(OUT / "pune_mask_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    serializable = []
    for result in results:
        clean = {key: value for key, value in result.items() if key != "_mask"}
        serializable.append(clean)

    first_area = areas[0]
    last_area = areas[-1]
    slope = (
        float(np.polyfit(np.arange(len(areas)), areas, 1)[0])
        if len(areas) >= 2 else 0.0
    )
    summary = {
        "status": "completed",
        "area": "Pune city-centre fixed 512 x 512 window",
        "centre_wgs84": [PUNE_LON, PUNE_LAT],
        "approximate_ground_footprint_km": [5.12, 5.12],
        "resolution_m": 10,
        "date_range_utc": DATE_RANGE,
        "stac_collection": COLLECTION,
        "raw_catalog_items": raw_count,
        "eligible_same_orbit_items": orbit_count,
        "selected_scene_count": len(results),
        "orbit_state": TARGET_ORBIT_STATE,
        "relative_orbit": TARGET_RELATIVE_ORBIT,
        "selection_method": "Evenly spaced scene dates across the available interval, one orbit only",
        "training_reference_stats_sample": training_stats,
        "time_series": serializable,
        "temporal_summary": {
            "first_date": results[0]["date"],
            "last_date": results[-1]["date"],
            "first_predicted_water_area_km2": first_area,
            "last_predicted_water_area_km2": last_area,
            "absolute_change_km2": last_area - first_area,
            "relative_change_percent": (last_area - first_area) / first_area * 100 if first_area else None,
            "linear_area_slope_km2_per_selected_acquisition": slope,
        },
        "limitations": [
            "Predicted water extent is not ground-truth water extent; no Pune reference labels were available.",
            "RTC gamma-nought and Sen1Floods11 GRD-derived dB share units after conversion but do not have guaranteed identical radiometric normalization.",
            "A fixed 5.12 km window is a local demonstration, not a city-wide map.",
            "Smooth non-water surfaces, radar shadow and seasonal surface changes can affect predictions.",
            "Predicted area changes should be interpreted as model-derived temporal signals, not confirmed flooding.",
        ],
        "attribution": "Contains modified Copernicus Sentinel data, processed by Microsoft Planetary Computer (CC-BY-4.0).",
    }
    (OUT / "pune_timeseries_summary.json").write_text(json.dumps(summary, indent=2))
    with (OUT / "pune_timeseries.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = [
            "date", "scene_id", "water_pixels", "valid_pixels",
            "predicted_water_percent", "predicted_water_area_km2",
            "water_area_delta_km2_vs_first", "water_area_percent_change_vs_first",
            "mask_iou_vs_first", "new_water_pixels", "lost_water_pixels",
        ]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for result in results:
            delta = result["change_vs_first_date"]
            writer.writerow({
                "date": result["date"],
                "scene_id": result["scene"]["id"],
                "water_pixels": result["water_pixels"],
                "valid_pixels": result["valid_pixels"],
                "predicted_water_percent": result["predicted_water_percent"],
                "predicted_water_area_km2": result["predicted_water_area_km2"],
                "water_area_delta_km2_vs_first": delta["water_area_delta_km2"],
                "water_area_percent_change_vs_first": delta["water_area_percent_change"],
                "mask_iou_vs_first": delta["mask_intersection_over_union_vs_first_date"],
                "new_water_pixels": delta["newly_predicted_water_pixels"],
                "lost_water_pixels": delta["no_longer_predicted_water_pixels"],
            })
    print(json.dumps({
        "status": "completed",
        "selected_dates": [result["date"] for result in results],
        "water_area_km2": [round(value, 4) for value in areas],
        "water_percent": [round(value, 3) for value in percents],
        "temporal_summary": summary["temporal_summary"],
    }, indent=2), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if not MODEL.exists() or MODEL.stat().st_size < 1000:
        raise FileNotFoundError(f"Trained ONNX model missing: {MODEL}")
    raw_items, eligible, selected = search_same_orbit_scenes()
    print(
        f"STAC returned {len(raw_items)} items; {len(eligible)} matched "
        f"{TARGET_ORBIT_STATE} orbit {TARGET_RELATIVE_ORBIT}; "
        f"selected {[item.properties.get('datetime') for item in selected]}",
        flush=True,
    )
    training_stats = download_training_reference_stats()
    results = run_parallel_inference(selected)
    results = add_temporal_comparisons(results)
    make_outputs(results, training_stats, len(raw_items), len(eligible))
    (OUT / "RUN_COMPLETE.txt").write_text(
        "Same-orbit Pune Sentinel-1 RTC time-series inference completed. "
        "See CSV/JSON, charts and georeferenced per-date masks.\n"
    )


if __name__ == "__main__":
    main()
