from __future__ import annotations

import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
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
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, transform as window_transform

PUNE_LON, PUNE_LAT = 73.8567, 18.5204
CHIP_SIZE = 512
PIXEL_AREA_KM2 = 0.0001
BBOX = [73.70, 18.40, 74.00, 18.70]
START_DATE, END_DATE = "2025-12-02", "2026-12-02"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
S1_COLLECTION, S2_COLLECTION = "sentinel-1-rtc", "sentinel-2-l2a"
TARGET_ORBIT_STATE, TARGET_RELATIVE_ORBIT = "descending", 136
MAX_SCENES_PER_PLATFORM = 6
MAX_WORKERS = 4
BUCKET = "sen1floods11"
MODEL_RUN_ID = 46850470307
ROOT = Path(__file__).resolve().parent
OUT, DATA = ROOT / "results", ROOT / "data"
MODEL = ROOT / "models" / "model.onnx"
SCL_CLEAR_LAND_CLASSES = (4, 5)
SCL_WATER_CLASS = 6
SCL_INVALID_CLASSES = (0, 1, 2, 3, 7, 8, 9, 10, 11)
PRIMARY_DATE_OFFSET_DAYS = 5
MAX_DATE_OFFSET_DAYS = 10


def safe_float(value, fallback=999.0) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else fallback
    except (TypeError, ValueError):
        return fallback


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


def read_s1_window(href: str, target_crs=None):
    with rasterio.Env(
        GDAL_HTTP_MAX_RETRY="5",
        GDAL_HTTP_RETRY_DELAY="2",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
    ):
        with rasterio.open(href) as src:
            if src.crs is None:
                raise RuntimeError("Sentinel-1 RTC asset has no CRS")
            resolution = tuple(abs(float(v)) for v in src.res)
            transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            x, y = transformer.transform(PUNE_LON, PUNE_LAT)
            col, row = src.index(x, y)
            window = Window(col - CHIP_SIZE // 2, row - CHIP_SIZE // 2, CHIP_SIZE, CHIP_SIZE)
            raw = src.read(1, window=window, boundless=True, fill_value=src.nodata or 0)
            valid = src.read_masks(1, window=window, boundless=True) > 0
            scale = float(src.scales[0]) if src.scales else 1.0
            offset = float(src.offsets[0]) if src.offsets else 0.0
            nodata = src.nodata
            profile = src.profile.copy()
            transform = window_transform(window, src.transform)
            inside = src.bounds.left <= x <= src.bounds.right and src.bounds.bottom <= y <= src.bounds.top
            meta = {
                "crs": str(src.crs),
                "resolution_m": [float(v) for v in resolution],
                "nodata": nodata,
                "scale": scale,
                "offset": offset,
                "centre_inside_asset": bool(inside),
                "transform": [float(v) for v in transform[:6]],
            }
    if not meta["centre_inside_asset"]:
        raise RuntimeError("Selected Sentinel-1 RTC scene does not cover the Pune centre")
    if not (8 <= resolution[0] <= 12 and 8 <= resolution[1] <= 12):
        raise RuntimeError(f"Unexpected Sentinel-1 pixel spacing: {resolution}")
    values = raw.astype(np.float32) * scale + offset
    if nodata is not None:
        valid &= raw != nodata
    valid &= np.isfinite(values) & (values > 0)
    db = np.full(values.shape, np.nan, dtype=np.float32)
    db[valid] = 10.0 * np.log10(values[valid])
    return db, valid, profile, transform, meta


def read_s2_on_s1_grid(href: str, target_crs, target_transform, width: int, height: int, method):
    with rasterio.Env(
        GDAL_HTTP_MAX_RETRY="5",
        GDAL_HTTP_RETRY_DELAY="2",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff,.jp2",
    ):
        with rasterio.open(href) as src:
            if src.crs is None:
                raise RuntimeError("Sentinel-2 asset has no CRS")
            vrt_options = {
                "crs": target_crs,
                "transform": target_transform,
                "width": width,
                "height": height,
                "resampling": method,
                "nodata": src.nodata,
            }
            with WarpedVRT(src, **vrt_options) as vrt:
                arr = vrt.read(1, out_dtype="float32")
                valid = vrt.dataset_mask() > 0
                scale = float(src.scales[0]) if src.scales else 1.0
                offset = float(src.offsets[0]) if src.offsets else 0.0
                meta = {
                    "source_crs": str(src.crs),
                    "source_resolution": [float(v) for v in src.res],
                    "source_nodata": src.nodata,
                    "scale": scale,
                    "offset": offset,
                    "resampling": method.name,
                }
    if np.issubdtype(arr.dtype, np.floating):
        valid &= np.isfinite(arr)
    arr = arr * scale + offset
    return arr, valid, meta


def stac_items():
    catalog = Client.open(STAC_URL)
    s1_search = catalog.search(
        collections=[S1_COLLECTION],
        bbox=BBOX,
        datetime=f"{START_DATE}/{END_DATE}",
        max_items=500,
        method="GET",
    )
    raw_s1 = list(s1_search.items())
    eligible_s1 = []
    for item in raw_s1:
        props = item.properties
        keys = {k.lower() for k in item.assets}
        pols = {str(v).upper() for v in props.get("sar:polarizations", [])}
        if not {"vv", "vh"}.issubset(keys):
            continue
        if pols and not {"VV", "VH"}.issubset(pols):
            continue
        if props.get("sar:instrument_mode") not in (None, "IW"):
            continue
        if str(props.get("sat:orbit_state", "")).lower() != TARGET_ORBIT_STATE:
            continue
        if int(props.get("sat:relative_orbit", -1) or -1) != TARGET_RELATIVE_ORBIT:
            continue
        eligible_s1.append(item)
    eligible_s1.sort(key=lambda x: x.properties.get("datetime") or datetime.min.replace(tzinfo=timezone.utc))
    grouped = {}
    for item in eligible_s1:
        grouped.setdefault(str(item.properties.get("platform", "unknown")), []).append(item)
    selected_s1 = []
    s1_counts = {k: len(v) for k, v in grouped.items()}
    for platform, items in sorted(grouped.items()):
        if len(items) < 2:
            continue
        indices = np.linspace(0, len(items) - 1, min(MAX_SCENES_PER_PLATFORM, len(items)))
        selected_s1.extend(items[int(round(i))] for i in sorted(set(indices)))
    if not selected_s1:
        raise RuntimeError("No suitable Sentinel-1 scenes found for Pune/orbit 136")

    s2_search = catalog.search(
        collections=[S2_COLLECTION],
        bbox=BBOX,
        datetime=f"{START_DATE}/{END_DATE}",
        max_items=1000,
        method="GET",
    )
    raw_s2 = list(s2_search.items())
    eligible_s2 = []
    for item in raw_s2:
        keys = {k.upper() for k in item.assets}
        if not {"B03", "B08", "SCL"}.issubset(keys):
            continue
        cloud = safe_float(item.properties.get("eo:cloud_cover"))
        if cloud > 85:
            continue
        eligible_s2.append(item)
    return raw_s1, eligible_s1, selected_s1, s1_counts, raw_s2, eligible_s2


def choose_s2_for_date(items, target_date: str):
    target = date.fromisoformat(target_date)
    candidates = []
    for item in items:
        stamp = item.properties.get("datetime")
        if not stamp:
            continue
        item_date = datetime.fromisoformat(stamp.replace("Z", "+00:00")).date()
        delta = abs((item_date - target).days)
        if delta > MAX_DATE_OFFSET_DAYS:
            continue
        cloud = safe_float(item.properties.get("eo:cloud_cover"))
        candidates.append((delta, cloud, item_date, item))
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    return candidates


def confusion_metrics(reference: np.ndarray, predicted: np.ndarray, valid: np.ndarray) -> dict:
    ref = reference[valid] == 1
    pred = predicted[valid] == 1
    tp = int(np.sum(ref & pred))
    fp = int(np.sum(~ref & pred))
    fn = int(np.sum(ref & ~pred))
    tn = int(np.sum(~ref & ~pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    total = tp + fp + fn + tn
    return {
        "pixel_accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "compared_pixels": total,
    }


def run_s1_inference(item, session, input_name, output_name):
    planetary_computer.sign_inplace(item)
    assets = {k.lower(): v for k, v in item.assets.items()}
    vv, vv_valid, profile, transform, vv_meta = read_s1_window(assets["vv"].href)
    vh, vh_valid, _, vh_transform, vh_meta = read_s1_window(assets["vh"].href)
    if vv.shape != vh.shape or transform != vh_transform:
        raise RuntimeError(f"Sentinel-1 VV/VH are misaligned: {item.id}")
    valid = vv_valid & vh_valid & np.isfinite(vv) & np.isfinite(vh)
    if valid.mean() < 0.98:
        raise RuntimeError(f"Too few valid Sentinel-1 pixels: {valid.mean():.1%}")
    image = np.stack([vv, vh]).astype(np.float32)
    clean = np.nan_to_num(image, nan=-50.0, posinf=1.0, neginf=-50.0)
    model_input = (np.clip(clean, -50.0, 1.0) + 50.0) / 51.0
    model_input[:, ~valid] = 0.0
    logits = session.run(
        [output_name],
        {input_name: model_input[None].astype(np.float32)},
    )[0]
    prediction = logits.argmax(axis=1)[0].astype(np.uint8)
    prediction[~valid] = 255
    return prediction, valid, profile, transform, vv_meta, vh_meta


def evaluate_one_optical_candidate(item, target, s1_prediction, s1_valid, s1_profile, s1_transform, s1_meta):
    planetary_computer.sign_inplace(item)
    assets = {k.upper(): v for k, v in item.assets.items()}
    target_crs = rasterio.crs.CRS.from_user_input(s1_meta["crs"])
    width = height = CHIP_SIZE
    green, green_valid, green_meta = read_s2_on_s1_grid(
        assets["B03"].href, target_crs, s1_transform, width, height, Resampling.bilinear
    )
    nir, nir_valid, nir_meta = read_s2_on_s1_grid(
        assets["B08"].href, target_crs, s1_transform, width, height, Resampling.bilinear
    )
    scl, scl_valid, scl_meta = read_s2_on_s1_grid(
        assets["SCL"].href, target_crs, s1_transform, width, height, Resampling.nearest
    )
    # L2A surface-reflectance values are normally stored as scaled integers.
    # NDWI is invariant to the common multiplicative scale, so raw scaled values are safe here.
    clear_classes = np.isin(scl.astype(np.int16), [*SCL_CLEAR_LAND_CLASSES, SCL_WATER_CLASS])
    optical_valid = green_valid & nir_valid & scl_valid & clear_classes & np.isfinite(green) & np.isfinite(nir)
    if optical_valid.mean() < 0.15:
        raise RuntimeError(
            f"Insufficient clear Sentinel-2 coverage over the target window: {optical_valid.mean():.1%}"
        )
    denom = green + nir
    optical_valid &= np.abs(denom) > 1e-6
    ndwi = np.full((height, width), np.nan, dtype=np.float32)
    ndwi[optical_valid] = (green[optical_valid] - nir[optical_valid]) / denom[optical_valid]
    optical_reference = np.full((height, width), 255, dtype=np.uint8)
    optical_reference[optical_valid] = (scl[optical_valid] == SCL_WATER_CLASS).astype(np.uint8)

    joint_valid = optical_valid & s1_valid & (s1_prediction != 255)
    if joint_valid.sum() < 1000:
        raise RuntimeError(f"Only {int(joint_valid.sum())} joint valid pixels for Sentinel-2 scene {item.id}")

    scl_water = optical_reference == 1
    scl_land = optical_reference == 0
    diagnostics = {
        "clear_reference_fraction_of_chip": float(optical_valid.mean()),
        "joint_valid_fraction_of_chip": float(joint_valid.mean()),
        "reference_water_fraction_of_clear_pixels": float(np.mean(scl_water[optical_valid])),
        "ndwi_median_scl_water": (
            float(np.nanmedian(ndwi[optical_valid & scl_water])) if np.any(optical_valid & scl_water) else None
        ),
        "ndwi_median_scl_land": (
            float(np.nanmedian(ndwi[optical_valid & scl_land])) if np.any(optical_valid & scl_land) else None
        ),
        "ndwi_fraction_ge_0_2_among_clear": float(np.mean(ndwi[optical_valid] >= 0.2)),
        "scl_classes_used_as_valid": [4, 5, 6],
        "scl_classes_ignored": list(SCL_INVALID_CLASSES),
    }
    primary_metrics = confusion_metrics(optical_reference, s1_prediction, joint_valid)
    # NDWI threshold is reported as a separate sensitivity check, not mixed into the primary reference.
    ndwi_reference = np.full((height, width), 255, dtype=np.uint8)
    ndwi_reference[optical_valid] = (ndwi[optical_valid] >= 0.2).astype(np.uint8)
    ndwi_metrics = confusion_metrics(ndwi_reference, s1_prediction, joint_valid)
    date_stamp = str(item.properties.get("datetime"))[:10]
    optical_dir = OUT / "optical_reference"
    optical_dir.mkdir(parents=True, exist_ok=True)
    optical_path = optical_dir / f"{target['date']}_matched_{date_stamp}_scl_water_reference.tif"
    ndwi_path = optical_dir / f"{target['date']}_matched_{date_stamp}_ndwi.tif"
    profile = s1_profile.copy()
    profile.update(
        driver="GTiff", height=height, width=width, count=1, dtype="uint8",
        crs=target_crs, transform=s1_transform, nodata=255,
        compress="deflate", predictor=2,
    )
    with rasterio.open(optical_path, "w", **profile) as dst:
        dst.write(optical_reference, 1)
        dst.set_band_description(1, "0=SCL clear land classes 4/5; 1=SCL water class 6; 255=cloud/shadow/ignored")
    ndwi_profile = profile.copy()
    ndwi_profile.update(dtype="float32", nodata=-9999.0, predictor=3)
    with rasterio.open(ndwi_path, "w", **ndwi_profile) as dst:
        dst.write(np.where(optical_valid, ndwi, -9999.0).astype(np.float32), 1)
        dst.set_band_description(1, "NDWI=(Sentinel-2 B03 green - B08 NIR)/(B03+B08)")
    return {
        "status": "matched",
        "s2_scene": {
            "id": item.id,
            "datetime": item.properties.get("datetime"),
            "platform": item.properties.get("platform"),
            "cloud_cover_percent_scene_level": safe_float(item.properties.get("eo:cloud_cover")),
            "collection": item.collection_id,
        },
        "date_offset_days": abs(
            (datetime.fromisoformat(str(item.properties["datetime"]).replace("Z", "+00:00")).date()
             - date.fromisoformat(target["date"])).days
        ),
        "timing_class": (
            "primary_0_to_5_days"
            if abs((datetime.fromisoformat(str(item.properties["datetime"]).replace("Z", "+00:00")).date()
                    - date.fromisoformat(target["date"])).days) <= PRIMARY_DATE_OFFSET_DAYS
            else "extended_6_to_10_days"
        ),
        "diagnostics": diagnostics,
        "scl_reference_metrics": primary_metrics,
        "ndwi_0_2_sensitivity_metrics": ndwi_metrics,
        "asset_metadata": {"B03": green_meta, "B08": nir_meta, "SCL": scl_meta},
        "reference_path": str(optical_path.relative_to(ROOT)),
        "ndwi_path": str(ndwi_path.relative_to(ROOT)),
        "_reference": optical_reference,
        "_ndwi": ndwi,
        "_joint_valid": joint_valid,
        "_prediction": s1_prediction,
    }


def process_s1_scene(item, s2_candidates, session, input_name, output_name):
    s1_prediction, s1_valid, profile, transform, s1_meta, vh_meta = run_s1_inference(
        item, session, input_name, output_name
    )
    scene = describe_item(item)
    target = {"date": str(scene["datetime"])[:10], "scene": scene}
    target_crs = rasterio.crs.CRS.from_user_input(s1_meta["crs"])
    candidates = choose_s2_for_date(s2_candidates, target["date"])
    if not candidates:
        return {
            "date": target["date"], "s1_scene": scene,
            "optical_reference": {"status": "no_match", "reason": f"No Sentinel-2 L2A item within {MAX_DATE_OFFSET_DAYS} days."},
            "s1_meta": s1_meta, "vh_meta": vh_meta,
        }

    last_error = None
    for delta, cloud, _, optical_item in candidates:
        try:
            result = evaluate_one_optical_candidate(
                optical_item, target, s1_prediction, s1_valid, profile, transform, s1_meta
            )
            result["candidate_selection"] = {
                "date_delta_days": delta,
                "scene_cloud_cover_percent": cloud,
                "selection_rule": "Nearest acquisition date within ±5 days where usable; if none is usable, fallback up to ±10 days. Tie-break on lower scene-level cloud cover. Extended matches are flagged separately.",
            }
            record = {
                "date": target["date"], "s1_scene": scene,
                "s1_predicted_water_percent": float(np.mean(s1_prediction[s1_valid] == 1) * 100),
                "s1_predicted_water_area_km2": int(np.sum(s1_prediction[s1_valid] == 1)) * PIXEL_AREA_KM2,
                "optical_reference": {k: v for k, v in result.items() if not k.startswith("_")},
                "_arrays": {k: result[k] for k in ("_reference", "_ndwi", "_joint_valid", "_prediction")},
            }
            print(
                f"Matched {target['date']} with {optical_item.id} (Δ{delta}d, clear={result['diagnostics']['clear_reference_fraction_of_chip']:.1%})",
                flush=True,
            )
            return record
        except Exception as exc:
            last_error = str(exc)
    return {
        "date": target["date"], "s1_scene": scene,
        "optical_reference": {
            "status": "no_usable_match",
            "reason": last_error or "All nearby optical candidates failed coverage/quality checks.",
            "candidate_count": len(candidates),
        },
        "s1_meta": s1_meta, "vh_meta": vh_meta,
    }


def save_outputs(records, stac_counts):
    OUT.mkdir(parents=True, exist_ok=True)
    matched = [r for r in records if r.get("optical_reference", {}).get("status") == "matched"]
    if not matched:
        raise RuntimeError("No usable time-matched Sentinel-2 optical reference scenes were produced.")

    # Primary comparison chart: S1 predicted fraction vs S2 SCL-water fraction over jointly observed pixels.
    ordered = sorted(matched, key=lambda r: r["date"])
    labels = [r["date"] + "\n" + str(r["s1_scene"]["platform"]).replace("sentinel-", "S1") + f" | Δ{r['optical_reference']['date_offset_days']}d" for r in ordered]
    x = np.arange(len(ordered))
    s1_frac, optical_frac, f1, iou = [], [], [], []
    for r in ordered:
        arrays = r["_arrays"]
        valid = arrays["_joint_valid"]
        s1_frac.append(float(np.mean(arrays["_prediction"][valid] == 1) * 100))
        optical_frac.append(float(np.mean(arrays["_reference"][valid] == 1) * 100))
        f1.append(r["optical_reference"]["scl_reference_metrics"]["f1"])
        iou.append(r["optical_reference"]["scl_reference_metrics"]["iou"])

    fig, ax = plt.subplots(figsize=(max(10, len(ordered) * 0.8), 5.5))
    width = 0.36
    ax.bar(x - width / 2, s1_frac, width, label="Sentinel-1 model water (%)")
    ax.bar(x + width / 2, optical_frac, width, label="Sentinel-2 SCL water (%)")
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_ylabel("Water share of jointly observed pixels (%)")
    ax.set_title("Independent optical cross-check — Sentinel-1 vs time-matched Sentinel-2")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "s1_s2_water_fraction_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(10, len(ordered) * 0.8), 5.5))
    ax.plot(x, f1, marker="o", linewidth=2, label="F1 vs SCL-water reference")
    ax.plot(x, iou, marker="s", linewidth=2, label="IoU vs SCL-water reference")
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Agreement score")
    ax.set_title("Per-acquisition agreement on clear, jointly observed pixels")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "s1_s2_reference_agreement.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Visual gallery: optical reference and SAR model mask.
    fig, axes = plt.subplots(2, len(ordered), figsize=(3.5 * len(ordered), 7), squeeze=False)
    for idx, r in enumerate(ordered):
        arrays = r["_arrays"]
        ref = arrays["_reference"]
        pred = arrays["_prediction"]
        axes[0, idx].imshow(np.ma.masked_where(ref == 255, ref), cmap="Blues", vmin=0, vmax=1)
        axes[0, idx].set_title(
            f"{r['date']}\nS2 SCL | Δ{r['optical_reference']['date_offset_days']}d"
        )
        axes[1, idx].imshow(np.ma.masked_where((pred == 255) | (~arrays["_joint_valid"]), pred), cmap="Blues", vmin=0, vmax=1)
        axes[1, idx].set_title(
            f"S1 model | F1 {r['optical_reference']['scl_reference_metrics']['f1']:.2f}"
        )
        for axis in axes[:, idx]:
            axis.axis("off")
    fig.suptitle("Sentinel-2 clear-pixel water reference (top) and Sentinel-1 model mask (bottom)")
    fig.tight_layout()
    fig.savefig(OUT / "optical_reference_vs_sar_gallery.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fields = [
        "date", "s1_platform", "s1_scene_id", "s2_scene_id", "s2_date", "date_offset_days", "timing_class",
        "scene_cloud_cover_percent", "clear_reference_fraction", "joint_valid_fraction",
        "s1_water_percent_joint", "s2_scl_water_percent_joint",
        "precision", "recall", "f1", "iou", "ndwi_median_scl_water", "ndwi_median_scl_land",
        "ndwi_0_2_f1", "ndwi_0_2_iou", "status",
    ]
    with (OUT / "optical_crosscheck.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in records:
            optical = r.get("optical_reference", {})
            if optical.get("status") != "matched":
                writer.writerow({
                    "date": r["date"], "s1_platform": r["s1_scene"]["platform"],
                    "s1_scene_id": r["s1_scene"]["id"], "status": optical.get("status"),
                })
                continue
            d, m, n = optical["diagnostics"], optical["scl_reference_metrics"], optical["ndwi_0_2_sensitivity_metrics"]
            writer.writerow({
                "date": r["date"], "s1_platform": r["s1_scene"]["platform"],
                "s1_scene_id": r["s1_scene"]["id"],
                "s2_scene_id": optical["s2_scene"]["id"],
                "s2_date": str(optical["s2_scene"]["datetime"])[:10],
                "date_offset_days": optical["date_offset_days"],
                "timing_class": optical["timing_class"],
                "scene_cloud_cover_percent": optical["s2_scene"]["cloud_cover_percent_scene_level"],
                "clear_reference_fraction": d["clear_reference_fraction_of_chip"],
                "joint_valid_fraction": d["joint_valid_fraction_of_chip"],
                "s1_water_percent_joint": 100 * (m["tp"] + m["fp"]) / m["compared_pixels"] if m["compared_pixels"] else None,
                "s2_scl_water_percent_joint": 100 * (m["tp"] + m["fn"]) / m["compared_pixels"] if m["compared_pixels"] else None,
                "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "iou": m["iou"],
                "ndwi_median_scl_water": d["ndwi_median_scl_water"],
                "ndwi_median_scl_land": d["ndwi_median_scl_land"],
                "ndwi_0_2_f1": n["f1"], "ndwi_0_2_iou": n["iou"],
                "status": "matched",
            })

    clean_records = []
    for r in records:
        clean = {k: v for k, v in r.items() if k != "_arrays"}
        clean_records.append(clean)
    primary_matches = [r for r in matched if r["optical_reference"]["timing_class"] == "primary_0_to_5_days"]
    extended_matches = [r for r in matched if r["optical_reference"]["timing_class"] == "extended_6_to_10_days"]

    platform_metrics = {}
    for platform in sorted({r["s1_scene"]["platform"] for r in matched}):
        platform_metrics[platform] = {}
        for timing_class, subset in (
            ("primary_0_to_5_days", [r for r in primary_matches if r["s1_scene"]["platform"] == platform]),
            ("extended_6_to_10_days", [r for r in extended_matches if r["s1_scene"]["platform"] == platform]),
        ):
            if not subset:
                platform_metrics[platform][timing_class] = {"scene_count": 0, "metrics": None}
                continue
            tp = sum(r["optical_reference"]["scl_reference_metrics"]["tp"] for r in subset)
            fp = sum(r["optical_reference"]["scl_reference_metrics"]["fp"] for r in subset)
            fn = sum(r["optical_reference"]["scl_reference_metrics"]["fn"] for r in subset)
            tn = sum(r["optical_reference"]["scl_reference_metrics"]["tn"] for r in subset)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
            platform_metrics[platform][timing_class] = {
                "scene_count": len(subset),
                "metrics": {
                    "precision": precision, "recall": recall, "f1": f1, "iou": iou,
                    "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "macro_scene_f1": float(np.mean([r["optical_reference"]["scl_reference_metrics"]["f1"] for r in subset])),
                    "mean_date_offset_days": float(np.mean([r["optical_reference"]["date_offset_days"] for r in subset])),
                    "mean_clear_reference_fraction": float(np.mean([r["optical_reference"]["diagnostics"]["clear_reference_fraction_of_chip"] for r in subset])),
                },
            }

    summary = {
        "status": "completed",
        "experiment": "Time-matched Sentinel-2 L2A optical reference cross-check of Sentinel-1 Pune water masks",
        "pune_area": "Fixed 512x512 window centered at Pune, Maharashtra, India",
        "centre_wgs84": [PUNE_LON, PUNE_LAT],
        "approximate_footprint_km": [5.12, 5.12],
        "sentinel1_collection": S1_COLLECTION,
        "sentinel2_collection": S2_COLLECTION,
        "sentinel1_orbit_state": TARGET_ORBIT_STATE,
        "sentinel1_relative_orbit": TARGET_RELATIVE_ORBIT,
        "sentinel1_raw_items": stac_counts["s1_raw"],
        "sentinel1_eligible_items": stac_counts["s1_eligible"],
        "sentinel1_selected_items": stac_counts["s1_selected"],
        "sentinel1_platform_counts": stac_counts["s1_platform_counts"],
        "sentinel2_raw_items": stac_counts["s2_raw"],
        "sentinel2_eligible_items": stac_counts["s2_eligible"],
        "matched_optical_scene_count": len(matched),
        "primary_matches_0_to_5_days": len(primary_matches),
        "extended_matches_6_to_10_days": len(extended_matches),
        "no_match_count": len(records) - len(matched),
        "platform_separated_aggregate_metrics": platform_metrics,
        "reference_definition": {
            "positive_water": "Sentinel-2 L2A SCL class 6 (water)",
            "negative_land": "SCL classes 4 (vegetation) and 5 (not vegetated)",
            "ignored": "SCL 0,1,2,3,7,8,9,10,11 and invalid reflectance/nodata; class 2 is excluded conservatively to avoid dark terrain/shadow ambiguity.",
            "ndwi": "(B03 green - B08 NIR)/(B03+B08), reported as a separate sensitivity diagnostic with threshold 0.2; not combined into the primary SCL reference.",
        },
        "records": clean_records,
        "limitations": [
            "Sentinel-2 SCL and NDWI are satellite-derived references, not field-verified ground truth.",
            "SCL is a scene-classification product, not a purpose-built high-accuracy local water inventory.",
            "Only clear SCL classes 4, 5, and 6 are used in the primary comparison; clouds, shadows, unclassified and other classes are ignored.",
            "SCL is natively 20 m and resampled to the Sentinel-1 10 m grid using nearest-neighbour; effective reference detail remains limited by 20 m input.",
            "B03/B08 NDWI at 10 m is a diagnostic from the same optical acquisition, not an independent sensor reference.",
            "Primary acquisitions are within five days; explicit extended fallback matches may be six to ten days apart, so timing confidence is lower.",
            "S1 RTC gamma-nought inputs and the Sen1Floods11 GRD training distribution are not guaranteed radiometrically equivalent.",
            "The fixed 5.12 km square is a local window, not a city-wide water map.",
            "Metrics measure agreement with the selected optical reference classes, not absolute hydrological accuracy.",
        ],
        "attribution": "Contains modified Copernicus Sentinel data, processed by Microsoft Planetary Computer (CC-BY-4.0).",
    }
    (OUT / "optical_crosscheck_summary.json").write_text(json.dumps(summary, indent=2))

    report = [
        "# STAR.VISION — time-matched optical cross-check",
        "",
        "## Purpose",
        "Compare the existing Sentinel-1 ONNX predictions with time-matched Sentinel-2 L2A optical water-reference pixels over the same Pune 5.12 km window.",
        "",
        "## Reference definition",
        "- Positive water: Sentinel-2 L2A Scene Classification Layer (SCL) class 6.",
        "- Negative land: SCL classes 4 (vegetation) and 5 (not vegetated).",
        "- Ignored: no-data, saturated, dark/shadow, cloud shadow, unclassified, cloud, cirrus and snow classes.",
        "- SCL is resampled to the Sentinel-1 10 m grid using nearest-neighbour; its native source resolution is 20 m.",
        "- B03/B08 NDWI is reported separately as an additional spectral sensitivity check (NDWI >= 0.2); it is not merged into the primary reference.",
        "",
        "## Matched-scene results",
        "| S1 date | S1 platform | S2 date | Offset days | Clear share | F1 vs SCL | IoU vs SCL | F1 vs NDWI 0.2 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in ordered:
        o = r["optical_reference"]
        report.append(
            f"| {r['date']} | {r['s1_scene']['platform']} | {str(o['s2_scene']['datetime'])[:10]} | {o['date_offset_days']} | {o['diagnostics']['clear_reference_fraction_of_chip']:.1%} | {o['scl_reference_metrics']['f1']:.4f} | {o['scl_reference_metrics']['iou']:.4f} | {o['ndwi_0_2_sensitivity_metrics']['f1']:.4f} |"
        )
    report += [
        "",
        "## Timing coverage",
        f"- Primary near-date matches (0–5 days): {len(primary_matches)}; extended fallback matches (6–10 days): {len(extended_matches)}; no usable match: {len(records) - len(matched)}.",
        "- Primary and extended matches are kept separately. The extended subset is a lower-temporal-confidence comparison.",
        "",
        "## Platform-separated aggregate metrics",
        "| S1 platform | Timing class | Scenes | Precision | Recall | F1 | IoU | Mean date gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for platform, groups in platform_metrics.items():
        for timing_class, data in groups.items():
            m = data["metrics"]
            if not m:
                report.append(f"| {platform} | {timing_class} | 0 | — | — | — | — | — |")
            else:
                report.append(
                    f"| {platform} | {timing_class} | {data['scene_count']} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['iou']:.4f} | {m['mean_date_offset_days']:.2f} d |"
                )
    report += [
        "",
        "## Important interpretation limits",
        "- These are satellite-derived reference labels, not field-verified ground truth.",
        "- SCL is a general scene-classification layer; it is useful for cross-checking but not a definitive urban water inventory.",
        "- The SCL reference is 20 m even though it is delivered on the 10 m SAR grid.",
        "- NDWI is a separate sensitivity diagnostic from the same optical acquisition, not an independent sensor.",
        "- Primary matches are within five days; extended fallback matches can be six to ten days apart and are reported separately because changing water levels can affect agreement.",
        "- Report all scores as agreement with the selected Sentinel-2 optical reference, not absolute flood/water accuracy.",
        "",
        "Contains modified Copernicus Sentinel data, processed by Microsoft Planetary Computer (CC-BY-4.0).",
    ]
    (OUT / "OPTICAL_CROSSCHECK_REPORT.md").write_text("\n".join(report) + "\n")
    (OUT / "RUN_COMPLETE.txt").write_text("Sentinel-2 optical cross-check completed.\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if not MODEL.exists() or MODEL.stat().st_size < 1000:
        raise FileNotFoundError(f"Validated ONNX model missing: {MODEL}")
    raw_s1, eligible_s1, selected_s1, s1_counts, raw_s2, eligible_s2 = stac_items()
    print(
        f"S1 raw={len(raw_s1)} eligible={len(eligible_s1)} selected={len(selected_s1)}; "
        f"S2 raw={len(raw_s2)} eligible={len(eligible_s2)}",
        flush=True,
    )
    if not eligible_s2:
        raise RuntimeError("No Sentinel-2 L2A items with B03/B08/SCL assets found.")
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    input_name, output_name = session.get_inputs()[0].name, session.get_outputs()[0].name
    records = []
    # Each inference uses one ONNX session; STAC objects are signed and consumed within their task.
    def process(item):
        return process_s1_scene(item, eligible_s2, session, input_name, output_name)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(process, item) for item in selected_s1]
        for future in as_completed(futures):
            records.append(future.result())
    records.sort(key=lambda r: r["date"])
    counts = {
        "s1_raw": len(raw_s1),
        "s1_eligible": len(eligible_s1),
        "s1_selected": len(selected_s1),
        "s1_platform_counts": s1_counts,
        "s2_raw": len(raw_s2),
        "s2_eligible": len(eligible_s2),
    }
    save_outputs(records, counts)
    print("OPTICAL_CROSSCHECK_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
