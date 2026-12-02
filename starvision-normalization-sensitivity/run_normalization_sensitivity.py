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
PIXEL_AREA_KM2 = 0.0001
BBOX = [73.70, 18.40, 74.00, 18.70]
DATE_RANGE = "2025-12-02/2026-12-02"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-1-rtc"
TARGET_ORBIT_STATE = "descending"
TARGET_RELATIVE_ORBIT = 136
MAX_SCENES_PER_PLATFORM = 6
MAX_WORKERS = 6
BUCKET = "sen1floods11"
TRAIN_SPLIT_OBJECT = "v1.1/splits/flood_handlabeled/flood_train_data.csv"
VALID_SPLIT_OBJECT = "v1.1/splits/flood_handlabeled/flood_valid_data.csv"
S1_PREFIX = "v1.1/data/flood_events/HandLabeled/S1Hand/"
LABEL_PREFIX = "v1.1/data/flood_events/HandLabeled/LabelHand/"
TRAIN_REFERENCE_CHIPS = 64
PIXELS_PER_REFERENCE_CHIP = 30000
ROOT = Path(__file__).resolve().parent
OUT, DATA = ROOT / "results", ROOT / "data"
MODEL = ROOT / "models" / "model.onnx"
VARIANTS = ("baseline", "median_aligned", "robust_range_aligned")


def download_object(object_name: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = "https://storage.googleapis.com/download/storage/v1/b/" + BUCKET + "/o/" + quote(object_name, safe="") + "?alt=media"
    error = None
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                tmp = destination.with_suffix(destination.suffix + ".part")
                with tmp.open("wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                if not tmp.exists() or tmp.stat().st_size == 0:
                    raise RuntimeError("Empty object: " + object_name)
                tmp.replace(destination)
                return
        except Exception as exc:
            error = exc
            time.sleep(min(2 ** attempt, 16))
    raise RuntimeError(f"Could not download {object_name}: {error}")


def parse_split(path: Path) -> list[dict[str, str]]:
    pairs, seen = [], set()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            names = [Path(str(v).strip().replace("\\", "/")).name for v in row]
            s1 = next((v for v in names if v.endswith("_S1Hand.tif")), None)
            if not s1 or s1 in seen:
                continue
            label = next((v for v in names if v.endswith("_LabelHand.tif")), None)
            if not label:
                label = s1.replace("_S1Hand.tif", "_LabelHand.tif")
            pairs.append({"s1": s1, "label": label})
            seen.add(s1)
    if not pairs:
        raise RuntimeError(f"No Sentinel-1 hand-labelled rows found in {path}")
    return pairs


def read_s1(path: Path) -> np.ndarray:
    with rasterio.open(path) as source:
        image = source.read(out_dtype="float32")
    if image.shape != (2, CHIP_SIZE, CHIP_SIZE):
        raise RuntimeError(f"Unexpected S1 chip shape {image.shape}: {path}")
    return image


def deterministic_sample(values: np.ndarray, count: int, seed: int) -> np.ndarray:
    values = values.reshape(-1)
    values = values[np.isfinite(values)]
    if values.size <= count:
        return values.astype(np.float32, copy=False)
    return values[np.random.default_rng(seed).choice(values.size, count, replace=False)].astype(np.float32)


def training_reference_stats() -> tuple[dict, dict]:
    train_csv = DATA / "flood_train_data.csv"
    valid_csv = DATA / "flood_valid_data.csv"
    download_object(TRAIN_SPLIT_OBJECT, train_csv)
    download_object(VALID_SPLIT_OBJECT, valid_csv)
    train_pairs, valid_pairs = parse_split(train_csv), parse_split(valid_csv)
    train_names = {p["s1"] for p in train_pairs}
    overlap = [p["s1"] for p in valid_pairs if p["s1"] in train_names]
    if overlap:
        raise RuntimeError(f"Train/validation leakage detected: {overlap[:5]}")
    indices = np.linspace(0, len(train_pairs) - 1, min(TRAIN_REFERENCE_CHIPS, len(train_pairs)))
    selected = [train_pairs[int(round(i))] for i in sorted(set(indices))]
    cache = DATA / "train_reference"

    def fetch(pair):
        s1, label = cache / pair["s1"], cache / pair["label"]
        if not s1.exists():
            download_object(S1_PREFIX + pair["s1"], s1)
        if not label.exists():
            download_object(LABEL_PREFIX + pair["label"], label)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(fetch, pair) for pair in selected]
        for future in as_completed(futures):
            future.result()

    samples = [[], []]
    for i, pair in enumerate(selected):
        image = read_s1(cache / pair["s1"])
        with rasterio.open(cache / pair["label"]) as source:
            labels = source.read(1)
        valid = np.isin(labels, [0, 1]) & np.isfinite(image).all(axis=0)
        if labels.shape != (CHIP_SIZE, CHIP_SIZE) or valid.sum() < 1000:
            raise RuntimeError(f"Invalid reference chip or too few labels: {pair['s1']}")
        for band in range(2):
            samples[band].append(deterministic_sample(image[band][valid], PIXELS_PER_REFERENCE_CHIP, 10000 + i * 101 + band))

    stats = {}
    for band, name in enumerate(("VV", "VH")):
        values = np.concatenate(samples[band])
        stats[name] = {
            "p05_db": float(np.percentile(values, 5)),
            "median_db": float(np.percentile(values, 50)),
            "p95_db": float(np.percentile(values, 95)),
            "sample_count": int(values.size),
        }
    stats["sampled_training_chips"] = [p["s1"] for p in selected]
    stats["official_training_chip_count"] = len(train_pairs)
    stats["reference_sampling"] = f"{len(selected)} evenly spaced train chips; valid labels only; up to {PIXELS_PER_REFERENCE_CHIP} samples per band/chip"
    return stats, {"train_pairs": train_pairs, "valid_pairs": valid_pairs}


def normalization_variants(image: np.ndarray, valid: np.ndarray, stats: dict) -> dict[str, np.ndarray]:
    baseline, median, robust = image.copy(), image.copy(), image.copy()
    for band, name in enumerate(("VV", "VH")):
        values = image[band][valid & np.isfinite(image[band])]
        if values.size < 1000:
            raise RuntimeError(f"Insufficient valid {name} values")
        p05, med, p95 = np.percentile(values, [5, 50, 95])
        ref = stats[name]
        median[band] = image[band] + (ref["median_db"] - med)
        span = float(p95 - p05)
        if span <= 1e-5:
            raise RuntimeError(f"Degenerate {name} distribution")
        gain = (ref["p95_db"] - ref["p05_db"]) / span
        robust[band] = (image[band] - p05) * gain + ref["p05_db"]
    return {"baseline": baseline, "median_aligned": median, "robust_range_aligned": robust}


def model_input(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(image, nan=-50.0, posinf=1.0, neginf=-50.0)
    scaled = (np.clip(clean, -50.0, 1.0) + 50.0) / 51.0
    scaled[:, ~valid] = 0.0
    return scaled[None].astype(np.float32)


def metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    total = tp + fp + fn + tn
    return {
        "pixel_accuracy": (tp + tn) / total if total else 0.0,
        "water_precision": precision, "water_recall": recall,
        "water_f1": f1, "water_iou": iou,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "valid_label_pixels": int(total),
    }


def bootstrap_ci(values: list[float], seed: int = 20261202) -> list[float] | None:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return None
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, arr.size, size=(2000, arr.size))
    means = arr[ids].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def evaluate_validation(session, input_name, output_name, stats, pairs: list[dict]) -> dict:
    cache = DATA / "validation"

    def fetch(pair):
        s1, label = cache / pair["s1"], cache / pair["label"]
        if not s1.exists():
            download_object(S1_PREFIX + pair["s1"], s1)
        if not label.exists():
            download_object(LABEL_PREFIX + pair["label"], label)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for future in as_completed([pool.submit(fetch, pair) for pair in pairs]):
            future.result()

    totals = {v: np.zeros(4, dtype=np.int64) for v in VARIANTS}
    chip_f1 = {v: [] for v in VARIANTS}
    agreement = {v: [] for v in VARIANTS if v != "baseline"}
    ignored_chips = []
    for index, pair in enumerate(pairs, 1):
        image = read_s1(cache / pair["s1"])
        with rasterio.open(cache / pair["label"]) as source:
            labels = source.read(1)
        valid = np.isfinite(image).all(axis=0)
        scored = valid & np.isin(labels, [0, 1])
        if scored.sum() < 1000:
            ignored_chips.append({
                "chip": pair["s1"],
                "valid_label_pixels": int(scored.sum()),
                "reason": "Official validation chip contains no usable hand-labelled pixels after no-data masking.",
            })
            continue
        truth = labels[scored] == 1
        variants = normalization_variants(image, valid, stats)
        baseline_prediction = None
        for variant in VARIANTS:
            logits = session.run([output_name], {input_name: model_input(variants[variant], valid)})[0]
            prediction = logits.argmax(axis=1)[0].astype(np.uint8)
            if variant == "baseline":
                baseline_prediction = prediction.copy()
            else:
                agreement[variant].append(float(np.mean(prediction[scored] == baseline_prediction[scored])))
            pred = prediction[scored] == 1
            tp = int(np.sum(pred & truth))
            fp = int(np.sum(pred & ~truth))
            fn = int(np.sum(~pred & truth))
            tn = int(np.sum(~pred & ~truth))
            totals[variant] += np.array([tp, fp, fn, tn], dtype=np.int64)
            chip_f1[variant].append(metrics(tp, fp, fn, tn)["water_f1"])
        if index % 10 == 0 or index == len(pairs):
            print(f"Validation {index}/{len(pairs)}", flush=True)

    if not any(chip_f1.values()):
        raise RuntimeError("No labelled validation chips remained after excluding no-data-only chips.")
    report = {
        "chip_count_in_official_validation_split": len(pairs),
        "evaluated_chip_count": len(next(iter(chip_f1.values()))),
        "ignored_no_data_chip_count": len(ignored_chips),
        "ignored_chips": ignored_chips,
        "results": {},
    }
    for variant in VARIANTS:
        tp, fp, fn, tn = [int(x) for x in totals[variant]]
        macro = chip_f1[variant]
        report["results"][variant] = {
            **metrics(tp, fp, fn, tn),
            "macro_chip_f1_mean": float(np.mean(macro)),
            "macro_chip_f1_median": float(np.median(macro)),
            "macro_chip_f1_bootstrap_95ci": bootstrap_ci(macro),
            "mask_agreement_with_baseline": 1.0 if variant == "baseline" else float(np.mean(agreement[variant])),
        }
    base = report["results"]["baseline"]
    for variant in VARIANTS:
        report["results"][variant]["delta_micro_f1_vs_baseline"] = report["results"][variant]["water_f1"] - base["water_f1"]
        report["results"][variant]["delta_macro_chip_f1_vs_baseline"] = report["results"][variant]["macro_chip_f1_mean"] - base["macro_chip_f1_mean"]
    report["candidate_best_by_validation_macro_f1"] = max(VARIANTS, key=lambda v: report["results"][v]["macro_chip_f1_mean"])
    report["selection_warning"] = "Validation-only model-selection evidence; canonical test chips were not used to select a normalization variant."
    return report


def search_pune_scenes():
    catalog = Client.open(STAC_URL)
    search = catalog.search(collections=[COLLECTION], bbox=BBOX, datetime=DATE_RANGE, max_items=300, method="GET")
    raw = list(search.items())
    eligible = []
    for item in raw:
        keys = {key.lower() for key in item.assets}
        props = item.properties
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
        eligible.append(item)
    eligible.sort(key=lambda x: x.properties.get("datetime") or datetime.min.replace(tzinfo=timezone.utc))
    grouped = {}
    for item in eligible:
        grouped.setdefault(str(item.properties.get("platform", "unknown")), []).append(item)
    selected, counts = [], {k: len(v) for k, v in grouped.items()}
    for _, items in sorted(grouped.items()):
        if len(items) < 2:
            continue
        indices = np.linspace(0, len(items) - 1, min(MAX_SCENES_PER_PLATFORM, len(items)))
        selected.extend(items[int(round(i))] for i in sorted(set(indices)))
    if not selected:
        raise RuntimeError("No suitable same-orbit Pune scenes")
    return raw, eligible, selected, counts


def read_rtc_window(href: str):
    with rasterio.Env(
        GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
    ):
        with rasterio.open(href) as source:
            if source.crs is None:
                raise RuntimeError("RTC asset has no CRS")
            resolution = tuple(abs(float(x)) for x in source.res)
            transformer = Transformer.from_crs("EPSG:4326", source.crs, always_xy=True)
            x, y = transformer.transform(PUNE_LON, PUNE_LAT)
            col, row = source.index(x, y)
            window = Window(col - CHIP_SIZE // 2, row - CHIP_SIZE // 2, CHIP_SIZE, CHIP_SIZE)
            raw = source.read(1, window=window, boundless=True, fill_value=source.nodata or 0)
            valid = source.read_masks(1, window=window, boundless=True) > 0
            scale = float(source.scales[0]) if source.scales else 1.0
            offset = float(source.offsets[0]) if source.offsets else 0.0
            nodata = source.nodata
            profile = source.profile.copy()
            transform = window_transform(window, source.transform)
            inside = source.bounds.left <= x <= source.bounds.right and source.bounds.bottom <= y <= source.bounds.top
            metadata = {
                "crs": str(source.crs), "resolution_m": [float(z) for z in resolution],
                "nodata": nodata, "scale": scale, "offset": offset,
                "centre_inside_asset": bool(inside), "transform": [float(z) for z in transform[:6]],
            }
    if not metadata["centre_inside_asset"]:
        raise RuntimeError("RTC item does not cover Pune centre")
    if not (8 <= resolution[0] <= 12 and 8 <= resolution[1] <= 12):
        raise RuntimeError(f"Unexpected RTC resolution: {resolution}")
    values = raw.astype(np.float32) * scale + offset
    if nodata is not None:
        valid &= raw != nodata
    valid &= np.isfinite(values) & (values > 0)
    db = np.full(values.shape, np.nan, dtype=np.float32)
    db[valid] = 10.0 * np.log10(values[valid])
    return db, valid, profile, transform, metadata


def write_mask(path: Path, prediction: np.ndarray, profile: dict, transform, crs: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = profile.copy()
    profile.update(
        driver="GTiff", height=CHIP_SIZE, width=CHIP_SIZE, count=1,
        dtype="uint8", crs=rasterio.crs.CRS.from_user_input(crs),
        transform=transform, nodata=255, compress="deflate", predictor=2,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(prediction, 1)
        dst.set_band_description(1, "0=non-water, 1=water, 255=no-data")


def infer_pune(session, input_name, output_name, stats, selected):
    records = []
    for index, item in enumerate(selected, 1):
        planetary_computer.sign_inplace(item)
        assets = {key.lower(): value for key, value in item.assets.items()}
        vv, vv_valid, profile, transform, vv_meta = read_rtc_window(assets["vv"].href)
        vh, vh_valid, _, vh_transform, vh_meta = read_rtc_window(assets["vh"].href)
        if vv.shape != vh.shape or transform != vh_transform:
            raise RuntimeError(f"VV/VH alignment failed: {item.id}")
        valid = vv_valid & vh_valid & np.isfinite(vv) & np.isfinite(vh)
        if valid.mean() < 0.98:
            raise RuntimeError(f"Insufficient valid pixels for {item.id}: {valid.mean():.1%}")
        image = np.stack([vv, vh]).astype(np.float32)
        variants = normalization_variants(image, valid, stats)
        p = item.properties
        scene = {
            "id": item.id, "datetime": p.get("datetime"), "platform": p.get("platform"),
            "orbit_state": p.get("sat:orbit_state"), "relative_orbit": p.get("sat:relative_orbit"),
            "instrument_mode": p.get("sar:instrument_mode"), "polarizations": p.get("sar:polarizations"),
            "collection": item.collection_id,
        }
        date = str(scene["datetime"])[:10]
        parameters = {}
        for band, name in enumerate(("VV", "VH")):
            p05, med, p95 = np.percentile(image[band][valid], [5, 50, 95])
            ref = stats[name]
            parameters[name] = {
                "local_p05_median_p95_db": [float(p05), float(med), float(p95)],
                "reference_p05_median_p95_db": [ref["p05_db"], ref["median_db"], ref["p95_db"]],
            }
        variant_results = {}
        for variant in VARIANTS:
            logits = session.run([output_name], {input_name: model_input(variants[variant], valid)})[0]
            pred = logits.argmax(axis=1)[0].astype(np.uint8)
            pred[~valid] = 255
            water = int(np.sum((pred == 1) & valid))
            valid_count = int(valid.sum())
            mask = OUT / "masks" / variant / f"{date}_orbit{TARGET_RELATIVE_ORBIT}_water.tif"
            write_mask(mask, pred, profile, transform, vv_meta["crs"])
            variant_results[variant] = {
                "water_pixels": water, "valid_pixels": valid_count,
                "predicted_water_percent": 100.0 * water / valid_count,
                "predicted_water_area_km2": water * PIXEL_AREA_KM2,
                "mask_path": str(mask.relative_to(ROOT)),
            }
        records.append({
            "date": date, "scene": scene, "valid_fraction": float(valid.mean()),
            "vv_median_db": float(np.median(vv[valid])), "vh_median_db": float(np.median(vh[valid])),
            "normalization_reference_comparison": parameters, "variants": variant_results,
            "rtc_vv_metadata": vv_meta, "rtc_vh_metadata": vh_meta,
            "crs": vv_meta["crs"], "transform": [float(x) for x in transform[:6]],
        })
        print(f"Pune {index}/{len(selected)}: {date} {scene['platform']}", flush=True)
    return records


def make_outputs(validation, records, train_stats, platform_counts):
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    x, width = np.arange(len(VARIANTS)), 0.36
    ax.bar(x - width / 2, [validation["results"][v]["water_f1"] for v in VARIANTS], width, label="Water F1")
    ax.bar(x + width / 2, [validation["results"][v]["water_iou"] for v in VARIANTS], width, label="Water IoU")
    ax.set_xticks(x, ["Baseline", "Median aligned", "5–95% range aligned"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Official validation split score")
    ax.set_title("Normalization sensitivity on labelled Sen1Floods11 validation chips")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "validation_normalization_metrics.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    platforms = sorted({str(r["scene"]["platform"]) for r in records})
    fig, axes = plt.subplots(len(platforms), 1, figsize=(11, 4.3 * len(platforms)), squeeze=False)
    for i, platform in enumerate(platforms):
        subset = sorted([r for r in records if r["scene"]["platform"] == platform], key=lambda r: r["date"])
        axis = axes[i, 0]
        for variant in VARIANTS:
            axis.plot(
                [datetime.fromisoformat(r["date"]) for r in subset],
                [r["variants"][variant]["predicted_water_area_km2"] for r in subset],
                marker="o", linewidth=2, label=variant.replace("_", " "),
            )
        axis.set_title(f"{platform} — descending relative orbit {TARGET_RELATIVE_ORBIT}")
        axis.set_ylabel("Model-predicted area (km²)")
        axis.grid(True, alpha=0.25)
        axis.legend()
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[-1, 0].set_xlabel("Acquisition date (UTC)")
    fig.suptitle("Pune normalization sensitivity — spacecraft series kept separate")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "pune_normalization_sensitivity.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    ordered = sorted(records, key=lambda r: r["date"])
    labels = [f"{r['date']}\n{str(r['scene']['platform']).replace('sentinel-', 'S1').upper()}" for r in ordered]
    fig, ax = plt.subplots(figsize=(14, 5.5))
    width = 0.25
    for i, variant in enumerate(VARIANTS):
        ax.bar(
            np.arange(len(labels)) + (i - 1) * width,
            [r["variants"][variant]["predicted_water_area_km2"] for r in ordered],
            width, label=variant.replace("_", " "),
        )
    ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    ax.set_ylabel("Model-predicted area (km²)")
    ax.set_title("Pune prediction sensitivity to preprocessing")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "pune_normalization_variant_bars.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    with (OUT / "pune_normalization_sensitivity.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["date", "platform", "scene_id", "variant", "predicted_water_percent", "predicted_water_area_km2", "mask_path"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in ordered:
            for variant in VARIANTS:
                v = r["variants"][variant]
                writer.writerow({
                    "date": r["date"], "platform": r["scene"]["platform"], "scene_id": r["scene"]["id"],
                    "variant": variant, "predicted_water_percent": v["predicted_water_percent"],
                    "predicted_water_area_km2": v["predicted_water_area_km2"], "mask_path": v["mask_path"],
                })

    summary = {
        "status": "completed",
        "experiment": "validation-led normalization sensitivity and Pune transfer comparison",
        "pune_area": "fixed 512x512 window centered at Pune, Maharashtra, India",
        "centre_wgs84": [PUNE_LON, PUNE_LAT], "approximate_footprint_km": [5.12, 5.12],
        "resolution_m": 10, "date_range_utc": DATE_RANGE,
        "stac_collection": COLLECTION, "orbit_state": TARGET_ORBIT_STATE,
        "relative_orbit": TARGET_RELATIVE_ORBIT, "selected_pune_scene_count": len(records),
        "eligible_items_by_platform": platform_counts, "training_reference_statistics": train_stats,
        "validation": validation, "pune_scenes": records,
        "normalization_variants": {
            "baseline": "Original preprocessing: clip dB to [-50, 1], then scale to [0, 1].",
            "median_aligned": "Per-scene additive dB offset so each polarization median matches the official training-reference median.",
            "robust_range_aligned": "Per-scene affine transform mapping each polarization p05–p95 range to the training-reference p05–p95 range.",
        },
        "limitations": [
            "Validation data informs candidate selection only; canonical test chips were not used.",
            "A validation winner does not prove improved transfer to RTC or Pune.",
            "Pune masks are predictions without local ground truth; no Pune accuracy metrics are claimed.",
            "RTC gamma-nought converted to dB is not physically identical to Sen1Floods11 GRD dB.",
            "Marginal percentile matching is a sensitivity experiment, not radiometric harmonization or sensor calibration.",
            "Sentinel-1A and Sentinel-1D are reported separately; no cross-platform area delta is computed.",
            "The 5.12 km window is a local demonstration, not a city-wide map.",
        ],
        "attribution": "Contains modified Copernicus Sentinel data, processed by Microsoft Planetary Computer (CC-BY-4.0).",
    }
    (OUT / "normalization_sensitivity_summary.json").write_text(json.dumps(summary, indent=2))

    report = [
        "# STAR.VISION — validation-led normalization sensitivity", "",
        "## Labelled Sen1Floods11 validation results",
        "| Variant | Precision | Recall | Water F1 | Water IoU | Macro-chip F1 | Agreement vs baseline |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        m = validation["results"][variant]
        report.append(
            f"| {variant} | {m['water_precision']:.4f} | {m['water_recall']:.4f} | {m['water_f1']:.4f} | {m['water_iou']:.4f} | {m['macro_chip_f1_mean']:.4f} | {m['mask_agreement_with_baseline']:.4f} |"
        )
    report += [
        "", f"**Highest macro-chip validation F1:** {validation['candidate_best_by_validation_macro_f1']}. This is validation-only evidence, not a canonical test score.",
        "", "## Pune scene predictions",
        "| Date | Spacecraft | Baseline km² | Median-aligned km² | Robust-range-aligned km² |",
        "|---|---|---:|---:|---:|",
    ]
    for r in ordered:
        report.append(
            f"| {r['date']} | {r['scene']['platform']} | {r['variants']['baseline']['predicted_water_area_km2']:.4f} | {r['variants']['median_aligned']['predicted_water_area_km2']:.4f} | {r['variants']['robust_range_aligned']['predicted_water_area_km2']:.4f} |"
        )
    report += [
        "", "## Interpretation limits",
        "- Transformations are compared, not silently substituted for the original preprocessing.",
        "- Reference statistics use 64 evenly spaced official training chips and valid hand-labelled pixels only.",
        "- The canonical test split was not used for normalization selection.",
        "- Pune outputs are unlabelled model predictions, not verified water extents.",
        "- RTC gamma-nought and Sen1Floods11 GRD are not guaranteed to be physically equivalent.",
        "- Percentile matching can alter meaningful backscatter differences; it is not cross-calibration.",
        "- Sentinel-1A and Sentinel-1D remain separate time series.",
        "", "Contains modified Copernicus Sentinel data, processed by Microsoft Planetary Computer (CC-BY-4.0).",
    ]
    (OUT / "NORMALIZATION_SENSITIVITY_REPORT.md").write_text("\n".join(report) + "\n")
    (OUT / "RUN_COMPLETE.txt").write_text("Validation-led normalization sensitivity and Pune transfer comparison completed.\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if not MODEL.exists() or MODEL.stat().st_size < 1000:
        raise FileNotFoundError(f"Validated model missing: {MODEL}")
    train_stats, splits = training_reference_stats()
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    input_name, output_name = session.get_inputs()[0].name, session.get_outputs()[0].name
    validation = evaluate_validation(session, input_name, output_name, train_stats, splits["valid_pairs"])
    print("VALIDATION_RESULTS=" + json.dumps(validation["results"], indent=2), flush=True)
    raw, eligible, selected, platform_counts = search_pune_scenes()
    print(f"Pune STAC raw={len(raw)}, eligible={len(eligible)}, selected={len(selected)}, platforms={platform_counts}", flush=True)
    records = infer_pune(session, input_name, output_name, train_stats, selected)
    make_outputs(validation, records, train_stats, platform_counts)
    print("NORMALIZATION_SENSITIVITY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
