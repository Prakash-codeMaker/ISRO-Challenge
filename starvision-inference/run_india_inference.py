from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import onnxruntime as ort
import pandas as pd
import rasterio
import requests
from rasterio.warp import transform_bounds

BUCKET = "sen1floods11"
SPLIT_OBJECT = "v1.1/splits/flood_handlabeled/flood_test_data.csv"
S1_PREFIX = "v1.1/data/flood_events/HandLabeled/S1Hand/"
LABEL_PREFIX = "v1.1/data/flood_events/HandLabeled/LabelHand/"
OUT = Path("results")
DATA = Path("data")
MODEL = Path("models/model.onnx")
MAX_CHIPS = 3


def download_object(object_name: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = ("https://storage.googleapis.com/download/storage/v1/b/"
           f"{BUCKET}/o/{quote(object_name, safe='')}?alt=media")
    last_error = None
    for attempt in range(5):
        try:
            with requests.get(url, timeout=(30, 180), stream=True) as response:
                response.raise_for_status()
                temporary = destination.with_suffix(destination.suffix + ".part")
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                if temporary.stat().st_size == 0:
                    raise RuntimeError(f"Empty object downloaded: {object_name}")
                temporary.replace(destination)
                return
        except Exception as exc:
            last_error = exc
            time.sleep(min(2 ** attempt, 16))
    raise RuntimeError(f"Could not download {object_name}: {last_error}")


def read_official_test_rows() -> list[dict[str, str]]:
    split_path = DATA / "flood_test_data.csv"
    download_object(SPLIT_OBJECT, split_path)
    rows: list[dict[str, str]] = []
    with split_path.open("r", newline="", encoding="utf-8-sig") as handle:
        for line_no, row in enumerate(csv.reader(handle), 1):
            if not row or len(row) < 2:
                continue
            s1_name = Path(row[0].strip()).name
            label_name = Path(row[1].strip()).name
            if not s1_name.endswith("_S1Hand.tif") or not label_name.endswith("_LabelHand.tif"):
                continue
            key = s1_name[: -len("_S1Hand.tif")]
            if label_name != f"{key}_LabelHand.tif":
                raise RuntimeError(f"Mispaired official test row at line {line_no}: {row}")
            rows.append({"key": key, "s1_name": s1_name, "label_name": label_name})
    if not rows:
        raise RuntimeError("No usable rows found in official Sen1Floods11 test split.")
    if len({row["key"] for row in rows}) != len(rows):
        raise RuntimeError("Duplicate chip keys found in the official test split.")
    return rows


def select_india_test_chips(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    selected = sorted((row for row in rows if row["key"].startswith("India_")),
                      key=lambda row: row["key"])[:MAX_CHIPS]
    if not selected:
        raise RuntimeError(
            "The official canonical test CSV contains no India_ chips; "
            "stopping rather than silently changing geographic scope."
        )
    return selected


def read_inputs(s1_path: Path, label_path: Path):
    with rasterio.open(s1_path) as source:
        image = source.read(out_dtype="float32")
        profile = source.profile.copy()
        transform = source.transform
        crs = source.crs
        bounds = source.bounds
        s1_valid = (np.all(source.read_masks() > 0, axis=0)
                    & np.all(np.isfinite(image), axis=0))
    with rasterio.open(label_path) as label_source:
        label = label_source.read(1)
        label_valid = label_source.read_masks(1) > 0
        if (label_source.height, label_source.width) != image.shape[-2:]:
            raise RuntimeError(f"Raster dimensions differ for {s1_path.stem}")
        if label_source.crs != crs or not label_source.transform.almost_equals(transform):
            raise RuntimeError(f"Raster georeferencing differs for {s1_path.stem}")
    if image.shape[0] != 2:
        raise RuntimeError(f"Expected VV/VH 2-band input for {s1_path.name}; got {image.shape[0]}")
    valid = s1_valid & label_valid & np.isin(label, [0, 1])
    if int(valid.sum()) < 16:
        raise RuntimeError(f"Too few valid labelled pixels for {s1_path.stem}")
    return image, label, valid, profile, crs, transform, bounds


def score_mask(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict:
    pred = prediction[valid].astype(bool)
    truth = target[valid].astype(bool)
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    tn = int(np.sum(~pred & ~truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {
        "valid_pixels": int(valid.sum()),
        "true_positive_water": tp,
        "false_positive_water": fp,
        "false_negative_water": fn,
        "true_negative_nonwater": tn,
        "water_precision": precision,
        "water_recall": recall,
        "water_f1": f1,
        "water_iou": iou,
        "pixel_accuracy": (tp + tn) / int(valid.sum()),
    }


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not MODEL.exists():
        raise FileNotFoundError(f"Expected ONNX model at {MODEL}")

    rows = select_india_test_chips(read_official_test_rows())
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    palette = ListedColormap(["#ffb000", "#00c2ff"])
    figure, axes = plt.subplots(len(rows), 3, figsize=(13, 3.9 * len(rows)), squeeze=False)
    metric_rows = []
    geospatial_rows = []

    for index, row in enumerate(rows):
        s1_path = DATA / f"{row['key']}_S1Hand.tif"
        label_path = DATA / f"{row['key']}_LabelHand.tif"
        download_object(S1_PREFIX + row["s1_name"], s1_path)
        download_object(LABEL_PREFIX + row["label_name"], label_path)

        image, target, valid, profile, crs, transform, bounds = read_inputs(s1_path, label_path)
        clean = np.nan_to_num(image, nan=-50.0, posinf=1.0, neginf=-50.0)
        model_input = (np.clip(clean, -50.0, 1.0) + 50.0) / 51.0
        logits = session.run([output_name], {input_name: model_input[None].astype(np.float32)})[0]
        prediction = logits.argmax(axis=1)[0].astype(np.uint8)
        prediction[~valid] = 255

        scores = score_mask(prediction, target, valid)
        with rasterio.open(s1_path) as source:
            out_profile = source.profile.copy()
        out_profile.update(driver="GTiff", count=1, dtype="uint8", nodata=255,
                           compress="deflate", predictor=2)
        mask_path = OUT / "georeferenced_masks" / f"{row['key']}_water_prediction.tif"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(mask_path, "w", **out_profile) as destination:
            destination.write(prediction, 1)
            destination.set_band_description(1, "0=not water, 1=water, 255=no data")

        if crs:
            wgs84_bounds = transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)
        else:
            wgs84_bounds = (None, None, None, None)

        metric_rows.append({"chip": row["key"], **scores})
        geospatial_rows.append({
            "chip": row["key"],
            "source_crs": str(crs),
            "source_bounds": [float(v) for v in bounds],
            "bounds_epsg4326": [float(v) if v is not None else None for v in wgs84_bounds],
            "transform": [float(v) for v in transform[:6]],
            "prediction_file": str(mask_path.relative_to(OUT)),
            "water_fraction_prediction_valid": float(np.mean(prediction[valid] == 1)),
            "water_fraction_reference_valid": float(np.mean(target[valid] == 1)),
        })

        vh = image[1]
        finite = vh[np.isfinite(vh)]
        lo, hi = np.percentile(finite, [2, 98]) if finite.size else (-50, 1)
        axes[index, 0].imshow(vh, cmap="gray", vmin=lo, vmax=hi)
        axes[index, 0].set_title(f"{row['key']} — Sentinel-1 VH")
        axes[index, 1].imshow(vh, cmap="gray", vmin=lo, vmax=hi)
        axes[index, 1].imshow(np.ma.masked_where((target < 0) | (~valid), target),
                              cmap=palette, vmin=0, vmax=1, alpha=0.58)
        axes[index, 1].set_title("Hand-labelled reference")
        axes[index, 2].imshow(vh, cmap="gray", vmin=lo, vmax=hi)
        axes[index, 2].imshow(np.ma.masked_where(~valid, prediction),
                              cmap=palette, vmin=0, vmax=1, alpha=0.58)
        axes[index, 2].set_title(f"U-Net prediction — F1 {scores['water_f1']:.3f}")
        for axis in axes[index]:
            axis.axis("off")

    figure.tight_layout()
    figure.savefig(OUT / "india_inference_gallery.png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    pd.DataFrame(metric_rows).to_csv(OUT / "india_chip_metrics.csv", index=False)
    valid_total = sum(row["valid_pixels"] for row in metric_rows)
    tp = sum(row["true_positive_water"] for row in metric_rows)
    fp = sum(row["false_positive_water"] for row in metric_rows)
    fn = sum(row["false_negative_water"] for row in metric_rows)
    tn = sum(row["true_negative_nonwater"] for row in metric_rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    summary = {
        "status": "completed",
        "dataset": "Sen1Floods11 v1.1 hand-labelled Sentinel-1 chips",
        "split": "official canonical test split only; no training or model selection on these chips",
        "geographic_subset": "India event chips in the official test split",
        "chips_inferred": len(rows),
        "chip_keys": [row["chip"] for row in metric_rows],
        "aggregate_pixel_weighted_metrics": {
            "valid_pixels": valid_total,
            "water_precision": precision,
            "water_recall": recall,
            "water_f1": f1,
            "water_iou": iou,
            "pixel_accuracy": (tp + tn) / valid_total if valid_total else 0.0,
        },
        "geospatial_metadata": geospatial_rows,
        "artifacts": [
            "india_inference_gallery.png",
            "india_chip_metrics.csv",
            "georeferenced_masks/*_water_prediction.tif",
        ],
        "important_scope_limit": (
            "These are India flood-event benchmark chips, not Pune-area scenes. "
            "The masks retain the source rasters' CRS and affine transform. "
            "Metrics are for this small inference sample and do not replace "
            "the full canonical test evaluation."
        ),
    }
    (OUT / "india_inference_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    run()
