from __future__ import annotations
import base64, csv, hashlib, json, random, statistics, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import rasterio
import requests
import torch
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from skimage.filters import threshold_otsu
from torch import nn
from torch.utils.data import Dataset, DataLoader

BUCKET = "sen1floods11"
S1_PREFIX = "v1.1/data/flood_events/HandLabeled/S1Hand/"
LABEL_PREFIX = "v1.1/data/flood_events/HandLabeled/LabelHand/"
SPLIT_PREFIX = "v1.1/splits/flood_handlabeled/"
SPLIT_NAMES = ["flood_train_data.csv", "flood_valid_data.csv", "flood_test_data.csv"]
OUT = Path("results")
DATA = Path("data")


def make_session():
    s = requests.Session()
    retry = Retry(total=5, connect=5, read=5, backoff_factor=1,
                  status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=12, pool_maxsize=12)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "STARVISION-Sen1Floods11-Research-Prototype/1.0"})
    return s


def list_objects(s, prefix):
    url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
    items, token = [], None
    while True:
        params = {"prefix": prefix, "maxResults": 1000}
        if token: params["pageToken"] = token
        r = s.get(url, params=params, timeout=(20, 90))
        if r.status_code in (401, 403):
            raise RuntimeError(f"Public bucket object listing denied (HTTP {r.status_code}) for {prefix}")
        r.raise_for_status()
        payload = r.json()
        items.extend(x for x in payload.get("items", []) if not x.get("name", "").endswith("/"))
        token = payload.get("nextPageToken")
        if not token: return items


def fetch_object(s, item, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = int(item.get("size", 0) or 0)
    if dst.exists() and (not size or dst.stat().st_size == size):
        data = dst.read_bytes()
    else:
        url = f"https://storage.googleapis.com/download/storage/v1/b/{BUCKET}/o/{quote(item['name'], safe='')}?alt=media"
        with s.get(url, stream=True, timeout=(30, 180)) as r:
            r.raise_for_status()
            tmp = dst.with_suffix(dst.suffix + ".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk: f.write(chunk)
            if size and tmp.stat().st_size != size:
                raise RuntimeError(f"Size mismatch for {item['name']}")
            tmp.replace(dst)
        data = dst.read_bytes()
    expected = item.get("md5Hash")
    if expected and base64.b64encode(hashlib.md5(data).digest()).decode() != expected:
        dst.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 mismatch for {item['name']}")
    return dst


def download_data():
    s = make_session()
    raw_s1 = DATA / "raw" / "s1_hand"
    raw_lab = DATA / "raw" / "labels_hand"
    splits = DATA / "splits"
    print("Listing public Sen1Floods11 bucket objects", flush=True)
    s1 = list_objects(s, S1_PREFIX)
    labs = list_objects(s, LABEL_PREFIX)
    if len(s1) != 446 or len(labs) != 446:
        raise RuntimeError(f"Expected 446 S1 and label chips, found {len(s1)} and {len(labs)}")
    jobs = [(x, raw_s1 / Path(x["name"]).name) for x in s1] + [(x, raw_lab / Path(x["name"]).name) for x in labs]
    errors = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch_object, s, item, dst) for item, dst in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            try: future.result()
            except Exception as exc: errors.append(str(exc))
            if i % 25 == 0 or i == len(futures):
                print(f"Downloaded {i}/{len(futures)} objects; errors={len(errors)}", flush=True)
    if errors: raise RuntimeError("Dataset downloads failed: " + " | ".join(errors[:10]))
    splits.mkdir(parents=True, exist_ok=True)
    split_meta = []
    for name in SPLIT_NAMES + ["flood_bolivia_data.csv"]:
        object_name = SPLIT_PREFIX + name
        url = f"https://storage.googleapis.com/download/storage/v1/b/{BUCKET}/o/{quote(object_name, safe='')}?alt=media"
        r = s.get(url, timeout=(20, 90))
        if r.status_code == 404 and name == "flood_bolivia_data.csv":
            print("Optional Bolivia holdout CSV not present; will not infer one.", flush=True)
            continue
        r.raise_for_status()
        (splits / name).write_bytes(r.content)
        split_meta.append({"name": name, "bytes": len(r.content), "sha256": hashlib.sha256(r.content).hexdigest()})
    (OUT / "download_manifest.json").write_text(json.dumps({
        "dataset": "Sen1Floods11 v1.1 hand-labelled subset", "bucket": BUCKET,
        "sentinel1_chips": len(s1), "label_chips": len(labs),
        "total_downloaded_objects": len(jobs), "split_files": split_meta,
        "raw_data_excluded_from_artifact": True}, indent=2))


def build_manifest():
    s1_files = sorted((DATA / "raw" / "s1_hand").glob("*.tif"))
    lab_files = sorted((DATA / "raw" / "labels_hand").glob("*.tif"))
    s1_map = {p.stem.replace("_S1Hand", ""): p for p in s1_files if p.stem.endswith("_S1Hand")}
    lab_map = {p.stem.replace("_LabelHand", ""): p for p in lab_files if p.stem.endswith("_LabelHand")}
    keys = sorted(set(s1_map) & set(lab_map))
    if len(keys) != 446: raise RuntimeError(f"Expected 446 matched chip pairs, found {len(keys)}")
    rows = [{"key": k, "event": k.rsplit("_", 1)[0], "s1_path": str(s1_map[k]), "label_path": str(lab_map[k])} for k in keys]
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "manifest.csv", index=False)
    print("Paired chip counts by event:\n" + df.groupby("event").size().to_string(), flush=True)
    return df


def audit_data(df):
    chip_rows, event_counts = [], {}
    preview_rows = []
    for idx, row in enumerate(df.itertuples(index=False)):
        with rasterio.open(row.s1_path) as s1, rasterio.open(row.label_path) as lab:
            image = s1.read(out_dtype="float32")
            mask = lab.read(1)
            valid_s1 = np.all(s1.read_masks() > 0, axis=0) & np.all(np.isfinite(image), axis=0)
            valid_lab = lab.read_masks(1) > 0
            errors = []
            if s1.count != 2: errors.append(f"Expected 2 S1 bands, got {s1.count}")
            if lab.count != 1: errors.append(f"Expected 1 label band, got {lab.count}")
            if (s1.height, s1.width) != (lab.height, lab.width): errors.append("Dimensions mismatch")
            if s1.crs != lab.crs: errors.append("CRS mismatch")
            if not s1.transform.almost_equals(lab.transform): errors.append("Transform mismatch")
            labels = {int(k): int(v) for k, v in zip(*np.unique(mask, return_counts=True))}
            unexpected = sorted(set(labels) - {-1, 0, 1})
            if unexpected: errors.append(f"Unexpected labels: {unexpected}")
            valid = np.isin(mask, [0, 1]) & valid_s1 & valid_lab
            water = int(np.sum((mask == 1) & valid)); nonwater = int(np.sum((mask == 0) & valid))
            no_data = int(np.sum((mask == -1) | (~valid_s1) | (~valid_lab)))
            valid_count = water + nonwater
            chip_rows.append({"key": row.key, "event": row.event, "status": "error" if errors else "ok",
                              "height": s1.height, "width": s1.width, "s1_bands": s1.count,
                              "label_bands": lab.count, "crs": str(s1.crs),
                              "label_values": json.dumps(labels), "water_pixels": water,
                              "not_water_pixels": nonwater, "no_data_pixels": no_data,
                              "valid_pixels": valid_count,
                              "water_fraction_valid": water / valid_count if valid_count else None,
                              "errors": " | ".join(errors)})
            stat = event_counts.setdefault(row.event, {"chips": 0, "water_pixels": 0, "not_water_pixels": 0, "no_data_pixels": 0, "bad_chips": 0})
            stat["chips"] += 1; stat["water_pixels"] += water; stat["not_water_pixels"] += nonwater; stat["no_data_pixels"] += no_data; stat["bad_chips"] += int(bool(errors))
            if len(preview_rows) < 4 and not errors: preview_rows.append((row.key, image, mask))
    chip_df = pd.DataFrame(chip_rows)
    if (chip_df.status != "ok").any(): raise RuntimeError("Raster audit found structural errors; see chip_audit.csv")
    ev_rows = []
    for event, s in event_counts.items():
        n = s["water_pixels"] + s["not_water_pixels"]
        ev_rows.append({**{"event": event}, **s, "water_fraction_valid": s["water_pixels"] / n if n else None})
    event_df = pd.DataFrame(ev_rows).sort_values("event")
    chip_df.to_csv(OUT / "chip_audit.csv", index=False)
    event_df.to_csv(OUT / "event_audit.csv", index=False)
    import matplotlib.pyplot as plt
    n = len(preview_rows)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.2 * n), squeeze=False)
    for i, (key, image, mask) in enumerate(preview_rows):
        for j, (band, label) in enumerate([(0, "VV (dB)"), (1, "VH (dB)")]):
            arr = image[band]; finite = arr[np.isfinite(arr)]
            lo, hi = np.percentile(finite, [2, 98]) if finite.size else (-50, 1)
            axes[i, j].imshow(arr, cmap="gray", vmin=lo, vmax=hi); axes[i, j].set_title(f"{key} — {label}"); axes[i, j].axis("off")
        axes[i, 2].imshow(np.ma.masked_where(mask == -1, mask), cmap="viridis", vmin=0, vmax=1)
        axes[i, 2].set_title(f"{key} — hand labels"); axes[i, 2].axis("off")
    fig.tight_layout(); fig.savefig(OUT / "preview.png", dpi=130); plt.close(fig)
    summary = {"chips": len(chip_df), "readable_chips": int((chip_df.status == "ok").sum()),
               "events": event_df.to_dict(orient="records"), "label_mapping": {"-1": "no data", "0": "not water", "1": "water"},
               "structural_errors": int((chip_df.status != "ok").sum())}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"audit_chips": len(chip_df), "events": len(event_df), "structural_errors": summary["structural_errors"]}, indent=2), flush=True)


def official_splits(df):
    by_s1 = {Path(r.s1_path).name: i for i, r in df.iterrows()}
    by_lab = {Path(r.label_path).name: i for i, r in df.iterrows()}
    result, seen = {}, {}
    for name, fn in [("train", "flood_train_data.csv"), ("val", "flood_valid_data.csv"), ("test", "flood_test_data.csv"), ("bolivia", "flood_bolivia_data.csv")]:
        p = DATA / "splits" / fn
        if not p.exists():
            if name == "bolivia": continue
            raise RuntimeError(f"Required official split missing: {fn}")
        ids = []
        with p.open(newline="", encoding="utf-8-sig") as f:
            for line, row in enumerate(csv.reader(f), 1):
                if not row: continue
                if len(row) < 2: raise RuntimeError(f"Malformed split row {fn}:{line}")
                a, b = Path(row[0].strip()).name, Path(row[1].strip()).name
                if a not in by_s1 or b not in by_lab or by_s1[a] != by_lab[b]: raise RuntimeError(f"Unmatched S1/label pair in {fn}:{line}")
                idx = by_s1[a]; key = df.iloc[idx].key
                if key in seen: raise RuntimeError(f"Duplicate chip across splits: {key} ({seen[key]} and {name})")
                seen[key] = name; ids.append(idx)
        if not ids: raise RuntimeError(f"Empty official split: {fn}")
        result[name] = df.iloc[ids].reset_index(drop=True)
    return result


def compute_metrics(pred, target):
    valid = target != 255
    p, t = pred[valid].long(), target[valid].long()
    tp = ((p == 1) & (t == 1)).sum().item(); fp = ((p == 1) & (t == 0)).sum().item(); fn = ((p == 0) & (t == 1)).sum().item()
    total = t.numel(); correct = (p == t).sum().item()
    precision = tp / (tp + fp) if tp + fp else 0.0; recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"accuracy": correct / total if total else 0.0, "water_precision": precision, "water_recall": recall, "water_f1": f1, "water_iou": iou, "valid_pixels": total}


class ChipDataset(Dataset):
    def __init__(self, frame, augment=False): self.frame = frame; self.augment = augment
    def __len__(self): return len(self.frame)
    def __getitem__(self, i):
        row = self.frame.iloc[i]
        with rasterio.open(row.s1_path) as src:
            image = src.read(out_dtype="float32"); valid_s1 = np.all(src.read_masks() > 0, axis=0) & np.all(np.isfinite(image), axis=0)
        with rasterio.open(row.label_path) as src:
            mask = src.read(1); valid_label = src.read_masks(1) > 0
        image = np.nan_to_num(image, nan=-50, posinf=1, neginf=-50); image = (np.clip(image, -50, 1) + 50) / 51
        target = np.where(mask == -1, 255, mask).astype(np.int64); target[~(valid_s1 & valid_label)] = 255
        if self.augment:
            if random.random() < 0.5: image = image[:, :, ::-1].copy(); target = target[:, ::-1].copy()
            if random.random() < 0.5: image = image[:, ::-1, :].copy(); target = target[::-1, :].copy()
        return torch.from_numpy(image.copy()).float(), torch.from_numpy(target.copy()).long()


class DoubleConv(nn.Module):
    def __init__(self, a, b):
        super().__init__(); self.net = nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True), nn.Conv2d(b,b,3,padding=1,bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
    def forward(self, x): return self.net(x)

class SmallUNet(nn.Module):
    def __init__(self, base=16):
        super().__init__(); self.pool=nn.MaxPool2d(2); self.e1=DoubleConv(2,base); self.e2=DoubleConv(base,base*2); self.e3=DoubleConv(base*2,base*4); self.b=DoubleConv(base*4,base*8); self.u3=nn.ConvTranspose2d(base*8,base*4,2,2); self.d3=DoubleConv(base*8,base*4); self.u2=nn.ConvTranspose2d(base*4,base*2,2,2); self.d2=DoubleConv(base*4,base*2); self.u1=nn.ConvTranspose2d(base*2,base,2,2); self.d1=DoubleConv(base*2,base); self.head=nn.Conv2d(base,2,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(self.pool(a)); c=self.e3(self.pool(b)); d=self.b(self.pool(c)); z=self.d3(torch.cat([self.u3(d),c],1)); z=self.d2(torch.cat([self.u2(z),b],1)); z=self.d1(torch.cat([self.u1(z),a],1)); return self.head(z)


def eval_model(model, loader, device):
    model.eval(); preds=[]; targets=[]
    with torch.no_grad():
        for x,y in loader: preds.append(model(x.to(device)).argmax(1).cpu()); targets.append(y)
    return compute_metrics(torch.cat(preds), torch.cat(targets))


def otsu_score(frame, name):
    preds=[]; targets=[]; thresholds=[]; used=0
    for row in frame.itertuples(index=False):
        with rasterio.open(row.s1_path) as src: image=src.read(out_dtype="float32"); valid_s1=np.all(src.read_masks()>0,axis=0) & np.all(np.isfinite(image),axis=0)
        with rasterio.open(row.label_path) as src: mask=src.read(1); valid_lab=src.read_masks(1)>0
        vh=image[1]; valid=np.isin(mask,[0,1]) & valid_s1 & valid_lab & np.isfinite(vh)
        if valid.sum()<16: continue
        threshold=float(threshold_otsu(vh[valid])); pred=(vh<threshold).astype(np.uint8)
        preds.append(torch.from_numpy(pred[valid])); targets.append(torch.from_numpy(mask[valid].astype(np.uint8))); thresholds.append(threshold); used+=1
    if not preds: raise RuntimeError(f"No valid pixels for Otsu {name}")
    return {"split":name,"chips_scored":used,"mean_vh_threshold_db":float(np.mean(thresholds)),**compute_metrics(torch.cat(preds),torch.cat(targets))}


def train_and_benchmark(splits):
    torch.set_num_threads(4); random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device=torch.device("cpu"); model=SmallUNet().to(device); criterion=nn.CrossEntropyLoss(ignore_index=255); opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    train_loader=DataLoader(ChipDataset(splits["train"],True),batch_size=2,shuffle=True,num_workers=0)
    val_loader=DataLoader(ChipDataset(splits["val"]),batch_size=2,shuffle=False,num_workers=0)
    test_loader=DataLoader(ChipDataset(splits["test"]),batch_size=2,shuffle=False,num_workers=0)
    best=-1; history=[]; OUT.mkdir(exist_ok=True)
    for epoch in range(1,6):
        model.train(); losses=[]
        for x,y in train_loader:
            if not torch.any(y != 255): continue
            opt.zero_grad(set_to_none=True); logits=model(x); loss=criterion(logits,y); loss.backward(); opt.step(); losses.append(float(loss.item()))
        if not losses: raise RuntimeError("No usable training batches; check no-data masks")
        vm=eval_model(model,val_loader,device); row={"epoch":epoch,"train_loss":float(np.mean(losses)),**{f"val_{k}":v for k,v in vm.items()}}; history.append(row); print(json.dumps(row),flush=True)
        if vm["water_iou"]>best:
            best=vm["water_iou"]; torch.save({"model_state":model.state_dict(),"epoch":epoch,"val_metrics":vm},OUT/"best_model.pt")
    pd.DataFrame(history).to_csv(OUT/"training_history.csv",index=False)
    cp=torch.load(OUT/"best_model.pt",map_location="cpu"); model.load_state_dict(cp["model_state"]); tm=eval_model(model,test_loader,device)
    metrics={"protocol":"official Sen1Floods11 canonical CSV splits","train_chips":len(splits["train"]),"validation_chips":len(splits["val"]),"test_chips":len(splits["test"]),"best_epoch":cp["epoch"],"test_metrics":tm}
    if "bolivia" in splits:
        metrics["additional_bolivia_holdout"]={"chips":len(splits["bolivia"]),"metrics":eval_model(model,DataLoader(ChipDataset(splits["bolivia"]),batch_size=2),device),"note":"Separate optional holdout; not used for training, model selection or canonical test."}
    (OUT/"unet_metrics.json").write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2),flush=True)

    onnx_path=OUT/"model.onnx"; dummy=torch.zeros(1,2,512,512)
    torch.onnx.export(model.eval(),dummy,str(onnx_path),input_names=["sentinel1_vv_vh"],output_names=["class_logits"],opset_version=17,dynamic_axes={"sentinel1_vv_vh":{0:"batch"},"class_logits":{0:"batch"}})
    import onnxruntime as ort
    rng=np.random.default_rng(42); x=rng.uniform(.05,.95,size=(1,2,512,512)).astype(np.float32); sess=ort.InferenceSession(str(onnx_path),providers=["CPUExecutionProvider"]); iname=sess.get_inputs()[0].name; oname=sess.get_outputs()[0].name
    with torch.no_grad(): tlogits=model(torch.from_numpy(x)).numpy()
    ologits=sess.run([oname],{iname:x})[0]; lat=[]
    for _ in range(2): sess.run([oname],{iname:x})
    for _ in range(10):
        t=time.perf_counter(); sess.run([oname],{iname:x}); lat.append((time.perf_counter()-t)*1000)
    parity={"input":"seeded synthetic normalized 512x512; used only for framework parity and latency","max_abs_logit_diff":float(np.max(np.abs(tlogits-ologits))),"mean_abs_logit_diff":float(np.mean(np.abs(tlogits-ologits))),"argmax_masks_equal":bool(np.array_equal(tlogits.argmax(1),ologits.argmax(1))),"onnx_size_bytes":onnx_path.stat().st_size,"cpu_latency_ms_median":float(statistics.median(lat)),"cpu_latency_ms_p95":float(np.percentile(lat,95)),"runs":10,"warmup":2,"caution":"Synthetic-input parity/latency is not satellite accuracy or STAR.VISION hardware testing."}
    (OUT/"onnx_validation.json").write_text(json.dumps(parity,indent=2)); print(json.dumps(parity,indent=2),flush=True)


def main():
    OUT.mkdir(exist_ok=True); download_data(); df=build_manifest(); audit_data(df); splits=official_splits(df)
    (OUT/"manifest.csv").write_text((DATA/"manifest.csv").read_text())
    baseline={"official_test":otsu_score(splits["test"],"official_test")}
    if "bolivia" in splits: baseline["additional_bolivia_holdout"]=otsu_score(splits["bolivia"],"bolivia_holdout")
    (OUT/"otsu_baseline.json").write_text(json.dumps(baseline,indent=2)); print(json.dumps(baseline,indent=2),flush=True)
    train_and_benchmark(splits)
    (OUT/"RUN_COMPLETE.txt").write_text("Real Sen1Floods11 hand-labelled S1/label subset downloaded, audited, scored and model pipeline executed. See JSON/CSV reports for actual counts and metrics.\n")

if __name__=="__main__":
    main()
