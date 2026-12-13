"""Unified COCO640 + Size-Stratified Recall + Speed/FLOPs evaluation suite for YOLO26 experiments."""
from __future__ import annotations

import collections
import contextlib
import gc
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.flop_counter import FlopCounterMode
from ultralytics import YOLO

COCO_KEYS = [
    "AP", "AP50", "AP75",
    "AP_small", "AP_medium", "AP_large",
    "AR1", "AR10", "AR100",
    "AR_small", "AR_medium", "AR_large",
]


def size_cat(area: float) -> str:
    return "small" if area < 32**2 else ("medium" if area < 96**2 else "large")


def build_coco_gt(img_dir: Path, lbl_dir: Path, imgsz: int = 640, cache_json: Path | None = None):
    """Build COCO GT dictionary and pycocotools COCO object in `imgsz`-scaled coordinates."""
    img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    gt = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "litter"}]}
    scale = {}
    for k, p in enumerate(img_paths):
        with Image.open(p) as im:
            W, H = im.size
        r = imgsz / max(W, H)
        scale[p.name] = r
        gt["images"].append({"id": k, "file_name": p.name, "width": round(W * r), "height": round(H * r)})
        lbl_path = lbl_dir / (p.stem + ".txt")
        if lbl_path.exists():
            for line in lbl_path.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                _, xc, yc, w, h = map(float, parts[:5])
                bw, bh = w * W * r, h * H * r
                if bw <= 0 or bh <= 0:
                    continue
                gt["annotations"].append({
                    "id": len(gt["annotations"]) + 1,
                    "image_id": k,
                    "category_id": 1,
                    "iscrowd": 0,
                    "bbox": [(xc * W - w * W / 2) * r, (yc * H - h * H / 2) * r, bw, bh],
                    "area": bw * bh,
                })
    img_id = {im["file_name"]: im["id"] for im in gt["images"]}
    if cache_json is not None:
        cache_json.parent.mkdir(parents=True, exist_ok=True)
        cache_json.write_text(json.dumps(gt))
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO(str(cache_json))
    else:
        coco_gt = COCO()
        coco_gt.dataset = gt
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt.createIndex()
    return img_paths, gt, scale, img_id, coco_gt


def predict_coco(weights: str | Path, img_paths: list[Path], scale: dict, img_id: dict,
                 imgsz: int = 640, nms: bool = False, chunk: int = 16, device: int = 0) -> list[dict]:
    """Run batched prediction and return COCO-formatted detection list in `imgsz` coordinates."""
    y = YOLO(str(weights))
    dets = []
    paths = [str(p) for p in img_paths]
    for i in range(0, len(paths), chunk):
        for res in y.predict(
            source=paths[i:i + chunk], imgsz=imgsz, conf=0.001, max_det=300,
            nms=nms, device=device, verbose=False,
        ):
            name = Path(res.path).name
            r = scale[name]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            for (x0, y0, x1, y1), c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
                bw, bh = (x1 - x0) * r, (y1 - y0) * r
                if bw <= 0 or bh <= 0:
                    continue
                dets.append({
                    "image_id": img_id[name],
                    "category_id": 1,
                    "score": float(c),
                    "bbox": [x0 * r, y0 * r, bw, bh],
                })
    del y
    gc.collect()
    torch.cuda.empty_cache()
    return dets


def coco_metrics(coco_gt: COCO, dets: list[dict]) -> dict[str, float]:
    if not dets:
        out = {k: 0.0 for k in COCO_KEYS}
        out.update({"AP50_small": 0.0, "AP50_medium": 0.0, "AP50_large": 0.0})
        return out
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(coco_gt, coco_gt.loadRes(dets), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    res = {k: float(v) for k, v in zip(COCO_KEYS, ev.stats)}
    # Extract AP@0.50 per size category: precision shape [T, R, K, A, M]
    # T=0 is IoU=0.50; A=1 small, A=2 medium, A=3 large; M=2 maxDets=100
    prec = ev.eval["precision"]
    for idx, label in ((1, "AP50_small"), (2, "AP50_medium"), (3, "AP50_large")):
        p = prec[0, :, 0, idx, 2]
        p = p[p > -1]
        res[label] = float(np.mean(p)) if p.size else 0.0
    return res


def _iou_xywh(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax1, ay1 = a[0] + a[2], a[1] + a[3]
    bx1, by1 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(a[0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(a[1], b[:, 1]), 0, None)
    inter = iw * ih
    return inter / np.clip(a[2] * a[3] + b[:, 2] * b[:, 3] - inter, 1e-9, None)


def recall_by_size(gt: dict, dets: list[dict], conf: float = 0.25, thr: float = 0.5) -> dict[str, float]:
    by_img = collections.defaultdict(list)
    n_pred = 0
    for d in dets:
        if d["score"] >= conf:
            by_img[d["image_id"]].append(d["bbox"])
            n_pred += 1
    hit = collections.Counter()
    tot = collections.Counter()
    for a in gt["annotations"]:
        c = size_cat(a["area"])
        tot[c] += 1
        b = np.array(by_img.get(a["image_id"], []))
        if len(b) and _iou_xywh(np.array(a["bbox"]), b).max() >= thr:
            hit[c] += 1
    out = {}
    for c in ("small", "medium", "large"):
        out[f"rec25_{c}"] = hit[c] / max(tot[c], 1)
    out["found_small"] = int(hit["small"])
    out["total_small"] = int(tot["small"])
    out["n_pred25"] = int(n_pred)
    return out


def eval_checkpoint(weights: str | Path, split_dir: Path, imgsz: int = 640,
                    heads: tuple[bool, ...] = (False, True), cache_dir: Path | None = None) -> list[dict]:
    """Evaluate one checkpoint on `split_dir` (must contain images/ and labels/)."""
    cache_json = (cache_dir / f"gt_{split_dir.parent.name}_{split_dir.name}_{imgsz}.json") if cache_dir else None
    img_paths, gt, scale, img_id, coco_gt = build_coco_gt(
        split_dir / "images", split_dir / "labels", imgsz=imgsz, cache_json=cache_json
    )
    rows = []
    for nms in heads:
        dets = predict_coco(weights, img_paths, scale, img_id, imgsz=imgsz, nms=nms)
        m = coco_metrics(coco_gt, dets)
        r = recall_by_size(gt, dets)
        rows.append({
            "head": "NMS" if nms else "NMS-free",
            **m,
            **r,
        })
    return rows


def measure_complexity_and_speed(weights: str | Path, imgsz: int = 640,
                                 device: str = "cuda:0", measure_cpu: bool = True) -> dict[str, float]:
    """Measure params, true PyTorch GFLOPs (including attention), GPU FP16 ms, and CPU ONNX ms."""
    y = YOLO(str(weights))
    m = y.model.to(device).eval()
    n_params = sum(p.numel() for p in m.parameters())
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(torch.zeros(1, 3, imgsz, imgsz, device=device))
    gflops = fc.get_total_flops() / 1e9

    # GPU FP16 latency (fused, NMS-free)
    m_fused = YOLO(str(weights)).model.fuse().to(device).half().eval()
    m_fused.model[-1].end2end = True
    x = torch.zeros(1, 3, imgsz, imgsz, device=device, dtype=torch.half)
    with torch.no_grad():
        for _ in range(40):
            m_fused(x)
        torch.cuda.synchronize()
        ts = []
        for _ in range(200):
            t = time.perf_counter()
            m_fused(x)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
    gpu_ms = 1000.0 * float(np.median(ts))

    out = {
        "params_M": n_params / 1e6,
        "gflops": gflops,
        "gpu_ms": gpu_ms,
        "gpu_fps": 1000.0 / gpu_ms,
    }

    if measure_cpu:
        try:
            import onnxruntime as ort
            onnx_path = YOLO(str(weights)).export(
                format="onnx", imgsz=imgsz, nms=False, simplify=False, dynamic=False, verbose=False
            )
            so = ort.SessionOptions()
            so.intra_op_num_threads = 4
            sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
            x_np = np.zeros((1, 3, imgsz, imgsz), np.float32)
            inp_name = sess.get_inputs()[0].name
            for _ in range(8):
                sess.run(None, {inp_name: x_np})
            ts = []
            for _ in range(60):
                t = time.perf_counter()
                sess.run(None, {inp_name: x_np})
                ts.append(time.perf_counter() - t)
            cpu_ms = 1000.0 * float(np.median(ts))
            out["cpu_ms"] = cpu_ms
            out["cpu_fps"] = 1000.0 / cpu_ms
        except Exception as e:
            out["cpu_ms"] = float("nan")
            out["cpu_fps"] = float("nan")
            out["cpu_err"] = str(e)[:120]

    del y, m, m_fused
    gc.collect()
    torch.cuda.empty_cache()
    return out
