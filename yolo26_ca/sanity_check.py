"""Comprehensive sanity checks for all YOLO26 candidate architectures & SA-NWD loss."""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

import yolo26_ca as yca

DEVICE = torch.device("cuda:0")
WEIGHTS = Path("/content/weights/yolo26n.pt")
DATA_YAML = Path("/content/data/urban_mix/data.yaml")
VAL_DIR = Path("/content/data/urban_mix/valid/images")
SANITY = Path("/content/sanity_runs")


def flat(o):
    if torch.is_tensor(o):
        return [o]
    if isinstance(o, dict):
        return [t for v in o.values() for t in flat(v)]
    if isinstance(o, (list, tuple)):
        return [t for v in o for t in flat(v)]
    return []


def torch_gflops(model, imgsz=640):
    model = model.eval()
    p = next(model.parameters())
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(torch.zeros(1, 3, imgsz, imgsz, device=p.device))
    return fc.get_total_flops() / 1e9


def main():
    print("=== 1. Complexity & Architecture Audit ===")
    rows = []
    for name in ("base", "ca_l12l15", "spd_ca", "p2_surgical", "p2_csa", "p2_csa_full"):
        m = yca.build_model(name, WEIGHTS, nc=1).to(DEVICE).eval()
        det = m.model[-1]
        n_params = sum(p.numel() for p in m.parameters())
        gf = torch_gflops(m, 640)
        rows.append({
            "exp": name,
            "nl": det.nl,
            "strides": [int(s) for s in det.stride.tolist()],
            "in_ch": [b[0].conv.in_channels for b in det.cv2],
            "c3": det.cv3[0][0][1].conv.out_channels,
            "params_M": round(n_params / 1e6, 3),
            "GFLOPs": round(gf, 2),
        })
        del m
    df = pd.DataFrame(rows).set_index("exp")
    print(df.to_string())

    # Check surgical transfer stats
    from ultralytics.nn.tasks import DetectionModel
    m_p2 = DetectionModel(str(yca.models.get_p2_yaml_path()), nc=1, verbose=False)
    n_tr, n_src = yca.surgical_load_yolo26n_to_p2(m_p2, WEIGHTS)
    print(f"\nSurgical transfer P2 (nc=1): {n_tr} / {n_src} tensors transferred from yolo26n.pt")

    print("\n=== 2. Init Equivalence Check (3-head models vs stock yolo26n, nc=80) ===")
    lb = LetterBox((640, 640), auto=False)
    val_files = sorted(VAL_DIR.iterdir())[:4]
    xb = torch.from_numpy(
        np.stack([lb(image=np.array(Image.open(f).convert("RGB"))) for f in val_files])
    ).permute(0, 3, 1, 2).float().div(255).to(DEVICE)

    stock = YOLO(str(WEIGHTS)).model.to(DEVICE).eval()
    for name in ("ca_l12l15", "spd_ca"):
        m = copy.deepcopy(stock)
        yca.apply_mods(m, yca.EXPERIMENTS[name]["mods"])
        m.eval()
        for e2e in (True, False):
            stock.model[-1].end2end = e2e
            m.model[-1].end2end = e2e
            with torch.no_grad():
                diff = (flat(m(xb))[0] - flat(stock(xb))[0]).abs().max().item()
            print(f"  {name:12s} end2end={str(e2e):5s} max|Δ| = {diff:.2e}")
            assert diff == 0.0, f"Expected exact 0.0 diff at init for {name}"
    stock.model[-1].end2end = None

    print("\n=== 3. 1-Epoch Smoke Test + Checkpoint Round-Trip (spd_ca_nwd, p2_csa_nwd) ===")
    for name in ("spd_ca_nwd", "p2_csa_nwd"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        y = YOLO(str(WEIGHTS))
        y.train(
            trainer=yca.make_trainer(name),
            data=str(DATA_YAML),
            epochs=1,
            batch=32,
            imgsz=640,
            optimizer="AdamW",
            lr0=0.001,
            seed=0,
            deterministic=True,
            workers=4,
            project=str(SANITY),
            name=name,
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        sec = time.time() - t0
        mem = torch.cuda.max_memory_allocated() / 1024**3
        best = y.trainer.best
        ratios = yca.branch_ratios(y.trainer.ema.ema, xb)
        # Reload checkpoint round-trip
        y2 = YOLO(str(best))
        res = y2.predict(source=[str(f) for f in val_files], imgsz=640, conf=0.001, nms=False, device=0, verbose=False)
        assert len(res) == len(val_files)
        print(f"  PASS {name:12s} | {sec:.1f}s | peak={mem:.2f}GB | ratios={ {k: round(v,4) for k,v in ratios.items()} } | reloaded OK")

    print("\nALL SANITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
