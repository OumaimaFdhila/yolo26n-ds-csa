"""Quick sanity & VRAM audit for Round 2A architectures."""
import sys, time
from pathlib import Path
sys.path.insert(0, "/content/research")

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode
from ultralytics import YOLO
import yolo26_ca as yca

DEVICE = torch.device("cuda:0")
WEIGHTS = Path("/content/weights/yolo26n.pt")
DATA_YAML = Path("/content/data/urban_mix/data.yaml")
VAL_IMGS = sorted(Path("/content/data/urban_mix/valid/images").iterdir())[:4]

rows = []
for name in ("base", "p2_par_csa", "hr_stem", "hr_csa", "hr_p6", "hr_p6_csa"):
    m = yca.build_model(name, WEIGHTS, nc=1).to(DEVICE).eval()
    det = m.model[-1]
    n_params = sum(p.numel() for p in m.parameters())
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(torch.zeros(1, 3, 640, 640, device=DEVICE))
    gf = fc.get_total_flops() / 1e9
    rows.append({
        "exp": name,
        "nl": det.nl,
        "strides": [int(s) for s in det.stride.tolist()],
        "c3": det.cv3[0][0][1].conv.out_channels,
        "params_M": round(n_params / 1e6, 3),
        "GFLOPs": round(gf, 2),
    })
    del m
    torch.cuda.empty_cache()

print("=== Round 2A Architecture Audit ===", flush=True)
print(pd.DataFrame(rows).set_index("exp").to_string(), flush=True)

print("\n=== 1-Epoch VRAM + Reload Smoke Test (batch=16) ===", flush=True)
for name in ("p2_par_csa", "hr_p6_csa"):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    y = YOLO(str(WEIGHTS))
    y.train(
        trainer=yca.make_trainer(name),
        data=str(DATA_YAML),
        epochs=1,
        batch=16,
        imgsz=640,
        optimizer="AdamW",
        lr0=0.001,
        seed=0,
        deterministic=True,
        workers=4,
        project="/content/sanity_r2",
        name=name,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    sec = time.time() - t0
    mem = torch.cuda.max_memory_allocated() / 1024**3
    mAP = y.trainer.metrics.get("metrics/mAP50-95(B)", 0.0)
    best = y.trainer.best
    y2 = YOLO(str(best))
    res = y2.predict(source=[str(p) for p in VAL_IMGS], imgsz=640, conf=0.001, nms=False, device=0, verbose=False)
    assert len(res) == len(VAL_IMGS)
    print(f"  PASS {name:12s} | {sec:.1f}s | peak={mem:.2f}GB | ep1_mAP={mAP:.4f} | reload OK", flush=True)
