"""Sanity & VRAM audit for Round 3A architectures (Dual-Stem DS-CSA & HR32-CSA + SA-Assign)."""
import sys, tarfile, time
from pathlib import Path

with tarfile.open("/content/research_pkg.tar.gz", "r:gz") as tf:
    tf.extractall("/content/research", filter="data")

for k in [k for k in sys.modules if k.startswith("yolo26_ca")]:
    del sys.modules[k]
sys.path.insert(0, "/content/research")

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode
from ultralytics import YOLO
import yolo26_ca as yca
from yolo26_ca.losses import ScaleAwareTaskAlignedAssigner

DEVICE = torch.device("cuda:0")
WEIGHTS = Path("/content/weights/yolo26n.pt")
DATA_YAML = Path("/content/data/urban_mix/data.yaml")
VAL_IMGS = sorted(Path("/content/data/urban_mix/valid/images").iterdir())[:4]

# 1. Verify AvgPool2d(1, 2) == Conv(s=2) mathematical identity
x_test = torch.randn(2, 3, 640, 640, device=DEVICE)
c_s2 = nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False).to(DEVICE).eval()
c_s1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False).to(DEVICE).eval()
c_s1.weight.data.copy_(c_s2.weight.data)
with torch.no_grad():
    diff_s = (nn.AvgPool2d(1, 2)(c_s1(x_test)) - c_s2(x_test)).abs().max().item()
print(f"Identity check AvgPool2d(1,2)(Conv_s1(x)) == Conv_s2(x): max|Δ| = {diff_s:.2e}", flush=True)
assert diff_s < 1e-5

# 2. Verify ScaleAwareTaskAlignedAssigner masks P2 for large boxes (>96^2) but NOT small boxes (<32^2)
assigner = ScaleAwareTaskAlignedAssigner(topk=10, num_classes=1, max_p2_side=96.0)
# Synthetic anchor centers for [4, 8, 16, 32] at 640x640 -> 34000 anchors (25600 P2 + 8400 P3-P5)
pts = []
for s in (4, 8, 16, 32):
    g = 640 // s
    yy, xx = torch.meshgrid(torch.arange(g, device=DEVICE) + 0.5, torch.arange(g, device=DEVICE) + 0.5, indexing="ij")
    pts.append(torch.stack([xx, yy], -1).reshape(-1, 2) * s)
anc_pts = torch.cat(pts, 0)
gt_boxes = torch.tensor([[[100.0, 100.0, 120.0, 120.0], [100.0, 100.0, 260.0, 260.0]]], device=DEVICE)  # 20x20 small, 160x160 large
mask_gt = torch.ones((1, 2, 1), device=DEVICE)
m_in = assigner.select_candidates_in_gts(anc_pts, gt_boxes, mask_gt)
p2_small = int(m_in[0, 0, :25600].sum().item())
p2_large = int(m_in[0, 1, :25600].sum().item())
p35_large = int(m_in[0, 1, 25600:].sum().item())
print(f"SA-Assign check: small_20x20 P2 anchors={p2_small} (>0) | large_160x160 P2 anchors={p2_large} (==0) | large P3-P5 anchors={p35_large} (>0)", flush=True)
assert p2_small > 0 and p2_large == 0 and p35_large > 0

# 3. Complexity audit
rows = []
for name in ("base", "ds_base", "ds_csa", "ds_csa_both", "hr32_csa"):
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

print("\n=== Round 3A Architecture Audit ===", flush=True)
print(pd.DataFrame(rows).set_index("exp").to_string(), flush=True)

# 4. 1-epoch smoke test + VRAM + reload round-trip
print("\n=== 1-Epoch VRAM + Reload Smoke Test (batch=16) ===", flush=True)
for name in ("ds_csa", "hr32_csa"):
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
        project="/content/sanity_r3",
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
print("\nALL ROUND 3A SANITY CHECKS PASSED!", flush=True)
