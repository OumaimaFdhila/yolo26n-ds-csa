"""Architecture builders, surgical weight transfer, and custom Ultralytics trainer for YOLO26 experiments."""
from __future__ import annotations

import copy
from pathlib import Path
import torch
import torch.nn as nn
from ultralytics.models.yolo.detect import DetectionTrainer

from .losses import patch_sa_assigner, patch_sa_nwd_loss
from .modules import CrossAttnConcat, PooledCrossAttnConcat, SPDP2CrossAttnConcat

YAML_P2_C64 = """# YOLO26-P2 with full-width P2 output (64ch at n-scale)
nc: 80
end2end: True
reg_max: 1
scales:
  n: [0.50, 0.25, 1024]
  s: [0.50, 0.50, 1024]
  m: [0.50, 1.00, 512]
  l: [1.00, 1.00, 512]
  x: [1.00, 1.50, 512]

backbone:
  - [-1, 1, Conv, [64, 3, 2]]           # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]]          # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]   # 2-P2/4 (64ch)
  - [-1, 1, Conv, [256, 3, 2]]          # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]   # 4-P3/8 (128ch)
  - [-1, 1, Conv, [512, 3, 2]]          # 5-P4/16
  - [-1, 2, C3k2, [512, True]]          # 6-P4/16 (128ch)
  - [-1, 1, Conv, [1024, 3, 2]]         # 7-P5/32
  - [-1, 2, C3k2, [1024, True]]         # 8-P5/32 (256ch)
  - [-1, 1, SPPF, [1024, 5, 3, True]]   # 9
  - [-1, 2, C2PSA, [1024]]              # 10 (256ch)

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 11
  - [[-1, 6], 1, Concat, [1]]                  # 12
  - [-1, 2, C3k2, [512, True]]                 # 13
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 14
  - [[-1, 4], 1, Concat, [1]]                  # 15
  - [-1, 2, C3k2, [256, True]]                 # 16
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 17
  - [[-1, 2], 1, Concat, [1]]                  # 18
  - [-1, 2, C3k2, [256, True]]                 # 19 (P2/4)
  - [-1, 1, Conv, [256, 3, 2]]                 # 20
  - [[-1, 16], 1, Concat, [1]]                 # 21
  - [-1, 2, C3k2, [256, True]]                 # 22 (P3/8)
  - [-1, 1, Conv, [256, 3, 2]]                 # 23 == stock L17
  - [[-1, 13], 1, Concat, [1]]                 # 24 == stock L18
  - [-1, 2, C3k2, [512, True]]                 # 25 == stock L19
  - [-1, 1, Conv, [512, 3, 2]]                 # 26 == stock L20
  - [[-1, 10], 1, Concat, [1]]                 # 27 == stock L21
  - [-1, 1, C3k2, [1024, True, 0.5, True]]     # 28 == stock L22
  - [[19, 22, 25, 28], 1, Detect, [nc]]        # 29
"""

YAML_P2_PAR = """# YOLO26-P2 Parallel Side-Branch: L0..L22 are 100% identical in series to pretrained YOLO26n!
nc: 80
end2end: True
reg_max: 1
scales:
  n: [0.50, 0.25, 1024]
  s: [0.50, 0.50, 1024]
  m: [0.50, 1.00, 512]
  l: [1.00, 1.00, 512]
  x: [1.00, 1.50, 512]

backbone:
  - [-1, 1, Conv, [64, 3, 2]]           # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]]          # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]   # 2-P2/4 (64ch)
  - [-1, 1, Conv, [256, 3, 2]]          # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]   # 4-P3/8 (128ch)
  - [-1, 1, Conv, [512, 3, 2]]          # 5-P4/16
  - [-1, 2, C3k2, [512, True]]          # 6-P4/16 (128ch)
  - [-1, 1, Conv, [1024, 3, 2]]         # 7-P5/32
  - [-1, 2, C3k2, [1024, True]]         # 8-P5/32 (256ch)
  - [-1, 1, SPPF, [1024, 5, 3, True]]   # 9
  - [-1, 2, C2PSA, [1024]]              # 10 (256ch)

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 11
  - [[-1, 6], 1, Concat, [1]]                  # 12
  - [-1, 2, C3k2, [512, True]]                 # 13
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 14
  - [[-1, 4], 1, Concat, [1]]                  # 15
  - [-1, 2, C3k2, [256, True]]                 # 16: untouched pretrained P3/8
  - [-1, 1, Conv, [256, 3, 2]]                 # 17: untouched pretrained
  - [[-1, 13], 1, Concat, [1]]                 # 18
  - [-1, 2, C3k2, [512, True]]                 # 19: untouched pretrained P4/16
  - [-1, 1, Conv, [512, 3, 2]]                 # 20: untouched pretrained
  - [[-1, 10], 1, Concat, [1]]                 # 21
  - [-1, 1, C3k2, [1024, True, 0.5, True]]     # 22: untouched pretrained P5/32 + PSA

  # Parallel P2/4 side-branch (does NOT disrupt L16->L19->L22!)
  - [16, 1, nn.Upsample, [None, 2, "nearest"]] # 23
  - [[-1, 2], 1, Concat, [1]]                  # 24: cat P2 skip (160x160)
  - [-1, 2, C3k2, [256, True]]                 # 25: P2/4 output (64ch)

  - [[25, 16, 19, 22], 1, Detect, [nc]]        # 26: Detect(P2, P3, P4, P5)
"""

YAML_HR_STEM = """# YOLO26-HR: Stride-1 Stem (zero stem pixel loss!) -> deep pretrained [4, 8, 16] heads
nc: 80
end2end: True
reg_max: 1
scales:
  n: [0.50, 0.25, 1024]
  s: [0.50, 0.50, 1024]
  m: [0.50, 1.00, 512]
  l: [1.00, 1.00, 512]
  x: [1.00, 1.50, 512]

backbone:
  - [-1, 1, Conv, [64, 3, 1]]           # 0: STRIDE-1 STEM (640x640, exact shape match with yolo26n!)
  - [-1, 1, Conv, [128, 3, 2]]          # 1-P1/2 (320x320)
  - [-1, 2, C3k2, [256, False, 0.25]]   # 2
  - [-1, 1, Conv, [256, 3, 2]]          # 3-P2/4 (160x160)
  - [-1, 2, C3k2, [512, False, 0.25]]   # 4-P2/4 (160x160, 128ch)
  - [-1, 1, Conv, [512, 3, 2]]          # 5-P3/8 (80x80)
  - [-1, 2, C3k2, [512, True]]          # 6-P3/8 (80x80, 128ch)
  - [-1, 1, Conv, [1024, 3, 2]]         # 7-P4/16 (40x40)
  - [-1, 2, C3k2, [1024, True]]         # 8-P4/16 (40x40, 256ch)
  - [-1, 1, SPPF, [1024, 5, 3, True]]   # 9
  - [-1, 2, C2PSA, [1024]]              # 10 (40x40, 256ch)

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 11
  - [[-1, 6], 1, Concat, [1]]                  # 12
  - [-1, 2, C3k2, [512, True]]                 # 13
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 14
  - [[-1, 4], 1, Concat, [1]]                  # 15
  - [-1, 2, C3k2, [256, True]]                 # 16: stride 4 (160x160)
  - [-1, 1, Conv, [256, 3, 2]]                 # 17
  - [[-1, 13], 1, Concat, [1]]                 # 18
  - [-1, 2, C3k2, [512, True]]                 # 19: stride 8 (80x80)
  - [-1, 1, Conv, [512, 3, 2]]                 # 20
  - [[-1, 10], 1, Concat, [1]]                 # 21
  - [-1, 1, C3k2, [1024, True, 0.5, True]]     # 22: stride 16 (40x40 + PSA)
  - [[16, 19, 22], 1, Detect, [nc]]            # 23: Detect(4, 8, 16)
"""

YAML_HR_P6 = """# YOLO26-HR-P6: Stride-1 Stem + Full 4-Scale [4, 8, 16, 32] (100% COCO-pretrained across all 4 heads!)
nc: 80
end2end: True
reg_max: 1
scales:
  n: [0.50, 0.25, 1024]
  s: [0.50, 0.50, 1024]
  m: [0.50, 1.00, 512]
  l: [1.00, 1.00, 512]
  x: [1.00, 1.50, 512]

backbone:
  - [-1, 1, Conv, [64, 3, 1]]           # 0: STRIDE-1 STEM (640x640)
  - [-1, 1, Conv, [128, 3, 2]]          # 1-P1/2 (320x320)
  - [-1, 2, C3k2, [256, False, 0.25]]   # 2
  - [-1, 1, Conv, [256, 3, 2]]          # 3-P2/4 (160x160)
  - [-1, 2, C3k2, [512, False, 0.25]]   # 4-P2/4 (160x160, 128ch)
  - [-1, 1, Conv, [512, 3, 2]]          # 5-P3/8 (80x80)
  - [-1, 2, C3k2, [512, True]]          # 6-P3/8 (80x80, 128ch)
  - [-1, 1, Conv, [1024, 3, 2]]         # 7-P4/16 (40x40)
  - [-1, 2, C3k2, [1024, True]]         # 8-P4/16 (40x40, 256ch)
  - [-1, 1, SPPF, [1024, 5, 3, True]]   # 9
  - [-1, 2, C2PSA, [1024]]              # 10 (40x40, 256ch)

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 11
  - [[-1, 6], 1, Concat, [1]]                  # 12
  - [-1, 2, C3k2, [512, True]]                 # 13
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 14
  - [[-1, 4], 1, Concat, [1]]                  # 15
  - [-1, 2, C3k2, [256, True]]                 # 16: stride 4 (160x160)
  - [-1, 1, Conv, [256, 3, 2]]                 # 17
  - [[-1, 13], 1, Concat, [1]]                 # 18
  - [-1, 2, C3k2, [512, True]]                 # 19: stride 8 (80x80)
  - [-1, 1, Conv, [512, 3, 2]]                 # 20
  - [[-1, 10], 1, Concat, [1]]                 # 21
  - [-1, 1, C3k2, [1024, True, 0.5, True]]     # 22: stride 16 (40x40 + PSA)

  # Dedicated Stride-32 Large-Object Global Head (warm-started from L22 + Detect[2]!)
  - [22, 1, Conv, [1024, 3, 2]]                # 23: (40->20, 256ch)
  - [-1, 1, C3k2, [1024, True, 0.5, True]]     # 24: stride 32 (20x20, 256ch + PSA)

  - [[16, 19, 22, 24], 1, Detect, [nc]]        # 25: Detect(4, 8, 16, 32)
"""

YAML_DS = """# YOLO26-DS-CSA: Dual-Stem Cross-Scale Attention (100% untouched stride-32 trunk + deep stride-4 fine branch!)
nc: 80
end2end: True
reg_max: 1
scales:
  n: [0.50, 0.25, 1024]
  s: [0.50, 0.50, 1024]
  m: [0.50, 1.00, 512]
  l: [1.00, 1.00, 512]
  x: [1.00, 1.50, 512]

backbone:
  - [-1, 1, Conv, [64, 3, 1]]           # 0: stride-1 stem (640x640, 16ch) <- stock L0
  - [-1, 1, nn.AvgPool2d, [1, 2]]       # 1: exact x[:,:,::2,::2] == stock L0(s=2) output (320x320, 16ch)!
  - [-1, 1, Conv, [128, 3, 2]]          # 2: <- stock L1
  - [-1, 2, C3k2, [256, False, 0.25]]   # 3: <- stock L2
  - [-1, 1, Conv, [256, 3, 2]]          # 4: <- stock L3
  - [-1, 2, C3k2, [512, False, 0.25]]   # 5: <- stock L4 (P3_std, 80x80, 128ch)
  - [-1, 1, Conv, [512, 3, 2]]          # 6: <- stock L5
  - [-1, 2, C3k2, [512, True]]          # 7: <- stock L6 (P4_std, 40x40, 128ch)
  - [-1, 1, Conv, [1024, 3, 2]]         # 8: <- stock L7
  - [-1, 2, C3k2, [1024, True]]         # 9: <- stock L8
  - [-1, 1, SPPF, [1024, 5, 3, True]]   # 10: <- stock L9 (TRUE stride-32 SPPF, 20x20!)
  - [-1, 2, C2PSA, [1024]]              # 11: <- stock L10 (TRUE stride-32 C2PSA, 20x20, 256ch!)

head:
  # Exact untouched stock YOLO26n neck (L12..L23 == stock L11..L22!)
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 12
  - [[-1, 7], 1, Concat, [1]]                  # 13
  - [-1, 2, C3k2, [512, True]]                 # 14 (40x40, 128ch)
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 15
  - [[-1, 5], 1, Concat, [1]]                  # 16: P3/8 fusion (optional CrossAttn Q=5, K/V=11)
  - [-1, 2, C3k2, [256, True]]                 # 17: H3/8 (80x80, 64ch)
  - [-1, 1, Conv, [256, 3, 2]]                 # 18
  - [[-1, 14], 1, Concat, [1]]                 # 19
  - [-1, 2, C3k2, [512, True]]                 # 20: H4/16 (40x40, 128ch)
  - [-1, 1, Conv, [512, 3, 2]]                 # 21
  - [[-1, 11], 1, Concat, [1]]                 # 22
  - [-1, 1, C3k2, [1024, True, 0.5, True]]     # 23: H5/32 + PSA (20x20, 256ch — untouched large-object trunk!)

  # Dedicated Pretrained Fine Branch (L0_hr -> L1_hr..L4_hr, +0.075M params, init from stock L1..L4!)
  - [0, 1, Conv, [128, 3, 2]]                  # 24: (320x320, 32ch) <- stock L1
  - [-1, 2, C3k2, [256, False, 0.25]]          # 25: (320x320, 64ch) <- stock L2
  - [-1, 1, Conv, [256, 3, 2]]                 # 26: (160x160, 64ch) <- stock L3
  - [-1, 2, C3k2, [512, False, 0.25]]          # 27: (160x160, 128ch) <- stock L4 (DEEP STRIDE-4!)

  # Cross-Scale Attention Fusion for P2/4 (Q=L27 deep stride-4, K/V=L11 true stride-32 C2PSA!)
  - [17, 1, nn.Upsample, [None, 2, "nearest"]] # 28: (160x160, 64ch)
  - [-1, 1, Conv, [512, 1, 1]]                 # 29: (160x160, 128ch)
  - [[-1, 27], 1, Concat, [1]]                 # 30: Concat(U=29, X=27) -> PooledCrossAttnConcat(Q=27, K/V=11)
  - [-1, 2, C3k2, [256, True]]                 # 31: H2/4 (160x160, 64ch) <- warm-started from stock L16!

  - [[31, 17, 20, 23], 1, Detect, [nc]]        # 32: Detect(H2/4, H3/8, H4/16, H5/32)
"""

YAML_HR32 = """# YOLO26-HR32-CSA: Unified 5-Stage Backbone with Stride-1 Stem AND True Stride-32 SPPF+C2PSA
nc: 80
end2end: True
reg_max: 1
scales:
  n: [0.50, 0.25, 1024]
  s: [0.50, 0.50, 1024]
  m: [0.50, 1.00, 512]
  l: [1.00, 1.00, 512]
  x: [1.00, 1.50, 512]

backbone:
  - [-1, 1, Conv, [64, 3, 1]]           # 0: stride-1 stem (640x640, 16ch)
  - [-1, 1, Conv, [128, 3, 2]]          # 1: (320x320, 32ch)
  - [-1, 2, C3k2, [256, False, 0.25]]   # 2: (320x320, 64ch)
  - [-1, 1, Conv, [256, 3, 2]]          # 3: (160x160, 64ch)
  - [-1, 2, C3k2, [512, False, 0.25]]   # 4: (160x160, 128ch) P2/4
  - [-1, 1, Conv, [512, 3, 2]]          # 5: (80x80, 128ch)
  - [-1, 2, C3k2, [512, True]]          # 6: (80x80, 128ch) P3/8
  - [-1, 1, Conv, [1024, 3, 2]]         # 7: (40x40, 256ch)
  - [-1, 2, C3k2, [1024, True]]         # 8: (40x40, 256ch) P4/16
  - [-1, 1, Conv, [1024, 3, 2]]         # 9: (20x20, 256ch) stride-32 downsample!
  - [-1, 1, SPPF, [1024, 5, 3, True]]   # 10: (20x20, 256ch) TRUE stride-32 SPPF!
  - [-1, 2, C2PSA, [1024]]              # 11: (20x20, 256ch) TRUE stride-32 C2PSA!

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 12: 20->40 (256ch)
  - [[-1, 8], 1, Concat, [1]]                  # 13: 512ch
  - [-1, 2, C3k2, [512, True]]                 # 14: 40x40, 128ch
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 15: 40->80 (128ch)
  - [[-1, 6], 1, Concat, [1]]                  # 16: 256ch
  - [-1, 2, C3k2, [512, True]]                 # 17: 80x80, 128ch
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 18: 80->160 (128ch)
  - [[-1, 4], 1, Concat, [1]]                  # 19: 256ch -> PooledCrossAttnConcat(Q=4, K/V=11)
  - [-1, 2, C3k2, [256, True]]                 # 20: 160x160, 64ch (P2/4 <- stock L16)
  - [-1, 1, Conv, [256, 3, 2]]                 # 21: 160->80 (64ch <- stock L17)
  - [[-1, 17], 1, Concat, [1]]                 # 22: 192ch
  - [-1, 2, C3k2, [512, True]]                 # 23: 80x80, 128ch (P3/8 <- stock L19)
  - [-1, 1, Conv, [512, 3, 2]]                 # 24: 80->40 (128ch <- stock L20)
  - [[-1, 14], 1, Concat, [1]]                 # 25: 256ch
  - [-1, 2, C3k2, [512, True]]                 # 26: 40x40, 128ch (P4/16)
  - [-1, 1, Conv, [512, 3, 2]]                 # 27: 40->20 (128ch)
  - [[-1, 11], 1, Concat, [1]]                 # 28: 384ch (== stock L21)
  - [-1, 1, C3k2, [1024, True, 0.5, True]]     # 29: 20x20, 256ch (P5/32 + PSA <- stock L22!)
  - [[20, 23, 26, 29], 1, Detect, [nc]]        # 30: Detect(4, 8, 16, 32)
"""

YAML_REGISTRY = {
    "p2_c64": ("yolo26n-p2-c64.yaml", YAML_P2_C64),
    "p2_par": ("yolo26n-p2-par.yaml", YAML_P2_PAR),
    "hr_stem": ("yolo26n-hr-stem.yaml", YAML_HR_STEM),
    "hr_p6": ("yolo26n-hr-p6.yaml", YAML_HR_P6),
    "ds": ("yolo26n-ds.yaml", YAML_DS),
    "hr32": ("yolo26n-hr32.yaml", YAML_HR32),
}


def get_yaml_path(arch_key: str) -> Path:
    fname, content = YAML_REGISTRY[arch_key]
    p = Path(__file__).resolve().parent / fname
    p.write_text(content)
    return p


def get_p2_yaml_path() -> Path:
    return get_yaml_path("p2_c64")


EXPERIMENTS: dict[str, dict] = {
    "base": {
        "arch": "stock",
        "mods": [],
        "nwd": None,
        "desc": "Stock YOLO26n baseline (3-head P3/P4/P5, strides 8/16/32)",
    },
    "ca_l12l15": {
        "arch": "stock",
        "mods": [("ca", 12, 6, 10, 0.0), ("ca", 15, 4, 10, 0.0)],
        "nwd": None,
        "desc": "3-head + CrossAttnConcat at L12 & L15",
    },
    "spd_ca": {
        "arch": "stock",
        "mods": [("ca", 12, 6, 10, 0.0), ("spd_ca", 15, 4, 10, 2)],
        "nwd": None,
        "desc": "3-head + CrossAttn(L12) + Lossless SPD(P2)->P3 & CrossAttn(L15)",
    },
    "spd_ca_nwd": {
        "arch": "stock",
        "mods": [("ca", 12, 6, 10, 0.0), ("spd_ca", 15, 4, 10, 2)],
        "nwd": {"alpha_max": 0.5, "constant": 12.8, "scale_sigma": 32.0, "small_weight_boost": 0.0},
        "desc": "spd_ca + Size-Adaptive NWD Loss",
    },
    "p2_surgical": {
        "arch": "p2_c64",
        "mods": [],
        "nwd": None,
        "desc": "4-head serial P2 (c3=80 surgical transfer)",
    },
    "p2_csa": {
        "arch": "p2_c64",
        "mods": [("ca", 15, 4, 10, 0.1), ("pooled_ca", 18, 2, 10, 10, 0.1)],
        "nwd": None,
        "desc": "4-head serial P2 + CrossAttn(L15, L18)",
    },
    "p2_csa_nwd": {
        "arch": "p2_c64",
        "mods": [("ca", 15, 4, 10, 0.0), ("pooled_ca", 18, 2, 10, 10, 0.0)],
        "nwd": {"alpha_max": 0.5, "constant": 12.8, "scale_sigma": 32.0, "small_weight_boost": 0.0},
        "desc": "4-head serial P2 + CrossAttn(L15, L18) + SA-NWD",
    },
    # --- ROUND 2A ARCHITECTURES ---
    "p2_par_csa": {
        "arch": "p2_par",
        "mods": [("ca", 15, 4, 10, 0.1), ("pooled_ca", 24, 2, 10, 10, 0.1)],
        "nwd": None,
        "desc": "Parallel P2 side-branch (unbroken pretrained P3/P4/P5 trunk!) + regularized CrossAttn(L15, L24)",
    },
    "hr_stem": {
        "arch": "hr_stem",
        "mods": [],
        "nwd": None,
        "desc": "High-Res Stride-1 Stem YOLO26n (deep pretrained [4, 8, 16] heads, 2.53M params)",
    },
    "hr_csa": {
        "arch": "hr_stem",
        "mods": [("pooled_ca", 15, 4, 10, 10, 0.1)],
        "nwd": None,
        "desc": "High-Res Stride-1 Stem + Dual-Pooled Cross-Scale Attention at L15 (stride-4 <- global P5)",
    },
    "hr_p6": {
        "arch": "hr_p6",
        "mods": [],
        "nwd": None,
        "desc": "High-Res Stride-1 Stem + Stride-32 P5-Large Head ([4, 8, 16, 32], all 4 heads COCO-pretrained)",
    },
    "hr_p6_csa": {
        "arch": "hr_p6",
        "mods": [("pooled_ca", 15, 4, 10, 10, 0.1)],
        "nwd": None,
        "desc": "HR Stride-1 Stem + Stride-32 Large Head + Dual-Pooled Cross-Scale Attention at L15 ([4, 8, 16, 32])",
    },
    "hr_p6_csa2": {
        "arch": "hr_p6",
        "mods": [("pooled_ca", 12, 6, 10, 10, 0.1), ("pooled_ca", 15, 4, 10, 10, 0.1)],
        "nwd": None,
        "desc": "HR Stride-1 Stem + Stride-32 Large Head + Cross-Scale Attention at L12 & L15",
    },
    # --- ROUND 3A ARCHITECTURES (Solving BOTH AP_small +5-7 AND AP_large >= base!) ---
    "ds_base": {
        "arch": "ds",
        "mods": [],
        "nwd": None,
        "sa_assign": 96.0,
        "desc": "Dual-Stem (untouched stride-32 trunk + deep stride-4 fine branch) + SA-Assign (NO CSA ablation)",
    },
    "ds_csa": {
        "arch": "ds",
        "mods": [("pooled_ca", 30, 27, 11, 10, 0.1)],
        "nwd": None,
        "sa_assign": 96.0,
        "desc": "Dual-Stem + Dual-Pooled Cross-Scale Attention (P2/4 <- true stride-32 P5) + SA-Assign",
    },
    "ds_csa_both": {
        "arch": "ds",
        "mods": [("ca", 16, 5, 11, 0.1), ("pooled_ca", 30, 27, 11, 10, 0.1)],
        "nwd": None,
        "sa_assign": 96.0,
        "desc": "Dual-Stem + Cross-Scale Attention at BOTH P3/8 (L16) & P2/4 (L30) + SA-Assign",
    },
    "hr32_csa": {
        "arch": "hr32",
        "mods": [("pooled_ca", 19, 4, 11, 10, 0.1)],
        "nwd": None,
        "sa_assign": 96.0,
        "desc": "Unified 5-Stage Stride-32 Backbone (true 20x20 SPPF+C2PSA) + Cross-Scale Attention + SA-Assign",
    },
    # --- ROUND 3B ARCHITECTURES (Fixed E2ELoss topk2=1 + Scale-Aware P2 <= 64px protecting medium & large!) ---
    "ds_base_s64": {
        "arch": "ds",
        "mods": [],
        "nwd": None,
        "sa_assign": 64.0,
        "desc": "Dual-Stem + Fixed SA-Assign(64px) (NO Cross-Scale Attention ablation)",
    },
    "ds_csa_s64": {
        "arch": "ds",
        "mods": [("pooled_ca", 30, 27, 11, 10, 0.1)],
        "nwd": None,
        "sa_assign": 64.0,
        "desc": "Dual-Stem + Dual-Pooled Cross-Scale Attention at P2/4 (L30) + Fixed SA-Assign(64px)",
    },
    "ds_csa_both_s64": {
        "arch": "ds",
        "mods": [("ca", 16, 5, 11, 0.1), ("pooled_ca", 30, 27, 11, 10, 0.1)],
        "nwd": None,
        "sa_assign": 64.0,
        "desc": "Dual-Stem + Cross-Scale Attention at P3/8 (L16) & P2/4 (L30) + Fixed SA-Assign(64px)",
    },
    "ds_csa_all_s64": {
        "arch": "ds",
        "mods": [("ca", 13, 7, 11, 0.1), ("ca", 16, 5, 11, 0.1), ("pooled_ca", 30, 27, 11, 10, 0.1)],
        "nwd": None,
        "sa_assign": 64.0,
        "desc": "Dual-Stem + Full Top-Down Cross-Scale Attention at P4(L13), P3(L16), P2(L30) + Fixed SA-Assign(64px)",
    },
}


@torch.no_grad()
def _layer_channels(model, imgsz: int = 640) -> dict[int, int]:
    ch: dict[int, int] = {}
    hooks = []
    for m in model.model:
        hooks.append(
            m.register_forward_hook(
                lambda mod, inp, out, idx=m.i: ch.__setitem__(idx, out.shape[1]) if torch.is_tensor(out) else None
            )
        )
    was_training = model.training
    p = next(model.parameters())
    model.eval()(torch.zeros(1, 3, imgsz, imgsz, device=p.device, dtype=p.dtype))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return ch


def apply_mods(model, mods: list[tuple], heads: int = 4):
    """Replace selected Concat layers in-place with CrossAttn / PooledCrossAttn / SPDP2CrossAttn."""
    if not mods:
        model.ca_mods = []
        return model
    ch = _layer_channels(model)
    p = next(model.parameters())
    for spec in mods:
        kind = spec[0]
        if kind == "ca":
            _, i, q, z = spec[:4]
            drop = spec[4] if len(spec) > 4 else 0.0
            old = model.model[i]
            assert type(old).__name__ == "Concat" and old.f == [-1, q], f"L{i} mismatch: {type(old)} {old.f}"
            new = CrossAttnConcat(ch[i - 1], ch[q], ch[z], heads=heads, kv_pool=0, use_norm=True, drop=drop).to(p.device)
            new.i, new.f, new.type = i, [-1, q, z], "CrossAttnConcat"
            extra_saves = {q, z}
        elif kind == "pooled_ca":
            _, i, q, z, kpool = spec[:5]
            drop = spec[5] if len(spec) > 5 else 0.0
            old = model.model[i]
            assert type(old).__name__ == "Concat" and old.f == [-1, q], f"L{i} mismatch: {type(old)} {old.f}"
            new = PooledCrossAttnConcat(ch[i - 1], ch[q], ch[z], heads=heads, kv_pool=kpool, drop=drop).to(p.device)
            new.i, new.f, new.type = i, [-1, q, z], "PooledCrossAttnConcat"
            extra_saves = {q, z}
        elif kind == "spd_ca":
            _, i, q, z, p2_idx = spec[:5]
            old = model.model[i]
            assert type(old).__name__ == "Concat" and old.f == [-1, q], f"L{i} mismatch: {type(old)} {old.f}"
            new = SPDP2CrossAttnConcat(ch[i - 1], ch[q], ch[z], ch[p2_idx], heads=heads).to(p.device)
            new.i, new.f, new.type = i, [-1, q, z, p2_idx], "SPDP2CrossAttnConcat"
            extra_saves = {q, z, p2_idx}
        else:
            raise ValueError(f"Unknown mod kind: {kind}")
        new.np = sum(t.numel() for t in new.parameters())
        model.model[i] = new
        model.save = sorted(set(model.save) | extra_saves)
    model.ca_mods = list(mods)
    return model


def _extract_source_model(weights):
    if hasattr(weights, "model") and hasattr(weights, "state_dict"):
        return weights
    if isinstance(weights, dict):
        m = weights.get("ema") or weights.get("model")
        if hasattr(m, "state_dict"):
            return m
        return None
    ckpt = torch.load(str(weights), map_location="cpu", weights_only=False)
    m = ckpt.get("ema") or ckpt.get("model")
    return m if hasattr(m, "state_dict") else None


def _remap_detect_cv3_to_c3(src_det, dst_det, dst_to_src_branch: dict[int, int], dev):
    """Preserve COCO pretrained c3=80 intermediate cv3/one2one_cv3 blocks across Detect head branches."""
    for attr in ("cv3", "one2one_cv3"):
        if hasattr(src_det, attr) and hasattr(dst_det, attr):
            s_list = getattr(src_det, attr)
            d_list = getattr(dst_det, attr)
            for dj, sj in dst_to_src_branch.items():
                c3_src = s_list[sj][0][1].conv.out_channels
                c3_dst = d_list[dj][0][1].conv.out_channels
                if c3_src != c3_dst:
                    d_list[dj][0] = copy.deepcopy(s_list[sj][0]).float().to(dev)
                    d_list[dj][1] = copy.deepcopy(s_list[sj][1]).float().to(dev)
                    old_last = d_list[dj][2]
                    new_last = nn.Conv2d(c3_src, dst_det.nc, 1).to(dev)
                    new_last.bias.data.copy_(old_last.bias.data)
                    d_list[dj][2] = new_last


def surgical_load_weights(model, arch: str, stock_weights) -> tuple[int, int]:
    """Surgically transfer 100% of compatible pretrained yolo26n.pt weights into any custom architecture."""
    if arch in ("stock", "hr_stem"):
        model.load(stock_weights)
        return len(model.state_dict()), len(model.state_dict())

    src_model = _extract_source_model(stock_weights)
    assert src_model is not None, "Could not extract source model from weights"
    src_sd = src_model.float().state_dict()
    dst_det_idx = len(model.model) - 1

    # If loading an already-trained checkpoint of the exact same arch, direct load
    if len(src_model.model) == len(model.model):
        dst_sd = model.state_dict()
        matched = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
        model.load_state_dict(matched, strict=False)
        return len(matched), len(src_sd)

    dev = next(model.parameters()).device
    src_det = src_model.model[23]
    dst_det = model.model[dst_det_idx]

    if arch == "p2_c64":
        # Detect branches [0,1,2,3] <- src [0,0,1,2]
        branch_map = {0: 0, 1: 0, 2: 1, 3: 2}
        layer_map = {i: [i] for i in range(17)}
        for i in range(17, 23):
            layer_map[i] = [i + 6]
    elif arch == "p2_par":
        # L0..L22 exact 1-to-1! Detect branches [0,1,2,3] <- src [0,0,1,2]
        branch_map = {0: 0, 1: 0, 2: 1, 3: 2}
        layer_map = {i: [i] for i in range(23)}
    elif arch == "hr_p6":
        # L0..L22 exact 1-to-1, PLUS warm-start L24 from L22! Detect branches [0,1,2,3] <- src [0,1,2,2]
        branch_map = {0: 0, 1: 1, 2: 2, 3: 2}
        layer_map = {i: [i] for i in range(23)}
        layer_map[22] = [22, 24]
    elif arch == "ds":
        # L0 -> 0; coarse trunk stock L1..L22 -> L2..L23; fine branch stock L1..L4 -> L24..L27; stock L16 -> L31!
        branch_map = {0: 0, 1: 0, 2: 1, 3: 2}
        layer_map = {0: [0]}
        for i in range(1, 23):
            layer_map[i] = [i + 1]
        for i, dst_i in ((1, 24), (2, 25), (3, 26), (4, 27), (16, 31)):
            layer_map[i].append(dst_i)
    elif arch == "hr32":
        # L0..L8 -> L0..L8; stock L9..L10 -> L10..L11; stock L16 -> L20; L17 -> L21; L19 -> L23; L20 -> L24; L22 -> L29!
        branch_map = {0: 0, 1: 1, 2: 1, 3: 2}
        layer_map = {i: [i] for i in range(9)}
        layer_map[9] = [10]
        layer_map[10] = [11]
        layer_map[16] = [20]
        layer_map[17] = [21]
        layer_map[19] = [23]
        layer_map[20] = [24]
        layer_map[22] = [29]
    else:
        raise ValueError(f"Unknown arch: {arch}")

    _remap_detect_cv3_to_c3(src_det, dst_det, branch_map, dev)
    dst_sd = model.state_dict()
    mapped: dict[str, torch.Tensor] = {}

    for k, v in src_sd.items():
        if not k.startswith("model."):
            continue
        parts = k.split(".")
        idx = int(parts[1])
        rest = ".".join(parts[2:])

        if idx in layer_map:
            for ti in layer_map[idx]:
                tk = f"model.{ti}.{rest}"
                if tk in dst_sd and dst_sd[tk].shape == v.shape:
                    mapped[tk] = v.clone()
        elif idx == 23 and len(parts) >= 4:
            branch = parts[2]
            if branch in ("cv2", "cv3", "one2one_cv2", "one2one_cv3") and parts[3].isdigit():
                sj = int(parts[3])
                tail = ".".join(parts[4:])
                for dj, mapped_sj in branch_map.items():
                    if mapped_sj == sj:
                        tk = f"model.{dst_det_idx}.{branch}.{dj}.{tail}"
                        if tk in dst_sd and dst_sd[tk].shape == v.shape:
                            mapped[tk] = v.clone()

    model.load_state_dict(mapped, strict=False)
    return len(mapped), len(src_sd)


def surgical_load_yolo26n_to_p2(p2_model, stock_weights) -> tuple[int, int]:
    return surgical_load_weights(p2_model, "p2_c64", stock_weights)


def ca_layers(model) -> list:
    return [m for m in model.model if isinstance(m, (CrossAttnConcat, PooledCrossAttnConcat, SPDP2CrossAttnConcat))]


@torch.no_grad()
def branch_ratios(model, x: torch.Tensor) -> dict[str, float]:
    cas = ca_layers(model)
    if not cas:
        return {}
    for m in cas:
        m.record = True
    was_training = model.training
    p = next(model.parameters())
    model.eval()(x.to(p.device, p.dtype))
    model.train(was_training)
    out = {}
    for m in cas:
        m.record = False
        out[f"L{m.i}"] = float(getattr(m, "last_ratio", 0.0))
        if isinstance(m, SPDP2CrossAttnConcat):
            out[f"L{m.i}_spd"] = float(getattr(m, "last_spd_ratio", 0.0))
    return out


def build_model(exp_name: str, stock_weights: str | Path, nc: int = 1):
    """Build a standalone DetectionModel for sanity checks & complexity measurement."""
    from ultralytics.nn.tasks import DetectionModel

    spec = EXPERIMENTS[exp_name]
    arch = spec["arch"]
    cfg_path = "yolo26n.yaml" if arch == "stock" else str(get_yaml_path(arch))
    m = DetectionModel(cfg_path, nc=nc, verbose=False)
    apply_mods(m, spec["mods"])
    surgical_load_weights(m, arch, torch.load(str(stock_weights), map_location="cpu", weights_only=False))
    return m


def make_trainer(exp_name: str):
    """Create a DetectionTrainer subclass configured for `exp_name`."""
    spec = EXPERIMENTS[exp_name]
    arch = spec["arch"]
    mods = list(spec["mods"])
    nwd_cfg = spec["nwd"]
    sa_assign = spec.get("sa_assign", None)
    custom_yaml = None if arch == "stock" else str(get_yaml_path(arch))

    class ExpTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            use_cfg = custom_yaml if custom_yaml is not None else cfg
            model = super().get_model(cfg=use_cfg, weights=None, verbose=False)
            apply_mods(model, mods)
            if weights:
                n_tr, n_src = surgical_load_weights(model, arch, weights)
                print(f"[{exp_name}] surgical weight transfer ({arch}): {n_tr}/{n_src} tensors loaded.")
            return model

        def _setup_train(self):
            super()._setup_train()
            if nwd_cfg is not None or sa_assign is not None:
                if getattr(self.model, "criterion", None) is None:
                    self.model.criterion = self.model.init_criterion()
            if nwd_cfg is not None:
                patch_sa_nwd_loss(self.model.criterion, **nwd_cfg)
                print(f"[{exp_name}] Patched E2EDetectLoss with SizeAdaptiveNWDLoss: {nwd_cfg}")
            if sa_assign is not None:
                patch_sa_assigner(self.model.criterion, max_p2_side=sa_assign)
                print(f"[{exp_name}] Patched E2EDetectLoss with ScaleAwareTaskAlignedAssigner(max_p2_side={sa_assign})")

    ExpTrainer.__name__ = ExpTrainer.__qualname__ = f"ExpTrainer_{exp_name}"
    return ExpTrainer
