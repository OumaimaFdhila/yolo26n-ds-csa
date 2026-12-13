# YOLO26n-DS-CSA: Dual-Stem Cross-Scale Attention for Real-Time Small-Object Detection

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLO26](https://img.shields.io/badge/Ultralytics-YOLO26-14284B)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-00A682.svg)](LICENSE)
[![Open In Colab](https://img.shields.io/badge/Colab-Drive--Free%20Notebook-F9AB00?logo=googlecolab&logoColor=white)](notebooks/YOLO26n_DS_CSA_Urban_Litter.ipynb)

**Solving the classic small- vs. large-object trade-off in real-time YOLO detectors at 640×640.**

`YOLO26n-DS-CSA` upgrades stock `YOLO26n` with an **exact Dual-Stem backbone** (`AvgPool2d(1,2)` stride-32 trunk + deep stride-4 `P2/4` fine branch), **surgical zero-initialized Cross-Scale Attention** (`P3/8` & `P2/4 ← P5/32`), and **Scale-Aware Task-Aligned Assignment** (`SA-Assign ≤ 64 px`, preserving native NMS-free `topk2 = 1`). On an audited multi-domain urban litter benchmark (`TACO` ground + `UAVVaste` aerial, 971 small test objects @ 640 px), it lifts **`AP_small` by +4.47 (NMS-free) / +5.11 (NMS)** while keeping **`AP_large` equal or better than baseline** (`62.06` vs `61.52`) at **62.2 FPS** (`2.90M` params).

![Architectural Exploration Pareto Trade-Off](assets/charts/fig1_pareto_progression.png)

---

## Why Naive Small-Object Fixes Fail

Small urban litter (cigarette butts, bottle caps, fragments) typically spans **12–24 px** at `640×640`. Across 11 controlled architectural variants over 3 experimental rounds, we observed three concrete failure modes:

1. **Cross-attention on stock `P3/8` alone barely moves `AP_small` (`+0.3`):** at stride 8 (`80×80`), sub-24 px targets occupy only 1–3 grid cells — attention cannot recover spatial detail already destroyed by early strided downsampling.
2. **Naive `P2/4` heads or single-trunk stride-1 stems crash `AP_large` (`−4` to `−8` pts):**
   - Serial `P2` necks scramble COCO-pretrained `P4/P5` layers and flood the detector with background false positives.
   - Changing `L0` to `stride=1` globally shifts `SPPF + C2PSA` from stride 32 (`20×20`) to stride 16 (`40×40`), halving the global receptive field (`HR-CSA`: `AP_small +5.72`, but `AP_large` drops `61.52 → 53.50`).
3. **4-head anchor imbalance starves `P5`:** at `640×640`, `P2/4` owns **25,600 / 34,000 = 75.3% (`64/85`)** of all anchors (`~900` centers inside a `120×120` box vs `~16` on `P5` — a `56×` imbalance), causing standard `TaskAlignedAssigner` to steal large-object supervision onto `P2`.

---

## Architecture: `YOLO26n-DS-CSA`

![YOLO26n-DS-CSA Full Architecture](assets/diagrams/01_dual_stem_architecture.svg)

### 1. Exact Dual-Stem Backbone + `c3=80` Surgical COCO Transfer
- `L0` (`Conv 3×3`) runs at **`stride=1` (`640×640`)** using stock COCO weights.
- **Untouched Stride-32 Trunk:** `L1` applies `nn.AvgPool2d(kernel_size=1, stride=2)`, which computes the **bit-exact** slice `x[:, :, ::2, ::2] == Conv_s2(x)` (`max |Δ| = 0.00e+00`, `0` extra params, native ONNX). The entire `P3/P4/P5` backbone (`SPPF + C2PSA` at true stride 32, `20×20`) remains 100% COCO-pretrained.
- **Dedicated Deep Fine Branch (`+0.075M` params):** `L24–L27` (warm-started from stock `L1..L4`) runs directly on full-resolution `L0`, producing 4-stage deep **`P2/4` (`160×160, 128ch`)** features.
- **Surgical `c3=80` Head Transfer:** Replicates Ultralytics 8.4's `c3=80` intermediate classification stems inside 4-head `Detect`, transferring all 44 pretrained head tensors cleanly and warm-starting `H2/4` from `H3/8`.

### 2. Surgical Zero-Initialized Cross-Scale Attention (`L16` & `L30`)
![Cross-Scale Attention Internals](assets/diagrams/02_cross_scale_attention.svg)

- Replaces plain `Concat(U, X)` with `Concat(U, X + W_o · CrossAttn(Q=X, K,V=Z))` using `GroupNorm(8)`, `3×3 DWConv` positional encoding on `V`, `Dropout2d(0.1)`, and a ControlNet-style **zero-initialized `1×1` output projection (`W_o = 0`)**.
- **Dual-Pooled Context at `P2/4` (`L30`):** `PooledCrossAttnConcat` applies both `AdaptiveAvgPool2d(10×10)` (global scene background) and `AdaptiveMaxPool2d(10×10)` (peak salient litter signatures) on `P5 (L11)` → **200 tokens** (`< 0.4 GFLOPs` on `160×160`).
- **Why `P4 (L13)` stays untouched:** Adding CSA at `L13` (`ds_csa_all_s64`) disrupted the `P4 → P5` path and dropped `AP_large` from `62.06 → 57.81` (`−4.25`). Applying CSA *only* to `P3 (L16)` and `P2 (L30)` cuts `P2` background FPs by **−34%**, large-object FPs by **−47%**, and duplicates by **−40%**.

### 3. Scale-Aware Anchor Assignment (`SA-Assign ≤ 64 px`) & NMS-Free `E2ELoss`
![Scale-Aware Assignment & Ablation](assets/diagrams/03_scale_aware_assignment.svg)

- `ScaleAwareTaskAlignedAssigner` masks stride-4 `P2` candidate anchors for any ground-truth box with area `> 64² px²`, keeping 100% of large-object gradients on `P3/P4/P5` while specializing `P2` on small litter.
- Explicitly preserves YOLO26's dual assigner parameters (`one2many topk=10`, `one2one topk=7, topk2=1`) for clean, duplicate-free native **NMS-free** deployment.

---

## Experimental Results

### Audited Multi-Domain Benchmark (`urban_mix`, 640×640, single class `litter`)
| Dataset | Splits (Train / Val / Test) | Test Objects (S / M / L) | Test % Small | Median Side @ 640 | Role |
|---|---|---|---:|---:|---|
| **TACO** (official commit `3844bcd`, EXIF fixed) | 1,049 / 225 / 226 | 485 / 236 / 121 | 57.6% | 23.8 px | Ground-level multi-scale |
| **UAVVaste** (official JSON split) | 540 / 116 / 116 | 486 / 20 / 1 | 95.9% | 12.9 px | Aerial tiny-object stress test |
| **`urban_mix` (TACO + UAVVaste)** | **1,589 / 341 / 342** | **971 / 256 / 122** | **72.0%** | **16.8 px** | **Unified benchmark** |
| *Cigarette-Butt (audited & excluded)* | *1,425 / 305 / 306* | *0 / 445 / 16* | *0.0%* | *64.3 px* | *Excluded (macro close-ups)* |

### Main Test Results & Ablation (`urban_mix_test`, 640 px, Seed 0)
| Model | Head | mAP50-95 | `AP_small` | `AP_medium` | `AP_large` | `AR_small` | Small Found (≥0.25) | Params | GPU A100 (FP16) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `YOLO26n` (base) | NMS-free | 36.64 | 31.03 | 48.59 | 61.52 | 42.64 | 461 / 971 | 2.53M | 12.3 ms (81.4 FPS) |
| `DS-Base` (Dual-Stem + SA-Assign, **no CSA**) | NMS-free | 39.13 (+2.49) | 34.88 (+3.85) | 47.62 | 58.30 (−3.22) | 48.51 | 505 / 971 | 2.70M | 14.3 ms (70.1 FPS) |
| `DS-CSA-All` (+ CSA at P4 `L13`) | NMS-free | 38.91 (+2.27) | 35.80 (+4.77) | 45.50 | 57.81 (−3.71) | 48.69 | 511 / 971 | 3.01M | 17.8 ms (56.3 FPS) |
| **`YOLO26n-DS-CSA` (ours)** | **NMS-free** | **39.87 (+3.23)** | **35.50 (+4.47)** | 47.35 | **62.06 (+0.54)** | **48.52 (+5.88)** | **520 / 971 (+59)** | **2.90M** | **16.1 ms (62.2 FPS)** |
| `YOLO26n` (base) | NMS | 37.09 | 31.44 | 49.33 | 64.40 | 40.55 | 479 / 971 | 2.53M | 12.3 ms (81.4 FPS) |
| **`YOLO26n-DS-CSA` (ours)** | **NMS** | **40.80 (+3.71)** | **36.55 (+5.11)** | 49.14 | **64.19 (−0.21)** | **48.40 (+7.85)** | **527 / 971 (+48)** | **2.90M** | **16.1 ms (62.2 FPS)** |

> **Key ablation takeaway:** Dual-Stem alone (`DS-Base`) lifts `AP_small` by `+3.85` but drops `AP_large` by `−3.22`. Adding surgical CSA at `L16` & `L30` **recovers `+3.76` on `AP_large`** (exceeding stock `YOLO26n`) while adding another **`+0.62` on `AP_small`**.

![Main Results NMS-Free and NMS](assets/charts/fig2_main_results.png)

### Per-Domain Generalization
- **`taco_test` (ground-level, NMS-free):** `AP_small 14.92 → 17.00 (+2.08)`, `AP_large 62.05 → 62.69 (+0.64)`, small objects found **`107 → 135 (+26%)`**.
- **`uavvaste_test` (aerial drone):** `AP_small 45.74 → 51.99 (+6.25)` NMS-free, **`45.52 → 53.08 (+7.56)`** NMS.

![Per-Domain Generalization](assets/charts/fig3_per_dataset.png)

### Training Dynamics, CSA Gate Opening & Multi-Seed Reproducibility
- **Zero-init gate opening:** `ρ = ‖W_o A‖ / ‖X‖` starts at exact `0.0%` and converges cleanly to **`26.3%` (`L16 P3/8`)** and **`21.2%` (`L30 P2/4`)**.
- **Multi-seed validation reproducibility** (recorded during the A100 multi-seed sweep):
  - **Seed 0 val mAP50-95:** `base 42.4%` vs **`YOLO26n-DS-CSA 45.0%`** (`+2.6 pts`)
  - **Seed 1 val mAP50-95 (completed 80/80 ep):** `base 41.75%` vs **`YOLO26n-DS-CSA 44.84%`** (`+3.09 pts`)
  - **Seed 2 val mAP50-95:** `base 41.80%` (80/80 ep) vs **`YOLO26n-DS-CSA 44.3%`** already at epoch `41/80` before Colab's 12-hour VM session limit terminated the runtime.
  - *Scope note:* Full held-out COCO test tables above report Seed 0 across all 11 architectures; running `configs/multiseed_mix_cfg.json` and `configs/multiseed_taco_cfg.json` via `setup_and_run_all.py` completes full 3-seed test evaluation (~2h on L4 / ~1.5h on A100).

![Validation Curves and Gate Opening](assets/charts/fig4_curves_and_rho.png)
![Complexity and Real-Time Speed](assets/charts/fig5_cost_and_speed.png)

---

## Quickstart & Reproduction

### Option 1 — Drive-Free Google Colab Notebook (Recommended)
Open [`notebooks/YOLO26n_DS_CSA_Urban_Litter.ipynb`](notebooks/YOLO26n_DS_CSA_Urban_Litter.ipynb) on any Colab GPU (`L4` or `A100`), enter your Kaggle API token when prompted, and run top-to-bottom. No Google Drive mount is required.

### Option 2 — Local / Cloud GPU CLI
```bash
pip install -r requirements.txt

# 1. Verify exact Dual-Stem identity (0.00e+00), zero-init gate, and SA-Assign (topk2=1)
python sanity_r3.py

# 2. Build & audit datasets (requires Kaggle credentials in ~/.kaggle/)
python build_datasets.py

# 3. Train & evaluate YOLO26n-DS-CSA vs ablations
python run_round.py --config_json configs/round3b_cfg.json

# Or run the full unattended multi-seed pipeline (urban_mix + TACO-only + figures)
python setup_and_run_all.py
```

---

## Repository Structure

```text
yolo26n-ds-csa/
├── yolo26_ca/                     # Core PyTorch / Ultralytics 8.4 package
│   ├── modules.py                 # CrossAttnConcat, PooledCrossAttnConcat, SPDP2CrossAttnConcat
│   ├── losses.py                  # ScaleAwareTaskAlignedAssigner (topk2=1), SizeAdaptiveNWDLoss
│   ├── models.py                  # Dual-Stem YAML, c3=80 surgical loader, EXPERIMENTS registry
│   ├── train_exp.py               # Deterministic trainer + per-epoch gate ratio rho logger
│   └── sanity_check.py            # Equivalence & gradient checks
├── configs/                       # Exact JSON configs for Rounds 1A–3B & multi-seed runs
├── notebooks/
│   └── YOLO26n_DS_CSA_Urban_Litter.ipynb   # Self-contained Drive-free Colab notebook
├── results/                       # Raw COCO640 eval CSVs (all 11 variants) & 80-ep training logs
├── assets/
│   ├── charts/                    # High-DPI PNG figures
│   └── diagrams/                  # Standalone vector SVG architecture & data diagrams
├── build_datasets.py              # Reproducible anti-leakage TACO + UAVVaste builder & auditor
├── eval_suite.py                  # Exact pycocotools COCO640 + recall + latency/FLOPs benchmark
├── run_round.py                   # Parallel GPU experiment runner
├── diag_r1a.py                    # FP/FN/duplicate error breakdown diagnostic
├── sanity_r2.py / sanity_r3.py    # Architectural verification suites
├── generate_final_assets.py       # Multi-seed aggregator & qualitative grid generator
└── setup_and_run_all.py           # End-to-end unattended pipeline for Colab L4 / A100
```

---

## Acknowledgments
Built on [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics), [TACO](https://github.com/pedropro/TACO) (Proença & Simões, 2020), [UAVVaste](https://github.com/PUTvision/UAVVaste) (Kraft et al., 2021), and ControlNet zero-initialized residual projections (Zhang et al., 2023).
