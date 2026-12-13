"""End-to-end unattended completion pipeline on a fresh Colab GPU VM (A100 or L4).

Stage 0: Install deps, build TACO + UAVVaste -> urban_mix, seed /content/results with local Seed-0 CSVs & curves.
Stage 1: Run 3-seed urban_mix completion (Seeds 1 & 2 for base, ds_base_s64, ds_csa_both_s64 -> multiseed_mix_s12_eval.csv).
Stage 2: Run 3-seed TACO-only verification (Seeds 0, 1, 2 for base & ds_csa_both_s64 -> multiseed_taco_eval.csv).
Stage 3: Generate all 3-seed summaries & publication figures (fig1..fig5) and pack /content/results/FINAL_BUNDLE.tar.gz.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

RES_DIR = Path("/content/results")
DATA_DIR = Path("/content/data")
RESEARCH_DIR = Path("/content/research")
WEIGHTS_DIR = Path("/content/weights")


def run_cmd(cmd: list[str], cwd: Path | None = None):
    print(f">>> RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=str(cwd) if cwd else None)


def stage0_setup():
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Install packages cleanly if missing
    try:
        import ultralytics  # noqa: F401
        import pycocotools  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "pycocotools", "onnx", "onnxruntime"])

    # 2. Restore Seed-0 eval CSVs & Seed-0 learning curves/ratios from bundled research package
    for fname in ("round1a_eval.csv", "round2a_eval.csv", "round3b_eval.csv", "dataset_audit.csv"):
        src = RESEARCH_DIR / fname
        if src.exists():
            shutil.copy2(src, RES_DIR / fname)

    curve_map = {
        "base_s0_results.csv": Path("/content/runs/round1a/base_s0/results.csv"),
        "ds_base_s0_results.csv": Path("/content/runs/round3b/ds_base_s64_s0/results.csv"),
        "ds_csa_s0_results.csv": Path("/content/runs/round3b/ds_csa_both_s64_s0/results.csv"),
        "ds_csa_s0_ratios.jsonl": Path("/content/runs/round3b/ds_csa_both_s64_s0/ratios.jsonl"),
    }
    for src_name, dst in curve_map.items():
        src = RESEARCH_DIR / "curves" / src_name
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # 3. Pre-download yolo26n.pt once cleanly
    w_pt = WEIGHTS_DIR / "yolo26n.pt"
    if not w_pt.exists():
        from ultralytics import YOLO
        YOLO("yolo26n.pt")
        for cand in (Path("yolo26n.pt"), RESEARCH_DIR / "yolo26n.pt"):
            if cand.exists():
                shutil.move(str(cand), str(w_pt))
                break
        assert w_pt.exists(), "Failed to download yolo26n.pt"

    # 4. Build TACO + UAVVaste -> urban_mix (skipping excluded cigbutt for speed)
    sys.path.insert(0, str(RESEARCH_DIR))
    import build_datasets as bd
    bd.build_taco(DATA_DIR, RES_DIR)
    bd.build_uavvaste(DATA_DIR, RES_DIR)
    if not (DATA_DIR / "urban_mix" / "data.yaml").exists():
        bd.build_mix(DATA_DIR, "urban_mix", [("taco", DATA_DIR / "taco"), ("uavvaste", DATA_DIR / "uavvaste")])

    # 5. Adapt parallelism & batch cleanly to GPU VRAM (A100 40GB vs L4 22GB)
    import torch
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[STAGE0] GPU={gpu_name} ({vram_gb:.1f} GB VRAM) ready in {(time.time()-t0)/60:.1f}m", flush=True)

    # Adjust multiseed_mix_cfg.json if VRAM < 30GB (L4 safe: max_parallel=2, batch=16 for 4-head P2)
    mix_cfg_p = RESEARCH_DIR / "multiseed_mix_cfg.json"
    mix_cfg = json.loads(mix_cfg_p.read_text())
    if vram_gb < 30.0:
        mix_cfg["max_parallel"] = 2
        for j in mix_cfg["jobs"]:
            j["batch"] = 16
        mix_cfg_p.write_text(json.dumps(mix_cfg, indent=2))
        print("[STAGE0] Tuned multiseed_mix_cfg.json for L4: max_parallel=2, batch=16", flush=True)

    taco_cfg_p = RESEARCH_DIR / "multiseed_taco_cfg.json"
    taco_cfg = json.loads(taco_cfg_p.read_text())
    if vram_gb < 30.0:
        taco_cfg["max_parallel"] = 2
        taco_cfg_p.write_text(json.dumps(taco_cfg, indent=2))
        print("[STAGE0] Tuned multiseed_taco_cfg.json for L4: max_parallel=2, batch=16", flush=True)

    (RES_DIR / "STAGE0_DONE").write_text(f"{gpu_name} ({vram_gb:.1f} GB)\n")


def stage1_urban_mix():
    t0 = time.time()
    print("\n================ STAGE 1: 3-SEED URBAN_MIX (SEEDS 1 & 2) ================", flush=True)
    run_cmd([sys.executable, "-u", str(RESEARCH_DIR / "run_round.py"),
             "--config_json", str(RESEARCH_DIR / "multiseed_mix_cfg.json")], cwd=RESEARCH_DIR)
    (RES_DIR / "STAGE1_DONE").write_text(f"elapsed_min={(time.time()-t0)/60:.1f}\n")
    print(f"[STAGE1] DONE in {(time.time()-t0)/60:.1f}m", flush=True)


def stage2_taco_only():
    t0 = time.time()
    print("\n================ STAGE 2: 3-SEED TACO-ONLY (SEEDS 0, 1, 2) ================", flush=True)
    run_cmd([sys.executable, "-u", str(RESEARCH_DIR / "run_round.py"),
             "--config_json", str(RESEARCH_DIR / "multiseed_taco_cfg.json")], cwd=RESEARCH_DIR)
    (RES_DIR / "STAGE2_DONE").write_text(f"elapsed_min={(time.time()-t0)/60:.1f}\n")
    print(f"[STAGE2] DONE in {(time.time()-t0)/60:.1f}m", flush=True)


def stage3_assets_and_bundle():
    t0 = time.time()
    print("\n================ STAGE 3: FINAL ASSETS & BUNDLE ================", flush=True)
    run_cmd([sys.executable, "-u", str(RESEARCH_DIR / "generate_final_assets.py")], cwd=RESEARCH_DIR)

    bundle_path = RES_DIR / "FINAL_BUNDLE.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tar:
        # 1. All CSVs & figures in /content/results
        for p in sorted(RES_DIR.glob("*.csv")):
            tar.add(p, arcname=f"results/{p.name}")
        fig_dir = RES_DIR / "final_figures"
        if fig_dir.exists():
            for p in sorted(fig_dir.iterdir()):
                tar.add(p, arcname=f"final_figures/{p.name}")

        # 2. All results.csv & ratios.jsonl from multiseed_mix & multiseed_taco
        for run_group in ("multiseed_mix", "multiseed_taco"):
            rg = Path("/content/runs") / run_group
            if not rg.exists():
                continue
            for run_dir in sorted(rg.iterdir()):
                if not run_dir.is_dir():
                    continue
                for fn in ("results.csv", "ratios.jsonl"):
                    fp = run_dir / fn
                    if fp.exists():
                        tar.add(fp, arcname=f"curves/{run_group}/{run_dir.name}_{fn}")

        # 3. Best model weights (small ~6 MB each!)
        ckpts = [
            (Path("/content/runs/multiseed_mix/base_s1/weights/best.pt"), "checkpoints/urban_mix_base_s1_best.pt"),
            (Path("/content/runs/multiseed_mix/ds_base_s64_s1/weights/best.pt"), "checkpoints/urban_mix_ds_base_s1_best.pt"),
            (Path("/content/runs/multiseed_mix/ds_csa_both_s64_s1/weights/best.pt"), "checkpoints/urban_mix_yolo26n_ds_csa_s1_best.pt"),
            (Path("/content/runs/multiseed_mix/ds_csa_both_s64_s2/weights/best.pt"), "checkpoints/urban_mix_yolo26n_ds_csa_s2_best.pt"),
            (Path("/content/runs/multiseed_taco/taco_base_s0/weights/best.pt"), "checkpoints/taco_only_base_s0_best.pt"),
            (Path("/content/runs/multiseed_taco/taco_ds_csa_s0/weights/best.pt"), "checkpoints/taco_only_yolo26n_ds_csa_s0_best.pt"),
        ]
        for src, arc in ckpts:
            if src.exists():
                tar.add(src, arcname=arc)

    sz_mb = bundle_path.stat().st_size / (1024 * 1024)
    (RES_DIR / "ALL_DONE").write_text(f"bundle_mb={sz_mb:.2f}\n")
    print(f"[STAGE3] Packed {bundle_path} ({sz_mb:.2f} MB) in {(time.time()-t0):.1f}s. ALL DONE!", flush=True)


def main():
    stage0_setup()
    stage1_urban_mix()
    stage2_taco_only()
    stage3_assets_and_bundle()


if __name__ == "__main__":
    main()
