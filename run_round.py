"""Launch parallel YOLO26 training runs on A100 and evaluate all checkpoints across all test splits."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from eval_suite import eval_checkpoint, measure_complexity_and_speed  # noqa: E402


def read_progress(run_dir: Path) -> dict:
    f = run_dir / "results.csv"
    if not f.exists():
        return {"ep": 0, "mAP50_95": 0.0, "best": 0.0}
    try:
        d = pd.read_csv(f)
        d.columns = d.columns.str.strip()
        if d.empty:
            return {"ep": 0, "mAP50_95": 0.0, "best": 0.0}
        last = d.iloc[-1]
        best = d["metrics/mAP50-95(B)"].max()
        return {"ep": int(last.epoch), "mAP50_95": float(last["metrics/mAP50-95(B)"]), "best": float(best)}
    except Exception:
        return {"ep": 0, "mAP50_95": 0.0, "best": 0.0}


def launch_and_wait(jobs: list[dict], project_dir: Path, max_parallel: int = 4):
    """Run jobs with up to `max_parallel` concurrent GPU processes."""
    project_dir.mkdir(parents=True, exist_ok=True)
    queue = list(jobs)
    active: dict[str, tuple[subprocess.Popen, object, dict]] = {}
    finished = {}
    t0 = time.time()

    while queue or active:
        while queue and len(active) < max_parallel:
            job = queue.pop(0)
            name = job["name"]
            log_f = open(project_dir / f"{name}.log", "w")
            cmd = [
                sys.executable, str(ROOT / "yolo26_ca" / "train_exp.py"),
                "--exp", job["exp"],
                "--data", str(job["data"]),
                "--weights", str(job["weights"]),
                "--project", str(project_dir),
                "--name", name,
                "--epochs", str(job.get("epochs", 80)),
                "--patience", str(job.get("patience", 25)),
                "--seed", str(job.get("seed", 0)),
                "--batch", str(job.get("batch", 32)),
                "--imgsz", str(job.get("imgsz", 640)),
                "--workers", str(job.get("workers", 3)),
                "--optimizer", str(job.get("optimizer", "AdamW")),
                "--lr0", str(job.get("lr0", 0.001)),
                "--copy_paste", str(job.get("copy_paste", 0.0)),
                "--scale", str(job.get("scale", 0.5)),
                "--close_mosaic", str(job.get("close_mosaic", 10)),
                "--cache", str(job.get("cache", "ram")),
            ]
            proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=ROOT)
            active[name] = (proc, log_f, job)
            print(f"[{(time.time()-t0)/60:5.1f}m] LAUNCHED {name} (pid={proc.pid})", flush=True)

        time.sleep(20)
        done_names = []
        status_parts = []
        for name, (proc, log_f, job) in active.items():
            pr = read_progress(project_dir / name)
            status_parts.append(f"{name}:ep{pr['ep']}(best={pr['best']:.3f})")
            rc = proc.poll()
            if rc is not None:
                log_f.close()
                finished[name] = rc
                done_names.append(name)
                print(f"[{(time.time()-t0)/60:5.1f}m] FINISHED {name} rc={rc} best_val={pr['best']:.4f}", flush=True)
        for n in done_names:
            del active[n]
        if active:
            print(f"[{(time.time()-t0)/60:5.1f}m] PROGRESS | " + " | ".join(status_parts), flush=True)

    return finished


def evaluate_round(jobs: list[dict], project_dir: Path, splits: dict[str, Path],
                   out_csv: Path, measure_speed: bool = False):
    cache_dir = Path("/content/results/coco_gt_cache")
    all_rows = []
    speed_cache = {}
    for job in jobs:
        name = job["name"]
        exp = job["exp"]
        seed = job.get("seed", 0)
        best_pt = project_dir / name / "weights" / "best.pt"
        if not best_pt.exists():
            print(f"WARNING: missing checkpoint {best_pt}")
            continue
        if measure_speed and exp not in speed_cache:
            speed_cache[exp] = measure_complexity_and_speed(best_pt, imgsz=job.get("imgsz", 640), measure_cpu=True)
        for split_name, split_dir in splits.items():
            res_rows = eval_checkpoint(best_pt, split_dir, imgsz=job.get("imgsz", 640),
                                       heads=(False, True), cache_dir=cache_dir)
            for r in res_rows:
                row = {"run": name, "exp": exp, "seed": seed, "split": split_name, **r}
                if exp in speed_cache:
                    row.update(speed_cache[exp])
                all_rows.append(row)
    df = pd.DataFrame(all_rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved full evaluation to {out_csv}")

    for split_name in splits:
        sub = df[(df["split"] == split_name) & (df["head"] == "NMS-free")].copy()
        if sub.empty:
            continue
        cols = ["AP", "AP50", "AP_small", "AP50_small", "AP_medium", "AP_large", "AR_small", "rec25_small", "found_small"]
        print(f"\n================ {split_name} (NMS-free, ×100 except found_small) ================")
        disp = sub.set_index("run")[cols].copy()
        for c in cols:
            if c != "found_small":
                disp[c] = (100.0 * disp[c]).round(2)
        print(disp.to_string())
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_json", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config_json).read_text())
    project_dir = Path(cfg["project_dir"])
    jobs = cfg["jobs"]
    max_parallel = cfg.get("max_parallel", 4)
    splits = {k: Path(v) for k, v in cfg["splits"].items()}
    out_csv = Path(cfg["out_csv"])
    measure_speed = cfg.get("measure_speed", False)

    if not cfg.get("eval_only", False):
        rc_map = launch_and_wait(jobs, project_dir, max_parallel=max_parallel)
        print("Return codes:", rc_map)
    evaluate_round(jobs, project_dir, splits, out_csv, measure_speed=measure_speed)


if __name__ == "__main__":
    main()
