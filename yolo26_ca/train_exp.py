"""Train one YOLO26 experiment cleanly as an independent OS process with per-epoch logging."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.data.augment import LetterBox  # noqa: E402

import yolo26_ca as yca  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True, choices=list(yca.EXPERIMENTS))
    p.add_argument("--data", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--project", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--optimizer", default="AdamW")
    p.add_argument("--lr0", type=float, default=0.001)
    p.add_argument("--cos_lr", action="store_true", default=True)
    p.add_argument("--copy_paste", type=float, default=0.0)
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--close_mosaic", type=int, default=10)
    p.add_argument("--cache", default="ram")
    a = p.parse_args()

    Trainer = yca.make_trainer(a.exp)

    cfg = yaml.safe_load(open(a.data))
    val_dir = Path(cfg["path"]) / cfg["val"]
    lb = LetterBox((a.imgsz, a.imgsz), auto=False)
    val_files = sorted(f for f in val_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))[:8]
    xb = torch.from_numpy(
        np.stack([lb(image=np.array(Image.open(f).convert("RGB"))) for f in val_files])
    ).permute(0, 3, 1, 2).float().div(255)

    def log_ratios(trainer):
        model = trainer.ema.ema if trainer.ema else trainer.model
        ratios = yca.branch_ratios(model, xb)
        if ratios:
            row = {"epoch": trainer.epoch + 1, **ratios}
            with open(Path(trainer.save_dir) / "ratios.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")

    y = YOLO(a.weights)
    y.add_callback("on_fit_epoch_end", log_ratios)
    y.train(
        trainer=Trainer,
        data=a.data,
        epochs=a.epochs,
        patience=a.patience,
        seed=a.seed,
        deterministic=True,
        batch=a.batch,
        imgsz=a.imgsz,
        workers=a.workers,
        optimizer=a.optimizer,
        lr0=a.lr0,
        cos_lr=a.cos_lr,
        copy_paste=a.copy_paste,
        scale=a.scale,
        close_mosaic=a.close_mosaic,
        cache=a.cache,
        project=a.project,
        name=a.name,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    print(f"FINISHED {a.exp} seed={a.seed} best={y.trainer.best} best_fitness={y.trainer.best_fitness:.4f}")


if __name__ == "__main__":
    main()
