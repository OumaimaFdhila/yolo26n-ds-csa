import sys, collections
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/content/research")
from eval_suite import build_coco_gt, predict_coco, size_cat, _iou_xywh

runs = ["base_s0", "spd_ca_nwd_s0", "p2_surgical_s0", "p2_csa_nwd_s0"]
root = Path("/content/runs/round1a")

print("=== 1. Training curves summary (results.csv) ===", flush=True)
for r in runs:
    df = pd.read_csv(root / r / "results.csv")
    df.columns = df.columns.str.strip()
    bi = df["metrics/mAP50-95(B)"].idxmax()
    b = df.loc[bi]
    e = df.iloc[-1]
    print(f"{r:16s} | best_ep={int(b.epoch):2d} val_mAP={b['metrics/mAP50-95(B)']:.4f} val_mAP50={b['metrics/mAP50(B)']:.4f} | "
          f"end_train_box={e['train/box_loss']:.3f} end_val_box={e['val/box_loss']:.3f} | "
          f"end_train_cls={e['train/cls_loss']:.3f} end_val_cls={e['val/cls_loss']:.3f}", flush=True)

print("\n=== 2. Small-Object Error Diagnosis on urban_mix_test (conf>=0.25) ===", flush=True)
split_dir = Path("/content/data/urban_mix/test")
img_paths, gt, scale, img_id, coco_gt = build_coco_gt(split_dir / "images", split_dir / "labels", 640)

gt_by_img = collections.defaultdict(list)
for a in gt["annotations"]:
    gt_by_img[a["image_id"]].append((np.array(a["bbox"]), size_cat(a["area"])))

def diagnose(weights, nms=False, conf=0.25):
    dets = predict_coco(weights, img_paths, scale, img_id, 640, nms=nms)
    by_img = collections.defaultdict(list)
    for d in dets:
        if d["score"] >= conf:
            by_img[d["image_id"]].append((d["score"], np.array(d["bbox"]), size_cat(d["bbox"][2]*d["bbox"][3])))
    tp_s = fp_s = dup_s = loc_s = fn_s = 0
    tp_l = fp_l = fn_l = 0
    for iid, gts in gt_by_img.items():
        preds = sorted(by_img.get(iid, []), key=lambda x: -x[0])
        matched = [False] * len(gts)
        gt_boxes = np.array([g[0] for g in gts])
        for sc, pb, pcat in preds:
            ious = _iou_xywh(pb, gt_boxes) if len(gt_boxes) else np.array([])
            best_i = int(ious.argmax()) if len(ious) else -1
            best_iou = float(ious[best_i]) if best_i >= 0 else 0.0
            if best_iou >= 0.5:
                gcat = gts[best_i][1]
                if not matched[best_i]:
                    matched[best_i] = True
                    if gcat == "small": tp_s += 1
                    elif gcat == "large": tp_l += 1
                else:
                    if gcat == "small": dup_s += 1
            elif best_iou >= 0.1:
                gcat = gts[best_i][1]
                if gcat == "small": loc_s += 1
            else:
                if pcat == "small": fp_s += 1
                elif pcat == "large": fp_l += 1
        for m, (_, gcat) in zip(matched, gts):
            if not m:
                if gcat == "small": fn_s += 1
                elif gcat == "large": fn_l += 1
    return dict(tp_s=tp_s, fn_s=fn_s, fp_s=fp_s, loc_s=loc_s, dup_s=dup_s, tp_l=tp_l, fn_l=fn_l, fp_l=fp_l)

for nms in (False, True):
    print(f"\n--- Head: {'NMS' if nms else 'NMS-free'} (conf>=0.25) ---", flush=True)
    for r in runs:
        d = diagnose(root / r / "weights" / "best.pt", nms=nms, conf=0.25)
        p_s = d["tp_s"] / max(d["tp_s"] + d["fp_s"] + d["loc_s"] + d["dup_s"], 1)
        r_s = d["tp_s"] / max(d["tp_s"] + d["fn_s"], 1)
        print(f"{r:16s} | SMALL: TP={d['tp_s']:3d} FN={d['fn_s']:3d} bgFP={d['fp_s']:3d} locErr={d['loc_s']:3d} DUP={d['dup_s']:3d} (P={p_s:.3f} R={r_s:.3f}) | LARGE: TP={d['tp_l']:3d} FN={d['fn_l']:2d} bgFP={d['fp_l']:2d}", flush=True)
