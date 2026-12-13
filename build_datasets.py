"""Idempotent, Drive-free dataset builder & auditor for TACO, UAVVaste, and UrbanLitter-Mix."""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import shutil
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

TACO_COMMIT = "3844bcd3535cd12ec0218494d1d79f1372f553cc"
TACO_ANN_URL = f"https://raw.githubusercontent.com/pedropro/TACO/{TACO_COMMIT}/data/annotations.json"
SPLITS = ["train", "valid", "test"]
MAX_SIDE = 1280
IMGSZ = 640


def md5_file(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def size_cat(area: float) -> str:
    return "small" if area < 32**2 else ("medium" if area < 96**2 else "large")


def ensure_kaggle_download(ref: str, raw_dir: Path, zip_name: str) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    zp = raw_dir / zip_name
    if not zp.exists():
        subprocess.run(["kaggle", "datasets", "download", ref, "-p", str(raw_dir)], check=True)
    assert zp.exists(), f"Expected downloaded archive at {zp}"
    return zp


def build_taco(data_root: Path, results_dir: Path) -> Path:
    """Build TACO single-class YOLO dataset with exact seed-0 70/15/15 split."""
    raw = data_root / "raw"
    src = data_root / "taco_src"
    ds = data_root / "taco"
    data_yaml = ds / "data.yaml"
    if (ds / ".done").exists() and data_yaml.exists():
        print("[taco] already built:", ds)
        return data_yaml

    if not (src / ".done").exists():
        zp = ensure_kaggle_download("kneroma/tacotrashdataset", raw, "tacotrashdataset.zip")
        src.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp) as z:
            members = [m for m in z.namelist() if m.startswith("data/")]
            z.extractall(src, members=members)
        urllib.request.urlretrieve(TACO_ANN_URL, src / "annotations_official.json")
        (src / ".done").touch()

    ann = json.loads((src / "annotations_official.json").read_text())
    imgs = sorted(ann["images"], key=lambda i: i["file_name"])
    digest = {i["file_name"]: md5_file(src / "data" / i["file_name"]) for i in imgs}
    groups = collections.defaultdict(list)
    for i in imgs:
        groups[digest[i["file_name"]]].append(i["file_name"])

    keys = sorted(groups)
    random.Random(0).shuffle(keys)
    n = len(keys)
    n_tr, n_va = round(0.70 * n), round(0.15 * n)
    split_of = {}
    for j, k in enumerate(keys):
        s = "train" if j < n_tr else ("valid" if j < n_tr + n_va else "test")
        for f in groups[k]:
            split_of[f] = s

    anns_by_img = collections.defaultdict(list)
    for a in ann["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    for s in SPLITS:
        (ds / s / "images").mkdir(parents=True, exist_ok=True)
        (ds / s / "labels").mkdir(parents=True, exist_ok=True)

    def _build_one(i):
        s = split_of[i["file_name"]]
        name = i["file_name"].replace("/", "_").rsplit(".", 1)[0] + ".jpg"
        dst = ds / s / "images" / name
        if not dst.exists():
            im = ImageOps.exif_transpose(Image.open(src / "data" / i["file_name"])).convert("RGB")
            r = MAX_SIDE / max(im.size)
            if r < 1:
                im = im.resize((round(im.width * r), round(im.height * r)), Image.Resampling.LANCZOS)
            im.save(dst, quality=95)
        W, H = i["width"], i["height"]
        lines = []
        for a in anns_by_img[i["id"]]:
            x, y, w, h = a["bbox"]
            x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(W), x + w), min(float(H), y + h)
            if x1 - x0 <= 1 or y1 - y0 <= 1:
                continue
            lines.append(f"0 {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}\n")
        (ds / s / "labels" / (dst.stem + ".txt")).write_text("".join(lines))

    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        list(ex.map(_build_one, imgs))

    data_yaml.write_text(
        f"path: {ds}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames:\n  0: litter\n"
    )
    (ds / ".done").touch()
    print("[taco] built successfully.")
    return data_yaml


def build_uavvaste(data_root: Path, results_dir: Path) -> Path:
    """Build UAVVaste single-class YOLO dataset using its official train/val/test split."""
    raw = data_root / "raw"
    src = data_root / "uavvaste_src"
    ds = data_root / "uavvaste"
    data_yaml = ds / "data.yaml"
    if (ds / ".done").exists() and data_yaml.exists():
        print("[uavvaste] already built:", ds)
        return data_yaml

    if not (src / ".done").exists():
        zp = ensure_kaggle_download("federicominutoli/uavvaste", raw, "uavvaste.zip")
        src.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp) as z:
            z.extractall(src)
        (src / ".done").touch()

    ann_path = next(src.rglob("annotations.json"))
    dist_path = next(src.rglob("train_val_test_distribution_file.json"))
    img_root = next(p for p in src.rglob("images") if p.is_dir())

    ann = json.loads(ann_path.read_text())
    dist = json.loads(dist_path.read_text())
    print("[uavvaste] distribution keys:", {k: len(v) if isinstance(v, (list, dict)) else type(v).__name__ for k, v in dist.items()})

    # Map official split filenames -> train/valid/test
    split_map_raw = {}
    for k, vals in dist.items():
        lk = k.lower()
        s = "train" if "train" in lk else ("valid" if "val" in lk else ("test" if "test" in lk else None))
        if s and isinstance(vals, list):
            for fn in vals:
                split_map_raw[Path(fn).name] = s

    # Map image files on disk
    disk_imgs = {p.name: p for p in img_root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    anns_by_img = collections.defaultdict(list)
    for a in ann["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    # Check if any images are missing from official split file; assign deterministically
    unassigned = []
    valid_imgs = []
    for i in ann["images"]:
        fn = Path(i["file_name"]).name
        if fn not in disk_imgs:
            continue
        valid_imgs.append(i)
        if fn not in split_map_raw:
            unassigned.append(fn)
    if unassigned:
        rng = random.Random(0)
        unassigned = sorted(set(unassigned))
        rng.shuffle(unassigned)
        n = len(unassigned)
        for j, fn in enumerate(unassigned):
            split_map_raw[fn] = "train" if j < round(0.70 * n) else ("valid" if j < round(0.85 * n) else "test")

    # Verify zero content duplicates across splits
    split_by_md5 = {}
    for i in valid_imgs:
        fn = Path(i["file_name"]).name
        h = md5_file(disk_imgs[fn])
        if h in split_by_md5:
            split_map_raw[fn] = split_by_md5[h]
        else:
            split_by_md5[h] = split_map_raw[fn]

    for s in SPLITS:
        (ds / s / "images").mkdir(parents=True, exist_ok=True)
        (ds / s / "labels").mkdir(parents=True, exist_ok=True)

    def _build_one(i):
        fn = Path(i["file_name"]).name
        s = split_map_raw[fn]
        src_p = disk_imgs[fn]
        out_stem = Path(fn).stem
        dst = ds / s / "images" / f"{out_stem}.jpg"
        im_raw = Image.open(src_p)
        raw_sz = im_raw.size
        im_rot = ImageOps.exif_transpose(im_raw)
        rot_sz = im_rot.size
        ann_sz = (int(i["width"]), int(i["height"]))
        # Choose orientation that matches annotations
        im = im_rot if rot_sz == ann_sz else im_raw
        W, H = im.size
        if not dst.exists():
            im_rgb = im.convert("RGB")
            r = MAX_SIDE / max(W, H)
            if r < 1:
                im_rgb = im_rgb.resize((round(W * r), round(H * r)), Image.Resampling.LANCZOS)
            im_rgb.save(dst, quality=95)
        lines = []
        for a in anns_by_img[i["id"]]:
            x, y, w, h = a["bbox"]
            x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(W), x + w), min(float(H), y + h)
            if x1 - x0 <= 1 or y1 - y0 <= 1:
                continue
            lines.append(f"0 {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}\n")
        (ds / s / "labels" / f"{out_stem}.txt").write_text("".join(lines))

    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        list(ex.map(_build_one, valid_imgs))

    data_yaml.write_text(
        f"path: {ds}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames:\n  0: litter\n"
    )
    (ds / ".done").touch()
    print("[uavvaste] built successfully.")
    return data_yaml


def build_cigbutt(data_root: Path, results_dir: Path) -> Path:
    """Build Cigarette Butt Pascal VOC dataset (estebanpacanchique/cigarette-butt) cleanly."""
    raw = data_root / "raw"
    src = data_root / "cigbutt_src"
    ds = data_root / "cigbutt"
    data_yaml = ds / "data.yaml"
    if (ds / ".done").exists() and data_yaml.exists():
        print("[cigbutt] already built:", ds)
        return data_yaml

    if not (src / ".done").exists():
        zp = ensure_kaggle_download("estebanpacanchique/cigarette-butt", raw, "cigarette-butt.zip")
        src.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp) as z:
            z.extractall(src)
        (src / ".done").touch()

    xmls = sorted(src.rglob("*.xml"))
    records = []
    for xp in xmls:
        # find matching image
        img_p = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            cand = xp.with_suffix(ext)
            if cand.exists():
                img_p = cand
                break
        if img_p is None:
            continue
        tree = ET.parse(xp)
        root = tree.getroot()
        boxes = []
        for obj in root.findall("object"):
            bb = obj.find("bndbox")
            if bb is None:
                continue
            xmin = float(bb.find("xmin").text)
            ymin = float(bb.find("ymin").text)
            xmax = float(bb.find("xmax").text)
            ymax = float(bb.find("ymax").text)
            if xmax > xmin + 1 and ymax > ymin + 1:
                boxes.append((xmin, ymin, xmax, ymax))
        if boxes:
            records.append((img_p, boxes))

    # Deduplicate by MD5 and split 70/15/15 deterministically
    by_md5 = collections.defaultdict(list)
    for img_p, boxes in records:
        by_md5[md5_file(img_p)].append((img_p, boxes))
    keys = sorted(by_md5)
    random.Random(0).shuffle(keys)
    n = len(keys)
    n_tr, n_va = round(0.70 * n), round(0.15 * n)

    for s in SPLITS:
        (ds / s / "images").mkdir(parents=True, exist_ok=True)
        (ds / s / "labels").mkdir(parents=True, exist_ok=True)

    for j, k in enumerate(keys):
        s = "train" if j < n_tr else ("valid" if j < n_tr + n_va else "test")
        img_p, boxes = by_md5[k][0]
        stem = f"cig_{j:04d}"
        im = Image.open(img_p).convert("RGB")
        W, H = im.size
        dst = ds / s / "images" / f"{stem}.jpg"
        r = MAX_SIDE / max(W, H)
        im_out = im.resize((round(W * r), round(H * r)), Image.Resampling.LANCZOS) if r < 1 else im
        im_out.save(dst, quality=95)
        lines = []
        for x0, y0, x1, y1 in boxes:
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(float(W), x1), min(float(H), y1)
            if x1 - x0 <= 1 or y1 - y0 <= 1:
                continue
            lines.append(f"0 {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}\n")
        (ds / s / "labels" / f"{stem}.txt").write_text("".join(lines))

    data_yaml.write_text(
        f"path: {ds}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames:\n  0: litter\n"
    )
    (ds / ".done").touch()
    print(f"[cigbutt] built successfully ({len(keys)} unique images).")
    return data_yaml


def audit_dataset(ds_dir: Path, name: str, imgsz: int = 640) -> pd.DataFrame:
    rows = []
    for s in SPLITS:
        imgs = sorted((ds_dir / s / "images").iterdir())
        cnt = collections.Counter()
        sides = []
        for p in imgs:
            with Image.open(p) as im:
                W, H = im.size
            r = imgsz / max(W, H)
            lp = ds_dir / s / "labels" / (p.stem + ".txt")
            if lp.exists():
                for line in lp.read_text().splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    _, _, _, w, h = map(float, parts[:5])
                    bw, bh = w * W * r, h * H * r
                    area = bw * bh
                    cnt[size_cat(area)] += 1
                    sides.append(area ** 0.5)
        tot = sum(cnt.values())
        rows.append({
            "dataset": name,
            "split": s,
            "images": len(imgs),
            "objects": tot,
            "small": cnt["small"],
            "medium": cnt["medium"],
            "large": cnt["large"],
            "%small": round(100 * cnt["small"] / max(tot, 1), 1),
            "%large": round(100 * cnt["large"] / max(tot, 1), 1),
            "med_side640": round(float(np.median(sides)) if sides else 0.0, 1),
        })
    df = pd.DataFrame(rows)
    print(f"\n=== AUDIT: {name} ===")
    print(df.to_string(index=False))
    return df


def build_mix(data_root: Path, mix_name: str, sources: list[tuple[str, Path]]) -> Path:
    """Combine multiple prepared YOLO datasets into one unified dataset via symlinks."""
    ds = data_root / mix_name
    if ds.exists():
        shutil.rmtree(ds)
    for s in SPLITS:
        (ds / s / "images").mkdir(parents=True, exist_ok=True)
        (ds / s / "labels").mkdir(parents=True, exist_ok=True)
        for prefix, src_dir in sources:
            for img_p in sorted((src_dir / s / "images").iterdir()):
                lbl_p = src_dir / s / "labels" / (img_p.stem + ".txt")
                dst_img = ds / s / "images" / f"{prefix}__{img_p.name}"
                dst_lbl = ds / s / "labels" / f"{prefix}__{img_p.stem}.txt"
                os.symlink(img_p.resolve(), dst_img)
                if lbl_p.exists():
                    os.symlink(lbl_p.resolve(), dst_lbl)
    data_yaml = ds / "data.yaml"
    data_yaml.write_text(
        f"path: {ds}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames:\n  0: litter\n"
    )
    print(f"[{mix_name}] built from {[p for p, _ in sources]}")
    return data_yaml


if __name__ == "__main__":
    data_root = Path("/content/data")
    res_dir = Path("/content/results")
    res_dir.mkdir(parents=True, exist_ok=True)
    build_taco(data_root, res_dir)
    build_uavvaste(data_root, res_dir)
    build_cigbutt(data_root, res_dir)
    dfs = [
        audit_dataset(data_root / "taco", "taco"),
        audit_dataset(data_root / "uavvaste", "uavvaste"),
        audit_dataset(data_root / "cigbutt", "cigbutt"),
    ]
    build_mix(data_root, "urban_mix", [
        ("taco", data_root / "taco"),
        ("uavvaste", data_root / "uavvaste"),
    ])
    dfs.append(audit_dataset(data_root / "urban_mix", "urban_mix (TACO+UAVVaste)"))
    pd.concat(dfs, ignore_index=True).to_csv(res_dir / "dataset_audit.csv", index=False)
