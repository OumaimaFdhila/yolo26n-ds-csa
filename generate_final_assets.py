"""Generate all 3-seed summary tables, publication figures, and qualitative visual comparisons."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO

import yolo26_ca  # noqa: F401  # ensure custom modules resolve on torch.load
from eval_suite import build_coco_gt, predict_coco, size_cat, _iou_xywh

INK, INK2, GRID, SURF = "#14284B", "#3D4A5C", "#DCE2EA", "#FDFCFA"
COLORS = {
    "base": "#257de0",
    "ds_base_s64": "#f2a600",
    "ds_csa_both_s64": "#00b894",
}
LABELS = {
    "base": "YOLO26n (base)",
    "ds_base_s64": "DS-Base (no CSA)",
    "ds_csa_both_s64": "YOLO26n-DS-CSA (ours)",
}


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": SURF,
        "axes.facecolor": SURF,
        "savefig.facecolor": SURF,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 11.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "font.size": 9.5,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
    })


def aggregate_multiseed(df: pd.DataFrame, exps: list[str], splits: list[str]) -> pd.DataFrame:
    metrics = ["AP", "AP50", "AP_small", "AP50_small", "AP_medium", "AP_large", "AR_small", "AR_large", "rec25_small", "found_small"]
    rows = []
    for sp in splits:
        for hd in ("NMS-free", "NMS"):
            for exp in exps:
                sub = df[(df["split"] == sp) & (df["head"] == hd) & (df["exp"] == exp)]
                if sub.empty:
                    continue
                row = {"split": sp, "head": hd, "exp": exp, "n_seeds": len(sub)}
                for m in metrics:
                    scale = 1.0 if m == "found_small" else 100.0
                    vals = sub[m].astype(float) * scale
                    row[f"{m}_mean"] = float(vals.mean())
                    row[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                rows.append(row)
    return pd.DataFrame(rows)


def fig1_progression(res_dir: Path, out_dir: Path):
    """Pareto scatter of AP_small vs AP_large across all architectural rounds (Seed 0, urban_mix_test, NMS-free)."""
    r1 = pd.read_csv(res_dir / "round1a_eval.csv")
    r2 = pd.read_csv(res_dir / "round2a_eval.csv")
    r3b = pd.read_csv(res_dir / "round3b_eval.csv")
    df = pd.concat([r1, r2, r3b], ignore_index=True)
    sub = df[(df["split"] == "urban_mix_test") & (df["head"] == "NMS-free")].copy()
    keep = [
        ("base_s0", "YOLO26n (base)", "#257de0", "o", (8, 5)),
        ("spd_ca_nwd_s0", "SPD-CA-NWD (R1)", "#95a5a6", "s", (-10, -14)),
        ("p2_surgical_s0", "P2-Surgical (R1)", "#95a5a6", "s", (6, -12)),
        ("p2_csa_nwd_s0", "P2-CSA-NWD (R1)", "#7f8c8d", "s", (-15, 7)),
        ("p2_par_csa_s0", "P2-Par-CSA (R2)", "#e67e22", "^", (7, -3)),
        ("hr_stem_s0", "HR-Stem (R2)", "#e74c3c", "D", (7, 4)),
        ("hr_csa_s0", "HR-CSA (R2)", "#c0392b", "D", (-45, -14)),
        ("hr_p6_csa_s0", "HR-P6-CSA (R2)", "#d35400", "D", (7, -10)),
        ("ds_base_s64_s0", "DS-Base no CSA (R3)", "#f2a600", "P", (-50, -14)),
        ("ds_csa_all_s64_s0", "DS-CSA-All (R3)", "#8e44ad", "P", (7, -12)),
        ("ds_csa_both_s64_s0", "YOLO26n-DS-CSA (Ours)", "#00b894", "*", (-95, 9)),
    ]
    sub = sub.set_index("run")
    base_s = 100 * sub.loc["base_s0", "AP_small"]
    base_l = 100 * sub.loc["base_s0", "AP_large"]

    setup_style()
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.axvspan(base_s, 38.2, ymin=(base_l - 52) / (65 - 52), ymax=1.0, color="#00b894", alpha=0.09, zorder=0)
    ax.axvline(base_s, color="#257de0", ls="--", lw=1.0, alpha=0.6)
    ax.axhline(base_l, color="#257de0", ls="--", lw=1.0, alpha=0.6)
    ax.text(37.9, 64.3, "Target zone:\nHigher AP_small\n& AP_large ≥ base", ha="right", va="top",
            fontsize=8.5, color="#007a62", fontweight="bold")

    for run_id, lbl, col, mk, offset in keep:
        if run_id not in sub.index:
            continue
        x = 100 * sub.loc[run_id, "AP_small"]
        y = 100 * sub.loc[run_id, "AP_large"]
        sz = 230 if mk == "*" else 75
        ax.scatter(x, y, s=sz, c=col, marker=mk, edgecolors="#14284B", linewidths=0.8, zorder=4)
        ax.annotate(lbl, (x, y), xytext=offset, textcoords="offset points",
                    fontsize=8.5, fontweight="bold" if mk in ("*", "o") else "normal",
                    color=col if mk == "*" else INK)

    ax.set(
        xlim=(28.5, 38.2), ylim=(52.0, 65.0),
        xlabel="AP_small × 100  (971 small test objects @ 640 px)",
        ylabel="AP_large × 100  (122 large test objects @ 640 px)",
        title="Architectural Exploration: Small- vs Large-Object Trade-Off (urban_mix_test, NMS-free)",
    )
    ax.grid(True, axis="both", color=GRID, lw=0.7)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_architecture_progression.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig2_multiseed_urban_mix(agg_mix: pd.DataFrame, out_dir: Path):
    """3-seed mean ± std comparison on urban_mix_test for both NMS-free and NMS heads."""
    setup_style()
    exps = ["base", "ds_base_s64", "ds_csa_both_s64"]
    metrics = [("AP_small", "AP_small"), ("AP_medium", "AP_medium"), ("AP_large", "AP_large"), ("AP", "mAP50-95")]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), sharey=True)
    x = np.arange(len(metrics))
    w = 0.26
    for ax, head in zip(axes, ("NMS-free", "NMS")):
        sub = agg_mix[(agg_mix["split"] == "urban_mix_test") & (agg_mix["head"] == head)].set_index("exp")
        for j, exp in enumerate(exps):
            if exp not in sub.index:
                continue
            means = [sub.loc[exp, f"{m}_mean"] for m, _ in metrics]
            stds = [sub.loc[exp, f"{m}_std"] for m, _ in metrics]
            bars = ax.bar(
                x + (j - 1) * w, means, w * 0.92,
                yerr=stds, capsize=3.5, color=COLORS[exp], label=LABELS[exp],
                error_kw=dict(ecolor=INK, lw=1.1),
            )
            for b, mu, sd in zip(bars, means, stds):
                ax.annotate(
                    f"{mu:.1f}", (b.get_x() + b.get_width() / 2, mu + sd),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, fontweight="bold" if exp == "ds_csa_both_s64" else "normal", color=INK,
                )
        ax.set_xticks(x, [lbl for _, lbl in metrics])
        ax.set_title(f"urban_mix_test — {head} head (3 seeds, mean ± std)")
        ax.set_ylim(0, 74)
    axes[0].set_ylabel("COCO AP × 100 (@ 640 px)")
    axes[0].legend(loc="upper left", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_multiseed_urban_mix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig3_per_dataset(agg_mix: pd.DataFrame, agg_taco: pd.DataFrame | None, out_dir: Path):
    """Per-dataset generalization: TACO-test & UAVVaste-test (trained on mix) + TACO-only 3-seed."""
    setup_style()
    ncols = 3 if agg_taco is not None and not agg_taco.empty else 2
    fig, axes = plt.subplots(1, ncols, figsize=(4.8 * ncols, 4.4))
    exps_mix = ["base", "ds_base_s64", "ds_csa_both_s64"]
    w = 0.26

    # Panel 1: TACO-test (from urban_mix)
    sub_t = agg_mix[(agg_mix["split"] == "taco_test") & (agg_mix["head"] == "NMS-free")].set_index("exp")
    mets_t = [("AP_small", "AP_small"), ("AP_large", "AP_large"), ("AP", "mAP50-95")]
    xt = np.arange(len(mets_t))
    for j, exp in enumerate(exps_mix):
        if exp not in sub_t.index:
            continue
        mu = [sub_t.loc[exp, f"{m}_mean"] for m, _ in mets_t]
        sd = [sub_t.loc[exp, f"{m}_std"] for m, _ in mets_t]
        bars = axes[0].bar(xt + (j - 1) * w, mu, w * 0.9, yerr=sd, capsize=3, color=COLORS[exp], label=LABELS[exp],
                           error_kw=dict(ecolor=INK, lw=1.0))
        for b, v, s in zip(bars, mu, sd):
            axes[0].annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v + s), xytext=(0, 2),
                             textcoords="offset points", ha="center", va="bottom", fontsize=7.8)
    axes[0].set_xticks(xt, [l for _, l in mets_t])
    axes[0].set_ylim(0, 74)
    axes[0].set_ylabel("COCO AP × 100 (NMS-free)")
    axes[0].set_title("TACO test (trained on urban_mix)")
    axes[0].legend(loc="upper left", fontsize=8)

    # Panel 2: UAVVaste-test (from urban_mix)
    sub_u = agg_mix[(agg_mix["split"] == "uavvaste_test") & (agg_mix["head"] == "NMS-free")].set_index("exp")
    mets_u = [("AP_small", "AP_small"), ("AP50_small", "AP50_small"), ("AR_small", "AR_small")]
    xu = np.arange(len(mets_u))
    for j, exp in enumerate(exps_mix):
        if exp not in sub_u.index:
            continue
        mu = [sub_u.loc[exp, f"{m}_mean"] for m, _ in mets_u]
        sd = [sub_u.loc[exp, f"{m}_std"] for m, _ in mets_u]
        bars = axes[1].bar(xu + (j - 1) * w, mu, w * 0.9, yerr=sd, capsize=3, color=COLORS[exp], label=LABELS[exp],
                           error_kw=dict(ecolor=INK, lw=1.0))
        for b, v, s in zip(bars, mu, sd):
            axes[1].annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v + s), xytext=(0, 2),
                             textcoords="offset points", ha="center", va="bottom", fontsize=7.8)
    axes[1].set_xticks(xu, [l for _, l in mets_u])
    axes[1].set_ylim(0, 96)
    axes[1].set_title("UAVVaste test (trained on urban_mix)")

    # Panel 3: TACO-only 3-seed study
    if ncols == 3 and agg_taco is not None:
        sub_to = agg_taco[(agg_taco["split"] == "taco_test") & (agg_taco["head"] == "NMS-free")].set_index("exp")
        exps_to = ["base", "ds_csa_both_s64"]
        w2 = 0.34
        for j, exp in enumerate(exps_to):
            if exp not in sub_to.index:
                continue
            mu = [sub_to.loc[exp, f"{m}_mean"] for m, _ in mets_t]
            sd = [sub_to.loc[exp, f"{m}_std"] for m, _ in mets_t]
            bars = axes[2].bar(xt + (j - 0.5) * w2, mu, w2 * 0.9, yerr=sd, capsize=3, color=COLORS[exp], label=LABELS[exp],
                               error_kw=dict(ecolor=INK, lw=1.0))
            for b, v, s in zip(bars, mu, sd):
                axes[2].annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v + s), xytext=(0, 2),
                                 textcoords="offset points", ha="center", va="bottom", fontsize=7.8)
        axes[2].set_xticks(xt, [l for _, l in mets_t])
        axes[2].set_ylim(0, 74)
        axes[2].set_title("TACO-only training (3 seeds)")
        axes[2].legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_per_dataset_and_taco_only.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig4_qualitative(base_pt: Path, ours_pt: Path, out_dir: Path):
    """Side-by-side visual detection grid: GT | Stock YOLO26n | YOLO26n-DS-CSA on real test images."""
    setup_style()
    selected = []
    for ds_name, split_dir, n_pick in (
        ("TACO", Path("/content/data/taco/test"), 2),
        ("UAVVaste", Path("/content/data/uavvaste/test"), 2),
    ):
        img_paths, gt, scale, img_id, _ = build_coco_gt(split_dir / "images", split_dir / "labels", 640)
        d_base = predict_coco(base_pt, img_paths, scale, img_id, 640, nms=False)
        d_ours = predict_coco(ours_pt, img_paths, scale, img_id, 640, nms=False)

        gt_by = collections.defaultdict(list)
        for a in gt["annotations"]:
            gt_by[a["image_id"]].append(a)
        b_by = collections.defaultdict(list)
        for d in d_base:
            if d["score"] >= 0.25:
                b_by[d["image_id"]].append(d)
        o_by = collections.defaultdict(list)
        for d in d_ours:
            if d["score"] >= 0.25:
                o_by[d["image_id"]].append(d)

        scored = []
        for p in img_paths:
            iid = img_id[p.name]
            gts = gt_by[iid]
            small_gts = [a for a in gts if size_cat(a["area"]) == "small"]
            if len(small_gts) < 2:
                continue
            def _hits(dets):
                if not dets:
                    return 0
                boxes = np.array([d["bbox"] for d in dets])
                return sum(_iou_xywh(np.array(a["bbox"]), boxes).max() >= 0.5 for a in small_gts)
            hb, ho = _hits(b_by[iid]), _hits(o_by[iid])
            scored.append((ho - hb, ho, len(small_gts), p, gts, b_by[iid], o_by[iid], scale[p.name]))
        scored.sort(key=lambda x: (-x[0], -x[1], -x[2]))
        for item in scored[:n_pick]:
            selected.append((ds_name, item))

    fig, axes = plt.subplots(len(selected), 3, figsize=(15, 4.1 * len(selected)))
    if len(selected) == 1:
        axes = axes[None, :]

    for row_i, (ds_name, (gain, ho, n_sm, img_p, gts, dets_b, dets_o, r)) in enumerate(selected):
        im = Image.open(img_p).convert("RGB")
        for col_i, (title, boxes_kind) in enumerate((
            (f"{ds_name} GT ({n_sm} small in yellow)", "gt"),
            (f"YOLO26n (base) — {ho - gain}/{n_sm} small found", "base"),
            (f"YOLO26n-DS-CSA (ours) — {ho}/{n_sm} small found (+{gain})", "ours"),
        )):
            ax = axes[row_i, col_i]
            ax.imshow(im)
            ax.axis("off")
            ax.set_title(title, fontsize=10, fontweight="bold" if col_i == 2 else "normal",
                         color="#007a62" if col_i == 2 else INK)
            if boxes_kind == "gt":
                for a in gts:
                    x, y, bw, bh = [v / r for v in a["bbox"]]
                    is_sm = size_cat(a["area"]) == "small"
                    ax.add_patch(patches.Rectangle((x, y), bw, bh, fill=False,
                                                   ec="#FFD400" if is_sm else "#FF5733", lw=2.3 if is_sm else 1.8))
            else:
                dets = dets_b if boxes_kind == "base" else dets_o
                col = "#257de0" if boxes_kind == "base" else "#00e6a8"
                for d in dets:
                    x, y, bw, bh = [v / r for v in d["bbox"]]
                    ax.add_patch(patches.Rectangle((x, y), bw, bh, fill=False, ec=col, lw=2.0))
                    ax.text(x, max(y - 3, 2), f"{d['score']:.2f}", color="white", fontsize=7,
                            bbox=dict(fc=col, ec="none", pad=0.8, alpha=0.85))
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_qualitative_detections.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig5_curves_and_ratios(out_dir: Path):
    """3-seed validation mAP50-95 learning curves + CSA branch ratio rho evolution."""
    setup_style()
    run_map = {
        "base": [
            Path("/content/runs/round1a/base_s0"),
            Path("/content/runs/multiseed_mix/base_s1"),
            Path("/content/runs/multiseed_mix/base_s2"),
        ],
        "ds_base_s64": [
            Path("/content/runs/round3b/ds_base_s64_s0"),
            Path("/content/runs/multiseed_mix/ds_base_s64_s1"),
            Path("/content/runs/multiseed_mix/ds_base_s64_s2"),
        ],
        "ds_csa_both_s64": [
            Path("/content/runs/round3b/ds_csa_both_s64_s0"),
            Path("/content/runs/multiseed_mix/ds_csa_both_s64_s1"),
            Path("/content/runs/multiseed_mix/ds_csa_both_s64_s2"),
        ],
    }

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    for exp, dirs in run_map.items():
        curves = []
        for d in dirs:
            f = d / "results.csv"
            if f.exists():
                df = pd.read_csv(f)
                df.columns = df.columns.str.strip()
                curves.append(df.set_index("epoch")["metrics/mAP50-95(B)"] * 100.0)
        if not curves:
            continue
        mat = pd.concat(curves, axis=1)
        mu = mat.mean(axis=1)
        sd = mat.std(axis=1).fillna(0.0)
        ax[0].plot(mu.index, mu.values, color=COLORS[exp], label=LABELS[exp])
        ax[0].fill_between(mu.index, (mu - sd).values, (mu + sd).values, color=COLORS[exp], alpha=0.15)
    ax[0].set(xlabel="Epoch", ylabel="Validation mAP50-95 (%)", title="Training Convergence on urban_mix (3 seeds, mean ± std)")
    ax[0].legend(loc="lower right")

    # Right: Branch ratio rho for YOLO26n-DS-CSA (L16 P3/8 and L30 P2/4) across 3 seeds
    for layer_key, lbl, col, ls in (
        ("L16", "CSA @ L16 (P3/8 ← P5)", "#f47230", "-"),
        ("L30", "Pooled-CSA @ L30 (P2/4 ← P5)", "#00b894", "--"),
    ):
        rs = []
        for d in run_map["ds_csa_both_s64"]:
            jf = d / "ratios.jsonl"
            if jf.exists():
                rows = [json.loads(l) for l in jf.read_text().splitlines() if l.strip()]
                rdf = pd.DataFrame(rows).drop_duplicates("epoch").set_index("epoch")
                if layer_key in rdf.columns:
                    rs.append(rdf[layer_key] * 100.0)
        if rs:
            mat = pd.concat(rs, axis=1)
            mu = mat.mean(axis=1)
            sd = mat.std(axis=1).fillna(0.0)
            ax[1].plot(mu.index, mu.values, ls=ls, color=col, label=lbl)
            ax[1].fill_between(mu.index, (mu - sd).values, (mu + sd).values, color=col, alpha=0.15)
    ax[1].set(xlabel="Epoch", ylabel="Branch ratio ρ = ‖W_o A‖ / ‖X‖ (%)",
              title="Cross-Scale Attention Gate Opening (YOLO26n-DS-CSA, 3 seeds)")
    ax[1].set_ylim(bottom=0)
    ax[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_curves_and_attention_rho.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    res_dir = Path("/content/results")
    out_dir = res_dir / "final_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Combine Seed 0 (Round 1A base + Round 3B ds_base/ds_csa_both) with Seeds 1 & 2
    r1 = pd.read_csv(res_dir / "round1a_eval.csv")
    r3b = pd.read_csv(res_dir / "round3b_eval.csv")
    ms12 = pd.read_csv(res_dir / "multiseed_mix_s12_eval.csv")
    all_mix = pd.concat([
        r1[r1["exp"] == "base"],
        r3b[r3b["exp"].isin(["ds_base_s64", "ds_csa_both_s64"])],
        ms12,
    ], ignore_index=True).drop_duplicates(subset=["run", "split", "head"], keep="last")
    all_mix.to_csv(res_dir / "multiseed_urban_mix_all.csv", index=False)

    agg_mix = aggregate_multiseed(
        all_mix,
        exps=["base", "ds_base_s64", "ds_csa_both_s64"],
        splits=["urban_mix_test", "taco_test", "uavvaste_test"],
    )
    agg_mix.to_csv(res_dir / "multiseed_urban_mix_summary.csv", index=False)

    agg_taco = None
    taco_csv = res_dir / "multiseed_taco_eval.csv"
    if taco_csv.exists():
        tdf = pd.read_csv(taco_csv)
        agg_taco = aggregate_multiseed(tdf, exps=["base", "ds_csa_both_s64"], splits=["taco_test"])
        agg_taco.to_csv(res_dir / "multiseed_taco_summary.csv", index=False)

    print("=== 3-SEED SUMMARY (urban_mix_test, NMS-free) ===")
    s = agg_mix[(agg_mix["split"] == "urban_mix_test") & (agg_mix["head"] == "NMS-free")]
    for _, r in s.iterrows():
        print(f"{r['exp']:16s} (n={int(r['n_seeds'])}) | "
              f"AP={r['AP_mean']:.2f}±{r['AP_std']:.2f} | "
              f"AP_s={r['AP_small_mean']:.2f}±{r['AP_small_std']:.2f} | "
              f"AP_m={r['AP_medium_mean']:.2f}±{r['AP_medium_std']:.2f} | "
              f"AP_l={r['AP_large_mean']:.2f}±{r['AP_large_std']:.2f} | "
              f"AR_s={r['AR_small_mean']:.2f}±{r['AR_small_std']:.2f}")

    fig1_progression(res_dir, out_dir)
    fig2_multiseed_urban_mix(agg_mix, out_dir)
    fig3_per_dataset(agg_mix, agg_taco, out_dir)

    def _first_existing(candidates: list[Path]) -> Path | None:
        for p in candidates:
            if p.exists():
                return p
        return None

    base_pt = _first_existing([
        Path("/content/runs/round1a/base_s0/weights/best.pt"),
        Path("/content/runs/multiseed_mix/base_s1/weights/best.pt"),
        Path("/content/runs/multiseed_mix/base_s2/weights/best.pt"),
    ])
    ours_pt = _first_existing([
        Path("/content/runs/round3b/ds_csa_both_s64_s0/weights/best.pt"),
        Path("/content/runs/multiseed_mix/ds_csa_both_s64_s1/weights/best.pt"),
        Path("/content/runs/multiseed_mix/ds_csa_both_s64_s2/weights/best.pt"),
    ])
    if base_pt and ours_pt:
        print(f"Generating qualitative grid using {base_pt} vs {ours_pt}")
        fig4_qualitative(base_pt, ours_pt, out_dir)
    else:
        print("Skipping fig4_qualitative: missing best.pt", base_pt, ours_pt)
    fig5_curves_and_ratios(out_dir)
    print("Generated all 5 figures in", out_dir)


if __name__ == "__main__":
    main()
