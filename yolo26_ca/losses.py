"""Size-Adaptive Normalized Wasserstein Distance (SA-NWD) bounding box loss for YOLO26."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import TaskAlignedAssigner, bbox2dist


def nwd_similarity_xyxy(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor, constant: float = 12.8) -> torch.Tensor:
    """Normalized 2D Gaussian Wasserstein Distance similarity in [0, 1] for xyxy pixel boxes."""
    px1, py1, px2, py2 = pred_xyxy.unbind(-1)
    tx1, ty1, tx2, ty2 = target_xyxy.unbind(-1)

    pw = (px2 - px1).clamp(min=1e-4)
    ph = (py2 - py1).clamp(min=1e-4)
    pcx = (px1 + px2) * 0.5
    pcy = (py1 + py2) * 0.5

    tw = (tx2 - tx1).clamp(min=1e-4)
    th = (ty2 - ty1).clamp(min=1e-4)
    tcx = (tx1 + tx2) * 0.5
    tcy = (ty1 + ty2) * 0.5

    w2_sq = (pcx - tcx).pow(2) + (pcy - tcy).pow(2) + 0.25 * ((pw - tw).pow(2) + (ph - th).pow(2))
    w2 = torch.sqrt(w2_sq.clamp(min=1e-8))
    return torch.exp(-w2 / constant).unsqueeze(-1)


class SizeAdaptiveNWDLoss(BboxLoss):
    """Drop-in replacement for Ultralytics BboxLoss with Size-Adaptive NWD + CIoU blending.

    For small ground-truth boxes (area < 32^2 px at input scale), NWD provides smooth,
    non-zero localization gradients even under 1-3 px jitter or zero IoU overlap.
    For large ground-truth boxes (area > 96^2 px), the NWD weight alpha(A) decays smoothly to ~0,
    preserving pure CIoU localization so AP_large is fully protected.
    """

    def __init__(
        self,
        reg_max: int = 1,
        alpha_max: float = 0.5,
        constant: float = 12.8,
        scale_sigma: float = 32.0,
        small_weight_boost: float = 0.0,
    ):
        super().__init__(reg_max=reg_max)
        self.alpha_max = float(alpha_max)
        self.constant = float(constant)
        self.scale_area = 2.0 * (float(scale_sigma) ** 2)
        self.small_weight_boost = float(small_weight_boost)

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fg_idx = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg_idx].sum(-1, keepdim=True)

        p_s = pred_bboxes[fg_idx]
        t_s = target_bboxes[fg_idx]

        # Standard CIoU in stride units (scale-invariant)
        iou = bbox_iou(p_s, t_s, xywh=False, CIoU=True)

        # Convert foreground boxes to pixel units for NWD & area computation
        st = stride[fg_idx[1]] if stride.ndim == 2 else stride[fg_idx]
        p_px = p_s * st
        t_px = t_s * st

        tw = (t_px[:, 2] - t_px[:, 0]).clamp(min=1e-4)
        th = (t_px[:, 3] - t_px[:, 1]).clamp(min=1e-4)
        area_px = (tw * th).unsqueeze(-1)

        # Size-adaptive NWD weight: ~alpha_max for tiny boxes, ~0 for large boxes
        alpha = self.alpha_max * torch.exp(-area_px / self.scale_area)
        nwd = nwd_similarity_xyxy(p_px, t_px, constant=self.constant)

        # Optional mild gradient emphasis on small boxes without down-weighting large boxes
        if self.small_weight_boost > 0.0:
            size_boost = 1.0 + self.small_weight_boost * torch.exp(-area_px / self.scale_area)
            w_eff = weight * size_boost
        else:
            w_eff = weight

        box_err = (1.0 - alpha) * (1.0 - iou) + alpha * (1.0 - nwd)
        loss_iou = (box_err * w_eff).sum() / target_scores_sum

        # DFL / L1 loss (identical to stock YOLO26 BboxLoss)
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_idx].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_idx]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2].div_(imgsz[1])
            target_ltrb[..., 1::2].div_(imgsz[0])
            pred_dist_n = pred_dist * stride
            pred_dist_n[..., 0::2].div_(imgsz[1])
            pred_dist_n[..., 1::2].div_(imgsz[0])
            loss_dfl = (
                F.l1_loss(pred_dist_n[fg_idx], target_ltrb[fg_idx], reduction="none").mean(-1, keepdim=True) * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl


def patch_sa_nwd_loss(
    criterion,
    alpha_max: float = 0.5,
    constant: float = 12.8,
    scale_sigma: float = 32.0,
    small_weight_boost: float = 0.0,
):
    """Patch both one2many and one2one sub-losses of E2EDetectLoss with SizeAdaptiveNWDLoss."""
    targets = []
    if hasattr(criterion, "one2many") and hasattr(criterion, "one2one"):
        targets.extend([criterion.one2many, criterion.one2one])
    elif hasattr(criterion, "bbox_loss"):
        targets.append(criterion)
    for sub in targets:
        reg_max = sub.reg_max
        dev = sub.device
        sub.bbox_loss = SizeAdaptiveNWDLoss(
            reg_max=reg_max,
            alpha_max=alpha_max,
            constant=constant,
            scale_sigma=scale_sigma,
            small_weight_boost=small_weight_boost,
        ).to(dev)
    return criterion


class ScaleAwareTaskAlignedAssigner(TaskAlignedAssigner):
    """Prevents stride-4 P2 anchors from stealing large GT objects (area > max_p2_side^2) from P4/P5.

    In a 4-head [4, 8, 16, 32] detector, P2 occupies exactly 64/85 of total anchors (e.g., 25,600 / 34,000 at 640px).
    Without scale masking, P2 has ~55x more anchor centers inside a large box than P5 and steals positive assignments,
    degrading AP_large. Masking P2 for large boxes keeps 100% of large-object supervision on P3/P4/P5 while P2
    specializes exclusively on small & medium targets.
    """

    def __init__(self, *args, max_p2_side: float = 96.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_p2_side = float(max_p2_side)

    def select_candidates_in_gts(self, xy_centers, gt_bboxes, mask_gt, eps=1e-9):
        mask = super().select_candidates_in_gts(xy_centers, gt_bboxes, mask_gt, eps=eps)
        n_tot = xy_centers.shape[0]
        if (n_tot * 64) % 85 == 0:
            n_p2 = (n_tot * 64) // 85
            gt_w = (gt_bboxes[..., 2] - gt_bboxes[..., 0]).clamp(min=0.0)
            gt_h = (gt_bboxes[..., 3] - gt_bboxes[..., 1]).clamp(min=0.0)
            is_large = (gt_w * gt_h) > (self.max_p2_side ** 2)  # (b, n_boxes)
            mask[..., :n_p2] = mask[..., :n_p2] & (~is_large.unsqueeze(-1))
        return mask


def patch_sa_assigner(criterion, max_p2_side: float = 96.0):
    """Patch both one2many and one2one assigners of E2EDetectLoss with ScaleAwareTaskAlignedAssigner."""
    targets = []
    if hasattr(criterion, "one2many") and hasattr(criterion, "one2one"):
        targets.extend([criterion.one2many, criterion.one2one])
    elif hasattr(criterion, "assigner"):
        targets.append(criterion)
    for sub in targets:
        old = sub.assigner
        new_a = ScaleAwareTaskAlignedAssigner(
            topk=old.topk,
            num_classes=old.num_classes,
            alpha=old.alpha,
            beta=old.beta,
            stride=list(old.stride),
            eps=old.eps,
            topk2=old.topk2,
            max_p2_side=max_p2_side,
        )
        assert new_a.topk == old.topk and new_a.topk2 == old.topk2, f"Assigner mismatch: {new_a.topk}/{new_a.topk2} vs {old.topk}/{old.topk2}"
        sub.assigner = new_a
    return criterion
