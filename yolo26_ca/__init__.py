"""YOLO26 Cross-Scale Attention, Lossless SPD-P2 Fusion, Surgical P2-Head, and SA-NWD package."""
from .modules import CrossAttnConcat, PooledCrossAttnConcat, SPDP2CrossAttnConcat
from .losses import SizeAdaptiveNWDLoss, ScaleAwareTaskAlignedAssigner, patch_sa_nwd_loss, patch_sa_assigner
from .models import (
    EXPERIMENTS,
    apply_mods,
    make_trainer,
    build_model,
    ca_layers,
    branch_ratios,
    surgical_load_yolo26n_to_p2,
)
