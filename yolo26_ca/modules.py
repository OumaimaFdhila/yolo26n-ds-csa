"""Novel cross-scale attention and detail-preserving fusion modules for YOLO26."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv


class CrossAttnConcat(nn.Module):
    """Cross-Scale Attention Fusion replacing Concat(U, X) with Concat(U, X + W_o * CrossAttn(Q=X, K,V=Z)).

    Enhancements over v2:
    - GroupNorm pre-normalization on Q and K/V stabilizes cross-scale attention between shallow (P3/P2)
      and deep (P5) features without changing the zero-init residual property.
    - Zero-initialized 1x1 output projection W_o guarantees exact equivalence to stock YOLO26n at init.
    - Optional spatial pooling of Z (kv_pool) enables fast O(HW * k^2) global context querying at P2 (160x160).
    """

    def __init__(
        self,
        c_u: int,
        c_x: int,
        c_z: int,
        dim: int | None = None,
        heads: int = 4,
        kv_pool: int = 0,
        use_norm: bool = True,
        drop: float = 0.0,
    ):
        super().__init__()
        dim = dim or c_x
        assert dim % heads == 0, f"dim={dim} must be divisible by heads={heads}"
        self.c_u = c_u
        self.c_x = c_x
        self.c_z = c_z
        self.dim = dim
        self.heads = heads
        self.kv_pool = kv_pool
        self.use_norm = use_norm
        self.drop_p = drop

        g_x = min(8, c_x) if c_x % min(8, c_x) == 0 else 1
        g_z = min(8, c_z) if c_z % min(8, c_z) == 0 else 1
        self.norm_x = nn.GroupNorm(g_x, c_x) if use_norm else nn.Identity()
        self.norm_z = nn.GroupNorm(g_z, c_z) if use_norm else nn.Identity()

        self.q = Conv(c_x, dim, 1, act=False)
        self.kv = Conv(c_z, 2 * dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, g=dim, act=False)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.proj = nn.Conv2d(dim, c_x, 1, bias=False)
        nn.init.zeros_(self.proj.weight)

        self.record = False
        self.last_ratio = 0.0

    def attend(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        h, dh = self.heads, self.dim // self.heads

        xn = self.norm_x(x)
        zn = self.norm_z(z)
        if self.kv_pool > 0 and (zn.shape[-2] > self.kv_pool or zn.shape[-1] > self.kv_pool):
            zn = F.adaptive_avg_pool2d(zn, (self.kv_pool, self.kv_pool))

        q = self.q(xn).view(B, h, dh, H * W).transpose(-1, -2)          # (B, h, HW, dh)
        k, v = self.kv(zn).split(self.dim, dim=1)
        v = v + self.pe(v)
        k = k.flatten(2).view(B, h, dh, -1).transpose(-1, -2)          # (B, h, hw, dh)
        v = v.flatten(2).view(B, h, dh, -1).transpose(-1, -2)

        a = F.scaled_dot_product_attention(q, k, v)                     # (B, h, HW, dh)
        out = self.drop(a.transpose(-1, -2).reshape(B, self.dim, H, W))
        return self.proj(out)

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        u, x, z = xs
        b = self.attend(x, z)
        if getattr(self, "record", False):
            self.last_ratio = (b.float().norm() / x.float().norm().clamp_min(1e-12)).item()
        return torch.cat((u, x + b), dim=1)

    def extra_repr(self) -> str:
        return (
            f"c_u={self.c_u}, c_x={self.c_x}, c_z={self.c_z}, dim={self.dim}, "
            f"heads={self.heads}, kv_pool={self.kv_pool}, use_norm={self.use_norm}"
        )


class PooledCrossAttnConcat(CrossAttnConcat):
    """CrossAttnConcat specialized for P2 (160x160): dual-pooled P5 context (avg + max -> 2*k^2 tokens).

    Max-pooling preserves peak salient object responses from P5 while Avg-pooling preserves global scene context,
    giving P2 both 'where is the scene background' and 'what salient litter signatures exist' at <0.4 GFLOPs.
    """

    def __init__(
        self,
        c_u: int,
        c_x: int,
        c_z: int,
        dim: int | None = None,
        heads: int = 4,
        kv_pool: int = 10,
        drop: float = 0.0,
    ):
        super().__init__(c_u=c_u, c_x=c_x, c_z=c_z, dim=dim, heads=heads, kv_pool=kv_pool, use_norm=True, drop=drop)

    def attend(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        h, dh = self.heads, self.dim // self.heads

        xn = self.norm_x(x)
        zn = self.norm_z(z)
        if self.kv_pool > 0 and (zn.shape[-2] > self.kv_pool or zn.shape[-1] > self.kv_pool):
            z_avg = F.adaptive_avg_pool2d(zn, (self.kv_pool, self.kv_pool))
            z_max = F.adaptive_max_pool2d(zn, (self.kv_pool, self.kv_pool))
            k_a, v_a = self.kv(z_avg).split(self.dim, dim=1)
            k_m, v_m = self.kv(z_max).split(self.dim, dim=1)
            v_a = v_a + self.pe(v_a)
            v_m = v_m + self.pe(v_m)
            k = torch.cat((k_a.flatten(2), k_m.flatten(2)), dim=-1)    # (B, dim, 2*k^2)
            v = torch.cat((v_a.flatten(2), v_m.flatten(2)), dim=-1)
        else:
            k, v = self.kv(zn).split(self.dim, dim=1)
            v = v + self.pe(v)
            k = k.flatten(2)
            v = v.flatten(2)

        q = self.q(xn).view(B, h, dh, H * W).transpose(-1, -2)
        k = k.view(B, h, dh, -1).transpose(-1, -2)
        v = v.view(B, h, dh, -1).transpose(-1, -2)

        a = F.scaled_dot_product_attention(q, k, v)
        out = self.drop(a.transpose(-1, -2).reshape(B, self.dim, H, W))
        return self.proj(out)


def space_to_depth_2x(x: torch.Tensor) -> torch.Tensor:
    """Lossless 2x Space-to-Depth (SPD-Conv): (B, C, 2H, 2W) -> (B, 4C, H, W)."""
    return torch.cat(
        [x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]],
        dim=1,
    )


class SPDP2CrossAttnConcat(nn.Module):
    """3-head detail-preserving fusion at P3 (L15): combines lossless SPD(P2) detail + P5 Cross-Scale Attention.

    Inputs: [U (upsampled P4), X (backbone P3, 80x80), Z (P5 context, 20x20), P2 (backbone P2, 160x160)]
    Output: Concat(U, X + W_spd(SPD(P2)) + W_ca(CrossAttn(Q=X_enriched, K,V=Z)))
    Both residual projections are zero-initialized -> exact equivalence to stock YOLO26n at init!
    """

    def __init__(self, c_u: int, c_x: int, c_z: int, c_p2: int, dim: int | None = None, heads: int = 4):
        super().__init__()
        dim = dim or c_x
        self.c_u, self.c_x, self.c_z, self.c_p2 = c_u, c_x, c_z, c_p2
        self.dim, self.heads = dim, heads

        # Lossless SPD(P2) branch: 4*c_p2 -> c_x (bottleneck + zero-init output proj)
        self.spd_reduce = Conv(4 * c_p2, c_x, 1, act=True)
        self.spd_dw = Conv(c_x, c_x, 3, g=c_x, act=True)
        self.spd_proj = nn.Conv2d(c_x, c_x, 1, bias=False)
        nn.init.zeros_(self.spd_proj.weight)

        # Cross-scale attention branch: Q = enriched P3, K/V = P5
        self.ca = CrossAttnConcat(c_u=c_u, c_x=c_x, c_z=c_z, dim=dim, heads=heads, kv_pool=0, use_norm=True)
        self.record = False
        self.last_ratio = 0.0
        self.last_spd_ratio = 0.0

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        u, x, z, p2 = xs
        # Align spatial size if input isn't divisible by 4 (safe guard)
        spd = space_to_depth_2x(p2)
        if spd.shape[-2:] != x.shape[-2:]:
            spd = F.interpolate(spd, size=x.shape[-2:], mode="bilinear", align_corners=False)
        b_spd = self.spd_proj(self.spd_dw(self.spd_reduce(spd)))
        x_det = x + b_spd
        b_ca = self.ca.attend(x_det, z)
        if getattr(self, "record", False):
            x_norm = x.float().norm().clamp_min(1e-12)
            self.last_spd_ratio = (b_spd.float().norm() / x_norm).item()
            self.last_ratio = ((b_spd + b_ca).float().norm() / x_norm).item()
        return torch.cat((u, x_det + b_ca), dim=1)
