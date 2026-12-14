#!/usr/bin/env python
"""TriMED: Tri-modal Multi-granularity Evidence Decoder.

The decoder is composed of a compact set of building blocks (multi-scale
channel attention, spatially competitive attention gates, decoder stages,
bottlenecks, refinement blocks, context aggregators) plus the
TriMED-specific adaptations (marked [TriMED]):
  * modality-native evidence pyramids
      CXR : 8x8 -> 4x4 -> 2x2 -> 1x1   (true 2D maps)
      ECG : 20x1 -> 10x1 -> 5x1 -> 1x1 (temporal patches as Hx1 maps, so the
             original Conv2d 3x3 / 5x5 kernels become 1D temporal kernels.)
      EHR : no pyramid; 4 feature blocks + global token are pooled by a
             Bottleneck into a single context vector injected at every level.
  * two per-modality decoder streams (CXR, ECG) that share the L4 Bottleneck
    output and see each other's previous-level state through ContextAggregator.
  * availability-masked modality competition at every level.
  * depth supervision on pooled evidence levels (main head + 3 aux heads).
  * edge supervision has no classification analogue and is exposed as an
    optional disagreement head (off by default).
  * MNMSCABlock (MN-MSCA): regional multi-scale channel attention with
    modality-native 2D (CXR) and 1D temporal (ECG) pooling.

Input interface
---------------
    out = model(x_e, x_c, x_g, a_c=..., a_g=..., cxr_levels=..., ecg_levels=...)

    x_e : (B, ehr_dim)                        EHR feature vector
    x_c : (B, 64, cxr_dim)                    CXR tokens, 8x8 grid [fallback]
    x_g : (B, 20, ecg_dim)                    ECGFounder tokens     [fallback]
    a_c : (B,) float/bool, 1 = CXR present (default all ones)
    a_g : (B,) float/bool, 1 = ECG present
    cxr_levels / ecg_levels : optional list of 4 tensors, L1..L4, each
        (B, H*W, C).  When provided, the model uses the re-extracted
        intermediate features instead of pooling the last-layer tokens.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# [TriMED] module-ablation switches (Section 4.5 of the paper)
# ===========================================================================
class _AblConfig:
    """Ablation switches; train_tri.py sets these from argparse before
    build_model().  The defaults reproduce the full TriMED model exactly,
    so the all-on code path is bit-identical to the published runs."""

    def __init__(self):
        self.seb = True        # L4 shared-evidence bottleneck + EHR bottleneck
        self.ca = True         # ContextAggregator stage injection
        self.rb = True         # RefinementBlock after each stage sum
        self.sca = True        # SCA-Gate skip attention (decoder_block.att)
        self.md = "gate"       # gate | guided3 | uniform | scalar | attnunet
        self.ra = True         # ResidualAttention inside Bottleneck / CA
        self.msc = "mn"        # mn | none | se | eca  (channel-attention variant)


ABL = _AblConfig()


# ===========================================================================
# Decoder building blocks
# ===========================================================================
def get_num_groups(num_channels):
    for g in [32, 16, 8, 4, 2, 1]:

        if num_channels % g == 0 and 4 <= (num_channels // g) <= 32:
            return g

    return 1


class MNMSCABlock(nn.Module):
    """[TriMED] MN-MSCA channel attention (Eq. 4), with ablation variants
    selected by ABL.msc: "mn" (ours) | "none" (attention removed) |
    "se" (Hu et al., CVPR 2018) | "eca" (Wang et al., CVPR 2020)."""

    def __init__(
        self,
        channels,
        gamma=2,
        b=1,
        pool_scales=(1, 2, 4),
        is_encoder=True,
        tau_init=1.0,
        tau_min=0.5,
        tau_max=2.0,
        mode="2d",
    ):
        super().__init__()


        self.channels = channels
        self.is_encoder = is_encoder
        self.mode = mode
        self.variant = ABL.msc


        if self.variant == "none":
            # [ablation] channel attention removed entirely (identity)
            return
        if self.variant == "se":
            # [ablation] SE-Net attention (Hu et al., CVPR 2018), r = 16
            red = max(1, channels // 16)
            self.se_attn = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, red, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(red, channels, 1),
                nn.Sigmoid(),
            )
            return
        if self.variant == "eca":
            # [ablation] ECA-Net attention (Wang et al., CVPR 2020)
            k = self.get_kernel_size(channels, gamma, b)
            self.eca_conv = nn.Conv1d(
                in_channels=1,
                out_channels=1,
                kernel_size=k,
                padding=(k - 1) // 2,
                bias=False,
            )
            self.sigmoid = nn.Sigmoid()
            return


        if not is_encoder:
            gamma *= 1.2
            b *= 0.8


        self.k_size = self.get_kernel_size(channels, gamma, b)


        self.pool_scales = pool_scales

        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=1,
                out_channels=1,
                kernel_size=self.k_size,
                padding=(self.k_size - 1) // 2,
                bias=False
            )
            for _ in self.pool_scales
        ])


        self.log_tau = nn.Parameter(torch.log(torch.tensor(tau_init)))
        self.tau_min = tau_min
        self.tau_max = tau_max


        self.sigmoid = nn.Sigmoid()


    def get_kernel_size(self, C, gamma, b):
        k = int(abs((math.log2(C) / gamma) + b))
        return k + 1 if k % 2 == 0 else k


    def _regional_logits(self, x, pool_size, conv):
        """[TriMED] One channel logit per region at one scale."""
        b, c, h, w = x.shape
        mode = self.mode
        if mode == "1d":                      # ECG: temporal only
            pooled = F.adaptive_avg_pool2d(x, (min(pool_size, h), 1))
        else:                                 # CXR: 2D regions
            pooled = F.adaptive_avg_pool2d(
                x, (min(pool_size, h), min(pool_size, w)))
        n = pooled.shape[2] * pooled.shape[3]
        desc = pooled.flatten(2).transpose(1, 2)          # (B, N, C)
        logits = conv(desc.reshape(-1, 1, c)).reshape(b, n, c)
        return logits.mean(dim=1)                          # (B, C)

    def forward(self, x):
        if self.variant == "none":
            return x
        if self.variant == "se":
            return x * self.se_attn(x)
        if self.variant == "eca":
            s = x.mean(dim=(2, 3))                        # (B, C)
            att = self.sigmoid(self.eca_conv(s.unsqueeze(1)))
            return x * att.transpose(1, 2).unsqueeze(-1)  # (B, C, 1, 1)

        logits = 0
        for pool_size, conv in zip(self.pool_scales, self.convs):
            logits = logits + self._regional_logits(x, pool_size, conv)
        logits = logits / len(self.pool_scales)

        tau = torch.exp(self.log_tau)
        tau = torch.clamp(tau, self.tau_min, self.tau_max)

        att = self.sigmoid(logits.unsqueeze(-1).unsqueeze(-1) / tau)
        att = att / (att.mean(dim=1, keepdim=True) + 1e-6)
        return x * att


class NonLocalBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()


        self.channels = channels


        inter_channels = max(1, channels // reduction)


        self.conv_mask = nn.Conv2d(channels, 1, kernel_size=1)


        self.transform = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, bias=False),
            nn.LayerNorm([inter_channels, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, bias=False)
        )


    def forward(self, x):
        B, C, H, W = x.shape


        mask = self.conv_mask(x)                 # [B, 1, H, W]


        mask = mask.view(B, 1, H * W)


        attn = torch.softmax(mask, dim=-1)       # [B, 1, HW]


        x_flat = x.view(B, C, H * W)


        context = torch.bmm(
            x_flat, attn.transpose(1, 2)
        )                                         # [B, C, 1]


        context = context.view(B, C, 1, 1)


        out = self.transform(context)


        return out


class ResidualAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()


        self.res_attn_block = NonLocalBlock(channels)


    def forward(self, x):

        attn_out = self.res_attn_block(x)


        return x + attn_out


class attention_gate(nn.Module):
    def __init__(self, g_c, x_c, inter_c, eca_mode="2d"):
        super().__init__()


        self.se_x = MNMSCABlock(x_c, is_encoder=True, mode=eca_mode)


        self.se_g = MNMSCABlock(g_c, is_encoder=False, mode=eca_mode)


        self.theta = nn.Sequential(
            nn.Conv2d(g_c, inter_c, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(inter_c), inter_c),
            nn.SiLU(),

            nn.Conv2d(
                inter_c, inter_c,
                kernel_size=3,
                padding=2,
                dilation=2,
                groups=inter_c,
                bias=False
            ),
            nn.GroupNorm(get_num_groups(inter_c), inter_c),
            nn.SiLU()
        )


        self.phi = nn.Sequential(
            nn.Conv2d(x_c, inter_c, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(inter_c), inter_c),
            nn.SiLU(),

            nn.Conv2d(
                inter_c, inter_c,
                kernel_size=3,
                padding=2,
                dilation=2,
                groups=inter_c,
                bias=False
            ),
            nn.GroupNorm(get_num_groups(inter_c), inter_c),
            nn.SiLU()
        )


        self.global_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(g_c + x_c, inter_c, 1),
            nn.SiLU(),
            nn.Sigmoid()
        )


        self.dw3 = nn.Conv2d(
            inter_c, inter_c,
            kernel_size=3,
            padding=1,
            groups=inter_c,
            bias=False
        )

        self.dw5 = nn.Conv2d(
            inter_c, inter_c,
            kernel_size=5,
            padding=2,
            groups=inter_c,
            bias=False
        )


        self.score_proj = nn.Conv2d(inter_c, 1, 1, bias=False)


        self.log_tau = nn.Parameter(torch.log(torch.tensor(0.7)))
        self.tau_min = 0.3
        self.tau_max = 2.0


        self.att = nn.Sequential(
            nn.GroupNorm(1, inter_c),
            nn.Conv2d(inter_c, 1, 1),
            nn.Hardsigmoid()
        )


    def forward(self, g, x):


        x = self.se_x(x)
        g = self.se_g(g)


        theta_x = self.theta(g)
        phi_g = self.phi(x)


        fused = F.normalize(theta_x * phi_g, p=2, dim=1)


        fused = fused + self.global_fc(
            torch.cat([g, x], dim=1)
        ) * fused


        selector_feat = self.dw3(fused) + self.dw5(fused)
        score = self.score_proj(selector_feat)  # [B, 1, H, W]


        tau = torch.exp(self.log_tau)
        tau = torch.clamp(tau, self.tau_min, self.tau_max)

        B, _, H, W = score.shape
        alpha_spatial = F.softmax(
            score.view(B, -1) / tau,
            dim=-1
        ).view(B, 1, H, W)


        fused = fused * (1.0 + alpha_spatial)


        alpha = self.att(fused + 1e-5)


        return x * alpha


class conv_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()


        groups = get_num_groups(out_c)


        self.conv = nn.Sequential(


            nn.Conv2d(
                in_c, in_c,
                kernel_size=3,
                padding=1,
                groups=in_c,
                bias=False
            ),
            nn.GroupNorm(get_num_groups(in_c), in_c),
            nn.SiLU(),


            nn.Conv2d(
                in_c, out_c,
                kernel_size=1,
                bias=False
            ),
            nn.GroupNorm(groups, out_c),
            nn.SiLU(),


            nn.Conv2d(
                out_c, out_c,
                kernel_size=3,
                padding=1,
                groups=out_c,
                bias=False
            ),
            nn.GroupNorm(groups, out_c),
            nn.SiLU(),


            nn.Conv2d(
                out_c, out_c,
                kernel_size=1,
                bias=False
            ),
            nn.GroupNorm(groups, out_c),
            nn.SiLU(),
        )


    def forward(self, x):
        return self.conv(x)


class decoder_block(nn.Module):
    def __init__(self, g_c, x_c, out_c, eca_mode="2d"):
        super().__init__()


        self.up = nn.ConvTranspose2d(
            g_c, out_c,
            kernel_size=2,
            stride=2
        )


        self.use_att = (x_c >= 64) and ABL.sca   # [TriMED] SCA-Gate ablation


        if x_c > 0:

            if self.use_att:

                self.att = attention_gate(
                    out_c,            # decoder channels (guidance)
                    x_c,              # encoder channels (to be gated)
                    max(1, x_c // 2), # intermediate latent width
                    eca_mode=eca_mode,
                )
            else:

                self.att = None


            self.conv = conv_block(
                out_c + x_c,
                out_c
            )
        else:

            self.att = None
            self.conv = conv_block(out_c, out_c)


    def forward(self, g, x):


        g = self.up(g)


        if x is not None:


            if g.shape[2:] != x.shape[2:]:
                g = F.interpolate(
                    g,
                    size=x.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )

            if self.att is not None:
                x = self.att(g, x)


            g = torch.cat([g, x], dim=1)


        return self.conv(g)


class Bottleneck(nn.Module):
    def __init__(self, in_ch, out_ch=512):
        super().__init__()


        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1)

        # [TriMED] channel recalibration before convolutional refinement
        self.eca = MNMSCABlock(out_ch, mode="1d")


        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(get_num_groups(out_ch), out_ch),
            nn.SiLU(),

            # Injects global spatial context
            ResidualAttention(out_ch) if ABL.ra else nn.Identity()
        )


    def forward(self, x):
        return self.refine(self.eca(self.proj(x)))


class RefinementBlock(nn.Module):
    def __init__(self, ch, spatial_focus=False, eca_mode="2d"):
        super().__init__()


        self.conv = conv_block(ch, ch)


        self.att = MNMSCABlock(ch, mode=eca_mode)


        self.spatial = (
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch)
            if spatial_focus else nn.Identity()
        )


    def forward(self, x):

        return self.att(self.spatial(self.conv(x)))


class ContextAggregator(nn.Module):
    def __init__(self, in_channels, out_ch):
        super().__init__()


        self.proj = nn.ModuleList([
            nn.Conv2d(c, out_ch, kernel_size=1)
            for c in in_channels
        ])


        self.global_attn = (ResidualAttention(out_ch) if ABL.ra
                            else nn.Identity())


    def forward(self, feats, target_size, valid=None):


        fused = 0
        n = 0
        for i, (f, proj) in enumerate(zip(feats, self.proj)):
            if valid is not None and not valid[i]:
                continue
            f = F.interpolate(
                proj(f),
                size=target_size,
                mode="bilinear",
                align_corners=False
            )
            fused = fused + f
            n += 1


        return self.global_attn(fused / max(n, 1))


# ===========================================================================
# [TriMED] additions
# ===========================================================================
DEC_C = (64, 128, 320, 512)          # L1 (finest) .. L4 (coarsest)

CXR_GRIDS = ((8, 8), (4, 4), (2, 2), (1, 1))
ECG_GRIDS = ((20, 1), (10, 1), (5, 1), (1, 1))


def _tokens_to_map(tokens: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """(B, N, C) -> (B, C, H, W).  N must equal H*W."""
    b, n, c = tokens.shape
    h, w = grid
    if n != h * w:
        raise ValueError(
            f"expected {h * w} tokens for grid {grid}, got {n}. "
            "Pool the re-extracted features to the grid declared in "
            "CXR_GRIDS / ECG_GRIDS before calling the model."
        )
    return tokens.transpose(1, 2).reshape(b, c, h, w)


def _pool_to_grid(x: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """Adaptive-average-pool a (B, C, H, W) map to a target grid."""
    return F.adaptive_avg_pool2d(x, grid)


class MSCARegionScorer(nn.Module):
    """[TriMED v2] MN-MSCA-style regional descriptor -> channel attention -> score.

    Mirrors Eq. 4 (multi-scale regional pooling, per-scale shared Conv1d,
    temperature sigmoid, mean normalisation) but returns the attention
    vector a in (B, C) and a scalar competition score.
    """

    def __init__(self, channels, mode="2d", gamma=2, b=1, tau_init=1.0):
        super().__init__()
        self.channels = channels
        self.mode = mode
        self.k_size = int(abs((math.log2(channels) / gamma) + b))
        self.k_size += 1 if self.k_size % 2 == 0 else 0
        self.scales = (1, 2, 4) if mode != "ehr" else (1,)
        self.convs = nn.ModuleList([
            nn.Conv1d(1, 1, self.k_size, padding=(self.k_size - 1) // 2,
                      bias=False)
            for _ in self.scales])
        self.log_tau = nn.Parameter(torch.log(torch.tensor(tau_init)))
        self.score = nn.Linear(channels, 1)

    def forward(self, x):
        """x: (B, C, H, W) -> (att (B, C), score (B, 1))."""
        logits = 0
        for pool_size, conv in zip(self.scales, self.convs):
            b, c, h, w = x.shape
            if self.mode == "1d":                     # ECG: temporal segments
                pooled = F.adaptive_avg_pool2d(x, (min(pool_size, h), 1))
            else:                                     # CXR / EHR: 2D regions
                pooled = F.adaptive_avg_pool2d(
                    x, (min(pool_size, h), min(pool_size, w)))
            n = pooled.shape[2] * pooled.shape[3]
            desc = pooled.flatten(2).transpose(1, 2)          # (B, N, C)
            lg = conv(desc.reshape(-1, 1, c)).reshape(b, n, c)
            logits = logits + lg.mean(dim=1)
        logits = logits / len(self.scales)
        tau = torch.clamp(torch.exp(self.log_tau), 0.5, 2.0)
        att = torch.sigmoid(logits.unsqueeze(-1).unsqueeze(-1) / tau)
        att = (att / (att.mean(dim=1, keepdim=True) + 1e-6)).squeeze(-1).squeeze(-1)
        return att, self.score(att)


class GuidedMDGate(nn.Module):
    """[TriMED v2] Three-way availability-masked competition (EHR/CXR/ECG)
    with strong-modality residual guidance (per level).

    Scores come from per-modality MN-MSCA-style regional descriptors
    (Section 3.3) instead of flat pooled vectors; the alpha-weighted
    consensus reference guides every stream through a gated residual
    absorption, so strong modalities guide weak ones instead of
    dominating them (Section 3.7).
    """

    def __init__(self, cxr_ch, ecg_ch, ehr_ch, guide_width):
        super().__init__()
        self.gw = guide_width
        self.desc_c = MSCARegionScorer(cxr_ch, mode="2d")
        self.desc_g = MSCARegionScorer(ecg_ch, mode="1d")
        self.desc_e = MSCARegionScorer(ehr_ch, mode="ehr")
        self.score_c = nn.Linear(cxr_ch, 1)
        self.score_g = nn.Linear(ecg_ch, 1)
        self.score_e = nn.Linear(ehr_ch, 1)
        # evidence projections to the common guidance width
        self.proj_c = nn.Identity() if cxr_ch == guide_width \
            else nn.Linear(cxr_ch, guide_width)
        self.proj_g = nn.Identity() if ecg_ch == guide_width \
            else nn.Linear(ecg_ch, guide_width)
        self.proj_e = nn.Linear(ehr_ch, guide_width)
        # per-stream guidance: gate + absorption from the consensus r
        self.gate_c = nn.Sequential(nn.Linear(2 * cxr_ch, cxr_ch),
                                    nn.GELU(), nn.Linear(cxr_ch, cxr_ch))
        self.gate_g = nn.Sequential(nn.Linear(2 * ecg_ch, ecg_ch),
                                    nn.GELU(), nn.Linear(ecg_ch, ecg_ch))
        self.gate_e = nn.Sequential(nn.Linear(2 * ehr_ch, ehr_ch),
                                    nn.GELU(), nn.Linear(ehr_ch, ehr_ch))
        self.abs_c = nn.Linear(guide_width, cxr_ch)
        self.abs_g = nn.Linear(guide_width, ecg_ch)
        self.abs_e = nn.Linear(guide_width, ehr_ch)
        self.out_e = nn.Linear(ehr_ch, guide_width)
        self.sigmoid = nn.Sigmoid()

    def forward(self, map_c, map_g, avail, ehr_ctx,
                pool_d, pool_b, use_e=True):
        """map_c/map_g: pre-pooling stream maps; ehr_ctx: (B, ehr_ch, 1, 1)."""
        v_c = pool_d(map_c)                    # (B, C)
        v_g = pool_b(map_g)                    # (B, C)
        v_e = ehr_ctx.flatten(1)               # (B, ehr_ch)

        # availability over (e, c, g): EHR present iff use_e
        a_e = torch.full_like(avail[:, :1], float(use_e))
        avail3 = torch.cat([a_e, avail], dim=1).bool()      # (B, 3)

        # competition scores from regional descriptors
        _, s_c = self.desc_c(map_c)
        _, s_g = self.desc_g(map_g)
        _, s_e = self.desc_e(ehr_ctx)
        logits = torch.cat([s_e, s_c, s_g], dim=1)          # (B, 3)
        logits = logits.masked_fill(~avail3, -1e9)
        alpha = torch.softmax(logits, dim=1)                # (B, 3)

        # consensus reference in the common width (alpha order: e, c, g;
        # same-subscript weighting as in Eq. 10, i.e. each stream's own
        # competition weight scales its own projected evidence)
        r = alpha[:, 1:2] * self.proj_c(v_c) \
            + alpha[:, 2:3] * self.proj_g(v_g) \
            + alpha[:, 0:1] * self.proj_e(v_e)              # (B, gw)

        # strong-modality guidance: gated residual absorption
        gc = self.sigmoid(self.gate_c(torch.cat([v_c, self.abs_c(r)], -1)))
        gg = self.sigmoid(self.gate_g(torch.cat([v_g, self.abs_g(r)], -1)))
        ge = self.sigmoid(self.gate_e(torch.cat([v_e, self.abs_e(r)], -1)))
        tv_c = v_c + gc * self.abs_c(r)
        tv_g = v_g + gg * self.abs_g(r)
        tv_e = self.out_e(v_e + ge * self.abs_e(r))

        z = (alpha[:, 1:2] * tv_c + alpha[:, 2:3] * tv_g
             + alpha[:, 0:1] * tv_e)                        # (B, gw)

        # alpha over (e, c, g) -> report order (c, g, e) appended later
        alpha_report = torch.cat([alpha[:, 1:3], alpha[:, 0:1]], dim=1)
        return z, alpha_report


class ModalityGate(nn.Module):
    """Availability-masked softmax competition over CXR / ECG at one level."""

    def __init__(self, d: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d, max(1, d // 2)), nn.GELU(),
            nn.Linear(max(1, d // 2), 1),
        )

    def forward(self, feats, avail):
        # feats: list of (B, d); avail: (B, M) bool
        s = torch.stack([self.score(f).squeeze(-1) for f in feats], dim=1)
        s = s.masked_fill(~avail.bool(), -1e9)
        return s.softmax(dim=1)


class ScalarGate(nn.Module):
    """[ablation] Content-independent learned per-level fusion weights."""

    def __init__(self, d: int):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(2))

    def forward(self, feats, avail):
        b = feats[0].shape[0]
        s = self.logits.unsqueeze(0).expand(b, 2)
        s = s.masked_fill(~avail.bool(), -1e9)
        return s.softmax(dim=1)


class UniformGate(nn.Module):
    """[ablation] Equal weights over the available streams (no gate)."""

    def forward(self, feats, avail):
        a = avail.bool().to(feats[0].dtype)
        return a / a.sum(dim=1, keepdim=True).clamp_min(1.0)


class AttnUnetGate(nn.Module):
    """[ablation] Additive sigmoid gating (Attention U-Net formulation)."""

    def __init__(self, d: int):
        super().__init__()
        h = max(1, d // 2)
        self.score = nn.Sequential(
            nn.Linear(2 * d, h), nn.ReLU(inplace=True), nn.Linear(h, 2))

    def forward(self, feats, avail):
        v = torch.cat(feats, dim=1)
        a = torch.sigmoid(self.score(v))
        a = a.masked_fill(~avail.bool(), 0.0)
        return a / a.sum(dim=1, keepdim=True).clamp_min(1e-6)


def make_md_gate(d: int) -> nn.Module:
    """[ablation] MD-Gate slot factory, selected by ABL.md."""
    if ABL.md == "gate":
        return ModalityGate(d)
    if ABL.md == "scalar":
        return ScalarGate(d)
    if ABL.md == "attnunet":
        return AttnUnetGate(d)
    if ABL.md in ("uniform", "concat", "sum", "max", "mult"):
        return UniformGate()      # non-learned fusion rule: zero-parameter placeholder
    raise ValueError(ABL.md)


class AttnPool(nn.Module):
    """Attention pooling over a token map -> (B, C)."""

    def __init__(self, d: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d, max(1, d // 2)), nn.Tanh(),
            nn.Linear(max(1, d // 2), 1),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)          # (B, N, C)
        a = self.score(t).squeeze(-1).softmax(-1)  # (B, N)
        return (a.unsqueeze(-1) * t).sum(1)


class TriMED(nn.Module):
    """Tri-modal Multi-granularity Evidence Decoder.

    See the module docstring for the input contract.
    """

    def __init__(
        self,
        ehr_dim: int = 3312,
        ehr_blocks=(2000, 500, 739, 73),
        cxr_dim: int = 768,
        ecg_dim: int = 1024,
        cxr_level_dims=None,
        ecg_level_dims=None,
        dropout: float = 0.2,
        d: int = 256,                 # accepted for API parity; unused
        dec_c=DEC_C,
        cxr_grids=None,
        ecg_grids=None,
        ehr_l1_tokens: bool = False,
        use_disagreement: bool = False,
        modalities=("e", "c", "g"),
    ):
        super().__init__()
        assert sum(ehr_blocks) == ehr_dim, (sum(ehr_blocks), ehr_dim)
        mods = set(modalities)
        assert mods and mods <= {"e", "c", "g"}, modalities
        self.modalities = frozenset(mods)
        self.use_e = "e" in mods
        self.use_c = "c" in mods
        self.use_g = "g" in mods
        assert len(dec_c) == 4
        self.dec_c = tuple(dec_c)
        self.cxr_grids = tuple(cxr_grids) if cxr_grids else CXR_GRIDS
        self.ecg_grids = tuple(ecg_grids) if ecg_grids else ECG_GRIDS
        self.ehr_dim = ehr_dim
        self.ehr_blocks = tuple(ehr_blocks)
        self.ehr_l1_tokens = ehr_l1_tokens
        self.use_disagreement = use_disagreement
        # keep train_cqf.py's attribute checks happy
        self.use_concepts = False

        cxr_dims = list(cxr_level_dims) if cxr_level_dims else [cxr_dim] * 4
        ecg_dims = list(ecg_level_dims) if ecg_level_dims else [ecg_dim] * 4
        assert len(cxr_dims) == 4 and len(ecg_dims) == 4

        # ---- [TriMED] per-level projections + positional embeddings ------
        self.cxr_proj = nn.ModuleList([
            nn.Conv2d(cxr_dims[l], self.dec_c[l], 1) for l in range(4)])
        self.ecg_proj = nn.ModuleList([
            nn.Conv2d(ecg_dims[l], self.dec_c[l], 1) for l in range(4)])

        self.cxr_pos = nn.ParameterList([
            nn.Parameter(torch.zeros(1, self.dec_c[l], *self.cxr_grids[l]))
            for l in range(4)])
        self.ecg_pos = nn.ParameterList([
            nn.Parameter(torch.zeros(1, self.dec_c[l], *self.ecg_grids[l]))
            for l in range(4)])
        for p in list(self.cxr_pos) + list(self.ecg_pos):
            nn.init.normal_(p, std=0.02)

        # learned missing-modality embeddings (per level)
        self.miss_c = nn.ParameterList([
            nn.Parameter(torch.zeros(1, self.dec_c[l], 1, 1)) for l in range(4)])
        self.miss_g = nn.ParameterList([
            nn.Parameter(torch.zeros(1, self.dec_c[l], 1, 1)) for l in range(4)])

        # ---- [TriMED] EHR context branch --------------------------------
        self.ehr_block_proj = nn.ModuleList([
            nn.Linear(b, self.dec_c[3]) for b in self.ehr_blocks])
        self.ehr_global = nn.Linear(ehr_dim, self.dec_c[3])
        # Bottleneck over the 5-token EHR map
        self.ehr_bottleneck = (Bottleneck(self.dec_c[3], self.dec_c[3])
                               if ABL.seb else None)
        if ehr_l1_tokens:
            self.ehr_l1_proj = nn.Linear(self.dec_c[3], self.dec_c[0])
        else:
            self.ehr_l1_proj = None

        # ---- [TriMED] L4 bottleneck over [EHR, CXR, ECG] ----------------
        self.bottleneck = (Bottleneck(self.dec_c[3], self.dec_c[3])
                           if ABL.seb else None)

        # ---- per-modality decoder streams -------------------------------
        self.cxr_dec3 = decoder_block(self.dec_c[3], self.dec_c[2], self.dec_c[2],
                                      eca_mode="2d")
        self.cxr_dec2 = decoder_block(self.dec_c[2], self.dec_c[1], self.dec_c[1],
                                      eca_mode="2d")
        self.cxr_dec1 = decoder_block(self.dec_c[1], self.dec_c[0], self.dec_c[0],
                                      eca_mode="2d")
        self.ecg_dec3 = decoder_block(self.dec_c[3], self.dec_c[2], self.dec_c[2],
                                      eca_mode="1d")
        self.ecg_dec2 = decoder_block(self.dec_c[2], self.dec_c[1], self.dec_c[1],
                                      eca_mode="1d")
        self.ecg_dec1 = decoder_block(self.dec_c[1], self.dec_c[0], self.dec_c[0],
                                      eca_mode="1d")

        self.cxr_ref3 = (RefinementBlock(self.dec_c[2], spatial_focus=False,
                                         eca_mode="2d")
                         if ABL.rb else nn.Identity())
        self.cxr_ref2 = (RefinementBlock(self.dec_c[1], spatial_focus=True,
                                         eca_mode="2d")
                         if ABL.rb else nn.Identity())
        self.cxr_ref1 = (RefinementBlock(self.dec_c[0], spatial_focus=True,
                                         eca_mode="2d")
                         if ABL.rb else nn.Identity())
        self.ecg_ref3 = (RefinementBlock(self.dec_c[2], spatial_focus=False,
                                         eca_mode="1d")
                         if ABL.rb else nn.Identity())
        self.ecg_ref2 = (RefinementBlock(self.dec_c[1], spatial_focus=True,
                                         eca_mode="1d")
                         if ABL.rb else nn.Identity())
        self.ecg_ref1 = (RefinementBlock(self.dec_c[0], spatial_focus=True,
                                         eca_mode="1d")
                         if ABL.rb else nn.Identity())

        # ---- context aggregators ----------------------------------------
        # each list = [own L1..L4, EHR context, other stream previous state]
        ctx_chs = {
            3: [self.dec_c[0], self.dec_c[1], self.dec_c[2], self.dec_c[3],
                self.dec_c[3], self.dec_c[3]],   # other L4 = 512
            2: [self.dec_c[0], self.dec_c[1], self.dec_c[2], self.dec_c[3],
                self.dec_c[3], self.dec_c[2]],   # other L3 = 320
            1: [self.dec_c[0], self.dec_c[1], self.dec_c[2], self.dec_c[3],
                self.dec_c[3], self.dec_c[1]],   # other L2 = 128
        }
        if ABL.ca:
            self.cxr_ctx3 = ContextAggregator(ctx_chs[3], self.dec_c[2])
            self.cxr_ctx2 = ContextAggregator(ctx_chs[2], self.dec_c[1])
            self.cxr_ctx1 = ContextAggregator(ctx_chs[1], self.dec_c[0])
            self.ecg_ctx3 = ContextAggregator(ctx_chs[3], self.dec_c[2])
            self.ecg_ctx2 = ContextAggregator(ctx_chs[2], self.dec_c[1])
            self.ecg_ctx1 = ContextAggregator(ctx_chs[1], self.dec_c[0])
        else:
            self.cxr_ctx3 = self.cxr_ctx2 = self.cxr_ctx1 = None
            self.ecg_ctx3 = self.ecg_ctx2 = self.ecg_ctx1 = None

        # ---- [TriMED] fusion gates and heads ----------------------------
        if ABL.md == "guided3":
            # [TriMED v2] three-way competition + regional-descriptor guidance
            self.gate4 = GuidedMDGate(self.dec_c[3], self.dec_c[3],
                                      self.dec_c[3], self.dec_c[3])
            self.gate3 = GuidedMDGate(self.dec_c[2], self.dec_c[2],
                                      self.dec_c[3], self.dec_c[2])
            self.gate2 = GuidedMDGate(self.dec_c[1], self.dec_c[1],
                                      self.dec_c[3], self.dec_c[1])
            self.gate1 = GuidedMDGate(self.dec_c[0], self.dec_c[0],
                                      self.dec_c[3], self.dec_c[0])
        else:
            self.gate4 = make_md_gate(self.dec_c[3])
            self.gate3 = make_md_gate(self.dec_c[2])
            self.gate2 = make_md_gate(self.dec_c[1])
            self.gate1 = make_md_gate(self.dec_c[0])
        if ABL.md == "concat":    # [ablation] concatenation fusion rule
            self.fuse4 = nn.Linear(2 * self.dec_c[3], self.dec_c[3])
            self.fuse3 = nn.Linear(2 * self.dec_c[2], self.dec_c[2])
            self.fuse2 = nn.Linear(2 * self.dec_c[1], self.dec_c[1])
            self.fuse1 = nn.Linear(2 * self.dec_c[0], self.dec_c[0])
        else:
            self.fuse4 = self.fuse3 = self.fuse2 = self.fuse1 = None

        if ABL.md != "guided3":
            self.ehr_to_l4 = nn.Linear(self.dec_c[3], self.dec_c[3])
            self.ehr_to_l3 = nn.Linear(self.dec_c[3], self.dec_c[2])
            self.ehr_to_l2 = nn.Linear(self.dec_c[3], self.dec_c[1])
            self.ehr_to_l1 = nn.Linear(self.dec_c[3], self.dec_c[0])
        else:
            self.ehr_to_l4 = self.ehr_to_l3 = None
            self.ehr_to_l2 = self.ehr_to_l1 = None

        self.aux_l4 = nn.Linear(self.dec_c[3], 1)
        self.aux_l3 = nn.Linear(self.dec_c[2], 1)
        self.aux_l2 = nn.Linear(self.dec_c[1], 1)

        head_in = self.dec_c[0] * 3 + self.dec_c[3]   # v_d + v_b + z1 + e_ctx
        self.head = nn.Sequential(
            nn.Linear(head_in, 2 * self.dec_c[3]), nn.LayerNorm(2 * self.dec_c[3]),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * self.dec_c[3], 1),
        )

        self.aux_e = nn.Linear(self.dec_c[3], 1)
        self.aux_c = nn.Linear(self.dec_c[0], 1)
        self.aux_g = nn.Linear(self.dec_c[0], 1)

        # [TriMED] attention pooling (replaces mean) + patch-level MIL heads
        self.pool_d = nn.ModuleList([AttnPool(self.dec_c[l]) for l in range(4)])
        self.pool_b = nn.ModuleList([AttnPool(self.dec_c[l]) for l in range(4)])
        self.mil_d = nn.Conv2d(self.dec_c[0], 1, 1)
        self.mil_b = nn.Conv2d(self.dec_c[0], 1, 1)

        if use_disagreement:
            self.dis_head = nn.Linear(self.dec_c[0], 1)

    # ------------------------------------------------------------------
    # [TriMED] pyramid construction
    # ------------------------------------------------------------------
    def _build_cxr_pyramid(self, x_c, cxr_levels):
        if cxr_levels is not None:
            maps = [_tokens_to_map(t, self.cxr_grids[l])
                    for l, t in enumerate(cxr_levels)]
        else:
            b, n, c = x_c.shape
            side = int(round(n ** 0.5))
            base = x_c.float().transpose(1, 2).reshape(b, c, side, side)
            maps = [_pool_to_grid(base, self.cxr_grids[l]) for l in range(4)]
        out = []
        for l, m in enumerate(maps):
            p = self.cxr_proj[l](m) + self.cxr_pos[l]
            out.append(p)
        return out

    def _build_ecg_pyramid(self, x_g, ecg_levels):
        if ecg_levels is not None:
            maps = [_tokens_to_map(t, self.ecg_grids[l])
                    for l, t in enumerate(ecg_levels)]
        else:
            b, n, c = x_g.shape
            base = x_g.float().transpose(1, 2).reshape(b, c, n, 1)
            maps = [_pool_to_grid(base, self.ecg_grids[l]) for l in range(4)]
        out = []
        for l, m in enumerate(maps):
            p = self.ecg_proj[l](m) + self.ecg_pos[l]
            out.append(p)
        return out

    def _apply_missing(self, maps, mask, miss):
        out = []
        for l, m in enumerate(maps):
            if mask is None:
                out.append(m)
                continue
            keep = mask.bool()[:, None, None, None]
            out.append(torch.where(keep, m,
                                   miss[l].expand_as(m).to(m.dtype)))
        return out

    def _ehr_context(self, x_e):
        e_list, s = [], 0
        for i, bs in enumerate(self.ehr_blocks):
            e_list.append(self.ehr_block_proj[i](x_e[:, s:s + bs]))
            s += bs
        e_list.append(self.ehr_global(x_e))
        e_tok = torch.stack(e_list, dim=1)                 # (B, 5, 512)
        e_map = e_tok.transpose(1, 2).unsqueeze(-1)        # (B, 512, 5, 1)
        if ABL.seb:
            e_map = self.ehr_bottleneck(e_map)
        e_ctx = e_map.mean(dim=2, keepdim=True)            # (B, 512, 1, 1)
        return e_map, e_ctx

    def _fuse_level(self, d, b, avail, ehr_proj, e_ctx, gate,
                    pool_d=None, pool_b=None, use_e=True, fuse=None):
        if ABL.md == "guided3":
            z, alpha = gate(d, b, avail, e_ctx, pool_d, pool_b, use_e)
            return z, alpha
        # d = CXR decoder state, b = ECG decoder state
        v_d = pool_d(d) if pool_d is not None else d.mean(dim=(2, 3))
        v_b = pool_b(b) if pool_b is not None else b.mean(dim=(2, 3))
        if fuse is not None:                                # [ablation] concat
            z = fuse(torch.cat([v_d, v_b], dim=-1))
        elif ABL.md == "sum":                               # [ablation]
            z = v_d + v_b
        elif ABL.md == "max":                               # [ablation]
            z = torch.maximum(v_d, v_b)
        elif ABL.md == "mult":                              # [ablation]
            z = v_d * v_b
        else:
            alpha = gate([v_d, v_b], avail)                 # (B, 2)
            z = alpha[:, 0:1] * v_d + alpha[:, 1:2] * v_b
        if ABL.md in ("concat", "sum", "max", "mult"):
            # element-wise rules have no learned weights; alpha is recorded as the
            # availability-weighted mean of the two streams
            alpha = avail / avail.sum(dim=1, keepdim=True).clamp_min(1.0)
        if use_e:
            z = z + ehr_proj(e_ctx.flatten(1))
        return z, alpha

    # ------------------------------------------------------------------
    def forward(self, x_e, x_c, x_g, a_c=None, a_g=None,
                cxr_levels=None, ecg_levels=None):
        b = x_e.shape[0]
        dev = x_e.device
        if a_c is None:
            a_c = torch.ones(b, device=dev)
        if a_g is None:
            a_g = torch.ones(b, device=dev)

        use_e, use_c, use_g = self.use_e, self.use_c, self.use_g
        a_c = a_c * (1.0 if use_c else 0.0)
        a_g = a_g * (1.0 if use_g else 0.0)

        # ---- pyramids ---------------------------------------------------
        p_c = (self._apply_missing(
            self._build_cxr_pyramid(x_c, cxr_levels), a_c, self.miss_c)
            if use_c else None)
        p_g = (self._apply_missing(
            self._build_ecg_pyramid(x_g, ecg_levels), a_g, self.miss_g)
            if use_g else None)

        # ---- EHR context ------------------------------------------------
        if use_e:
            _, e_ctx = self._ehr_context(x_e)
        else:
            e_ctx = torch.zeros(b, self.dec_c[3], 1, 1,
                                device=dev, dtype=x_e.dtype)

        # ---- L4 bottleneck over the selected modalities -----------------
        if ABL.seb:
            l4_tokens = []
            if use_c:
                l4_tokens.append(p_c[3])
            if use_g:
                l4_tokens.append(p_g[3])
            if use_e:
                l4_tokens.append(e_ctx)
            assert l4_tokens, "at least one modality must be enabled"
            l4 = self.bottleneck(torch.cat(l4_tokens, dim=2))
            idx = 0
            if use_c:
                d4 = l4[:, :, idx:idx + 1, :]
                idx += 1
            else:
                d4 = torch.zeros(b, self.dec_c[3], 1, 1,
                                 device=dev, dtype=l4.dtype)
            if use_g:
                b4 = l4[:, :, idx:idx + 1, :]
                idx += 1
            else:
                b4 = torch.zeros_like(d4)
            if use_e:
                e_ctx = l4[:, :, idx:idx + 1, :]
            else:
                e_ctx = torch.zeros_like(d4)
        else:
            # [ablation] no shared bottleneck: each stream starts from its
            # own coarsest evidence; EHR keeps its plain context vector.
            ref = (p_c[3] if use_c else p_g[3] if use_g else e_ctx)
            d4 = p_c[3] if use_c else torch.zeros(
                b, self.dec_c[3], 1, 1, device=dev, dtype=ref.dtype)
            b4 = p_g[3] if use_g else torch.zeros_like(d4)

        # ---- stage L4 -> L3 ---------------------------------------------
        if use_c:
            d3 = self.cxr_dec3(d4, p_c[2])
            if ABL.ca:
                d3 = d3 + self.cxr_ctx3(
                    [p_c[0], p_c[1], p_c[2], p_c[3], e_ctx, b4],
                    d3.shape[2:], valid=[True, True, True, True, use_e, use_g])
            if ABL.rb:
                d3 = self.cxr_ref3(d3)
        else:
            d3 = torch.zeros(b, self.dec_c[2], *self.cxr_grids[2],
                             device=dev, dtype=x_e.dtype)
        if use_g:
            b3 = self.ecg_dec3(b4, p_g[2])
            if ABL.ca:
                b3 = b3 + self.ecg_ctx3(
                    [p_g[0], p_g[1], p_g[2], p_g[3], e_ctx, d4],
                    b3.shape[2:], valid=[True, True, True, True, use_e, use_c])
            if ABL.rb:
                b3 = self.ecg_ref3(b3)
        else:
            b3 = torch.zeros(b, self.dec_c[2], *self.ecg_grids[2],
                             device=dev, dtype=x_e.dtype)

        # ---- stage L3 -> L2 ---------------------------------------------
        if use_c:
            d2 = self.cxr_dec2(d3, p_c[1])
            if ABL.ca:
                d2 = d2 + self.cxr_ctx2(
                    [p_c[0], p_c[1], p_c[2], p_c[3], e_ctx, b3],
                    d2.shape[2:], valid=[True, True, True, True, use_e, use_g])
            if ABL.rb:
                d2 = self.cxr_ref2(d2)
        else:
            d2 = torch.zeros(b, self.dec_c[1], *self.cxr_grids[1],
                             device=dev, dtype=x_e.dtype)
        if use_g:
            b2 = self.ecg_dec2(b3, p_g[1])
            if ABL.ca:
                b2 = b2 + self.ecg_ctx2(
                    [p_g[0], p_g[1], p_g[2], p_g[3], e_ctx, d3],
                    b2.shape[2:], valid=[True, True, True, True, use_e, use_c])
            if ABL.rb:
                b2 = self.ecg_ref2(b2)
        else:
            b2 = torch.zeros(b, self.dec_c[1], *self.ecg_grids[1],
                             device=dev, dtype=x_e.dtype)

        # ---- stage L2 -> L1 ---------------------------------------------
        if use_c:
            d1 = self.cxr_dec1(d2, p_c[0])
            if ABL.ca:
                d1 = d1 + self.cxr_ctx1(
                    [p_c[0], p_c[1], p_c[2], p_c[3], e_ctx, b2],
                    d1.shape[2:], valid=[True, True, True, True, use_e, use_g])
            if ABL.rb:
                d1 = self.cxr_ref1(d1)
        else:
            d1 = torch.zeros(b, self.dec_c[0], *self.cxr_grids[0],
                             device=dev, dtype=x_e.dtype)
        if use_g:
            b1 = self.ecg_dec1(b2, p_g[0])
            if ABL.ca:
                b1 = b1 + self.ecg_ctx1(
                    [p_g[0], p_g[1], p_g[2], p_g[3], e_ctx, d2],
                    b1.shape[2:], valid=[True, True, True, True, use_e, use_c])
            if ABL.rb:
                b1 = self.ecg_ref1(b1)
        else:
            b1 = torch.zeros(b, self.dec_c[0], *self.ecg_grids[0],
                             device=dev, dtype=x_e.dtype)

        # ---- level-wise fusion ------------------------------------------
        avail = torch.stack([a_c, a_g], dim=1)
        z4, a4 = self._fuse_level(d4, b4, avail, self.ehr_to_l4,
                                  e_ctx, self.gate4, self.pool_d[3],
                                  self.pool_b[3], use_e,
                                  fuse=self.fuse4)
        z3, a3 = self._fuse_level(d3, b3, avail, self.ehr_to_l3,
                                  e_ctx, self.gate3, self.pool_d[2],
                                  self.pool_b[2], use_e,
                                  fuse=self.fuse3)
        z2, a2 = self._fuse_level(d2, b2, avail, self.ehr_to_l2,
                                  e_ctx, self.gate2, self.pool_d[1],
                                  self.pool_b[1], use_e,
                                  fuse=self.fuse2)
        z1, a1 = self._fuse_level(d1, b1, avail, self.ehr_to_l1,
                                  e_ctx, self.gate1, self.pool_d[0],
                                  self.pool_b[0], use_e,
                                  fuse=self.fuse1)

        v_d = self.pool_d[0](d1)
        v_b = self.pool_b[0](b1)
        e_v = e_ctx.flatten(1)
        if self.ehr_l1_proj is not None and use_e:
            # [TriMED] optional ablation: a direct EHR residual at L1
            z1 = z1 + self.ehr_l1_proj(e_v)

        feat = torch.cat([v_d, v_b, z1, e_v], dim=-1)

        out = {
            "logit": self.head(feat).squeeze(-1),
            "h_cls": feat,
            "aux": {
                "ehr": self.aux_e(e_v).squeeze(-1),
                "cxr": self.aux_c(v_d).squeeze(-1),
                "ecg": self.aux_g(v_b).squeeze(-1),
            },
            "aux_levels": [
                self.aux_l4(z4).squeeze(-1),
                self.aux_l3(z3).squeeze(-1),
                self.aux_l2(z2).squeeze(-1),
            ],
            "alpha": torch.stack([a4, a3, a2, a1], dim=1),  # (B,4,2)
            "mil_logits": {
                "cxr": self.mil_d(d1).flatten(1).max(dim=1).values,
                "ecg": self.mil_b(b1).flatten(1).max(dim=1).values,
            },
        }
        if self.use_disagreement:
            out["disagreement"] = self.dis_head(z1).squeeze(-1)
            out["disagreement_target"] = (
                torch.sigmoid(out["aux"]["cxr"])
                - torch.sigmoid(out["aux"]["ecg"])).abs().detach()
        return out


# ===========================================================================
# Concat baseline: like-for-like anchor for the fusion ablation
# ===========================================================================
def _mlp(in_dim: int, d: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout),
    )


class ConcatModel(nn.Module):
    def __init__(self, ehr_dim: int = 3312, cxr_dim: int = 768,
                 ecg_dim: int = 1024, d: int = 256, dropout: float = 0.2):
        super().__init__()
        self.use_concepts = False
        self.ehr = nn.Sequential(
            nn.Linear(ehr_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(512, d),
        )
        self.cxr = _mlp(cxr_dim, d, dropout)
        self.ecg = _mlp(ecg_dim, d, dropout)
        self.miss_c = nn.Parameter(torch.zeros(d))
        self.miss_g = nn.Parameter(torch.zeros(d))
        self.head = nn.Sequential(
            nn.Linear(3 * d, 2 * d), nn.LayerNorm(2 * d), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(2 * d, 1),
        )

    def forward(self, x_e, x_c, x_g, a_c=None, a_g=None, **_):
        b = x_e.shape[0]
        one = torch.ones(b, dtype=torch.bool, device=x_e.device)
        c_mask = a_c.bool() if a_c is not None else one
        g_mask = a_g.bool() if a_g is not None else one
        e = self.ehr(x_e)
        c = self.cxr(x_c.float().mean(1))
        g = self.ecg(x_g.float().mean(1))
        c = torch.where(c_mask[:, None], c, self.miss_c)
        g = torch.where(g_mask[:, None], g, self.miss_g)
        logit = self.head(torch.cat([e, c, g], dim=-1)).squeeze(-1)
        return {"logit": logit, "h_cls": torch.cat([e, c, g], dim=-1)}


def build_model(arm: str, **kw) -> nn.Module:
    if arm in ("trimed", "triad"):
        return TriMED(**kw)
    if arm == "concat":
        return ConcatModel(**{k: v for k, v in kw.items()
                              if k in {"ehr_dim", "cxr_dim", "ecg_dim",
                                       "d", "dropout"}})
    raise ValueError(arm)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
