"""V2 <15M Two-Level Structural-Blueprint Hierarchical Assembly Transformer.

Level 1: MacroPlanner + Blueprint3DHead (~2.8M params)
  1) Generates a high-resolution 3-channel 24x12x12 3D Structural Blueprint from whole-car spec:
       [target_solid, target_surface_shell, target_hollow_cavity]
     (1-stud = 8 mm horizontal resolution, 2-plate = 6.4 mm vertical resolution!)
  2) Generates the Required Structural Slot Plan (chassis_root, wheel_ground, wheel_arch_fender,
     front_nose_hood, side_door_wall, cockpit_canopy_roof, rear_deck_wing) with exact 3D bboxes.

Level 2: MicroBuilder (~11.1M params)
  Sees BOTH the active Structural Slot AND a 3-channel 24x12x12 3D CNN encoding of
    [current_built_occupancy, target_surface_shell, target_hollow_cavity]
  so it explicitly sees 1-stud thin door walls, hollow cockpit cavity, wheel-well cutouts,
  and uncovered outer shell voxels at every step!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from brickgpt.grid_dataset import (
    GRID_X_SIZE,
    GRID_Y_SIZE,
    GRID_Z_SIZE,
)
from brickgpt.model import CausalBlock

from .macro_discovery import BP_NX, BP_NY, BP_NZ, N_STRUCTURAL_SLOTS

MACRO_COUNT_BUCKETS = 36  # 0..35 bricks per structural slot


@dataclass(frozen=True)
class HierarchicalConfig:
    vocab_size: int = 106                  # 0=<BOS>, 1=<EOS>, 2..=Tier-1 LDraw core parts
    n_macro_types: int = N_STRUCTURAL_SLOTS  # 7 universal structural slots (+2 special: BOS, EOS)
    spec_dim: int = 8
    # Level 1 MacroPlanner + 3D Blueprint Decoder (~2.8M)
    macro_d_model: int = 256
    macro_layers: int = 3
    macro_heads: int = 4
    macro_d_ff: int = 768
    # Level 2 MicroBuilder (~11.1M)
    micro_d_model: int = 384
    micro_layers: int = 6
    micro_heads: int = 8
    micro_d_ff: int = 1280
    dropout: float = 0.15
    max_macro_len: int = 12
    max_micro_len: int = 44


class Blueprint3DHead(nn.Module):
    """Lightweight 3D Transposed-Conv Decoder: spec_vec (B, 8) -> (B, 3, 24, 12, 12) [solid, shell, cavity]."""

    def __init__(self, spec_dim: int = 8, base_ch: int = 64) -> None:
        super().__init__()
        self.base_ch = base_ch
        self.fc = nn.Sequential(
            nn.Linear(spec_dim, 192),
            nn.GELU(),
            nn.Linear(192, base_ch * 3 * 3 * 3),
            nn.GELU(),
        )
        # (3, 3, 3) -> (6, 6, 6) -> (12, 12, 12) -> (24, 12, 12)
        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(base_ch, 48, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(48, 24, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(4, 24),
            nn.GELU(),
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose3d(24, 16, kernel_size=(4, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1)),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv3d(16, 3, kernel_size=3, padding=1),
        )

    def forward(self, spec_vec: torch.Tensor) -> torch.Tensor:
        B = spec_vec.shape[0]
        x = self.fc(spec_vec).view(B, self.base_ch, 3, 3, 3)
        x = self.up1(x)  # (B, 64, 6, 6, 6)
        x = self.up2(x)  # (B, 32, 12, 12, 12)
        logits = self.up3(x)  # (B, 3, 24, 12, 12)
        return logits

    def blueprint_loss(self, spec_vec: torch.Tensor, target_bp: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits = self.forward(spec_vec)  # (B, 3, 24, 12, 12)
        # Positive-class weighting so sparse surface_shell and cavity voxels get sharp gradients!
        pos_w = torch.tensor([2.5, 4.0, 10.0], device=logits.device, dtype=logits.dtype).view(1, 3, 1, 1, 1)
        bce = F.binary_cross_entropy_with_logits(logits, target_bp, pos_weight=pos_w)

        probs = torch.sigmoid(logits)
        inter = (probs * target_bp).sum(dim=(2, 3, 4))
        denom = probs.sum(dim=(2, 3, 4)) + target_bp.sum(dim=(2, 3, 4)) + 1e-4
        dice_loss = (1.0 - (2.0 * inter + 1e-4) / denom).mean()
        loss = bce + 0.6 * dice_loss

        with torch.no_grad():
            pred_bin = (probs >= 0.5).float()
            shell_iou = (
                (pred_bin[:, 1] * target_bp[:, 1]).sum()
                / ((pred_bin[:, 1] + target_bp[:, 1] - pred_bin[:, 1] * target_bp[:, 1]).sum() + 1e-4)
            ).item()
            cav_iou = (
                (pred_bin[:, 2] * target_bp[:, 2]).sum()
                / ((pred_bin[:, 2] + target_bp[:, 2] - pred_bin[:, 2] * target_bp[:, 2]).sum() + 1e-4)
            ).item()
        return loss, {"bp_loss": float(loss.item()), "shell_iou": float(shell_iou), "cavity_iou": float(cav_iou)}

    @torch.no_grad()
    def predict_symmetric_blueprint(self, spec_vec: torch.Tensor) -> np.ndarray:
        """Predict bilaterally Z-symmetric [solid, shell, cavity] probabilities (3, 24, 12, 12)."""
        probs = torch.sigmoid(self.forward(spec_vec))[0]  # (3, 24, 12, 12)
        sym = 0.5 * (probs + torch.flip(probs, dims=[-1]))
        return sym.detach().cpu().numpy()


class MacroPlanner(nn.Module):
    """Level-1 Structural Brain: Whole Spec -> 24x12x12 Shell+Cavity Blueprint + Required Structural Slot Plan."""

    def __init__(self, cfg: HierarchicalConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.macro_d_model
        self.bos_type = cfg.n_macro_types
        self.eos_type = cfg.n_macro_types + 1

        self.blueprint_head = Blueprint3DHead(spec_dim=cfg.spec_dim, base_ch=64)

        self.spec_enc = nn.Sequential(nn.Linear(cfg.spec_dim, d), nn.GELU(), nn.Linear(d, d))
        self.emb_mtype = nn.Embedding(cfg.n_macro_types + 2, d)
        self.emb_x0 = nn.Embedding(GRID_X_SIZE, d)
        self.emb_y0 = nn.Embedding(GRID_Y_SIZE, d)
        self.emb_z0 = nn.Embedding(GRID_Z_SIZE, d)
        self.emb_x1 = nn.Embedding(GRID_X_SIZE, d)
        self.emb_y1 = nn.Embedding(GRID_Y_SIZE, d)
        self.emb_z1 = nn.Embedding(GRID_Z_SIZE, d)
        self.emb_cnt = nn.Embedding(MACRO_COUNT_BUCKETS, d)
        self.pos_emb = nn.Embedding(cfg.max_macro_len + 2, d)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList(
            [CausalBlock(d, cfg.macro_heads, cfg.macro_d_ff, cfg.dropout) for _ in range(cfg.macro_layers)]
        )
        self.norm = nn.LayerNorm(d)

        self.head_mtype = nn.Linear(d, cfg.n_macro_types + 2)
        self.cond_lo = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.head_x0 = nn.Linear(d, GRID_X_SIZE)
        self.head_y0 = nn.Linear(d, GRID_Y_SIZE)
        self.head_z0 = nn.Linear(d, GRID_Z_SIZE)
        self.cond_hi = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.head_x1 = nn.Linear(d, GRID_X_SIZE)
        self.head_y1 = nn.Linear(d, GRID_Y_SIZE)
        self.head_z1 = nn.Linear(d, GRID_Z_SIZE)
        self.head_cnt = nn.Linear(d, MACRO_COUNT_BUCKETS)

    def encode(
        self,
        spec_vec: torch.Tensor,
        mtype_in: torch.Tensor,
        lo_in: torch.Tensor,
        hi_in: torch.Tensor,
        cnt_in: torch.Tensor,
    ) -> torch.Tensor:
        B, M = mtype_in.shape
        spec_tok = self.spec_enc(spec_vec).unsqueeze(1)
        is_bos = (mtype_in == self.bos_type).unsqueeze(-1).float()
        tok = self.emb_mtype(mtype_in) + (1.0 - is_bos) * (
            self.emb_x0(lo_in[..., 0])
            + self.emb_y0(lo_in[..., 1])
            + self.emb_z0(lo_in[..., 2])
            + self.emb_x1(hi_in[..., 0])
            + self.emb_y1(hi_in[..., 1])
            + self.emb_z1(hi_in[..., 2])
            + self.emb_cnt(cnt_in)
        )
        tok = tok + self.pos_emb(torch.arange(M, device=mtype_in.device).unsqueeze(0))
        x = self.drop(torch.cat([spec_tok, tok], dim=1))
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 1:, :]

    def forward_loss(
        self,
        spec_vec: torch.Tensor,
        mtype_in: torch.Tensor,
        lo_in: torch.Tensor,
        hi_in: torch.Tensor,
        cnt_in: torch.Tensor,
        mtype_tgt: torch.Tensor,
        lo_tgt: torch.Tensor,
        hi_tgt: torch.Tensor,
        cnt_tgt: torch.Tensor,
        target_bp: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        h = self.encode(spec_vec, mtype_in, lo_in, hi_in, cnt_in)
        ls = 0.05 if self.training else 0.0

        logits_mt = self.head_mtype(h)
        loss_mt = F.cross_entropy(logits_mt.reshape(-1, logits_mt.size(-1)), mtype_tgt.reshape(-1), ignore_index=-100, label_smoothing=ls)

        safe_mt = mtype_tgt.clamp(min=0, max=self.eos_type)
        h1 = h + self.cond_lo(self.emb_mtype(safe_mt))
        lx0, ly0, lz0 = self.head_x0(h1), self.head_y0(h1), self.head_z0(h1)
        loss_lo = (
            F.cross_entropy(lx0.reshape(-1, GRID_X_SIZE), lo_tgt[..., 0].reshape(-1), ignore_index=-100, label_smoothing=ls)
            + F.cross_entropy(ly0.reshape(-1, GRID_Y_SIZE), lo_tgt[..., 1].reshape(-1), ignore_index=-100, label_smoothing=ls)
            + F.cross_entropy(lz0.reshape(-1, GRID_Z_SIZE), lo_tgt[..., 2].reshape(-1), ignore_index=-100, label_smoothing=ls)
        ) / 3.0

        safe_lo = lo_tgt.clamp(min=0)
        h2 = h1 + self.cond_hi(self.emb_x0(safe_lo[..., 0]) + self.emb_y0(safe_lo[..., 1]) + self.emb_z0(safe_lo[..., 2]))
        lx1, ly1, lz1 = self.head_x1(h2), self.head_y1(h2), self.head_z1(h2)
        lcnt = self.head_cnt(h2)
        loss_hi = (
            F.cross_entropy(lx1.reshape(-1, GRID_X_SIZE), hi_tgt[..., 0].reshape(-1), ignore_index=-100, label_smoothing=ls)
            + F.cross_entropy(ly1.reshape(-1, GRID_Y_SIZE), hi_tgt[..., 1].reshape(-1), ignore_index=-100, label_smoothing=ls)
            + F.cross_entropy(lz1.reshape(-1, GRID_Z_SIZE), hi_tgt[..., 2].reshape(-1), ignore_index=-100, label_smoothing=ls)
        ) / 3.0
        loss_cnt = F.cross_entropy(lcnt.reshape(-1, MACRO_COUNT_BUCKETS), cnt_tgt.reshape(-1), ignore_index=-100, label_smoothing=ls)

        loss = loss_mt + loss_lo + loss_hi + 0.5 * loss_cnt
        metrics: Dict[str, float] = {"macro_loss": float(loss.item())}
        if target_bp is not None:
            bp_loss, bp_m = self.blueprint_head.blueprint_loss(spec_vec, target_bp)
            loss = loss + 2.0 * bp_loss
            metrics.update(bp_m)

        with torch.no_grad():
            vm = mtype_tgt >= 0
            acc_mt = (logits_mt.argmax(-1)[vm] == mtype_tgt[vm]).float().mean().item() if vm.any() else 0.0
            metrics["macro_type_acc"] = acc_mt
        return loss, metrics

    @torch.no_grad()
    def plan_macros(
        self,
        spec_vec: torch.Tensor,
        max_macros: int = 7,
        temperature: float = 0.4,
    ) -> List[Dict[str, object]]:
        """Autoregressively generate the Structural Slot plan (no duplicate slots!)."""
        device = spec_vec.device
        mtypes = [self.bos_type]
        los = [[0, 0, 0]]
        his = [[0, 0, 0]]
        cnts = [0]
        used_slots: set[int] = set()
        plan: List[Dict[str, object]] = []

        for _ in range(max_macros):
            h = self.encode(
                spec_vec,
                torch.tensor([mtypes], dtype=torch.long, device=device),
                torch.tensor([los], dtype=torch.long, device=device),
                torch.tensor([his], dtype=torch.long, device=device),
                torch.tensor([cnts], dtype=torch.long, device=device),
            )[0, -1, :]

            mt_logits = self.head_mtype(h) / max(temperature, 1e-3)
            mt_logits[self.bos_type] = -1e9
            for u in used_slots:
                mt_logits[u] = -1e9
            if len(plan) < 5:
                mt_logits[self.eos_type] = -1e9
            mt = int(torch.argmax(mt_logits).item())
            if mt == self.eos_type:
                break
            used_slots.add(mt)

            h1 = h + self.cond_lo(self.emb_mtype(torch.tensor(mt, device=device)))
            x0 = int(self.head_x0(h1).argmax().item())
            y0 = int(self.head_y0(h1).argmax().item())
            z0 = int(self.head_z0(h1).argmax().item())

            h2 = h1 + self.cond_hi(
                self.emb_x0(torch.tensor(x0, device=device))
                + self.emb_y0(torch.tensor(y0, device=device))
                + self.emb_z0(torch.tensor(z0, device=device))
            )
            lx1 = self.head_x1(h2).clone()
            ly1 = self.head_y1(h2).clone()
            lz1 = self.head_z1(h2).clone()
            lx1[:x0] = -1e9
            ly1[:y0] = -1e9
            lz1[:z0] = -1e9
            x1 = int(lx1.argmax().item())
            y1 = int(ly1.argmax().item())
            z1 = int(lz1.argmax().item())
            cnt = max(4, int(self.head_cnt(h2).argmax().item()))

            plan.append(
                {
                    "macro_type": mt,
                    "grid_lo": [x0, y0, z0],
                    "grid_hi": [x1, y1, z1],
                    "target_bricks": cnt,
                }
            )
            mtypes.append(mt)
            los.append([x0, y0, z0])
            his.append([x1, y1, z1])
            cnts.append(min(cnt, MACRO_COUNT_BUCKETS - 1))
        return plan


class MicroBuilder(nn.Module):
    """Level-2 Shell- & Cavity-Conditioned Transformer (sees 3x24x12x12 at 1-stud resolution!)."""

    def __init__(
        self,
        cfg: HierarchicalConfig,
        part_rot_geom: np.ndarray,
        prob_p_given_c: np.ndarray,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.micro_d_model

        self.register_buffer("part_rot_geom", torch.from_numpy(part_rot_geom.astype(np.float32)))
        log_prior = np.log(np.clip(prob_p_given_c, 1e-5, 1.0)).astype(np.float32)
        log_prior[:, 0] = -10.0
        log_prior[:, 1] = 0.0
        self.register_buffer("log_prior_p_given_c", torch.from_numpy(log_prior))
        self.prior_scale = nn.Parameter(torch.tensor(0.5))

        # Prefix encoders: 1 spec + 1 structural slot + 4 high-res 3D CNN [occ, shell, cavity] tokens
        self.spec_enc = nn.Sequential(nn.Linear(cfg.spec_dim, d), nn.GELU(), nn.Linear(d, d))
        self.emb_mtype = nn.Embedding(cfg.n_macro_types, d)
        self.macro_box_enc = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, d))
        # 3-channel 24x12x12 3D CNN -> (48, 3, 3, 3) -> 4 tokens (8x sharper than 12x6x8, <15M total!)
        self.ctx_vox_cnn = nn.Sequential(
            nn.Conv3d(3, 24, kernel_size=3, stride=2, padding=1),           # -> (24, 12, 6, 6)
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv3d(24, 32, kernel_size=3, stride=2, padding=1),          # -> (32, 6, 3, 3)
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv3d(32, 48, kernel_size=3, stride=(2, 1, 1), padding=1),  # -> (48, 3, 3, 3)
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )
        self.ctx_vox_proj = nn.Sequential(
            nn.Linear(48 * 3 * 3 * 3, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 4 * d),
        )
        self.pref_pos = nn.Parameter(torch.randn(1, 6, d) * 0.02)

        self.emb_part = nn.Embedding(cfg.vocab_size, d)
        self.emb_rot = nn.Embedding(24, d)
        self.emb_iy = nn.Embedding(GRID_Y_SIZE, d)
        self.emb_ix = nn.Embedding(GRID_X_SIZE, d)
        self.emb_iz = nn.Embedding(GRID_Z_SIZE, d)
        self.geom_proj = nn.Linear(6, d)
        self.rel_macro_proj = nn.Linear(3, d)
        self.seq_pos = nn.Embedding(cfg.max_micro_len + 4, d)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList(
            [CausalBlock(d, cfg.micro_heads, cfg.micro_d_ff, cfg.dropout) for _ in range(cfg.micro_layers)]
        )
        self.norm = nn.LayerNorm(d)

        self.head_part = nn.Linear(d, cfg.vocab_size)
        self.cond_rot = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.head_rot = nn.Linear(d, 24)
        self.cond_iy = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.head_iy = nn.Linear(d, GRID_Y_SIZE)
        self.cond_ix = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.head_ix = nn.Linear(d, GRID_X_SIZE)
        self.cond_iz = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.head_iz = nn.Linear(d, GRID_Z_SIZE)

    def encode_macro_sequence(
        self,
        spec_vec: torch.Tensor,         # (B, 8)
        macro_type: torch.Tensor,       # (B,) int64
        macro_box_feat: torch.Tensor,   # (B, 8)
        ctx_voxel: torch.Tensor,        # (B, 3, 24, 12, 12) [current_occ, target_shell, target_cavity]
        part_in: torch.Tensor,          # (B, L)
        rot_in: torch.Tensor,
        iy_in: torch.Tensor,
        ix_in: torch.Tensor,
        iz_in: torch.Tensor,
        rel_in: torch.Tensor,           # (B, L, 3)
    ) -> torch.Tensor:
        B, L = part_in.shape
        t_spec = self.spec_enc(spec_vec).unsqueeze(1)
        t_macro = (self.emb_mtype(macro_type) + self.macro_box_enc(macro_box_feat)).unsqueeze(1)
        feat3d = self.ctx_vox_cnn(ctx_voxel).reshape(B, -1)
        t_ctx = self.ctx_vox_proj(feat3d).view(B, 4, -1)
        pref = torch.cat([t_spec, t_macro, t_ctx], dim=1) + self.pref_pos

        is_bos = (part_in == 0).unsqueeze(-1).float()
        geom = self.part_rot_geom[part_in, rot_in]
        btok = self.emb_part(part_in) + (1.0 - is_bos) * (
            self.emb_rot(rot_in)
            + self.emb_iy(iy_in)
            + self.emb_ix(ix_in)
            + self.emb_iz(iz_in)
            + self.geom_proj(geom)
            + self.rel_macro_proj(rel_in)
        )
        btok = btok + self.seq_pos(torch.arange(L, device=part_in.device).unsqueeze(0))
        x = self.drop(torch.cat([pref, btok], dim=1))
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 6:, :]

    def forward_loss(
        self,
        spec_vec: torch.Tensor,
        macro_type: torch.Tensor,
        macro_box_feat: torch.Tensor,
        ctx_voxel: torch.Tensor,
        part_in: torch.Tensor,
        rot_in: torch.Tensor,
        iy_in: torch.Tensor,
        ix_in: torch.Tensor,
        iz_in: torch.Tensor,
        rel_in: torch.Tensor,
        part_tgt: torch.Tensor,
        rot_tgt: torch.Tensor,
        iy_tgt: torch.Tensor,
        ix_tgt: torch.Tensor,
        iz_tgt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        h = self.encode_macro_sequence(
            spec_vec, macro_type, macro_box_feat, ctx_voxel,
            part_in, rot_in, iy_in, ix_in, iz_in, rel_in,
        )
        ls = 0.06 if self.training else 0.0

        prior_bias = self.prior_scale.clamp(0.0, 2.0) * self.log_prior_p_given_c[macro_type].unsqueeze(1)
        logits_part = self.head_part(h) + prior_bias
        loss_p = F.cross_entropy(logits_part.reshape(-1, logits_part.size(-1)), part_tgt.reshape(-1), ignore_index=-100, label_smoothing=ls)

        valid = rot_tgt >= 0
        sp = part_tgt.clamp(min=0)
        sr = rot_tgt.clamp(min=0)
        sy = iy_tgt.clamp(min=0)
        sx = ix_tgt.clamp(min=0)

        h1 = h + self.cond_rot(self.emb_part(sp))
        logits_r = self.head_rot(h1)
        loss_r = F.cross_entropy(logits_r.reshape(-1, 24), rot_tgt.reshape(-1), ignore_index=-100, label_smoothing=ls)

        h2 = h1 + self.cond_iy(self.emb_rot(sr) + self.geom_proj(self.part_rot_geom[sp, sr]))
        logits_y = self.head_iy(h2)
        loss_y = F.cross_entropy(logits_y.reshape(-1, GRID_Y_SIZE), iy_tgt.reshape(-1), ignore_index=-100, label_smoothing=ls)

        h3 = h2 + self.cond_ix(self.emb_iy(sy))
        logits_x = self.head_ix(h3)
        loss_x = F.cross_entropy(logits_x.reshape(-1, GRID_X_SIZE), ix_tgt.reshape(-1), ignore_index=-100, label_smoothing=ls)

        h4 = h3 + self.cond_iz(self.emb_ix(sx))
        logits_z = self.head_iz(h4)
        loss_z = F.cross_entropy(logits_z.reshape(-1, GRID_Z_SIZE), iz_tgt.reshape(-1), ignore_index=-100, label_smoothing=ls)

        loss = loss_p + loss_r + loss_y + loss_x + loss_z
        with torch.no_grad():
            pm = part_tgt >= 0
            metrics = {
                "loss": float(loss.item()),
                "part_acc": (logits_part.argmax(-1)[pm] == part_tgt[pm]).float().mean().item() if pm.any() else 0.0,
                "rot_acc": (logits_r.argmax(-1)[valid] == rot_tgt[valid]).float().mean().item() if valid.any() else 0.0,
                "iy_acc": (logits_y.argmax(-1)[valid] == iy_tgt[valid]).float().mean().item() if valid.any() else 0.0,
                "ix_acc": (logits_x.argmax(-1)[valid] == ix_tgt[valid]).float().mean().item() if valid.any() else 0.0,
                "iz_acc": (logits_z.argmax(-1)[valid] == iz_tgt[valid]).float().mean().item() if valid.any() else 0.0,
            }
        return loss, metrics

    @torch.no_grad()
    def score_legal_candidates(
        self,
        spec_vec: torch.Tensor,
        macro_type: int,
        macro_box_feat: torch.Tensor,
        ctx_voxel: torch.Tensor,        # (1, 3, 24, 12, 12)
        part_in: torch.Tensor,
        rot_in: torch.Tensor,
        iy_in: torch.Tensor,
        ix_in: torch.Tensor,
        iz_in: torch.Tensor,
        rel_in: torch.Tensor,
        cand_tuples: Sequence[Tuple[int, int, int, int, int]],
    ) -> Tuple[float, np.ndarray]:
        device = spec_vec.device
        mt_t = torch.tensor([macro_type], dtype=torch.long, device=device)
        h_seq = self.encode_macro_sequence(
            spec_vec, mt_t, macro_box_feat, ctx_voxel,
            part_in, rot_in, iy_in, ix_in, iz_in, rel_in,
        )
        h_last = h_seq[0, -1, :]

        prior_bias = self.prior_scale.clamp(0.0, 2.0) * self.log_prior_p_given_c[macro_type]
        lp_part = F.log_softmax(self.head_part(h_last) + prior_bias, dim=-1)
        eos_prob = float(torch.exp(lp_part[1]).item())

        if not cand_tuples:
            return eos_prob, np.zeros((0,), dtype=np.float32)

        arr = torch.tensor(cand_tuples, dtype=torch.long, device=device)
        cp, cr, cy, cx, cz = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
        K = arr.size(0)
        h0 = h_last.unsqueeze(0).expand(K, -1)

        s_p = lp_part[cp]
        h1 = h0 + self.cond_rot(self.emb_part(cp))
        s_r = F.log_softmax(self.head_rot(h1), dim=-1)[torch.arange(K, device=device), cr]

        h2 = h1 + self.cond_iy(self.emb_rot(cr) + self.geom_proj(self.part_rot_geom[cp, cr]))
        s_y = F.log_softmax(self.head_iy(h2), dim=-1)[torch.arange(K, device=device), cy]

        h3 = h2 + self.cond_ix(self.emb_iy(cy))
        s_x = F.log_softmax(self.head_ix(h3), dim=-1)[torch.arange(K, device=device), cx]

        h4 = h3 + self.cond_iz(self.emb_ix(cx))
        s_z = F.log_softmax(self.head_iz(h4), dim=-1)[torch.arange(K, device=device), cz]

        joint = (s_p + s_r + s_y + s_x + s_z).detach().cpu().numpy()
        return eos_prob, joint


class HierarchicalAssemblyModel(nn.Module):
    """Unified <16M Two-Level Structural-Blueprint Hierarchical Assembly Decision Model."""

    def __init__(
        self,
        cfg: HierarchicalConfig,
        part_rot_geom: np.ndarray,
        prob_p_given_c: np.ndarray,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.macro_planner = MacroPlanner(cfg)
        self.micro_builder = MicroBuilder(cfg, part_rot_geom, prob_p_given_c)

    def count_parameters(self) -> Tuple[int, int, int]:
        n1 = sum(p.numel() for p in self.macro_planner.parameters())
        n2 = sum(p.numel() for p in self.micro_builder.parameters())
        return n1 + n2, n1, n2
