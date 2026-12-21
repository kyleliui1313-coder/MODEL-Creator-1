"""14.5M BrickGPT-Style Factored Autoregressive Assembly Transformer for Pure-LDraw Cars.

Every brick token explicitly encodes:
  (part_id, rot_24, iy, ix, iz, color_id) + exact rotated 3D bounding-box geometry.
Conditioned on 5 prefix tokens: 1 Car-Spec token + 4 3D-Voxel Occupancy tokens
(with Classifier-Free Dropout so the model generates both with & without a 3D target!).

At every sequence step, factored chain-rule heads predict:
  p(part_id | h)
  * p(rot_24 | h, part_id)
  * p(iy     | h, part_id, rot_24)
  * p(ix     | h, part_id, rot_24, iy)
  * p(iz     | h, part_id, rot_24, iy, ix)
  * p(color  | h, part_id, rot_24, iy, ix, iz)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .grid_dataset import (
    GRID_X_SIZE,
    GRID_Y_SIZE,
    GRID_Z_SIZE,
    NUM_COLORS,
    VOX_NX,
    VOX_NY,
    VOX_NZ,
)


@dataclass(frozen=True)
class BrickGPTConfig:
    vocab_size: int = 122  # 0=<BOS>, 1=<EOS>, 2..=LDraw part IDs
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1536
    dropout: float = 0.10
    max_seq_len: int = 160
    spec_dim: int = 8
    n_voxel_tokens: int = 4


class CausalBlock(nn.Module):
    """Pre-LN Causal Transformer block using PyTorch native Flash/SDPA attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.10) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + F.dropout(self.proj(out), p=self.dropout, training=self.training)
        x = x + self.ffn(self.norm2(x))
        return x


class BrickGPTModel(nn.Module):
    """~14.5M Factored 3D-Grid Autoregressive Assembly Transformer."""

    def __init__(self, config: BrickGPTConfig, part_rot_geom: np.ndarray) -> None:
        super().__init__()
        self.config = config
        d = config.d_model

        # Register exact rotated 3D bounding-box geometry table: (V, 24, 6)
        self.register_buffer("part_rot_geom", torch.from_numpy(part_rot_geom.astype(np.float32)))

        # Prefix conditioning encoders: 1 spec token + 4 3D-voxel spatial tokens
        self.spec_encoder = nn.Sequential(nn.Linear(config.spec_dim, d), nn.GELU(), nn.Linear(d, d))
        vox_flat = VOX_NX * VOX_NY * VOX_NZ  # 12*6*8 = 576
        self.voxel_encoder = nn.Sequential(
            nn.Linear(vox_flat, d * 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(d * 2, config.n_voxel_tokens * d),
        )
        self.prefix_pos_emb = nn.Parameter(torch.randn(1, 1 + config.n_voxel_tokens, d) * 0.02)

        # Brick token factor embeddings (all explicitly visible to attention!)
        self.emb_part = nn.Embedding(config.vocab_size, d)
        self.emb_rot = nn.Embedding(24, d)
        self.emb_iy = nn.Embedding(GRID_Y_SIZE, d)
        self.emb_ix = nn.Embedding(GRID_X_SIZE, d)
        self.emb_iz = nn.Embedding(GRID_Z_SIZE, d)
        self.emb_color = nn.Embedding(NUM_COLORS, d)
        self.geom_proj = nn.Linear(6, d)
        self.seq_pos_emb = nn.Embedding(config.max_seq_len + 4, d)
        self.emb_drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [CausalBlock(d, config.n_heads, config.d_ff, config.dropout) for _ in range(config.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d)

        # Factored Chain-Rule Autoregressive Prediction Heads:
        #   h -> part -> rot -> iy -> ix -> iz -> color
        self.head_part = nn.Linear(d, config.vocab_size)

        self.cond_rot = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.head_rot = nn.Linear(d, 24)

        self.cond_iy = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.head_iy = nn.Linear(d, GRID_Y_SIZE)

        self.cond_ix = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.head_ix = nn.Linear(d, GRID_X_SIZE)

        self.cond_iz = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.head_iz = nn.Linear(d, GRID_Z_SIZE)

        self.cond_color = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.head_color = nn.Linear(d, NUM_COLORS)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_sequence(
        self,
        spec_vec: torch.Tensor,   # (B, 8)
        voxel_grid: torch.Tensor, # (B, 12, 6, 8)
        part_in: torch.Tensor,    # (B, L)  starts with <BOS>=0
        rot_in: torch.Tensor,     # (B, L)
        iy_in: torch.Tensor,      # (B, L)
        ix_in: torch.Tensor,      # (B, L)
        iz_in: torch.Tensor,      # (B, L)
        color_in: torch.Tensor,   # (B, L)
    ) -> torch.Tensor:
        """Run causal Transformer backbone and return hidden states h for brick positions (B, L, D)."""
        B, L = part_in.shape
        n_pref = 1 + self.config.n_voxel_tokens

        # Prefix tokens
        spec_tok = self.spec_encoder(spec_vec).unsqueeze(1)  # (B, 1, D)
        vox_toks = self.voxel_encoder(voxel_grid.reshape(B, -1)).view(B, self.config.n_voxel_tokens, -1)
        pref = torch.cat([spec_tok, vox_toks], dim=1) + self.prefix_pos_emb  # (B, 5, D)

        # Brick sequence tokens (position 0 is <BOS> with zeroed coord/rot contributions)
        is_bos = (part_in == 0).unsqueeze(-1).float()
        geom = self.part_rot_geom[part_in, rot_in]  # (B, L, 6)
        brick_tok = (
            self.emb_part(part_in)
            + (1.0 - is_bos)
            * (
                self.emb_rot(rot_in)
                + self.emb_iy(iy_in)
                + self.emb_ix(ix_in)
                + self.emb_iz(iz_in)
                + self.emb_color(color_in)
                + self.geom_proj(geom)
            )
        )
        pos_ids = torch.arange(L, device=part_in.device).unsqueeze(0)
        brick_tok = brick_tok + self.seq_pos_emb(pos_ids)

        x = self.emb_drop(torch.cat([pref, brick_tok], dim=1))
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        return x[:, n_pref:, :]  # (B, L, D)

    def forward_loss(
        self,
        spec_vec: torch.Tensor,
        voxel_grid: torch.Tensor,
        part_in: torch.Tensor,
        rot_in: torch.Tensor,
        iy_in: torch.Tensor,
        ix_in: torch.Tensor,
        iz_in: torch.Tensor,
        color_in: torch.Tensor,
        part_tgt: torch.Tensor,   # (B, L), -100 on padding, 1 on <EOS>
        rot_tgt: torch.Tensor,    # (B, L), -100 on padding or <EOS>
        iy_tgt: torch.Tensor,
        ix_tgt: torch.Tensor,
        iz_tgt: torch.Tensor,
        color_tgt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        h = self.encode_sequence(spec_vec, voxel_grid, part_in, rot_in, iy_in, ix_in, iz_in, color_in)

        # Step 1: Part ID (including <EOS>) with label smoothing for well-calibrated sampling!
        ls = 0.08 if self.training else 0.0
        logits_part = self.head_part(h)
        loss_part = F.cross_entropy(logits_part.reshape(-1, logits_part.size(-1)), part_tgt.reshape(-1), ignore_index=-100, label_smoothing=ls)

        # Safe indices for teacher-forced conditioning on valid brick steps
        valid_mask = (rot_tgt >= 0)
        safe_part = part_tgt.clamp(min=0)
        safe_rot = rot_tgt.clamp(min=0)
        safe_iy = iy_tgt.clamp(min=0)
        safe_ix = ix_tgt.clamp(min=0)
        safe_iz = iz_tgt.clamp(min=0)

        # Step 2: Exact 24-cube rotation conditioned on part_id
        h1 = h + self.cond_rot(self.emb_part(safe_part))
        logits_rot = self.head_rot(h1)
        loss_rot = F.cross_entropy(logits_rot.reshape(-1, 24), rot_tgt.reshape(-1), ignore_index=-100, label_smoothing=ls)

        # Step 3: Plate layer iy conditioned on (part_id, rot_24, rotated_geom)
        geom_tgt = self.part_rot_geom[safe_part, safe_rot]
        h2 = h1 + self.cond_iy(self.emb_rot(safe_rot) + self.geom_proj(geom_tgt))
        logits_iy = self.head_iy(h2)
        loss_iy = F.cross_entropy(logits_iy.reshape(-1, GRID_Y_SIZE), iy_tgt.reshape(-1), ignore_index=-100, label_smoothing=ls)

        # Step 4: Longitudinal ix conditioned on (..., iy)
        h3 = h2 + self.cond_ix(self.emb_iy(safe_iy))
        logits_ix = self.head_ix(h3)
        loss_ix = F.cross_entropy(logits_ix.reshape(-1, GRID_X_SIZE), ix_tgt.reshape(-1), ignore_index=-100, label_smoothing=ls)

        # Step 5: Lateral iz conditioned on (..., ix)
        h4 = h3 + self.cond_iz(self.emb_ix(safe_ix))
        logits_iz = self.head_iz(h4)
        loss_iz = F.cross_entropy(logits_iz.reshape(-1, GRID_Z_SIZE), iz_tgt.reshape(-1), ignore_index=-100, label_smoothing=ls)

        # Step 6: Semantic LEGO color conditioned on (..., iz)
        h5 = h4 + self.cond_color(self.emb_iz(safe_iz))
        logits_color = self.head_color(h5)
        loss_color = F.cross_entropy(logits_color.reshape(-1, NUM_COLORS), color_tgt.reshape(-1), ignore_index=-100)

        total_loss = loss_part + loss_rot + loss_iy + loss_ix + loss_iz + 0.35 * loss_color

        with torch.no_grad():
            pm = (part_tgt >= 0)
            part_acc = (logits_part.argmax(-1)[pm] == part_tgt[pm]).float().mean().item() if pm.any() else 0.0
            rot_acc = (logits_rot.argmax(-1)[valid_mask] == rot_tgt[valid_mask]).float().mean().item() if valid_mask.any() else 0.0
            iy_acc = (logits_iy.argmax(-1)[valid_mask] == iy_tgt[valid_mask]).float().mean().item() if valid_mask.any() else 0.0
            ix_acc = (logits_ix.argmax(-1)[valid_mask] == ix_tgt[valid_mask]).float().mean().item() if valid_mask.any() else 0.0
            iz_acc = (logits_iz.argmax(-1)[valid_mask] == iz_tgt[valid_mask]).float().mean().item() if valid_mask.any() else 0.0
            col_acc = (logits_color.argmax(-1)[valid_mask] == color_tgt[valid_mask]).float().mean().item() if valid_mask.any() else 0.0
            metrics = {
                "loss": float(total_loss.item()),
                "part_acc": part_acc,
                "rot_acc": rot_acc,
                "iy_acc": iy_acc,
                "ix_acc": ix_acc,
                "iz_acc": iz_acc,
                "col_acc": col_acc,
            }
        return total_loss, metrics

    @torch.no_grad()
    def propose_next_bricks(
        self,
        spec_vec: torch.Tensor,    # (1, 8)
        voxel_grid: torch.Tensor,  # (1, 12, 6, 8)
        part_in: torch.Tensor,     # (1, L)
        rot_in: torch.Tensor,      # (1, L)
        iy_in: torch.Tensor,       # (1, L)
        ix_in: torch.Tensor,       # (1, L)
        iz_in: torch.Tensor,       # (1, L)
        color_in: torch.Tensor,    # (1, L)
        min_iy: int = 0,
        top_parts: int = 8,
        top_rots: int = 3,
        top_iy: int = 2,
        top_ix: int = 3,
        top_iz: int = 3,
        temperature: float = 0.75,
        allowed_part_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[float, List[Tuple[float, int, int, int, int, int, int]]]:
        """Run exact factored chain-rule beam expansion at the last step.

        Returns (eos_prob, candidates) where each candidate is:
          (joint_logp, part_id, rot_id, iy, ix, iz, color_id) sorted descending by logp.
        """
        h = self.encode_sequence(spec_vec, voxel_grid, part_in, rot_in, iy_in, ix_in, iz_in, color_in)
        h_last = h[0, -1, :]  # (D,)

        p_logits = self.head_part(h_last) / max(temperature, 1e-3)
        p_logits[0] = -1e9  # never emit <BOS>
        if allowed_part_mask is not None:
            p_logits = p_logits.masked_fill(~allowed_part_mask, -1e9)
        p_logp = F.log_softmax(p_logits, dim=-1)
        eos_prob = float(torch.exp(p_logp[1]).item())

        # Exclude <BOS> and <EOS> from brick candidates
        brick_logp = p_logp.clone()
        brick_logp[0] = -1e9
        brick_logp[1] = -1e9
        kp = min(top_parts, int((brick_logp > -1e8).sum().item()))
        if kp == 0:
            return eos_prob, []
        top_p_vals, top_p_ids = torch.topk(brick_logp, k=kp)

        # Stage 2: Rotations given top parts (vectorized!)
        h1 = h_last.unsqueeze(0) + self.cond_rot(self.emb_part(top_p_ids))  # (kp, D)
        r_logp = F.log_softmax(self.head_rot(h1) / max(temperature, 1e-3), dim=-1)  # (kp, 24)
        kr = min(top_rots, 24)
        top_r_vals, top_r_ids = torch.topk(r_logp, k=kr, dim=-1)  # (kp, kr)

        # Flatten (kp * kr)
        flat_p = top_p_ids.unsqueeze(1).expand(kp, kr).reshape(-1)
        flat_r = top_r_ids.reshape(-1)
        flat_lp1 = (top_p_vals.unsqueeze(1) + top_r_vals).reshape(-1)
        flat_h1 = h1.unsqueeze(1).expand(kp, kr, -1).reshape(-1, h_last.size(0))

        # Stage 3: Layer iy >= min_iy (strict bottom-to-top monotonicity!)
        geom_pr = self.part_rot_geom[flat_p, flat_r]
        h2 = flat_h1 + self.cond_iy(self.emb_rot(flat_r) + self.geom_proj(geom_pr))
        iy_logits = self.head_iy(h2) / max(temperature, 1e-3)
        if min_iy > 0:
            iy_logits[:, :min_iy] = -1e9
        iy_logp = F.log_softmax(iy_logits, dim=-1)
        ky = min(top_iy, GRID_Y_SIZE - min_iy)
        top_y_vals, top_y_ids = torch.topk(iy_logp, k=ky, dim=-1)

        # Prune to top 24 (p, r, iy) hypotheses before expanding ix, iz
        n_pr = flat_p.size(0)
        cand_lp2 = (flat_lp1.unsqueeze(1) + top_y_vals).reshape(-1)
        keep2 = min(24, cand_lp2.size(0))
        top2_vals, top2_idx = torch.topk(cand_lp2, k=keep2)
        pr_idx = top2_idx // ky
        y_sel = top_y_ids.reshape(-1)[top2_idx]
        p_sel = flat_p[pr_idx]
        r_sel = flat_r[pr_idx]
        h2_sel = h2[pr_idx]

        # Stage 4: Longitudinal ix
        h3 = h2_sel + self.cond_ix(self.emb_iy(y_sel))
        ix_logp = F.log_softmax(self.head_ix(h3) / max(temperature, 1e-3), dim=-1)
        kx = min(top_ix, GRID_X_SIZE)
        top_x_vals, top_x_ids = torch.topk(ix_logp, k=kx, dim=-1)

        cand_lp3 = (top2_vals.unsqueeze(1) + top_x_vals).reshape(-1)
        keep3 = min(40, cand_lp3.size(0))
        top3_vals, top3_idx = torch.topk(cand_lp3, k=keep3)
        parent3 = top3_idx // kx
        x_sel = top_x_ids.reshape(-1)[top3_idx]
        p3 = p_sel[parent3]
        r3 = r_sel[parent3]
        y3 = y_sel[parent3]
        h3_sel = h3[parent3]

        # Stage 5: Lateral iz
        h4 = h3_sel + self.cond_iz(self.emb_ix(x_sel))
        iz_logp = F.log_softmax(self.head_iz(h4) / max(temperature, 1e-3), dim=-1)
        kz = min(top_iz, GRID_Z_SIZE)
        top_z_vals, top_z_ids = torch.topk(iz_logp, k=kz, dim=-1)

        cand_lp4 = (top3_vals.unsqueeze(1) + top_z_vals).reshape(-1)
        keep4 = min(64, cand_lp4.size(0))
        top4_vals, top4_idx = torch.topk(cand_lp4, k=keep4)
        parent4 = top4_idx // kz
        z_sel = top_z_ids.reshape(-1)[top4_idx]
        p4 = p3[parent4]
        r4 = r3[parent4]
        y4 = y3[parent4]
        x4 = x_sel[parent4]
        h4_sel = h4[parent4]

        # Stage 6: Semantic LEGO color (argmax per final proposal)
        h5 = h4_sel + self.cond_color(self.emb_iz(z_sel))
        col_sel = self.head_color(h5).argmax(dim=-1)

        out: List[Tuple[float, int, int, int, int, int, int]] = []
        for i in range(keep4):
            out.append(
                (
                    float(top4_vals[i].item()),
                    int(p4[i].item()),
                    int(r4[i].item()),
                    int(y4[i].item()),
                    int(x4[i].item()),
                    int(z_sel[i].item()),
                    int(col_sel[i].item()),
                )
            )
        return eos_prob, out
