"""V3 Multi-View 3.2 mm Surface Planner + Live-State Candidate Ranking Transformer (~12.4M, <15M).

Two-level architecture matching the discrete CAD solver paradigm:
  1. `MultiViewSurfacePlanner` (~1.8M):
       spec_vec (12,) -> symmetric 3.2 mm Multi-View Surface Depth Maps:
         - Top Heightmap H(x, z):  (48, 24)
         - Side Profile W(x, y):   (48, 24)
         - Front Depth F(y, z):    (24, 24)
         - Rear Depth R(y, z):     (24, 24)
         - Coarse 3D Blueprint:    (3, 24, 12, 12) [solid, shell, cavity]
  2. `V3CandidateRanker` (~10.6M):
       Encodes live 3.2 mm multi-view surface residuals (`cur` vs `target`) + recent 48-step
       assembly history Transformer (6 layers, d_model=320) -> ranks any set of legal CAD
       candidates (single parts, exact Z-mirror pairs, or SNOT cladding) via `f_theta(s, a_i)`
       + predicts structural completion value `V_theta(s)`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from brickgpt.grid_dataset import GRID_X_SIZE, GRID_Y_SIZE, GRID_Z_SIZE

from .dataset import BP_NX, BP_NY, BP_NZ, MV_NX, MV_NY, MV_NZ

NUM_PHASES = 5
CAND_GEOM_DIM = 12


@dataclass
class V3Config:
    vocab_size: int = 79
    spec_dim: int = 12
    style_dim: int = 12
    d_model: int = 320
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1024
    max_hist_len: int = 80
    dropout: float = 0.1

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class MultiViewSurfacePlanner(nn.Module):
    """Level-1 CVAE: Predicts diverse, crisp bilateral Z-symmetric 3.2 mm multi-view surfaces from (spec, style_z)."""

    def __init__(self, spec_dim: int = 12, style_dim: int = 12, hidden: int = 256) -> None:
        super().__init__()
        self.spec_dim = spec_dim
        self.style_dim = style_dim

        # Training-only lightweight style encoder q(z | top_h, side_w, spec) -> (mu, logvar)
        self.style_cnn = nn.Sequential(
            nn.Conv2d(2, 24, kernel_size=3, stride=2, padding=1),   # 24x12
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),  # 12x6
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),  # 6x3
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),  # 256
        )
        self.style_fc = nn.Sequential(
            nn.Linear(256 + spec_dim, 128),
            nn.GELU(),
            nn.Linear(128, style_dim * 2),
        )

        self.spec_mlp = nn.Sequential(
            nn.Linear(spec_dim + style_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        # 2D decoder for Top (48x24) & Side (48x24) from (6x3) -> (12x6) -> (24x12) -> (48x24)
        self.seed_2d = nn.Linear(hidden, 96 * 6 * 3)
        self.dec_2d = nn.Sequential(
            nn.ConvTranspose2d(96, 64, kernel_size=4, stride=2, padding=1),  # 12x6
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 48, kernel_size=4, stride=2, padding=1),  # 24x12
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.ConvTranspose2d(48, 32, kernel_size=4, stride=2, padding=1),  # 48x24
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 2, kernel_size=3, padding=1),  # [top_h, side_w]
        )

        # 2D decoder for Front & Rear (24x24) from (3x3) -> (6x6) -> (12x12) -> (24x24)
        self.seed_fr = nn.Linear(hidden, 64 * 3 * 3)
        self.dec_fr = nn.Sequential(
            nn.ConvTranspose2d(64, 48, kernel_size=4, stride=2, padding=1),  # 6x6
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.ConvTranspose2d(48, 32, kernel_size=4, stride=2, padding=1),  # 12x12
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.ConvTranspose2d(32, 24, kernel_size=4, stride=2, padding=1),  # 24x24
            nn.GroupNorm(8, 24),
            nn.GELU(),
            nn.Conv2d(24, 2, kernel_size=3, padding=1),  # [front_d, rear_d]
        )

        # 3D Blueprint decoder (3 x 24 x 12 x 12) from (6x3x3) -> (12x6x6) -> (24x12x12)
        self.seed_3d = nn.Linear(hidden, 48 * 6 * 3 * 3)
        self.dec_3d = nn.Sequential(
            nn.ConvTranspose3d(48, 32, kernel_size=4, stride=2, padding=1),  # 12x6x6
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.ConvTranspose3d(32, 16, kernel_size=4, stride=2, padding=1),  # 24x12x12
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv3d(16, 3, kernel_size=3, padding=1),
        )

    def encode_style(
        self, top_h: torch.Tensor, side_w: torch.Tensor, spec_vec: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mv = torch.stack([top_h, side_w], dim=1)  # (B, 2, 48, 24)
        feat = self.style_cnn(mv)
        stats = self.style_fc(torch.cat([feat, spec_vec], dim=-1))
        mu, logvar = stats.chunk(2, dim=-1)
        logvar = torch.clamp(logvar, -6.0, 2.0)
        return mu, logvar

    def forward(
        self, spec_vec: torch.Tensor, style_z: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = spec_vec.size(0)
        if style_z is None:
            style_z = torch.zeros((B, self.style_dim), dtype=spec_vec.dtype, device=spec_vec.device)
        h = self.spec_mlp(torch.cat([spec_vec, style_z], dim=-1))

        out_2d = torch.sigmoid(self.dec_2d(self.seed_2d(h).view(B, 96, 6, 3)))  # (B, 2, 48, 24)
        top_h = out_2d[:, 0]
        # Exact bilateral Z-symmetry on top heightmap (Z is last axis)
        top_h = 0.5 * (top_h + torch.flip(top_h, dims=[-1]))
        side_w = out_2d[:, 1]

        out_fr = torch.sigmoid(self.dec_fr(self.seed_fr(h).view(B, 64, 3, 3)))  # (B, 2, 24, 24)
        front_d = 0.5 * (out_fr[:, 0] + torch.flip(out_fr[:, 0], dims=[-1]))
        rear_d = 0.5 * (out_fr[:, 1] + torch.flip(out_fr[:, 1], dims=[-1]))

        bp3_logits = self.dec_3d(self.seed_3d(h).view(B, 48, 6, 3, 3))  # (B, 3, 24, 12, 12)
        bp3_logits = 0.5 * (bp3_logits + torch.flip(bp3_logits, dims=[-1]))
        return top_h, side_w, front_d, rear_d, bp3_logits

    @torch.no_grad()
    def predict_surfaces(
        self, spec_vec: torch.Tensor, style_z: torch.Tensor | None = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        top_h, side_w, front_d, rear_d, bp3_logits = self.forward(spec_vec, style_z=style_z)
        return (
            top_h[0].cpu().numpy(),
            side_w[0].cpu().numpy(),
            front_d[0].cpu().numpy(),
            rear_d[0].cpu().numpy(),
            torch.sigmoid(bp3_logits[0]).cpu().numpy(),
        )


class V3CandidateRanker(nn.Module):
    """Level-2: Live 3.2 mm Multi-View Residual CNN + 6-layer History Transformer + Candidate Ranker."""

    def __init__(self, cfg: V3Config) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model

        # 2D CNN encoding live vs target 3.2 mm surface residuals:
        # 6 channels: [cur_top_h, tgt_top_h, tgt_top_h - cur_top_h, cur_side_w, tgt_side_w, tgt_side_w - cur_side_w]
        self.mv_cnn = nn.Sequential(
            nn.Conv2d(6, 48, kernel_size=3, stride=2, padding=1),   # 24x12
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),  # 12x6
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Conv2d(96, 160, kernel_size=3, stride=2, padding=1),  # 6x3
            nn.GroupNorm(8, 160),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(160 * 4, D),
            nn.LayerNorm(D),
            nn.GELU(),
        )

        # Shared token embeddings for both history items and legal candidates
        self.part_emb = nn.Embedding(cfg.vocab_size, 96)
        self.rot_emb = nn.Embedding(24, 32)
        self.iy_emb = nn.Embedding(GRID_Y_SIZE, 32)
        self.ix_emb = nn.Embedding(GRID_X_SIZE, 48)
        self.iz_emb = nn.Embedding(GRID_Z_SIZE, 48)
        self.phase_emb = nn.Embedding(NUM_PHASES, 32)
        self.mir_emb = nn.Embedding(2, 16)
        tok_raw_dim = 96 + 32 + 32 + 48 + 48 + 32 + 16  # 304

        self.hist_proj = nn.Sequential(
            nn.Linear(tok_raw_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
        )
        self.pos_emb = nn.Embedding(cfg.max_hist_len + 2, D)
        self.spec_proj = nn.Sequential(nn.Linear(cfg.spec_dim + 32, D), nn.LayerNorm(D), nn.GELU())

        enc_layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers)
        self.state_norm = nn.LayerNorm(D)

        # Candidate encoder combining token semantics + 12 explicit 3.2 mm surface/geometry features
        self.cand_proj = nn.Sequential(
            nn.Linear(tok_raw_dim + CAND_GEOM_DIM, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Linear(D, D),
            nn.LayerNorm(D),
            nn.GELU(),
        )
        # Candidate Ranking Scorer f_theta(s, a_i)
        self.rank_head = nn.Sequential(
            nn.Linear(D * 3, D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, 1),
        )
        # Structural completion value head V_theta(s) in [0, 1]
        self.value_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Linear(D // 2, 1),
        )

    def _embed_action_tokens(
        self,
        part_idx: torch.Tensor,
        rot_idx: torch.Tensor,
        iy: torch.Tensor,
        ix: torch.Tensor,
        iz: torch.Tensor,
        phase: torch.Tensor,
        is_mir: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat(
            [
                self.part_emb(part_idx),
                self.rot_emb(rot_idx),
                self.iy_emb(iy),
                self.ix_emb(ix),
                self.iz_emb(iz),
                self.phase_emb(phase),
                self.mir_emb(is_mir),
            ],
            dim=-1,
        )

    def encode_state(
        self,
        spec_vec: torch.Tensor,        # (B, 12)
        cur_phase: torch.Tensor,       # (B,)
        mv_ctx: torch.Tensor,          # (B, 6, 48, 24)
        hist_toks: torch.Tensor,       # (B, H, 7) int64
        hist_pad_mask: torch.Tensor,   # (B, H) bool (True = padded)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode current partial assembly state into state vector `s (B, D)` and value `v (B,)`."""
        B, H, _ = hist_toks.shape
        device = spec_vec.device

        mv_vec = self.mv_cnn(mv_ctx).unsqueeze(1)  # (B, 1, D)
        ph_vec = self.phase_emb(cur_phase)
        spec_tok = self.spec_proj(torch.cat([spec_vec, ph_vec], dim=-1)).unsqueeze(1)  # (B, 1, D)

        h_raw = self._embed_action_tokens(
            hist_toks[:, :, 0],
            hist_toks[:, :, 1],
            hist_toks[:, :, 2],
            hist_toks[:, :, 3],
            hist_toks[:, :, 4],
            hist_toks[:, :, 5],
            hist_toks[:, :, 6],
        )
        h_emb = self.hist_proj(h_raw)  # (B, H, D)

        seq = torch.cat([spec_tok, mv_vec, h_emb], dim=1)  # (B, H+2, D)
        pos_ids = torch.arange(H + 2, device=device).unsqueeze(0)
        seq = seq + self.pos_emb(pos_ids)

        prefix_valid = torch.zeros((B, 2), dtype=torch.bool, device=device)
        full_pad = torch.cat([prefix_valid, hist_pad_mask], dim=1)
        out = self.transformer(seq, src_key_padding_mask=full_pad)
        # Pool prefix summary (spec + multi-view context) cleanly
        state_vec = self.state_norm(0.5 * (out[:, 0] + out[:, 1]))
        val = torch.sigmoid(self.value_head(state_vec).squeeze(-1))
        return state_vec, val

    def score_candidates(
        self,
        state_vec: torch.Tensor,       # (B, D)
        cand_toks: torch.Tensor,       # (B, K, 7) int64
        cand_geom: torch.Tensor,       # (B, K, 12) float32
    ) -> torch.Tensor:
        """Compute ranking scores `f_theta(s, a_i)` of shape `(B, K)`."""
        B, K, _ = cand_toks.shape
        c_raw = self._embed_action_tokens(
            cand_toks[:, :, 0],
            cand_toks[:, :, 1],
            cand_toks[:, :, 2],
            cand_toks[:, :, 3],
            cand_toks[:, :, 4],
            cand_toks[:, :, 5],
            cand_toks[:, :, 6],
        )
        c_emb = self.cand_proj(torch.cat([c_raw, cand_geom], dim=-1))  # (B, K, D)
        s_exp = state_vec.unsqueeze(1).expand(B, K, -1)
        pair = torch.cat([s_exp, c_emb, s_exp * c_emb], dim=-1)  # (B, K, 3D)
        return self.rank_head(pair).squeeze(-1)  # (B, K)


class V3AssemblySolverModel(nn.Module):
    """Combined <15M V3 Multi-View Surface Planner + Candidate Ranking Model."""

    def __init__(self, cfg: V3Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.planner = MultiViewSurfacePlanner(spec_dim=cfg.spec_dim, style_dim=cfg.style_dim)
        self.ranker = V3CandidateRanker(cfg)

    def count_parameters(self) -> Tuple[int, int, int]:
        n1 = sum(p.numel() for p in self.planner.parameters())
        n2 = sum(p.numel() for p in self.ranker.parameters())
        return n1 + n2, n1, n2
