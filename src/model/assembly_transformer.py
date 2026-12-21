"""Under-10M Assembly Transformer (Policy + Pointer + Value) with 3D Relative Spatial Bias.

Presets (all strictly < 10M parameters):
  - 'lite'   : 6L x d128 x 4H  (~1.8M params)
  - 'base'   : 6L x d256 x 8H  (~6.5M params)  [V1 recommended default for 100-part builds]
  - 'max_v1' : 8L x d256 x 8H  (~8.4M params)  [strictly < 10M hard cap]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from env.macro_actions import ACTION_FEAT_DIM
from .tokenizer import GOAL_FEAT_DIM, PART_TOKEN_DIM, PORT_TOKEN_DIM, TokenizedState


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024
    dropout: float = 0.05
    goal_dim: int = GOAL_FEAT_DIM
    part_dim: int = PART_TOKEN_DIM
    port_dim: int = PORT_TOKEN_DIM
    action_dim: int = ACTION_FEAT_DIM
    visual_dim: int = 0  # Optional V2 visual prefix token dim


MODEL_PRESETS: Dict[str, ModelConfig] = {
    "lite": ModelConfig(d_model=128, n_layers=6, n_heads=4, d_ff=512),
    "base": ModelConfig(d_model=256, n_layers=6, n_heads=8, d_ff=1024),
    "max_v1": ModelConfig(d_model=256, n_layers=8, n_heads=8, d_ff=1024),
    "xl_15m": ModelConfig(d_model=384, n_layers=8, n_heads=8, d_ff=1408),  # ~14.6M params for 150-200 part builds!
}


class SpatialAttentionBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention with additive 3D relative spatial + Mate edge bias."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: (B, T, D), attn_bias: (B, H, T, T), key_padding_mask: (B, T) True where padded
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, T, H, Dh)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scale = self.head_dim**-0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if attn_bias is not None:
            scores = scores + attn_bias
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))

        weights = self.attn_drop(F.softmax(scores, dim=-1))
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class CandidateCrossAttention(nn.Module):
    """Cross-attention letting candidate action queries attend over encoded assembly tokens."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_out = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        action_queries: torch.Tensor,
        state_tokens: torch.Tensor,
        state_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.norm_q(action_queries)
        kv = self.norm_kv(state_tokens)
        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=state_padding_mask, need_weights=False)
        h = action_queries + attn_out
        return h + self.mlp(self.norm_out(h))


class AssemblyTransformer(nn.Module):
    """Under-10M Assembly Transformer predicting candidate action scores, port pointers, and state value."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model

        # Separate input encoders for heterogeneous token types
        self.goal_encoder = nn.Sequential(nn.Linear(config.goal_dim, d), nn.GELU(), nn.Linear(d, d))
        self.part_encoder = nn.Sequential(nn.Linear(config.part_dim, d), nn.GELU(), nn.Linear(d, d))
        self.port_encoder = nn.Sequential(nn.Linear(config.port_dim, d), nn.GELU(), nn.Linear(d, d))
        self.action_encoder = nn.Sequential(nn.Linear(config.action_dim, d), nn.GELU(), nn.Linear(d, d))
        self.visual_encoder = (
            nn.Linear(config.visual_dim, d) if config.visual_dim > 0 else None
        )

        # Token type embedding: 0=goal, 1=part, 2=port, 3=visual
        self.type_embed = nn.Embedding(4, d)

        # 3D relative spatial displacement (dx, dy, dz, dist) + Mate adjacency bias -> per-head bias
        self.rel_pos_bias = nn.Sequential(
            nn.Linear(4, config.n_heads * 2),
            nn.GELU(),
            nn.Linear(config.n_heads * 2, config.n_heads),
        )
        self.edge_bias = nn.Embedding(3, config.n_heads)  # 0=none, 1=mate/folded, 2=port-host

        self.blocks = nn.ModuleList(
            [
                SpatialAttentionBlock(d, config.n_heads, config.d_ff, config.dropout)
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)

        # Head 1: Value head predicting final assembly reward V(s) in [-1, 1]
        self.value_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
            nn.Tanh(),
        )

        # Head 2: Pointer head over active frontier ports (for large-catalog two-stage mode)
        self.pointer_q = nn.Linear(d, d)
        self.pointer_k = nn.Linear(d, d)

        # Head 3: Candidate action cross-attention & policy scoring head
        self.action_cross_attn = CandidateCrossAttention(d, config.n_heads, config.dropout)
        self.policy_scorer = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_state(
        self,
        goal_feat: torch.Tensor,  # (B, GOAL_FEAT_DIM)
        part_feats: torch.Tensor,  # (B, N_p, PART_TOKEN_DIM)
        port_feats: torch.Tensor,  # (B, N_f, PORT_TOKEN_DIM)
        token_coords: torch.Tensor,  # (B, T, 3) where T = 1 + N_p + N_f
        token_types: torch.Tensor,  # (B, T)
        mate_adj: torch.Tensor,  # (B, T, T)
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Transformer backbone and return (encoded_tokens, value, port_pointer_logits)."""
        B = goal_feat.shape[0]
        g_tok = self.goal_encoder(goal_feat).unsqueeze(1)  # (B, 1, D)
        p_tok = self.part_encoder(part_feats)  # (B, N_p, D)
        f_tok = self.port_encoder(port_feats)  # (B, N_f, D)

        x = torch.cat([g_tok, p_tok, f_tok], dim=1)  # (B, T, D)
        x = x + self.type_embed(token_types)

        # Build pairwise 3D spatial + Mate topology attention bias (B, H, T, T)
        rel_xyz = token_coords[:, None, :, :] - token_coords[:, :, None, :]  # (B, T, T, 3)
        dist = torch.linalg.norm(rel_xyz, dim=-1, keepdim=True)
        rel_feat = torch.cat([rel_xyz, dist], dim=-1)  # (B, T, T, 4)
        bias = self.rel_pos_bias(rel_feat) + self.edge_bias(mate_adj)  # (B, T, T, H)
        bias = bias.permute(0, 3, 1, 2).contiguous()  # (B, H, T, T)

        for blk in self.blocks:
            x = blk(x, attn_bias=bias, key_padding_mask=key_padding_mask)
        x = self.final_norm(x)

        goal_hidden = x[:, 0, :]  # (B, D)
        value = self.value_head(goal_hidden).squeeze(-1)  # (B,)

        # Pointer logits over frontier port slice
        n_p = part_feats.shape[1]
        n_f = port_feats.shape[1]
        if n_f > 0:
            port_hidden = x[:, 1 + n_p :, :]  # (B, N_f, D)
            pq = self.pointer_q(goal_hidden).unsqueeze(1)  # (B, 1, D)
            pk = self.pointer_k(port_hidden)  # (B, N_f, D)
            port_logits = torch.matmul(pq, pk.transpose(-2, -1)).squeeze(1) * (self.config.d_model**-0.5)
        else:
            port_logits = torch.zeros((B, 0), device=x.device, dtype=x.dtype)

        return x, value, port_logits

    def score_actions(
        self,
        state_tokens: torch.Tensor,  # (B, T, D)
        action_feats: torch.Tensor,  # (B, K, ACTION_FEAT_DIM)
        state_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if action_feats.shape[1] == 0:
            return torch.zeros((state_tokens.shape[0], 0), device=state_tokens.device, dtype=state_tokens.dtype)
        q = self.action_encoder(action_feats)
        h = self.action_cross_attn(q, state_tokens, state_padding_mask=state_padding_mask)
        return self.policy_scorer(h).squeeze(-1)  # (B, K)

    def forward(
        self,
        goal_feat: torch.Tensor,
        part_feats: torch.Tensor,
        port_feats: torch.Tensor,
        token_coords: torch.Tensor,
        token_types: torch.Tensor,
        mate_adj: torch.Tensor,
        action_feats: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        state_tokens, value, port_logits = self.encode_state(
            goal_feat, part_feats, port_feats, token_coords, token_types, mate_adj, key_padding_mask
        )
        action_logits = self.score_actions(state_tokens, action_feats, state_padding_mask=key_padding_mask)
        return {
            "action_logits": action_logits,
            "value": value,
            "port_logits": port_logits,
        }

    @torch.no_grad()
    def infer_single(self, tok: TokenizedState, device: torch.device | str = "cpu") -> Dict[str, torch.Tensor]:
        """Convenience single-state inference directly from TokenizedState."""
        dev = torch.device(device)
        return self.forward(
            goal_feat=torch.from_numpy(tok.goal_feat).unsqueeze(0).to(dev),
            part_feats=torch.from_numpy(tok.part_feats).unsqueeze(0).to(dev),
            port_feats=torch.from_numpy(tok.port_feats).unsqueeze(0).to(dev),
            token_coords=torch.from_numpy(tok.token_coords).unsqueeze(0).to(dev),
            token_types=torch.from_numpy(tok.token_types).unsqueeze(0).to(dev),
            mate_adj=torch.from_numpy(tok.mate_adj).unsqueeze(0).to(dev),
            action_feats=torch.from_numpy(tok.action_feats).unsqueeze(0).to(dev),
        )


def build_model(preset: str = "base") -> AssemblyTransformer:
    if preset not in MODEL_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {list(MODEL_PRESETS)}")
    return AssemblyTransformer(MODEL_PRESETS[preset])
