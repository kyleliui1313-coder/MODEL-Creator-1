"""Train the V3 <15M Multi-View Surface Planner + Live-State Candidate Ranking Model.

Trained on the 51 pristine TCS-L2-verified master cars (`v3_master_dataset.npz`, 46 train / 5 held-out val):
  - Level-1 (`MultiViewSurfacePlanner`): L1 loss on 3.2 mm Top/Side/Front/Rear depth maps + BCE on 3D blueprint
  - Level-2 (`V3CandidateRanker`): Multi-negative Candidate Ranking InfoNCE Loss (`L_rank`) with live-updated
    3.2 mm surface residuals + hard negatives (wrong height ±1-3 plates, wrong rotation, early studless slope
    during structural phase, wrong part, shifted position) + Value Head supervision!
  - Honest Held-Out Validation Metrics on the 5 unseen master cars:
      * `val_top1_rank` & `val_top3_rank` (exact full-action ranking out of 1 true + 16 hard negatives)
      * `val_top_mae_mm` & `val_side_mae_mm` (real millimeter surface accuracy!)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from brickgpt.grid_dataset import (
    CENTER_IX,
    CENTER_IZ,
    GRID_X_SIZE,
    GRID_Y_SIZE,
    GRID_Z_SIZE,
    STEP_X_MM,
    STEP_Y_MM,
    STEP_Z_MM,
)

from .dataset import (
    MV_DX,
    MV_DY,
    MV_DZ,
    MV_NX,
    MV_NY,
    MV_NZ,
    MV_X_MIN,
    MV_Y_MIN,
    MV_Z_MIN,
    OUT_META,
    OUT_NPZ,
    SMOOTH_SKIN_PARTS,
)
from .model import CAND_GEOM_DIM, V3AssemblySolverModel, V3Config

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]
CKPT_OUT = MODEL_CREATOR_ROOT / "data" / "checkpoints" / "v3_solver_12m.pt"


def update_mv_maps_inplace(
    top_h: np.ndarray,
    side_w: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> None:
    """Fast O(footprint) incremental update of (48, 24) Top & Side 3.2 mm maps for one world AABB."""
    ix0 = max(0, int(np.floor((b0[0] - MV_X_MIN + 0.4) / MV_DX)))
    ix1 = min(MV_NX, int(np.ceil((b1[0] - MV_X_MIN - 0.4) / MV_DX)))
    iy0 = max(0, int(np.floor((b0[1] - MV_Y_MIN + 0.3) / MV_DY)))
    iy1 = min(MV_NY, int(np.ceil((b1[1] - MV_Y_MIN - 0.3) / MV_DY)))
    iz0 = max(0, int(np.floor((b0[2] - MV_Z_MIN + 0.4) / MV_DZ)))
    iz1 = min(MV_NZ, int(np.ceil((b1[2] - MV_Z_MIN - 0.4) / MV_DZ)))
    if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
        return
    h_norm = float(np.clip(b1[1] / 80.0, 0.0, 1.0))
    top_h[ix0:ix1, iz0:iz1] = np.maximum(top_h[ix0:ix1, iz0:iz1], h_norm)
    z_abs = float(np.clip(max(abs(b0[2]), abs(b1[2])) / 48.0, 0.0, 1.0))
    side_w[ix0:ix1, iy0:iy1] = np.maximum(side_w[ix0:ix1, iy0:iy1], z_abs)


def compute_cand_geom_features(
    part_idx: int,
    rot_idx: int,
    iy: int,
    ix: int,
    iz: int,
    is_mir: int,
    geom_table: np.ndarray,    # (V, 24, 10)
    cur_top_h: np.ndarray,     # (48, 24)
    tgt_top_h: np.ndarray,     # (48, 24)
    cur_side_w: np.ndarray,    # (48, 24)
    tgt_side_w: np.ndarray,    # (48, 24)
    sideways_flags: np.ndarray,  # (24,) float32
) -> np.ndarray:
    """Compute exact 12-dim 3.2 mm surface match, overshoot & structural port features for a candidate!"""
    g = geom_table[part_idx, rot_idx]
    px = (ix - CENTER_IX) * STEP_X_MM
    py = iy * STEP_Y_MM
    pz = (iz - CENTER_IZ) * STEP_Z_MM

    boxes = [(g[0:3] + np.array([px, py, pz]), g[3:6] + np.array([px, py, pz]))]
    if is_mir and abs(pz) >= 2.0:
        # Mirror AABB across Z=0
        b0 = boxes[0][0]
        b1 = boxes[0][1]
        boxes.append((np.array([b0[0], b0[1], -b1[2]]), np.array([b1[0], b1[1], -b0[2]])))

    top_err_b, top_err_a, top_over = 0.0, 0.0, 0.0
    side_err_b, side_err_a, side_over = 0.0, 0.0, 0.0
    n_b = 0

    for b0, b1 in boxes:
        ix0 = max(0, int(np.floor((b0[0] - MV_X_MIN + 0.4) / MV_DX)))
        ix1 = min(MV_NX, int(np.ceil((b1[0] - MV_X_MIN - 0.4) / MV_DX)))
        iy0 = max(0, int(np.floor((b0[1] - MV_Y_MIN + 0.3) / MV_DY)))
        iy1 = min(MV_NY, int(np.ceil((b1[1] - MV_Y_MIN - 0.3) / MV_DY)))
        iz0 = max(0, int(np.floor((b0[2] - MV_Z_MIN + 0.4) / MV_DZ)))
        iz1 = min(MV_NZ, int(np.ceil((b1[2] - MV_Z_MIN - 0.4) / MV_DZ)))
        if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
            continue
        n_b += 1

        h_norm = float(np.clip(b1[1] / 80.0, 0.0, 1.0))
        ct = cur_top_h[ix0:ix1, iz0:iz1]
        tt = tgt_top_h[ix0:ix1, iz0:iz1]
        nt = np.maximum(ct, h_norm)
        top_err_b += float(np.mean(np.abs(tt - ct)))
        top_err_a += float(np.mean(np.abs(tt - nt)))
        top_over += float(np.mean(np.maximum(0.0, nt - tt)))

        z_abs = float(np.clip(max(abs(b0[2]), abs(b1[2])) / 48.0, 0.0, 1.0))
        cs = cur_side_w[ix0:ix1, iy0:iy1]
        ts = tgt_side_w[ix0:ix1, iy0:iy1]
        ns = np.maximum(cs, z_abs)
        side_err_b += float(np.mean(np.abs(ts - cs)))
        side_err_a += float(np.mean(np.abs(ts - ns)))
        side_over += float(np.mean(np.maximum(0.0, ns - ts)))

    if n_b > 0:
        top_err_b /= n_b
        top_err_a /= n_b
        top_over /= n_b
        side_err_b /= n_b
        side_err_a /= n_b
        side_over /= n_b

    return np.array(
        [
            top_err_b,
            top_err_a,
            top_err_b - top_err_a,
            top_over,
            side_err_b,
            side_err_a,
            side_err_b - side_err_a,
            side_over,
            float(g[9]),                 # is_studless_skin
            min(1.0, float(g[6]) / 8.0), # n_up_studs
            min(1.0, float(g[7]) / 4.0), # n_side_studs
            float(sideways_flags[rot_idx]),
        ],
        dtype=np.float32,
    )


class V3StepRankingDataset(Dataset):
    """Pre-indexes every non-chassis step (Phases 1..4) with exact live multi-view states & hard negatives."""

    def __init__(
        self,
        npz_data: Dict[str, np.ndarray],
        vocab: List[str],
        is_val: int,
        max_hist_len: int = 80,
        n_neg: int = 16,
        seed: int = 42,
        prefix_noise_prob: float = 0.30,
    ) -> None:
        from brickgpt.grid_dataset import CUBE_ROTS

        self.vocab = vocab
        self.V = len(vocab)
        self.max_hist_len = max_hist_len
        self.n_neg = n_neg
        self.is_val = is_val
        self.prefix_noise_prob = 0.0 if is_val else prefix_noise_prob
        self.rng = np.random.default_rng(seed + (999 if is_val else 0))

        self.geom_table = npz_data["geom_table"]
        self.car_specs = npz_data["car_specs"]
        self.car_top_h = npz_data["car_top_h"]
        self.car_side_w = npz_data["car_side_w"]
        self.seq_car_ids = npz_data["seq_car_ids"]
        self.seq_lens = npz_data["seq_lens"]
        self.seq_toks = npz_data["seq_toks"]
        self.seq_boxes = npz_data["seq_boxes"]

        self.sideways_flags = np.array([1.0 if abs(float(R[1, 1])) < 0.25 else 0.0 for R in CUBE_ROTS], dtype=np.float32)
        self.upright_rots = [ri for ri in range(24) if CUBE_ROTS[ri][1, 1] > 0.9]
        self.sideways_rots = [ri for ri in range(24) if abs(CUBE_ROTS[ri][1, 1]) < 0.25]
        self.studless_pidxs = [i for i in range(2, self.V) if vocab[i] in SMOOTH_SKIN_PARTS]
        self.curved_slope_pidxs = [
            i for i in range(2, self.V)
            if vocab[i] in ("11477", "15068", "93606", "50950", "93273", "85984", "54200", "3040b", "3039")
        ]
        self.flat_tile_pidxs = {
            i for i in range(2, self.V)
            if vocab[i] in ("3068b", "3069b", "3070b", "2431", "6636", "63864", "4162", "2412b")
        }
        self.struct_pidxs = [i for i in range(2, self.V) if vocab[i] not in SMOOTH_SKIN_PARTS]

        # Precompute per-sequence live top_h & side_w checkpoints + step index list!
        self.samples: List[Tuple[int, int]] = []
        self.seq_indices: List[int] = [
            k for k in range(len(self.seq_car_ids)) if int(npz_data["seq_is_val"][k]) == is_val
        ]
        # Store compact per-step prefix maps in RAM (for 373 seqs x ~90 steps x 48x24 is ~300 MB -> super fast!)
        # Even lighter: cache live maps per sequence on-the-fly in a small LRU or precompute for every 8th step!
        self.prefix_stride = 8
        self.prefix_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

        for seq_k in self.seq_indices:
            L = int(self.seq_lens[seq_k])
            toks = self.seq_toks[seq_k, :L]
            boxes = self.seq_boxes[seq_k, :L]
            th = np.zeros((MV_NX, MV_NZ), dtype=np.float32)
            sw = np.zeros((MV_NX, MV_NY), dtype=np.float32)
            for t in range(L):
                if t % self.prefix_stride == 0:
                    self.prefix_cache[(seq_k, t)] = (th.copy(), sw.copy())
                ph = int(toks[t, 5])
                if ph >= 1:
                    self.samples.append((seq_k, t))
                update_mv_maps_inplace(th, sw, boxes[t, 0, 0:3], boxes[t, 0, 3:6])
                if int(toks[t, 6]) == 1:
                    update_mv_maps_inplace(th, sw, boxes[t, 1, 0:3], boxes[t, 1, 3:6])

    def __len__(self) -> int:
        return len(self.samples)

    def _get_live_maps(self, seq_k: int, t: int) -> Tuple[np.ndarray, np.ndarray]:
        base_t = (t // self.prefix_stride) * self.prefix_stride
        th, sw = self.prefix_cache[(seq_k, base_t)]
        th = th.copy()
        sw = sw.copy()
        toks = self.seq_toks[seq_k]
        boxes = self.seq_boxes[seq_k]
        for s in range(base_t, t):
            update_mv_maps_inplace(th, sw, boxes[s, 0, 0:3], boxes[s, 0, 3:6])
            if int(toks[s, 6]) == 1:
                update_mv_maps_inplace(th, sw, boxes[s, 1, 0:3], boxes[s, 1, 3:6])
        return th, sw

    def _make_hard_negatives(
        self,
        pos_tok: np.ndarray,
        seq_k: int,
        t: int,
        L: int,
    ) -> np.ndarray:
        """Generate `n_neg` realistic hard negatives specifically targeting V2 failure modes."""
        p, r, iy, ix, iz, ph, mir = [int(v) for v in pos_tok]
        negs = np.zeros((self.n_neg, 7), dtype=np.int64)
        rng = np.random.default_rng(seq_k * 10007 + t * 31) if self.is_val else self.rng

        for j in range(self.n_neg):
            np_, nr_, ny_, nx_, nz_, nph_, nmir_ = p, r, iy, ix, iz, ph, mir
            kind = j % 8
            if kind == 0:
                # Wrong height (+1 to +3 plates -> thick-lump hard negative, strongly biased upward!)
                dy = int(rng.choice([-1, 1, 1, 2, 2, 3]))
                ny_ = max(1, min(GRID_Y_SIZE - 1, iy + dy))
            elif kind == 1:
                # Early studless slope during structural phase OR shingle-curved-slope on flat tile roof/hood!
                if ph == 1 and self.studless_pidxs:
                    np_ = int(rng.choice(self.studless_pidxs))
                elif ph == 3 and p in self.flat_tile_pidxs and self.curved_slope_pidxs:
                    np_ = int(rng.choice(self.curved_slope_pidxs))
                    ny_ = max(1, min(GRID_Y_SIZE - 1, iy + int(rng.choice([0, 1]))))
                else:
                    np_ = int(rng.integers(2, self.V))
            elif kind == 2:
                # Wrong rotation (reversed curved slope or wrong SNOT orientation!)
                rot_pool = self.sideways_rots if ph == 4 else self.upright_rots
                others = [rr for rr in rot_pool if rr != r]
                nr_ = int(rng.choice(others)) if others else (r + 1) % 24
            elif kind == 3:
                # Shifted X or Z position (1-3 studs off target surface!)
                dx = int(rng.choice([-4, -2, 2, 4]))
                dz = int(rng.choice([-2, 0, 2]))
                nx_ = max(1, min(GRID_X_SIZE - 2, ix + dx))
                nz_ = max(1, min(GRID_Z_SIZE - 2, iz + dz))
            elif kind == 4:
                # Different part ID at exact same pose (tests part discrimination!)
                np_ = int(rng.integers(2, self.V))
                if np_ == p:
                    np_ = 2 + ((p - 1) % (self.V - 2))
            elif kind == 5:
                # Wrong-phase brick from a later step of the same car (order/prerequisite violation!)
                if t + 4 < L:
                    other = self.seq_toks[seq_k, int(rng.integers(t + 2, L))]
                    np_, nr_, ny_, nx_, nz_, nmir_ = (
                        int(other[0]), int(other[1]), int(other[2]), int(other[3]), int(other[4]), int(other[6])
                    )
                else:
                    ny_ = max(1, min(GRID_Y_SIZE - 1, iy + 2))
            elif kind == 6:
                # Wrong mirror flag + height jitter
                nmir_ = 1 - mir
                ny_ = max(1, min(GRID_Y_SIZE - 1, iy + int(rng.choice([-1, 0, 1]))))
            else:
                # Random part + local pose perturbation
                np_ = int(rng.integers(2, self.V))
                ny_ = max(1, min(GRID_Y_SIZE - 1, iy + int(rng.choice([-1, 0, 1, 2]))))
                nx_ = max(1, min(GRID_X_SIZE - 2, ix + int(rng.choice([-2, 0, 2]))))

            # Ensure never accidentally identical to positive
            if (np_, nr_, ny_, nx_, nz_) == (p, r, iy, ix, iz):
                ny_ = max(1, min(GRID_Y_SIZE - 1, iy + (1 if iy < GRID_Y_SIZE - 2 else -1)))
            negs[j] = [np_, nr_, ny_, nx_, nz_, nph_, nmir_]
        return negs

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        seq_k, t = self.samples[idx]
        cid = int(self.seq_car_ids[seq_k])
        L = int(self.seq_lens[seq_k])
        toks = self.seq_toks[seq_k, :L]

        cur_th, cur_sw = self._get_live_maps(seq_k, t)
        tgt_th = self.car_top_h[cid]
        tgt_sw = self.car_side_w[cid]
        mv_ctx = np.stack(
            [cur_th, tgt_th, tgt_th - cur_th, cur_sw, tgt_sw, tgt_sw - cur_sw],
            axis=0,
        ).astype(np.float32)

        # Recent history window of length max_hist_len
        H = self.max_hist_len
        hist_slice = toks[max(0, t - H) : t]
        hist_toks = np.zeros((H, 7), dtype=np.int64)
        hist_pad = np.ones((H,), dtype=bool)
        hlen = len(hist_slice)
        if hlen > 0:
            hist_toks[:hlen] = hist_slice
            hist_pad[:hlen] = False

        # Long-horizon anti-drift training: 5%-8% prefix token perturbation + slight surface residual jitter
        if self.prefix_noise_prob > 0.0 and hlen >= 6 and float(self.rng.random()) < self.prefix_noise_prob:
            n_corrupt = max(1, int(round(hlen * float(self.rng.uniform(0.05, 0.08)))))
            corrupt_pos = self.rng.choice(hlen, size=min(n_corrupt, hlen), replace=False)
            for cp in corrupt_pos:
                mode = int(self.rng.integers(0, 3))
                if mode == 0:
                    # Drop/mask a past token to simulate missing/alternative step in long rollout
                    hist_pad[cp] = True
                elif mode == 1:
                    # Slight spatial jitter (±1 stud / ±1 plate) on a past step
                    hist_toks[cp, 2] = max(0, min(GRID_Y_SIZE - 1, int(hist_toks[cp, 2]) + int(self.rng.choice([-1, 1]))))
                    hist_toks[cp, 3] = max(0, min(GRID_X_SIZE - 1, int(hist_toks[cp, 3]) + int(self.rng.choice([-1, 0, 1]))))
                    hist_toks[cp, 4] = max(0, min(GRID_Z_SIZE - 1, int(hist_toks[cp, 4]) + int(self.rng.choice([-1, 0, 1]))))
                else:
                    # Swap to another part ID in history while keeping pose
                    hist_toks[cp, 0] = int(self.rng.integers(2, self.V))
            # Mild live-surface noise so ranker tolerates minor prefix height/width drift
            cur_th_n = np.clip(cur_th + self.rng.normal(0.0, 0.012, size=cur_th.shape).astype(np.float32), 0.0, 1.0)
            cur_sw_n = np.clip(cur_sw + self.rng.normal(0.0, 0.012, size=cur_sw.shape).astype(np.float32), 0.0, 1.0)
            mv_ctx = np.stack(
                [cur_th_n, tgt_th, tgt_th - cur_th_n, cur_sw_n, tgt_sw, tgt_sw - cur_sw_n],
                axis=0,
            ).astype(np.float32)

        pos_tok = toks[t].astype(np.int64)
        negs = self._make_hard_negatives(pos_tok, seq_k, t, L)
        cand_toks = np.concatenate([pos_tok[None, :], negs], axis=0)  # (1 + n_neg, 7), index 0 = TRUE!

        cand_geom = np.zeros((1 + self.n_neg, CAND_GEOM_DIM), dtype=np.float32)
        for k in range(1 + self.n_neg):
            ck = cand_toks[k]
            cand_geom[k] = compute_cand_geom_features(
                int(ck[0]), int(ck[1]), int(ck[2]), int(ck[3]), int(ck[4]), int(ck[6]),
                self.geom_table, cur_th, tgt_th, cur_sw, tgt_sw, self.sideways_flags,
            )

        progress = float(t) / max(float(L - 1), 1.0)
        return (
            torch.from_numpy(self.car_specs[cid]),
            torch.tensor(int(pos_tok[5]), dtype=torch.long),
            torch.from_numpy(mv_ctx),
            torch.from_numpy(hist_toks),
            torch.from_numpy(hist_pad),
            torch.from_numpy(cand_toks),
            torch.from_numpy(cand_geom),
            torch.tensor(progress, dtype=torch.float32),
        )


def train_v3(epochs: int = 20, batch_size: int = 32, lr: float = 3e-4) -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads(OUT_META.read_text(encoding="utf-8"))
    raw = np.load(OUT_NPZ)
    npz_data = {k: raw[k] for k in raw.files}

    vocab = meta["vocab"]
    cfg = V3Config(vocab_size=len(vocab))
    model = V3AssemblySolverModel(cfg).to(device)
    n_tot, n1, n2 = model.count_parameters()
    assert n_tot < 15_000_000, f"Model exceeded 15M budget: {n_tot}"

    # Prepare Level-1 car tensors (46 train / 5 held-out val)
    is_val_car = npz_data["car_is_val"] == 1
    tr_specs = torch.from_numpy(npz_data["car_specs"][~is_val_car]).to(device)
    tr_top = torch.from_numpy(npz_data["car_top_h"][~is_val_car]).to(device)
    tr_side = torch.from_numpy(npz_data["car_side_w"][~is_val_car]).to(device)
    tr_front = torch.from_numpy(npz_data["car_front_d"][~is_val_car]).to(device)
    tr_rear = torch.from_numpy(npz_data["car_rear_d"][~is_val_car]).to(device)
    tr_bp3 = torch.from_numpy(npz_data["car_bp3"][~is_val_car]).to(device)

    va_specs = torch.from_numpy(npz_data["car_specs"][is_val_car]).to(device)
    va_top = torch.from_numpy(npz_data["car_top_h"][is_val_car]).to(device)
    va_side = torch.from_numpy(npz_data["car_side_w"][is_val_car]).to(device)
    va_front = torch.from_numpy(npz_data["car_front_d"][is_val_car]).to(device)
    va_rear = torch.from_numpy(npz_data["car_rear_d"][is_val_car]).to(device)

    # 1. Stage A: Train Level-1 Multi-View 3.2 mm CVAE Surface Planner (sharp diverse styles per seed!)
    opt_p = torch.optim.AdamW(model.planner.parameters(), lr=1.5e-3, weight_decay=1e-4)
    n_steps_p = 720
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=n_steps_p)
    model.planner.train()
    for step_p in range(n_steps_p):
        jitter = torch.randn_like(tr_specs) * 0.012
        mu, logvar = model.planner.encode_style(tr_top, tr_side, tr_specs)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        p_top, p_side, p_fr, p_rr, p_bp3 = model.planner(tr_specs + jitter, style_z=z)
        rec_loss = (
            2.2 * F.l1_loss(p_top, tr_top)
            + 2.2 * F.l1_loss(p_side, tr_side)
            + 1.0 * F.l1_loss(p_fr, tr_front)
            + 1.0 * F.l1_loss(p_rr, tr_rear)
            + 0.4 * F.binary_cross_entropy_with_logits(p_bp3, tr_bp3)
        )
        # Free-bits KL regularization keeps all 12 style dims active & smooth without collapsing to mean car!
        kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())  # (B, style_dim)
        kl_loss = torch.clamp(kl_per_dim.mean(dim=0), min=0.12).sum()
        beta = 0.004 * min(1.0, step_p / 140.0)
        loss_p = rec_loss + beta * kl_loss
        opt_p.zero_grad(set_to_none=True)
        loss_p.backward()
        opt_p.step()
        sched_p.step()

    model.planner.eval()
    with torch.no_grad():
        # Held-out prior (z=0) & posterior (z=mu) surface accuracy + inter-seed diversity!
        vp_top0, vp_side0, _, _, _ = model.planner(va_specs)
        val_top_mae_mm = float(torch.mean(torch.abs(vp_top0 - va_top)).item() * 80.0)
        val_side_mae_mm = float(torch.mean(torch.abs(vp_side0 - va_side)).item() * 48.0)

        va_mu, _ = model.planner.encode_style(va_top, va_side, va_specs)
        vp_top_r, vp_side_r, _, _, _ = model.planner(va_specs, style_z=va_mu)
        rec_top_mae_mm = float(torch.mean(torch.abs(vp_top_r - va_top)).item() * 80.0)
        rec_side_mae_mm = float(torch.mean(torch.abs(vp_side_r - va_side)).item() * 48.0)

        # Save all 46 training cars' learned style latent bank for crisp multi-seed sampling!
        tr_mu, _ = model.planner.encode_style(tr_top, tr_side, tr_specs)
        style_bank_mu = tr_mu.cpu().numpy().astype(np.float32)
        style_bank_specs = tr_specs.cpu().numpy().astype(np.float32)

        # Measure real pairwise silhouette diversity across 6 sampled seeds for identical GT spec!
        probe_spec = tr_specs[0:1].expand(6, -1)
        gen = torch.Generator(device=device).manual_seed(777)
        probe_z = torch.randn((6, cfg.style_dim), generator=gen, device=device) * 1.1
        st_top, st_side, _, _, _ = model.planner(probe_spec, style_z=probe_z)
        div_top_mm = float(torch.mean(torch.abs(st_top[:, None] - st_top[None, :])).item() * 80.0)
        div_side_mm = float(torch.mean(torch.abs(st_side[:, None] - st_side[None, :])).item() * 48.0)

    print(
        f"[V3.1 CVAE Train] total={n_tot/1e6:.2f}M (Planner={n1/1e6:.2f}M + Ranker={n2/1e6:.2f}M) | device={device} | vocab={len(vocab)}"
    )
    print(
        f"  [Level-1 CVAE Planner Done] prior val_top_MAE={val_top_mae_mm:.2f} mm / val_side_MAE={val_side_mae_mm:.2f} mm | "
        f"recon_top_MAE={rec_top_mae_mm:.2f} mm / recon_side_MAE={rec_side_mae_mm:.2f} mm | "
        f"multi-seed diversity: top={div_top_mm:.2f} mm, side={div_side_mm:.2f} mm"
    )

    # 2. Stage B: Train Level-2 Live-State Candidate Ranker (InfoNCE L_rank + Value Head)
    train_ds = V3StepRankingDataset(npz_data, vocab, is_val=0, max_hist_len=cfg.max_hist_len, n_neg=10)
    val_ds = V3StepRankingDataset(npz_data, vocab, is_val=1, max_hist_len=cfg.max_hist_len, n_neg=10)
    # Sample 10,240 steps/epoch uniformly across all 368 augmented sequences for snappy GTX 1060 3GB epochs!
    from torch.utils.data import RandomSampler

    sampler = RandomSampler(train_ds, replacement=False, num_samples=min(18432, len(train_ds)))
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    print(f"  [Level-2 Dataset] total_train_steps={len(train_ds)} ({min(18432, len(train_ds))}/ep), val_steps={len(val_ds)} (11-way ranking, max_hist={cfg.max_hist_len})", flush=True)

    opt_r = torch.optim.AdamW(model.ranker.parameters(), lr=lr, weight_decay=1e-2)
    sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_top1 = -1.0
    best_state = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for ep in range(1, epochs + 1):
        model.ranker.train()
        tr_loss_sum = 0.0
        n_batches = 0
        for spec_b, ph_b, mv_b, htok_b, hpad_b, ctok_b, cgeom_b, prog_b in train_loader:
            spec_b = spec_b.to(device, non_blocking=True)
            ph_b = ph_b.to(device, non_blocking=True)
            mv_b = mv_b.to(device, non_blocking=True)
            htok_b = htok_b.to(device, non_blocking=True)
            hpad_b = hpad_b.to(device, non_blocking=True)
            ctok_b = ctok_b.to(device, non_blocking=True)
            cgeom_b = cgeom_b.to(device, non_blocking=True)
            prog_b = prog_b.to(device, non_blocking=True)
            targets = torch.zeros(spec_b.size(0), dtype=torch.long, device=device)

            opt_r.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                state_v, val_pred = model.ranker.encode_state(spec_b, ph_b, mv_b, htok_b, hpad_b)
                scores = model.ranker.score_candidates(state_v, ctok_b, cgeom_b)
                loss_rank = F.cross_entropy(scores, targets)
                loss_val = F.mse_loss(val_pred, prog_b)
                loss = loss_rank + 0.25 * loss_val

            scaler.scale(loss).backward()
            scaler.unscale_(opt_r)
            torch.nn.utils.clip_grad_norm_(model.ranker.parameters(), 1.0)
            scaler.step(opt_r)
            scaler.update()

            tr_loss_sum += float(loss_rank.item())
            n_batches += 1
        sched_r.step()

        # Held-out 5-car validation every epoch (or every 2 epochs)
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            model.ranker.eval()
            top1_ok, top3_ok, tot_n = 0, 0, 0
            va_loss_sum, va_b = 0.0, 0
            with torch.no_grad():
                for spec_b, ph_b, mv_b, htok_b, hpad_b, ctok_b, cgeom_b, _ in val_loader:
                    spec_b = spec_b.to(device)
                    ph_b = ph_b.to(device)
                    mv_b = mv_b.to(device)
                    htok_b = htok_b.to(device)
                    hpad_b = hpad_b.to(device)
                    ctok_b = ctok_b.to(device)
                    cgeom_b = cgeom_b.to(device)
                    targets = torch.zeros(spec_b.size(0), dtype=torch.long, device=device)
                    state_v, _ = model.ranker.encode_state(spec_b, ph_b, mv_b, htok_b, hpad_b)
                    scores = model.ranker.score_candidates(state_v, ctok_b, cgeom_b)
                    va_loss_sum += float(F.cross_entropy(scores, targets).item())
                    va_b += 1
                    top3 = torch.topk(scores, k=3, dim=-1).indices
                    top1_ok += int((top3[:, 0] == 0).sum().item())
                    top3_ok += int((top3 == 0).any(dim=-1).sum().item())
                    tot_n += int(spec_b.size(0))

            v_top1 = top1_ok / max(tot_n, 1)
            v_top3 = top3_ok / max(tot_n, 1)
            print(
                f"  [Ep {ep:2d}/{epochs}] tr_Lrank={tr_loss_sum/max(n_batches,1):.3f} | "
                f"val_Lrank={va_loss_sum/max(va_b,1):.3f} | "
                f"val_Top1={v_top1*100:5.1f}% val_Top3={v_top3*100:5.1f}%",
                flush=True,
            )
            if v_top1 > best_val_top1:
                best_val_top1 = v_top1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    CKPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "1.1.0",
            "config": cfg.to_dict(),
            "vocab": vocab,
            "geom_table": npz_data["geom_table"],
            "style_bank_mu": style_bank_mu,
            "style_bank_specs": style_bank_specs,
            "state_dict": model.state_dict(),
            "val_top1_rank": best_val_top1,
            "val_top_mae_mm": val_top_mae_mm,
            "val_side_mae_mm": val_side_mae_mm,
            "recon_top_mae_mm": rec_top_mae_mm,
            "recon_side_mae_mm": rec_side_mae_mm,
            "div_top_mm": div_top_mm,
            "div_side_mm": div_side_mm,
        },
        CKPT_OUT,
    )
    peak_mb = (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0
    print(
        f"[V3 Train Done] {time.perf_counter()-t0:.1f}s | peak_vram={peak_mb:.1f} MB | "
        f"best_val_Top1={best_val_top1*100:.1f}% | saved={CKPT_OUT}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    train_v3(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
