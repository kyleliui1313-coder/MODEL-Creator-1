"""Train V2 Structural-Blueprint Hierarchical Assembly Model (MacroPlanner+Blueprint3D + 3-Ch MicroBuilder).

Key V2 upgrades:
  1. NO flip_y180! Uses exact bilateral Z-mirror augmentation (preserving Front=+X, Rear=-X!).
  2. Supervises MacroPlanner's 24x12x12 Blueprint3DHead on [solid, surface_shell, hollow_cavity]
     (1-stud = 8 mm horizontal resolution!) so Level-1 genuinely learns hollow cockpits & wheel arches!
  3. Conditions MicroBuilder on 3-channel 24x12x12 [current_built_occ, target_shell, target_cavity]
     so Level-2 explicitly sees thin 1-stud door walls, empty cavities, and uncovered surface shell!
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from brickgpt.grid_dataset import (
    CENTER_IX,
    CENTER_IZ,
    CUBE_ROTS,
    GRID_X_SIZE,
    GRID_Y_SIZE,
    GRID_Z_SIZE,
    STEP_X_MM,
    STEP_Y_MM,
    STEP_Z_MM,
    build_part_rot_geom_table,
    nearest_cube_rot_idx,
)
from env.catalog import PartCatalog
from env.ldraw_bounds import load_or_build_ldraw_multiboxes

from .macro_discovery import BP_MIN, BP_NX, BP_NY, BP_NZ, BP_RES
from .model import (
    MACRO_COUNT_BUCKETS,
    HierarchicalAssemblyModel,
    HierarchicalConfig,
)

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]

# Exact bilateral Z-mirror permutation over SO(3)_cube (M_z @ R @ M_z preserves det=+1 AND Front=+X!)
_MZ = np.diag([1.0, 1.0, -1.0])
ROT_ZMIRROR_MAP: List[int] = [nearest_cube_rot_idx(_MZ @ R @ _MZ)[0] for R in CUBE_ROTS]


@dataclass
class MacroPlanSample:
    spec_vec: np.ndarray
    mtypes: np.ndarray        # (M,)
    los: np.ndarray           # (M, 3)
    his: np.ndarray           # (M, 3)
    cnts: np.ndarray          # (M,)
    target_bp: np.ndarray     # (3, 24, 12, 12) float32 [solid, shell, cavity]


@dataclass
class MicroSeqSample:
    spec_vec: np.ndarray
    macro_type: int
    macro_box_feat: np.ndarray  # (8,)
    ctx_voxel: np.ndarray       # (3, 24, 12, 12) [current_occ, target_shell, target_cavity]
    bricks: np.ndarray          # (N, 5) [part_idx, rot_idx, iy, ix, iz]
    rel_coords: np.ndarray      # (N, 3)


def _rasterize_bricks_24x12x12(
    bricks_list: Sequence[Sequence[int]],
    geom_table: np.ndarray,
) -> np.ndarray:
    """Fast 1-stud (24x12x12) 3D occupancy of currently built bricks."""
    vox = np.zeros((BP_NX, BP_NY, BP_NZ), dtype=np.float32)
    for b in bricks_list:
        p_idx, r_idx, iy, ix, iz = b[0], b[1], b[2], b[3], b[4]
        px = (ix - CENTER_IX) * STEP_X_MM
        py = iy * STEP_Y_MM
        pz = (iz - CENTER_IZ) * STEP_Z_MM
        g = geom_table[p_idx, r_idx] * 20.0
        he = np.maximum(g[0:3] - 0.5, 0.5)
        ctr = np.array([px, py, pz]) + g[3:6]
        lo, hi = ctr - he, ctr + he
        x0 = max(0, min(BP_NX - 1, int(np.floor((lo[0] - BP_MIN[0]) / BP_RES[0]))))
        x1 = max(0, min(BP_NX, int(np.ceil((hi[0] - BP_MIN[0]) / BP_RES[0]))))
        y0 = max(0, min(BP_NY - 1, int(np.floor((lo[1] - BP_MIN[1]) / BP_RES[1]))))
        y1 = max(0, min(BP_NY, int(np.ceil((hi[1] - BP_MIN[1]) / BP_RES[1]))))
        z0 = max(0, min(BP_NZ - 1, int(np.floor((lo[2] - BP_MIN[2]) / BP_RES[2]))))
        z1 = max(0, min(BP_NZ, int(np.ceil((hi[2] - BP_MIN[2]) / BP_RES[2]))))
        if x1 > x0 and y1 > y0 and z1 > z0:
            vox[x0:x1, y0:y1, z0:z1] = 1.0
    return vox


def _shift_bp_voxel(bp: np.ndarray, dx_bp: int, dz_bp: int) -> np.ndarray:
    """Zero-padded integer shift of (3, 24, 12, 12) blueprint along X and Z."""
    if dx_bp == 0 and dz_bp == 0:
        return bp
    out = np.zeros_like(bp)
    sx0, sx1 = max(0, -dx_bp), min(BP_NX, BP_NX - dx_bp)
    dx0, dx1 = max(0, dx_bp), min(BP_NX, BP_NX + dx_bp)
    sz0, sz1 = max(0, -dz_bp), min(BP_NZ, BP_NZ - dz_bp)
    dz0, dz1 = max(0, dz_bp), min(BP_NZ, BP_NZ + dz_bp)
    if sx1 > sx0 and sz1 > sz0:
        out[:, dx0:dx1, :, dz0:dz1] = bp[:, sx0:sx1, :, sz0:sz1]
    return out


def _build_samples_from_assembly(
    asm: Dict[str, object],
    target_bp_raw: np.ndarray,  # (3, 24, 12, 12) float32
    geom_table: np.ndarray,
    mirror_z: bool = False,
    dx_studs: int = 0,          # shift in full 8mm studs (= 2 grid cells = 1 bp cell!)
    dz_studs: int = 0,
) -> Tuple[MacroPlanSample | None, List[MicroSeqSample]]:
    spec = np.array(asm["spec_vec"], dtype=np.float32)
    macros = asm["macros"]

    bp = target_bp_raw[:, :, :, ::-1].copy() if mirror_z else target_bp_raw.copy()
    bp = _shift_bp_voxel(bp, dx_studs, dz_studs)
    dx_cells = dx_studs * 2
    dz_cells = dz_studs * 2

    mtypes: List[int] = []
    los: List[List[int]] = []
    his: List[List[int]] = []
    cnts: List[int] = []
    micro_samples: List[MicroSeqSample] = []
    built_bricks_so_far: List[List[int]] = []

    for m in macros:
        mt = int(m["macro_type"])
        transformed: List[List[int]] = []
        for b in m["bricks"]:
            p_idx, r_idx, iy, ix, iz = int(b[0]), int(b[1]), int(b[2]), int(b[3]), int(b[4])
            if mirror_z:
                iz = (2 * CENTER_IZ) - iz
                r_idx = ROT_ZMIRROR_MAP[r_idx]
            ix += dx_cells
            iz += dz_cells
            if not (0 <= ix < GRID_X_SIZE and 0 <= iy < GRID_Y_SIZE and 0 <= iz < GRID_Z_SIZE):
                return None, []
            transformed.append([p_idx, r_idx, iy, ix, iz])
        if not transformed:
            continue

        transformed.sort(key=lambda b: (b[2], b[3], b[4], b[0]))
        x0 = min(b[3] for b in transformed)
        y0 = min(b[2] for b in transformed)
        z0 = min(b[4] for b in transformed)
        x1 = max(b[3] for b in transformed)
        y1 = max(b[2] for b in transformed)
        z1 = max(b[4] for b in transformed)
        n_b = len(transformed)

        mtypes.append(mt)
        los.append([x0, y0, z0])
        his.append([x1, y1, z1])
        cnts.append(min(n_b, MACRO_COUNT_BUCKETS - 1))

        mbox_feat = np.array(
            [
                x0 / GRID_X_SIZE,
                y0 / GRID_Y_SIZE,
                z0 / GRID_Z_SIZE,
                x1 / GRID_X_SIZE,
                y1 / GRID_Y_SIZE,
                z1 / GRID_Z_SIZE,
                min(n_b, 35) / 35.0,
                float(m["parent_local_id"] + 1) / 7.0,
            ],
            dtype=np.float32,
        )
        span_x = max(1, x1 - x0)
        span_y = max(1, y1 - y0)
        span_z = max(1, z1 - z0)
        rel = np.array(
            [[(b[3] - x0) / span_x, (b[2] - y0) / span_y, (b[4] - z0) / span_z] for b in transformed],
            dtype=np.float32,
        )
        cur_occ = _rasterize_bricks_24x12x12(built_bricks_so_far, geom_table)
        # 3-channel 24x12x12 context: [current_built_occ, target_surface_shell, target_hollow_cavity]!
        ctx_3ch = np.stack([cur_occ, bp[1], bp[2]], axis=0).astype(np.float32)

        micro_samples.append(
            MicroSeqSample(
                spec_vec=spec,
                macro_type=mt,
                macro_box_feat=mbox_feat,
                ctx_voxel=ctx_3ch,
                bricks=np.array(transformed[:42], dtype=np.int64),
                rel_coords=rel[:42],
            )
        )
        built_bricks_so_far.extend(transformed)

    if not mtypes:
        return None, []
    plan = MacroPlanSample(
        spec_vec=spec,
        mtypes=np.array(mtypes, dtype=np.int64),
        los=np.array(los, dtype=np.int64),
        his=np.array(his, dtype=np.int64),
        cnts=np.array(cnts, dtype=np.int64),
        target_bp=bp.astype(np.float32),
    )
    return plan, micro_samples


def _collate_macro(samples: Sequence[MacroPlanSample], bos_type: int, eos_type: int, device: torch.device) -> Dict[str, torch.Tensor]:
    B = len(samples)
    M = max(len(s.mtypes) + 1 for s in samples)
    spec = np.stack([s.spec_vec for s in samples])
    bp = np.stack([s.target_bp for s in samples])
    mt_in = np.full((B, M), bos_type, dtype=np.int64)
    lo_in = np.zeros((B, M, 3), dtype=np.int64)
    hi_in = np.zeros((B, M, 3), dtype=np.int64)
    cnt_in = np.zeros((B, M), dtype=np.int64)

    mt_tgt = np.full((B, M), -100, dtype=np.int64)
    lo_tgt = np.full((B, M, 3), -100, dtype=np.int64)
    hi_tgt = np.full((B, M, 3), -100, dtype=np.int64)
    cnt_tgt = np.full((B, M), -100, dtype=np.int64)

    for b, s in enumerate(samples):
        n = len(s.mtypes)
        mt_in[b, 1 : 1 + n] = s.mtypes
        lo_in[b, 1 : 1 + n] = s.los
        hi_in[b, 1 : 1 + n] = s.his
        cnt_in[b, 1 : 1 + n] = s.cnts

        mt_tgt[b, 0:n] = s.mtypes
        mt_tgt[b, n] = eos_type
        lo_tgt[b, 0:n] = s.los
        hi_tgt[b, 0:n] = s.his
        cnt_tgt[b, 0:n] = s.cnts

    return {
        "spec_vec": torch.from_numpy(spec).to(device),
        "target_bp": torch.from_numpy(bp).to(device),
        "mtype_in": torch.from_numpy(mt_in).to(device),
        "lo_in": torch.from_numpy(lo_in).to(device),
        "hi_in": torch.from_numpy(hi_in).to(device),
        "cnt_in": torch.from_numpy(cnt_in).to(device),
        "mtype_tgt": torch.from_numpy(mt_tgt).to(device),
        "lo_tgt": torch.from_numpy(lo_tgt).to(device),
        "hi_tgt": torch.from_numpy(hi_tgt).to(device),
        "cnt_tgt": torch.from_numpy(cnt_tgt).to(device),
    }


def _collate_micro(samples: Sequence[MicroSeqSample], device: torch.device) -> Dict[str, torch.Tensor]:
    B = len(samples)
    L = max(len(s.bricks) + 1 for s in samples)
    spec = np.stack([s.spec_vec for s in samples])
    mt = np.array([s.macro_type for s in samples], dtype=np.int64)
    mbox = np.stack([s.macro_box_feat for s in samples])
    ctx = np.stack([s.ctx_voxel for s in samples])

    p_in = np.zeros((B, L), dtype=np.int64)
    r_in = np.zeros((B, L), dtype=np.int64)
    y_in = np.zeros((B, L), dtype=np.int64)
    x_in = np.full((B, L), CENTER_IX, dtype=np.int64)
    z_in = np.full((B, L), CENTER_IZ, dtype=np.int64)
    rel_in = np.zeros((B, L, 3), dtype=np.float32)

    p_tgt = np.full((B, L), -100, dtype=np.int64)
    r_tgt = np.full((B, L), -100, dtype=np.int64)
    y_tgt = np.full((B, L), -100, dtype=np.int64)
    x_tgt = np.full((B, L), -100, dtype=np.int64)
    z_tgt = np.full((B, L), -100, dtype=np.int64)

    for b, s in enumerate(samples):
        n = len(s.bricks)
        p_in[b, 1 : 1 + n] = s.bricks[:, 0]
        r_in[b, 1 : 1 + n] = s.bricks[:, 1]
        y_in[b, 1 : 1 + n] = s.bricks[:, 2]
        x_in[b, 1 : 1 + n] = s.bricks[:, 3]
        z_in[b, 1 : 1 + n] = s.bricks[:, 4]
        rel_in[b, 1 : 1 + n] = s.rel_coords

        p_tgt[b, 0:n] = s.bricks[:, 0]
        p_tgt[b, n] = 1  # <EOS>
        r_tgt[b, 0:n] = s.bricks[:, 1]
        y_tgt[b, 0:n] = s.bricks[:, 2]
        x_tgt[b, 0:n] = s.bricks[:, 3]
        z_tgt[b, 0:n] = s.bricks[:, 4]

    return {
        "spec_vec": torch.from_numpy(spec).to(device),
        "macro_type": torch.from_numpy(mt).to(device),
        "macro_box_feat": torch.from_numpy(mbox).to(device),
        "ctx_voxel": torch.from_numpy(ctx).to(device),
        "part_in": torch.from_numpy(p_in).to(device),
        "rot_in": torch.from_numpy(r_in).to(device),
        "iy_in": torch.from_numpy(y_in).to(device),
        "ix_in": torch.from_numpy(x_in).to(device),
        "iz_in": torch.from_numpy(z_in).to(device),
        "rel_in": torch.from_numpy(rel_in).to(device),
        "part_tgt": torch.from_numpy(p_tgt).to(device),
        "rot_tgt": torch.from_numpy(r_tgt).to(device),
        "iy_tgt": torch.from_numpy(y_tgt).to(device),
        "ix_tgt": torch.from_numpy(x_tgt).to(device),
        "iz_tgt": torch.from_numpy(z_tgt).to(device),
    }


def train_hierarchical(epochs: int = 24, batch_size: int = 32, lr: float = 4e-4) -> Path:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    data_path = MODEL_CREATOR_ROOT / "data" / "preprocessed" / "hierarchical_ldraw_v1.json"
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    vocab = raw["vocab"]
    prob_p_given_c = np.array(raw["prob_p_given_c"], dtype=np.float32)
    bp_all = np.load(MODEL_CREATOR_ROOT / "data" / "preprocessed" / raw["blueprint_npz"])["blueprints"].astype(np.float32)

    cat = PartCatalog(include_ldraw=True)
    outer_boxes, _ = load_or_build_ldraw_multiboxes(cat)
    geom_table = build_part_rot_geom_table(vocab, outer_boxes)

    train_plans: List[MacroPlanSample] = []
    train_micros: List[MicroSeqSample] = []
    val_plans: List[MacroPlanSample] = []
    val_micros: List[MicroSeqSample] = []

    for asm in raw["assemblies"]:
        bp_raw = bp_all[int(asm["bp_index"])]
        if asm["is_val"]:
            p, ms = _build_samples_from_assembly(asm, bp_raw, geom_table, mirror_z=False, dx_studs=0, dz_studs=0)
            if p is not None:
                val_plans.append(p)
                val_micros.extend(ms)
        else:
            # Pure Z-mirror + 1-stud horizontal shifts (ZERO front-rear flip_y180! Preserves Front=+X!)
            for mir in (False, True):
                for dx_s in (-1, 0, 1):
                    for dz_s in (-1, 0, 1):
                        p, ms = _build_samples_from_assembly(asm, bp_raw, geom_table, mirror_z=mir, dx_studs=dx_s, dz_studs=dz_s)
                        if p is not None:
                            train_plans.append(p)
                            train_micros.extend(ms)

    cfg = HierarchicalConfig(
        vocab_size=len(vocab),
        n_macro_types=int(raw["n_macro_prototypes"]),
    )
    model = HierarchicalAssemblyModel(cfg, geom_table, prob_p_given_c).to(device)
    n_tot, n1, n2 = model.count_parameters()
    print(
        f"[Hierarchical V2 Structural Train] total={n_tot/1e6:.2f}M (Macro+BP3D={n1/1e6:.2f}M + Micro3D={n2/1e6:.2f}M) | "
        f"device={device} | vocab={len(vocab)} | train_plans={len(train_plans)}, train_macros={len(train_micros)} | "
        f"val_plans={len(val_plans)}, val_macros={len(val_micros)}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    ckpt_path = MODEL_CREATOR_ROOT / "data" / "checkpoints" / "hierarchical_ldraw_13m.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_score = -1.0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        # 1) Level-1 MacroPlanner + 24x12x12 Blueprint3DHead epoch
        p_order = rng.permutation(len(train_plans))
        l1_losses: List[float] = []
        bp_losses: List[float] = []
        for s in range(0, len(p_order), batch_size):
            batch = [train_plans[i] for i in p_order[s : s + batch_size]]
            mb = _collate_macro(batch, model.macro_planner.bos_type, model.macro_planner.eos_type, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss1, m1 = model.macro_planner.forward_loss(**mb)
            scaler.scale(loss1).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.macro_planner.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            l1_losses.append(float(m1["macro_loss"]))
            bp_losses.append(float(m1.get("bp_loss", 0.0)))

        # 2) Level-2 3-Channel 24x12x12 MicroBuilder epoch
        m_order = rng.permutation(len(train_micros))
        l2_losses: List[float] = []
        for s in range(0, len(m_order), batch_size):
            batch = [train_micros[i] for i in m_order[s : s + batch_size]]
            ub = _collate_micro(batch, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss2, _ = model.micro_builder.forward_loss(**ub)
            scaler.scale(loss2).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.micro_builder.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            l2_losses.append(float(loss2.item()))
        sched.step()

        # Validation
        model.eval()
        with torch.no_grad():
            if val_plans:
                vmb = _collate_macro(val_plans, model.macro_planner.bos_type, model.macro_planner.eos_type, device)
                _, vm1 = model.macro_planner.forward_loss(**vmb)
            else:
                vm1 = {"macro_type_acc": 0.0, "shell_iou": 0.0, "cavity_iou": 0.0}
            if val_micros:
                vub = _collate_micro(val_micros, device)
                _, vm2 = model.micro_builder.forward_loss(**vub)
            else:
                vm2 = {"part_acc": 0.0, "rot_acc": 0.0, "iy_acc": 0.0, "ix_acc": 0.0, "iz_acc": 0.0}

        val_score = 0.25 * vm2["part_acc"] + 0.20 * vm2["rot_acc"] + 0.20 * vm2["iy_acc"] + 0.175 * vm2["ix_acc"] + 0.175 * vm2["iz_acc"]
        if val_score > best_val_score:
            best_val_score = val_score
            torch.save(
                {
                    "version": "v2_structural_blueprint_24x12x12",
                    "config": cfg.__dict__,
                    "vocab": vocab,
                    "slot_names": raw.get("slot_names", []),
                    "geom_table": geom_table,
                    "prob_p_given_c": prob_p_given_c,
                    "state_dict": model.state_dict(),
                    "best_val_score": best_val_score,
                    "epoch": ep,
                },
                ckpt_path,
            )

        if ep in (1, 2) or ep % 2 == 0 or ep == epochs:
            print(
                f"  [Ep {ep:2d}/{epochs}] L1={np.mean(l1_losses):.2f} BP={np.mean(bp_losses):.2f} "
                f"(val_slot={vm1['macro_type_acc']*100:.1f}% shellIoU={vm1.get('shell_iou',0)*100:.1f}% cavIoU={vm1.get('cavity_iou',0)*100:.1f}%) | "
                f"L2={np.mean(l2_losses):.2f} | val={val_score*100:.1f}% "
                f"[p={vm2['part_acc']*100:.1f}% r={vm2['rot_acc']*100:.1f}% y={vm2['iy_acc']*100:.1f}% x={vm2['ix_acc']*100:.1f}% z={vm2['iz_acc']*100:.1f}%]",
                flush=True,
            )

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if use_amp else 0.0
    print(f"[Hierarchical V2 Train Done] {time.perf_counter()-t0:.1f}s | peak_vram={peak_mb:.1f} MB | best_val={best_val_score*100:.1f}% | saved={ckpt_path}")
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=4e-4)
    args = parser.parse_args()
    train_hierarchical(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
