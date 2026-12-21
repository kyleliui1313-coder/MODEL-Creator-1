"""Train the 14.5M BrickGPT-Style Factored Autoregressive Assembly Transformer on Pure-LDraw System Cars.

Uses FP16 AMP on GTX 1060 3GB with:
  - Strict bottom-to-top raster sequence order
  - Exact 180-deg yaw flip + synchronized 12mm (3-half-stud / 1-voxel) shift augmentation
  - 25% Classifier-Free 3D-Voxel Dropout (enables BOTH 3D-voxel-conditioned & unconditional generation!)
  - Held-out evaluation on 3 unseen real LEGO System cars (8301, 8148, 8195).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from env.catalog import PartCatalog

from .grid_dataset import (
    CENTER_IX,
    CENTER_IZ,
    GridCarExample,
    augment_grid_example,
    build_system_car_dataset,
)
from .model import BrickGPTConfig, BrickGPTModel

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]


def _collate_batch(
    examples: Sequence[GridCarExample],
    device: torch.device,
    voxel_drop_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> Dict[str, torch.Tensor]:
    B = len(examples)
    max_len = max(len(e.part_ids) + 1 for e in examples)  # +1 for <BOS> / <EOS>

    spec = np.zeros((B, 8), dtype=np.float32)
    vox = np.zeros((B, 12, 6, 8), dtype=np.float32)
    part_in = np.zeros((B, max_len), dtype=np.int64)
    rot_in = np.zeros((B, max_len), dtype=np.int64)
    iy_in = np.zeros((B, max_len), dtype=np.int64)
    ix_in = np.full((B, max_len), CENTER_IX, dtype=np.int64)
    iz_in = np.full((B, max_len), CENTER_IZ, dtype=np.int64)
    col_in = np.zeros((B, max_len), dtype=np.int64)

    part_tgt = np.full((B, max_len), -100, dtype=np.int64)
    rot_tgt = np.full((B, max_len), -100, dtype=np.int64)
    iy_tgt = np.full((B, max_len), -100, dtype=np.int64)
    ix_tgt = np.full((B, max_len), -100, dtype=np.int64)
    iz_tgt = np.full((B, max_len), -100, dtype=np.int64)
    col_tgt = np.full((B, max_len), -100, dtype=np.int64)

    for b, ex in enumerate(examples):
        n = len(ex.part_ids)
        spec[b] = ex.spec_vec
        if voxel_drop_prob > 0.0 and rng is not None and rng.random() < voxel_drop_prob:
            spec[b, 7] = 0.0  # Classifier-free unconditional mode!
        else:
            vox[b] = ex.voxel_grid

        # Input: [<BOS>, brick_0, brick_1, ..., brick_{n-1}]
        part_in[b, 0] = 0
        part_in[b, 1 : 1 + n] = ex.part_ids
        rot_in[b, 1 : 1 + n] = ex.rot_ids
        iy_in[b, 1 : 1 + n] = ex.iy
        ix_in[b, 1 : 1 + n] = ex.ix
        iz_in[b, 1 : 1 + n] = ex.iz
        col_in[b, 1 : 1 + n] = ex.color_ids

        # Target: [brick_0, brick_1, ..., brick_{n-1}, <EOS>]
        part_tgt[b, 0:n] = ex.part_ids
        part_tgt[b, n] = 1  # <EOS>
        rot_tgt[b, 0:n] = ex.rot_ids
        iy_tgt[b, 0:n] = ex.iy
        ix_tgt[b, 0:n] = ex.ix
        iz_tgt[b, 0:n] = ex.iz
        col_tgt[b, 0:n] = ex.color_ids

    return {
        "spec_vec": torch.from_numpy(spec).to(device),
        "voxel_grid": torch.from_numpy(vox).to(device),
        "part_in": torch.from_numpy(part_in).to(device),
        "rot_in": torch.from_numpy(rot_in).to(device),
        "iy_in": torch.from_numpy(iy_in).to(device),
        "ix_in": torch.from_numpy(ix_in).to(device),
        "iz_in": torch.from_numpy(iz_in).to(device),
        "color_in": torch.from_numpy(col_in).to(device),
        "part_tgt": torch.from_numpy(part_tgt).to(device),
        "rot_tgt": torch.from_numpy(rot_tgt).to(device),
        "iy_tgt": torch.from_numpy(iy_tgt).to(device),
        "ix_tgt": torch.from_numpy(ix_tgt).to(device),
        "iz_tgt": torch.from_numpy(iz_tgt).to(device),
        "color_tgt": torch.from_numpy(col_tgt).to(device),
    }


@torch.no_grad()
def evaluate(
    model: BrickGPTModel,
    val_exs: Sequence[GridCarExample],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    batch = _collate_batch(val_exs, device, voxel_drop_prob=0.0)
    _, metrics = model.forward_loss(**batch)
    return metrics


def train_brickgpt(
    epochs: int = 18,
    batch_size: int = 12,
    lr: float = 3.5e-4,
    d_model: int = 384,
    n_layers: int = 7,
    n_heads: int = 8,
    d_ff: int = 1344,
) -> Path:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    cat = PartCatalog(include_ldraw=True)
    train_raw, val_exs, vocab, geom_table = build_system_car_dataset(cat)

    # Build lossless synchronized augmented training set (180-deg flip + exact +/-16mm = +/-4 half-stud = +/-1 voxel shifts!)
    train_aug: List[GridCarExample] = []
    for ex in train_raw:
        # Upweight wide/large 6-8 stud cars (n >= 70) so the model excels at Speed Champions / Creator scale!
        is_wide = bool(ex.spec_vec[6] > 0.5 or len(ex.part_ids) >= 70)
        dx_vals = (-4, 0, 4) if is_wide else (0, 4)
        dz_vals = (-4, 0, 4) if is_wide else (-4, 0)
        for flip in (False, True):
            for dx in dx_vals:
                for dz in dz_vals:
                    ae = augment_grid_example(ex, flip_y180=flip, dx_cells=dx, dz_cells=dz)
                    if ae is not None:
                        train_aug.append(ae)

    cfg = BrickGPTConfig(
        vocab_size=len(vocab),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        dropout=0.16,
        max_seq_len=max(260, max(len(e.part_ids) for e in train_raw) + 8),
    )
    model = BrickGPTModel(cfg, geom_table).to(device)
    n_params = model.count_parameters()
    print(
        f"[BrickGPT] params={n_params:,} ({n_params/1e6:.2f}M) | device={device} | "
        f"train_cars={len(train_raw)} -> aug_seqs={len(train_aug)} ({sum(len(e.part_ids) for e in train_aug):,} brick tokens) | "
        f"val_cars={len(val_exs)} ({[e.model_id for e in val_exs]}) | vocab={len(vocab)}"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = MODEL_CREATOR_ROOT / "data" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "brickgpt_ldraw_v2_15m.pt"

    best_val_score = -1.0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(train_aug))
        ep_loss = 0.0
        n_steps = 0
        for start in range(0, len(train_aug), batch_size):
            idxs = perm[start : start + batch_size]
            batch = _collate_batch(
                [train_aug[int(i)] for i in idxs],
                device=device,
                voxel_drop_prob=0.25,
                rng=rng,
            )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss, _ = model.forward_loss(**batch)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.item())
            n_steps += 1
        sched.step()

        vm = evaluate(model, val_exs, device)
        val_score = 0.30 * vm["part_acc"] + 0.25 * vm["rot_acc"] + 0.15 * vm["iy_acc"] + 0.15 * vm["ix_acc"] + 0.15 * vm["iz_acc"]
        if val_score > best_val_score:
            best_val_score = val_score
            torch.save(
                {
                    "config": cfg.__dict__,
                    "vocab": vocab,
                    "geom_table": geom_table,
                    "state_dict": model.state_dict(),
                    "val_metrics": vm,
                },
                ckpt_path,
            )
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            print(
                f"  [Ep {ep:2d}/{epochs}] train_loss={ep_loss/max(n_steps,1):.3f} | "
                f"val_loss={vm['loss']:.3f} score={val_score*100:.1f}% | part={vm['part_acc']*100:.1f}% rot={vm['rot_acc']*100:.1f}% "
                f"iy={vm['iy_acc']*100:.1f}% ix={vm['ix_acc']*100:.1f}% iz={vm['iz_acc']*100:.1f}%",
                flush=True,
            )

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    print(f"[BrickGPT Done] {time.perf_counter()-t0:.1f}s | peak_vram={peak_mb:.1f} MB | best_val_score={best_val_score*100:.1f}% | saved={ckpt_path}")
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    args = parser.parse_args()
    train_brickgpt(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
