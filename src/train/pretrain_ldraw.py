"""Pretrain the <10M AssemblyTransformer on reconstructed LDraw OMR + TCS community graphs,
then evaluate Cross-Catalog Transfer onto tcx-std (Zero-Shot / Fast GRPO Fine-Tuning).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from data_pipeline.hard_negatives import PretrainSample, extract_samples_from_graph_file
from env.catalog import PartCatalog
from model.assembly_transformer import AssemblyTransformer, build_model

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]


def _forward_sample(
    model: AssemblyTransformer,
    sample: PretrainSample,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tok = sample.tok
    out = model.forward(
        goal_feat=torch.from_numpy(tok.goal_feat).unsqueeze(0).to(device),
        part_feats=torch.from_numpy(tok.part_feats).unsqueeze(0).to(device),
        port_feats=torch.from_numpy(tok.port_feats).unsqueeze(0).to(device),
        token_coords=torch.from_numpy(tok.token_coords).unsqueeze(0).to(device),
        token_types=torch.from_numpy(tok.token_types).unsqueeze(0).to(device),
        mate_adj=torch.from_numpy(tok.mate_adj).unsqueeze(0).to(device),
        action_feats=torch.from_numpy(tok.action_feats).unsqueeze(0).to(device),
    )
    return (
        out["action_logits"].squeeze(0),
        out["port_logits"].squeeze(0),
        out["value"].squeeze(0),
    )


@torch.no_grad()
def evaluate_pretrain_split(
    model: AssemblyTransformer,
    samples: List[PretrainSample],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    top1 = 0
    top3 = 0
    port_top5 = 0
    port_valid = 0
    losses = []
    for s in samples:
        a_logits, p_logits, val = _forward_sample(model, s, device)
        loss = F.cross_entropy(a_logits.unsqueeze(0), torch.tensor([s.pos_action_idx], device=device))
        losses.append(float(loss.item()))
        ranked = torch.argsort(a_logits, descending=True)
        if int(ranked[0].item()) == s.pos_action_idx:
            top1 += 1
        if s.pos_action_idx in ranked[:3].tolist():
            top3 += 1
        if s.target_port_idx >= 0 and p_logits.numel() > s.target_port_idx:
            port_valid += 1
            p_ranked = torch.argsort(p_logits, descending=True)[:5].tolist()
            if s.target_port_idx in p_ranked:
                port_top5 += 1
    n = max(len(samples), 1)
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "action_top1": top1 / n,
        "action_top3": top3 / n,
        "port_top5": port_top5 / max(port_valid, 1),
    }


def pretrain_on_ldraw(
    preset: str = "base",
    epochs: int = 8,
    lr: float = 3e-4,
    max_samples_per_model: int = 16,
    include_tier2: bool = False,
) -> Path:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    catalog = PartCatalog(include_ldraw=True)

    graphs_root = MODEL_CREATOR_ROOT / "data" / "ldraw_graphs"
    tier1_files = sorted((graphs_root / "tier1").glob("*.json"))
    all_files = list(tier1_files)
    if include_tier2:
        all_files.extend(sorted((graphs_root / "tier2").glob("*.json")))
    assert all_files, f"No reconstructed graphs found in {graphs_root}. Run build_ldraw_dataset first."

    # Split by model (85% train / 15% held-out validation models — zero model leakage!)
    # Hold out tcx-* models cleanly for cross-catalog (LDraw -> tcx-std) evaluation!
    ldraw_files = [f for f in all_files if f.name.startswith("ldraw_")]
    tcs_files = [f for f in all_files if f.name.startswith("tcs_")]
    rng.shuffle(ldraw_files)
    val_count = max(4, int(len(ldraw_files) * 0.15))
    val_ldraw_files = ldraw_files[:val_count]
    train_ldraw_files = ldraw_files[val_count:]

    t0 = time.perf_counter()
    train_samples: List[PretrainSample] = []
    for fp in train_ldraw_files:
        train_samples.extend(
            extract_samples_from_graph_file(fp, catalog, rng, max_samples_per_model=max_samples_per_model, mirror_aug=False)
        )
        # Mirror-Z augmentation doubles structural training diversity
        train_samples.extend(
            extract_samples_from_graph_file(fp, catalog, rng, max_samples_per_model=max_samples_per_model // 2, mirror_aug=True)
        )

    val_ldraw_samples: List[PretrainSample] = []
    for fp in val_ldraw_files:
        val_ldraw_samples.extend(
            extract_samples_from_graph_file(fp, catalog, rng, max_samples_per_model=max_samples_per_model, mirror_aug=False)
        )

    # Zero-shot Cross-Catalog Evaluation set: NEVER seen during LDraw-only pretraining!
    val_tcs_samples: List[PretrainSample] = []
    for fp in tcs_files:
        val_tcs_samples.extend(
            extract_samples_from_graph_file(fp, catalog, rng, max_samples_per_model=max_samples_per_model, mirror_aug=False)
        )

    print(
        f"[Pretrain Data] Built in {time.perf_counter()-t0:.1f}s | "
        f"train_ldraw={len(train_samples)} steps ({len(train_ldraw_files)} models) | "
        f"val_ldraw={len(val_ldraw_samples)} ({len(val_ldraw_files)} models) | "
        f"zero_shot_tcs={len(val_tcs_samples)} ({len(tcs_files)} tcx models)"
    )

    model = build_model(preset).to(device)
    n_params = model.count_parameters()
    cap = 16_000_000 if preset == "xl_15m" else 10_000_000
    assert n_params < cap, f"Preset {preset} exceeded cap: {n_params}"
    use_amp = device.type == "cuda"
    print(f"[Pretrain Model] preset={preset} | params={n_params:,} ({n_params/1e6:.2f}M) | device={device} | fp16_amp={use_amp}")

    m0_ld = evaluate_pretrain_split(model, val_ldraw_samples, device)
    m0_tc = evaluate_pretrain_split(model, val_tcs_samples, device)
    print(
        f"  [Epoch 0 Random] val_ldraw top1={m0_ld['action_top1']*100:.1f}% top3={m0_ld['action_top3']*100:.1f}% "
        f"port@5={m0_ld['port_top5']*100:.1f}% | "
        f"ZERO-SHOT tcx top1={m0_tc['action_top1']*100:.1f}% top3={m0_tc['action_top3']*100:.1f}% "
        f"port@5={m0_tc['port_top5']*100:.1f}%"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ckpt_dir = MODEL_CREATOR_ROOT / "data" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"assembly_transformer_{preset}_ldraw_pretrain.pt"

    best_val = -1.0
    t_train = time.perf_counter()
    accum = 8

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_samples))
        opt.zero_grad()
        running_loss = 0.0
        for step_i, idx in enumerate(order, start=1):
            s = train_samples[int(idx)]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                a_logits, p_logits, val = _forward_sample(model, s, device)
                loss_a = F.cross_entropy(a_logits.unsqueeze(0), torch.tensor([s.pos_action_idx], device=device))
                loss_v = F.mse_loss(val, torch.tensor(s.target_value, dtype=val.dtype, device=device))
                if s.target_port_idx >= 0 and p_logits.numel() > s.target_port_idx:
                    loss_p = F.cross_entropy(p_logits.unsqueeze(0), torch.tensor([s.target_port_idx], device=device))
                else:
                    loss_p = torch.tensor(0.0, device=device)
                loss = (loss_a + 0.35 * loss_p + 0.25 * loss_v) / accum
            scaler.scale(loss).backward()
            running_loss += float(loss_a.item())

            if step_i % accum == 0 or step_i == len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
        sched.step()

        m_ld = evaluate_pretrain_split(model, val_ldraw_samples, device)
        m_tc = evaluate_pretrain_split(model, val_tcs_samples, device)
        if m_ld["action_top1"] >= best_val:
            best_val = m_ld["action_top1"]
            torch.save(
                {
                    "preset": preset,
                    "state_dict": model.state_dict(),
                    "val_ldraw": m_ld,
                    "zero_shot_tcs": m_tc,
                },
                ckpt_path,
            )
        print(
            f"  [Epoch {ep:2d}/{epochs}] train_loss={running_loss/len(train_samples):.3f} | "
            f"val_ldraw top1={m_ld['action_top1']*100:.1f}% top3={m_ld['action_top3']*100:.1f}% port@5={m_ld['port_top5']*100:.1f}% | "
            f"ZERO-SHOT tcx top1={m_tc['action_top1']*100:.1f}% top3={m_tc['action_top3']*100:.1f}% port@5={m_tc['port_top5']*100:.1f}%"
        )

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    print(f"[Pretrain Done] {time.perf_counter()-t_train:.1f}s | peak_vram={peak_mb:.1f} MB | saved={ckpt_path}")
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="base", choices=["lite", "base", "max_v1", "xl_15m"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-samples-per-model", type=int, default=16)
    parser.add_argument("--include-tier2", action="store_true")
    args = parser.parse_args()
    pretrain_on_ldraw(
        preset=args.preset,
        epochs=args.epochs,
        lr=args.lr,
        max_samples_per_model=args.max_samples_per_model,
        include_tier2=args.include_tier2,
    )
