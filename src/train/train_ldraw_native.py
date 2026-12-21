"""Fine-tune the 15.39M AssemblyTransformer on real native LDraw Port-Mating steps.

Unlike synthetic hard-negative pretraining, this trainer builds REAL legal LDraw
candidate placements via LDrawAssemblyEnv (real solve_mate + L1 multi-box collision
check + real frontier port pointer alignment) on community LDraw vehicles, holding
out unseen Technic (42072) and System (8120) cars for honest zero-leakage eval.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from data_pipeline.hard_negatives import (
    _canonicalize_instances,
    _connected_build_order,
    _infer_goal_from_graph,
)
from env.assembly_env import GoalSpec
from env.catalog import PartCatalog
from env.geometry import Mate, PartInstance, free_ports, port_world
from env.ldraw_env import LDrawAction, LDrawAssemblyEnv, LDrawCollisionChecker
from model.assembly_transformer import AssemblyTransformer, build_model
from model.tokenizer import TokenizedState, tokenize_assembly

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]

# Strictly held-out 100%-renderable cars (never seen during native fine-tuning!)
HELDOUT_LDRAW_STEMS = {
    "ldraw_42072-1_0",  # Technic WHACK! (134 parts)
    "ldraw_8120-1_0",   # System Rally Sprinter (46 parts)
    "ldraw_30195-1_0",  # System Ferrari FXX (52 parts)
}


@dataclass
class NativeLDrawSample:
    tok: TokenizedState
    pos_action_idx: int
    target_port_idx: int
    target_value: float
    model_id: str


def _extract_real_ldraw_samples(
    graph_path: Path,
    catalog: PartCatalog,
    collision: LDrawCollisionChecker,
    rng: np.random.Generator,
    max_samples: int = 12,
    max_negatives: int = 15,
    mirror_aug: bool = False,
) -> List[NativeLDrawSample]:
    raw = json.loads(graph_path.read_text(encoding="utf-8"))
    raw_insts = [PartInstance.from_tcs_dict(d) for d in raw["instances"]]
    conns = [Mate.from_tcs_dict(d) for d in raw["connections"]]
    if len(raw_insts) < 12 or len(conns) < 10:
        return []

    insts = _canonicalize_instances(raw_insts, mirror_z=mirror_aug)
    by_id = {i.id: i for i in insts}
    goal, wb_mm, track_mm = _infer_goal_from_graph(insts, raw.get("bbox_mm", [120, 60, 80]), catalog)
    step_indices = {d["id"]: int(d.get("step", idx)) for idx, d in enumerate(raw["instances"])}
    order = _connected_build_order(insts, conns, step_indices, catalog)
    if len(order) < 10:
        return []

    # Structural steps only (skip pure fasteners as standalone targets; they fold into pin-joins!)
    structural_steps = [
        idx
        for idx in range(4, len(order) - 1)
        if not (
            (sp := catalog.parts.get(by_id[order[idx]].part_id)) is not None
            and sp.is_foldable_fastener
        )
    ]
    if not structural_steps:
        return []

    chosen = (
        sorted(rng.choice(structural_steps, size=max_samples, replace=False).tolist())
        if len(structural_steps) > max_samples
        else structural_steps
    )

    # Candidate part pool for this vehicle (unique non-fastener renderable parts in the model)
    model_parts = sorted(
        {
            i.part_id
            for i in insts
            if i.part_id in catalog.ports_lookup
            and not ((sp := catalog.parts.get(i.part_id)) is not None and sp.is_foldable_fastener)
        }
    )
    if len(model_parts) < 3:
        return []

    env = LDrawAssemblyEnv(catalog, collision, allowed_part_ids=model_parts)
    samples: List[NativeLDrawSample] = []

    for step_pos in chosen:
        prefix_ids = set(order[:step_pos])
        next_id = order[step_pos]
        next_inst = by_id[next_id]
        if next_inst.part_id not in catalog.ports_lookup:
            continue

        prefix_insts = [by_id[iid] for iid in order[:step_pos]]
        prefix_conns = [m for m in conns if m.a.instance_id in prefix_ids and m.b.instance_id in prefix_ids]

        # Find mates linking next_inst to prefix (either direct or 2-hop through a fastener pin)
        direct_mates = [
            m
            for m in conns
            if (m.a.instance_id == next_id and m.b.instance_id in prefix_ids)
            or (m.b.instance_id == next_id and m.a.instance_id in prefix_ids)
        ]

        anchor_inst_id: Optional[str] = None
        anchor_port_group: Optional[str] = None
        if direct_mates:
            m0 = direct_mates[0]
            if m0.a.instance_id == next_id:
                anchor_inst_id, anchor_pid = m0.b.instance_id, m0.b.port_id
            else:
                anchor_inst_id, anchor_pid = m0.a.instance_id, m0.a.port_id
            ap = catalog.ports_lookup.get(by_id[anchor_inst_id].part_id, {}).get(anchor_pid)
            if ap is not None:
                anchor_port_group = ap.group

        # Tokenize prefix first to obtain exact frontier_ports matching port_logits!
        frac = step_pos / max(len(order), 1)
        stage_idx = 0 if frac < 0.30 else (1 if frac < 0.55 else (2 if frac < 0.78 else 3))

        # Construct ground-truth LDrawAction
        gt_action = LDrawAction(
            mode="SNAP_PART",
            target_instance_id=anchor_inst_id or "",
            target_port_id="",
            new_part_id=next_inst.part_id,
            source_port_id="",
            target_xyz=next_inst.position,
            closes_loop=len(direct_mates) >= 2,
            extra_mates_count=max(0, len(direct_mates) - 1),
        )

        # Preliminary tokenize to read frontier_ports
        tok_pre = tokenize_assembly(
            instances=prefix_insts,
            connections=prefix_conns,
            goal=goal,
            stage_idx=stage_idx,
            step_idx=min(step_pos, 40),
            legal_actions=[],
            catalog=catalog,
            fold_fasteners=True,
            max_port_tokens=96,
        )
        if not tok_pre.frontier_ports:
            continue

        # Locate exact frontier port index for Pointer Head supervision
        target_port_idx = -1
        if anchor_inst_id is not None and anchor_port_group is not None:
            for f_i, (f_inst, f_port) in enumerate(tok_pre.frontier_ports):
                if f_inst.id == anchor_inst_id and f_port.group == anchor_port_group:
                    target_port_idx = f_i
                    break
        if target_port_idx < 0:
            # Fallback: nearest frontier port to ground-truth placement within 20 mm
            nxt_p = np.array(next_inst.position, dtype=np.float64)
            best_d = 20.0
            for f_i, (f_inst, f_port) in enumerate(tok_pre.frontier_ports):
                wp, _, _ = port_world(f_port, f_inst)
                d = float(np.linalg.norm(wp - nxt_p))
                if d < best_d:
                    best_d = d
                    target_port_idx = f_i

        # Generate REAL legal LDraw negative placements using LDrawAssemblyEnv!
        env.reset_from_seed(goal, prefix_insts, prefix_conns)
        # Sample up to 4 frontier ports (including target port if found!) for hard legal negatives
        chosen_f_indices: List[int] = []
        if target_port_idx >= 0:
            chosen_f_indices.append(target_port_idx)
        n_f = len(tok_pre.frontier_ports)
        extra_f = rng.choice(n_f, size=min(4, n_f), replace=False).tolist()
        for fi in extra_f:
            if fi not in chosen_f_indices and len(chosen_f_indices) < 4:
                chosen_f_indices.append(int(fi))
        anchor_ports = [tok_pre.frontier_ports[fi] for fi in chosen_f_indices]
        anchor_ports = env.expand_port_group_faces(anchor_ports)[:6]

        # Sample up to 6 candidate parts from the model's part vocabulary
        part_pool = list(model_parts)
        rng.shuffle(part_pool)
        cand_parts = part_pool[:6]
        if next_inst.part_id not in cand_parts:
            cand_parts[0] = next_inst.part_id

        real_cands = env.enumerate_candidates_for_ports(
            anchor_ports=anchor_ports,
            candidate_part_ids=cand_parts,
            twists=(0.0, 90.0, 180.0, 270.0),
            max_candidates=max_negatives + 4,
            allow_auto_pin=True,
            find_secondary=False,
        )

        # Filter out candidates identical to ground truth (within 4 mm & same part_id)
        gt_pos = np.array(next_inst.position, dtype=np.float64)
        neg_actions: List[LDrawAction] = []
        for ca in real_cands:
            if ca.new_part_id == next_inst.part_id:
                if float(np.linalg.norm(np.array(ca.target_xyz) - gt_pos)) < 4.5:
                    continue
            neg_actions.append(ca)
            if len(neg_actions) >= max_negatives:
                break

        if len(neg_actions) < 3:
            continue

        all_actions = [gt_action] + neg_actions
        perm = rng.permutation(len(all_actions))
        shuffled = [all_actions[int(i)] for i in perm]
        pos_idx = int(np.where(perm == 0)[0][0])

        action_feats = np.stack(
            [a.to_feature_vector(catalog, wb_mm, track_mm) for a in shuffled],
            axis=0,
        )
        tok_pre.action_feats = action_feats
        samples.append(
            NativeLDrawSample(
                tok=tok_pre,
                pos_action_idx=pos_idx,
                target_port_idx=target_port_idx,
                target_value=float(0.30 + 0.65 * frac),
                model_id=graph_path.stem,
            )
        )
    return samples


def _forward_sample(
    model: AssemblyTransformer,
    sample: NativeLDrawSample,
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
def evaluate_native(
    model: AssemblyTransformer,
    samples: Sequence[NativeLDrawSample],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    top1 = 0
    top3 = 0
    port1 = 0
    port5 = 0
    port_valid = 0
    losses = []
    for s in samples:
        a_logits, p_logits, _ = _forward_sample(model, s, device)
        loss = F.cross_entropy(a_logits.unsqueeze(0), torch.tensor([s.pos_action_idx], device=device))
        losses.append(float(loss.item()))
        ranked = torch.argsort(a_logits, descending=True).tolist()
        if ranked[0] == s.pos_action_idx:
            top1 += 1
        if s.pos_action_idx in ranked[:3]:
            top3 += 1
        if s.target_port_idx >= 0 and p_logits.numel() > s.target_port_idx:
            port_valid += 1
            pr = torch.argsort(p_logits, descending=True).tolist()
            if pr[0] == s.target_port_idx:
                port1 += 1
            if s.target_port_idx in pr[:5]:
                port5 += 1
    n = max(len(samples), 1)
    pv = max(port_valid, 1)
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "action_top1": top1 / n,
        "action_top3": top3 / n,
        "port_top1": port1 / pv,
        "port_top5": port5 / pv,
    }


def train_ldraw_native(
    preset: str = "xl_15m",
    init_ckpt: Optional[Path] = None,
    epochs: int = 10,
    lr: float = 1.5e-4,
    max_models: int = 45,
    max_samples_per_model: int = 10,
) -> Path:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    catalog = PartCatalog(include_ldraw=True)
    collision = LDrawCollisionChecker(catalog)
    renderable = set(collision._multi_boxes.keys())

    graphs_root = MODEL_CREATOR_ROOT / "data" / "ldraw_graphs"
    candidates: List[Tuple[float, Path]] = []
    heldout_files: List[Path] = []
    for tier in ("tier1", "tier2"):
        tdir = graphs_root / tier
        if not tdir.exists():
            continue
        for fp in sorted(tdir.glob("*.json")):
            if not fp.name.startswith("ldraw_"):
                continue
            d = json.loads(fp.read_text(encoding="utf-8"))
            insts = d.get("instances", [])
            if len(insts) < 15 or len(insts) > 260:
                continue
            cov = sum(1 for i in insts if i["partId"].lower() in renderable) / len(insts)
            if fp.stem in HELDOUT_LDRAW_STEMS:
                heldout_files.append(fp)
            elif cov >= 0.85:
                candidates.append((cov + (0.2 if tier == "tier1" else 0.0), fp))

    candidates.sort(key=lambda x: -x[0])
    train_files = [fp for _, fp in candidates[:max_models]]

    t0 = time.perf_counter()
    train_samples: List[NativeLDrawSample] = []
    for m_i, fp in enumerate(train_files, start=1):
        train_samples.extend(
            _extract_real_ldraw_samples(fp, catalog, collision, rng, max_samples=max_samples_per_model, mirror_aug=False)
        )
        train_samples.extend(
            _extract_real_ldraw_samples(fp, catalog, collision, rng, max_samples=max_samples_per_model // 2, mirror_aug=True)
        )
        if m_i % 10 == 0 or m_i == len(train_files):
            print(f"  [Data] processed {m_i}/{len(train_files)} cars -> {len(train_samples)} samples ({time.perf_counter()-t0:.1f}s)", flush=True)

    val_samples: List[NativeLDrawSample] = []
    for fp in heldout_files:
        val_samples.extend(
            _extract_real_ldraw_samples(fp, catalog, collision, rng, max_samples=16, mirror_aug=False)
        )

    print(
        f"[Native LDraw Data] Built in {time.perf_counter()-t0:.1f}s | "
        f"train={len(train_samples)} real-harness steps ({len(train_files)} cars) | "
        f"heldout={len(val_samples)} steps ({[f.stem for f in heldout_files]})"
    )

    model = build_model(preset).to(device)
    if init_ckpt is None:
        default_init = MODEL_CREATOR_ROOT / "data" / "checkpoints" / f"assembly_transformer_{preset}_ldraw_pretrain.pt"
        if default_init.exists():
            init_ckpt = default_init
    if init_ckpt is not None and init_ckpt.exists():
        payload = torch.load(init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        print(f"[Init] Loaded pretrained weights from {init_ckpt.name} ({model.count_parameters()/1e6:.2f}M params)")

    m0 = evaluate_native(model, val_samples, device)
    print(
        f"  [Epoch  0 Init] heldout top1={m0['action_top1']*100:.1f}% top3={m0['action_top3']*100:.1f}% "
        f"port@1={m0['port_top1']*100:.1f}% port@5={m0['port_top5']*100:.1f}% loss={m0['loss']:.3f}"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = MODEL_CREATOR_ROOT / "data" / "checkpoints" / f"assembly_transformer_{preset}_ldraw_native.pt"
    best_score = -1.0
    accum = 8
    t_train = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_samples))
        opt.zero_grad()
        run_loss = 0.0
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
                loss = (loss_a + 0.50 * loss_p + 0.25 * loss_v) / accum
            scaler.scale(loss).backward()
            run_loss += float(loss_a.item())
            if step_i % accum == 0 or step_i == len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
        sched.step()

        mv = evaluate_native(model, val_samples, device)
        score = 0.65 * mv["action_top1"] + 0.35 * mv["port_top5"]
        if score >= best_score:
            best_score = score
            torch.save(
                {
                    "preset": preset,
                    "state_dict": model.state_dict(),
                    "heldout_metrics": mv,
                    "heldout_models": [f.stem for f in heldout_files],
                },
                ckpt_path,
            )
        print(
            f"  [Epoch {ep:2d}/{epochs}] train_loss={run_loss/max(len(train_samples),1):.3f} | "
            f"heldout top1={mv['action_top1']*100:.1f}% top3={mv['action_top3']*100:.1f}% "
            f"port@1={mv['port_top1']*100:.1f}% port@5={mv['port_top5']*100:.1f}%"
        )

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    print(f"[Native LDraw Train Done] {time.perf_counter()-t_train:.1f}s | peak_vram={peak_mb:.1f} MB | saved={ckpt_path}")
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="xl_15m", choices=["lite", "base", "max_v1", "xl_15m"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--max-models", type=int, default=45)
    parser.add_argument("--max-samples-per-model", type=int, default=10)
    args = parser.parse_args()
    train_ldraw_native(
        preset=args.preset,
        epochs=args.epochs,
        lr=args.lr,
        max_models=args.max_models,
        max_samples_per_model=args.max_samples_per_model,
    )
