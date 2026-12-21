"""End-to-end smoke training & evaluation benchmark for the <10M Assembly Transformer.

Demonstrates the complete Phase 1 -> Phase 3 loop on local hardware (GTX 1060 3GB or CPU):
  1. Generates real vehicle assembly trajectories + hard negatives via Beam Search.
  2. Trains the <10M AssemblyTransformer (Policy Ranking + Value MSE).
  3. Runs pure neural-guided Beam Search (ZERO hand-coded heuristic!) to build vehicles
     and verifies them with ToyCreatorStudio's real 0.05 mm L2 mesh validator.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from env.assembly_env import AssemblyEnv, EnvState, GoalSpec
from env.catalog import PartCatalog
from env.collision_fast import FastCollisionChecker
from env.exporter import build_tcs_document, save_tcs_document, verify_with_tcs_l2
from env.macro_actions import MacroAction
from model.assembly_transformer import build_model
from model.tokenizer import TokenizedState, tokenize_env_state
from search.beam_search import run_beam_search


def collect_expert_samples(
    specs: List[GoalSpec],
    catalog: PartCatalog,
    collision: FastCollisionChecker,
) -> List[Tuple[TokenizedState, int, float]]:
    """Collect (tokenized_state, expert_action_idx, terminal_reward) pairs from Beam Search."""
    samples: List[Tuple[TokenizedState, int, float]] = []
    env = AssemblyEnv(catalog=catalog, collision=collision)
    for spec in specs:
        res = run_beam_search(spec, catalog, collision, beam_width=4, max_steps=14)
        if res.best_state is None or res.best_reward is None or not res.best_reward.valid:
            continue
        target_val = float(res.best_reward.total)
        # Replay winning trajectory to capture every step's legal candidate pool (positives + hard negatives)
        env.reset(spec)
        for expert_action in res.best_state.action_history:
            assert env.state is not None
            legal = env.legal_actions()
            if expert_action not in legal:
                break
            pos_idx = legal.index(expert_action)
            if len(legal) > 1:
                tok = tokenize_env_state(env.state, legal, catalog)
                samples.append((tok, pos_idx, target_val))
            env.step(expert_action)
    return samples


def train_and_evaluate(preset: str = "base", epochs: int = 25, lr: float = 3e-4) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    catalog = PartCatalog(include_ldraw=False)
    collision = FastCollisionChecker(catalog)

    train_specs = [
        GoalSpec(vehicle_type="gt", wheelbase_l=12, track_width_l=7, chassis_height_l=3),
        GoalSpec(vehicle_type="gt", wheelbase_l=10, track_width_l=7, chassis_height_l=3),
        GoalSpec(vehicle_type="formula", wheelbase_l=12, track_width_l=7, chassis_height_l=3),
        GoalSpec(vehicle_type="formula", wheelbase_l=10, track_width_l=5, chassis_height_l=3),
        GoalSpec(vehicle_type="offroad", wheelbase_l=12, track_width_l=7, chassis_height_l=4),
        GoalSpec(vehicle_type="offroad", wheelbase_l=10, track_width_l=7, chassis_height_l=4),
        GoalSpec(vehicle_type="kart", wheelbase_l=8, track_width_l=5, chassis_height_l=2),
        GoalSpec(vehicle_type="kart", wheelbase_l=10, track_width_l=5, chassis_height_l=2),
    ]
    eval_spec = GoalSpec(vehicle_type="gt", wheelbase_l=12, track_width_l=5, chassis_height_l=3)

    t0 = time.perf_counter()
    samples = collect_expert_samples(train_specs, catalog, collision)
    print(f"[Data] Collected {len(samples)} decision steps from {len(train_specs)} specs in {time.perf_counter()-t0:.2f}s")

    model = build_model(preset).to(device)
    n_params = model.count_parameters()
    print(f"[Model] preset={preset} | params={n_params:,} ({n_params/1e6:.2f}M < 10M) | device={device}")
    assert n_params < 10_000_000

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(42)

    t_train = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(samples))
        total_loss = 0.0
        correct = 0
        opt.zero_grad()
        accum = 4
        for step_i, idx in enumerate(order, start=1):
            tok, pos_idx, target_val = samples[int(idx)]
            out = model.forward(
                goal_feat=torch.from_numpy(tok.goal_feat).unsqueeze(0).to(device),
                part_feats=torch.from_numpy(tok.part_feats).unsqueeze(0).to(device),
                port_feats=torch.from_numpy(tok.port_feats).unsqueeze(0).to(device),
                token_coords=torch.from_numpy(tok.token_coords).unsqueeze(0).to(device),
                token_types=torch.from_numpy(tok.token_types).unsqueeze(0).to(device),
                mate_adj=torch.from_numpy(tok.mate_adj).unsqueeze(0).to(device),
                action_feats=torch.from_numpy(tok.action_feats).unsqueeze(0).to(device),
            )
            logits = out["action_logits"]
            val = out["value"]
            loss_p = F.cross_entropy(logits, torch.tensor([pos_idx], dtype=torch.long, device=device))
            loss_v = F.mse_loss(val, torch.tensor([target_val], dtype=torch.float32, device=device))
            loss = (loss_p + 0.5 * loss_v) / accum
            loss.backward()

            if step_i % accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()

            total_loss += float((loss_p + 0.5 * loss_v).item())
            if int(logits.argmax(dim=-1).item()) == pos_idx:
                correct += 1
        sched.step()
        if ep in (1, 5, 15, epochs):
            print(f"  epoch {ep:2d}/{epochs} | loss={total_loss/len(samples):.4f} | top1_acc={correct/len(samples)*100:.1f}%")

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    print(f"[Train] Done in {time.perf_counter()-t_train:.2f}s | peak_vram={peak_mb:.1f} MB")

    # Pure Neural-Guided Beam Search on UNSEEN eval_spec (ZERO heuristic!)
    model.eval()

    def neural_scorer(state: EnvState, legal: List[MacroAction]) -> Tuple[np.ndarray, float]:
        tok = tokenize_env_state(state, legal, catalog)
        out = model.infer_single(tok, device=device)
        scores = F.log_softmax(out["action_logits"].squeeze(0), dim=-1).cpu().numpy()
        val = float(out["value"].item())
        return scores, val

    t_eval = time.perf_counter()
    res = run_beam_search(eval_spec, catalog, collision, scorer=neural_scorer, beam_width=3, max_steps=14)
    eval_ms = (time.perf_counter() - t_eval) * 1000.0
    assert res.best_state is not None and res.best_reward is not None
    doc = build_tcs_document(
        f"Neural-{preset}-GT-WB{eval_spec.wheelbase_l}-TW{eval_spec.track_width_l}",
        res.best_state.instances,
        res.best_state.connections,
    )
    out_path = Path("data") / f"neural_{preset}_eval_gt.json"
    save_tcs_document(doc, out_path)
    l2 = verify_with_tcs_l2(out_path, interfaces_only=False)
    print(
        f"[Neural Eval (unseen GT WB={eval_spec.wheelbase_l}L TW={eval_spec.track_width_l}L)] "
        f"time={eval_ms:.1f}ms nodes={res.expanded_nodes} | "
        f"parts={res.best_reward.part_count} wb_meas={res.best_reward.measured_wheelbase_l:.0f}L "
        f"reward={res.best_reward.total:.3f} | L2_ok={l2['ok']} issues={l2['totalIssueCount']}"
    )
    assert l2["ok"], f"Neural build failed L2 TCS validation: {l2['issues']}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="base", choices=["lite", "base", "max_v1"])
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    train_and_evaluate(preset=args.preset, epochs=args.epochs)
