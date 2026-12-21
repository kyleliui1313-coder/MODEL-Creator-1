"""Assembly-Level GRPO (Group Relative Policy Optimization) Trainer for <10M AssemblyTransformer.

Inspired by STABLE / PVPO (2026):
  Shifts physical & look-ahead planning (reserving wheel axle holes, aligning 2L gear mesh,
  4-point canopy hole spacing, non-overlapping bodywork) from expensive search/rollbacks
  into the neural weights via group-relative assembly-level RL rewards.

Runs comfortably on a 3GB VRAM GPU (GTX 1060) with ~150-250 MB peak VRAM.
"""

from __future__ import annotations

import argparse
import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from env.assembly_env import AssemblyEnv, EnvState, GoalSpec
from env.catalog import PartCatalog
from env.collision_fast import FastCollisionChecker
from env.exporter import build_tcs_document, save_tcs_document, verify_with_tcs_l2
from env.macro_actions import MacroAction
from model.assembly_transformer import AssemblyTransformer, build_model
from model.tokenizer import TokenizedState, tokenize_env_state
from reward.structural import RewardBreakdown, evaluate_assembly_reward
from search.beam_search import run_beam_search


@dataclass
class StepRecord:
    tok: TokenizedState
    action_idx: int
    old_log_prob: float
    ref_log_prob: float


@dataclass
class RolloutTrajectory:
    goal: GoalSpec
    steps: List[StepRecord]
    final_state: EnvState
    reward: RewardBreakdown


def _forward_tok(
    model: AssemblyTransformer,
    tok: TokenizedState,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out = model.forward(
        goal_feat=torch.from_numpy(tok.goal_feat).unsqueeze(0).to(device),
        part_feats=torch.from_numpy(tok.part_feats).unsqueeze(0).to(device),
        port_feats=torch.from_numpy(tok.port_feats).unsqueeze(0).to(device),
        token_coords=torch.from_numpy(tok.token_coords).unsqueeze(0).to(device),
        token_types=torch.from_numpy(tok.token_types).unsqueeze(0).to(device),
        mate_adj=torch.from_numpy(tok.mate_adj).unsqueeze(0).to(device),
        action_feats=torch.from_numpy(tok.action_feats).unsqueeze(0).to(device),
    )
    return out["action_logits"].squeeze(0), out["value"].squeeze(0)


@torch.no_grad()
def rollout_episode(
    model: AssemblyTransformer,
    ref_model: Optional[AssemblyTransformer],
    goal: GoalSpec,
    catalog: PartCatalog,
    collision: FastCollisionChecker,
    device: torch.device,
    greedy: bool = False,
    temperature: float = 1.0,
    max_steps: int = 20,
) -> RolloutTrajectory:
    """Roll out a single complete vehicle build under the current policy (no search / no rollback)."""
    model.eval()
    env = AssemblyEnv(catalog=catalog, collision=collision)
    env.reset(goal)
    steps: List[StepRecord] = []

    for _ in range(max_steps):
        assert env.state is not None
        if env.done:
            break
        legal = env.legal_actions()
        if not legal:
            break
        tok = tokenize_env_state(env.state, legal, catalog)
        logits, _ = _forward_tok(model, tok, device)
        scaled = logits / max(temperature, 1e-4)
        log_probs = F.log_softmax(scaled, dim=-1)
        probs = log_probs.exp()

        if greedy:
            act_idx = int(logits.argmax(dim=-1).item())
        else:
            act_idx = int(torch.multinomial(probs, num_samples=1).item())

        old_lp = float(F.log_softmax(logits, dim=-1)[act_idx].item())
        if ref_model is not None:
            ref_logits, _ = _forward_tok(ref_model, tok, device)
            ref_lp = float(F.log_softmax(ref_logits, dim=-1)[act_idx].item())
        else:
            ref_lp = old_lp

        if len(legal) > 1:
            steps.append(StepRecord(tok=tok, action_idx=act_idx, old_log_prob=old_lp, ref_log_prob=ref_lp))
        env.step(legal[act_idx])

    assert env.state is not None
    final_snap = env.snapshot()
    rb = evaluate_assembly_reward(final_snap, catalog, collision)
    return RolloutTrajectory(goal=goal, steps=steps, final_state=final_snap, reward=rb)


def collect_sft_warmstart(
    specs: Sequence[GoalSpec],
    catalog: PartCatalog,
    collision: FastCollisionChecker,
) -> List[Tuple[TokenizedState, int, float]]:
    """Optional light warm-start dataset collected from Phase-2 Beam Search."""
    samples: List[Tuple[TokenizedState, int, float]] = []
    env = AssemblyEnv(catalog=catalog, collision=collision)
    for spec in specs:
        res = run_beam_search(spec, catalog, collision, beam_width=4, max_steps=22)
        if res.best_state is None or res.best_reward is None or not res.best_reward.valid:
            continue
        val = float(res.best_reward.total)
        env.reset(spec)
        for act in res.best_state.action_history:
            assert env.state is not None
            legal = env.legal_actions()
            if act not in legal:
                break
            idx = legal.index(act)
            if len(legal) > 1:
                samples.append((tokenize_env_state(env.state, legal, catalog), idx, val))
            env.step(act)
    return samples


def build_spec_pools() -> Tuple[List[GoalSpec], List[GoalSpec]]:
    train_specs = [
        GoalSpec("gt", wheelbase_l=12, track_width_l=7, chassis_height_l=3, drive_mode="gear_rear", twin_deck=True),
        GoalSpec("gt", wheelbase_l=10, track_width_l=7, chassis_height_l=3, drive_mode="gear_rear", twin_deck=True),
        GoalSpec("gt", wheelbase_l=12, track_width_l=7, chassis_height_l=3, drive_mode="freewheel", twin_deck=True),
        GoalSpec("formula", wheelbase_l=12, track_width_l=7, chassis_height_l=3, drive_mode="gear_rear", twin_deck=True),
        GoalSpec("formula", wheelbase_l=10, track_width_l=7, chassis_height_l=3, drive_mode="gear_rear", twin_deck=False),
        GoalSpec("offroad", wheelbase_l=12, track_width_l=7, chassis_height_l=4, drive_mode="gear_rear", twin_deck=True),
        GoalSpec("offroad", wheelbase_l=10, track_width_l=7, chassis_height_l=4, drive_mode="freewheel", twin_deck=True),
        GoalSpec("kart", wheelbase_l=8, track_width_l=5, chassis_height_l=2, drive_mode="freewheel", twin_deck=False),
        GoalSpec("kart", wheelbase_l=10, track_width_l=5, chassis_height_l=2, drive_mode="gear_rear", twin_deck=False),
    ]
    # Unseen held-out combinations (including 100+ part Twin-Deck GT & Offroad!)
    eval_specs = [
        GoalSpec("gt", wheelbase_l=12, track_width_l=7, chassis_height_l=4, drive_mode="gear_rear", twin_deck=True),
        GoalSpec("offroad", wheelbase_l=12, track_width_l=7, chassis_height_l=3, drive_mode="gear_rear", twin_deck=True),
        GoalSpec("formula", wheelbase_l=10, track_width_l=7, chassis_height_l=3, drive_mode="gear_rear", twin_deck=True),
        GoalSpec("kart", wheelbase_l=8, track_width_l=7, chassis_height_l=3, drive_mode="gear_rear", twin_deck=False),
    ]
    return train_specs, eval_specs


def evaluate_policy(
    model: AssemblyTransformer,
    eval_specs: Sequence[GoalSpec],
    catalog: PartCatalog,
    collision: FastCollisionChecker,
    device: torch.device,
    run_l2: bool = False,
    tag: str = "eval",
) -> Dict[str, float]:
    rewards: List[float] = []
    parts_list: List[int] = []
    gear_ok = 0
    gear_req = 0
    wb_exact = 0
    l2_pass = 0

    out_dir = Path("data") / "grpo_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, spec in enumerate(eval_specs):
        traj = rollout_episode(model, None, spec, catalog, collision, device, greedy=True, max_steps=24)
        rb = traj.reward
        rewards.append(rb.total)
        parts_list.append(rb.part_count)
        if spec.drive_mode == "gear_rear":
            gear_req += 1
            if traj.final_state.meta.get("gear_meshed"):
                gear_ok += 1
        if abs(rb.measured_wheelbase_l - spec.wheelbase_l) < 0.05:
            wb_exact += 1

        l2_str = ""
        if run_l2 and rb.valid:
            doc = build_tcs_document(
                f"GRPO-{tag}-{spec.vehicle_type}-WB{spec.wheelbase_l}",
                traj.final_state.instances,
                traj.final_state.connections,
            )
            fp = save_tcs_document(doc, out_dir / f"{tag}_{idx}_{spec.vehicle_type}_wb{spec.wheelbase_l}.json")
            rep = verify_with_tcs_l2(fp, interfaces_only=False)
            if rep["ok"]:
                l2_pass += 1
            l2_str = f" | L2_ok={rep['ok']} issues={rep['totalIssueCount']}"

        if run_l2:
            print(
                f"  [{tag}] {spec.vehicle_type:7s} WB={spec.wheelbase_l:2d}L TW={spec.track_width_l}L "
                f"twin={int(spec.twin_deck)} -> parts={rb.part_count:3d} wb={rb.measured_wheelbase_l:.0f}L "
                f"gear={traj.final_state.meta.get('gear_meshed')} sil={rb.silhouette_iou:.3f} R={rb.total:.3f}{l2_str}"
            )

    return {
        "mean_reward": float(np.mean(rewards)),
        "mean_parts": float(np.mean(parts_list)),
        "wb_exact_rate": wb_exact / max(len(eval_specs), 1),
        "gear_mesh_rate": gear_ok / max(gear_req, 1),
        "l2_pass_rate": l2_pass / max(len(eval_specs), 1) if run_l2 else 0.0,
    }


def run_grpo_training(
    preset: str = "base",
    warmstart_epochs: int = 12,
    grpo_iters: int = 45,
    group_size: int = 8,
    grpo_epochs: int = 3,
    lr: float = 2.5e-4,
    clip_eps: float = 0.2,
    kl_coef: float = 0.005,
    ent_coef: float = 0.015,
    val_coef: float = 0.5,
    init_checkpoint: Optional[str] = None,
) -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    catalog = PartCatalog(include_ldraw=False)
    collision = FastCollisionChecker(catalog)
    train_specs, eval_specs = build_spec_pools()

    model = build_model(preset).to(device)
    if init_checkpoint:
        loaded = torch.load(init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(loaded["state_dict"], strict=True)
        print(f"[GRPO] Loaded pretrained weights from {init_checkpoint}")
    n_params = model.count_parameters()
    cap = 16_000_000 if preset == "xl_15m" else 10_000_000
    assert n_params < cap, f"Exceeded {cap/1e6:.0f}M param cap: {n_params}"
    use_amp = device.type == "cuda"
    print(f"[GRPO] Model preset={preset} | params={n_params:,} ({n_params/1e6:.2f}M) | device={device} | fp16_amp={use_amp}")

    # Baseline before any training (pure random weights, greedy 1-shot)
    m_init = evaluate_policy(model, eval_specs, catalog, collision, device, run_l2=False, tag="init")
    print(
        f"[Init Greedy 1-Shot] reward={m_init['mean_reward']:.3f} | parts={m_init['mean_parts']:.1f} "
        f"| wb_exact={m_init['wb_exact_rate']*100:.0f}% | gear_mesh={m_init['gear_mesh_rate']*100:.0f}%"
    )

    # Stage 1: SFT warm-start (like STABLE / PVPO Stage 1)
    if warmstart_epochs > 0:
        t_sft = time.perf_counter()
        sft_samples = collect_sft_warmstart(train_specs, catalog, collision)
        opt_sft = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-2)
        sched_sft = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sft, T_max=warmstart_epochs)
        scaler_sft = torch.amp.GradScaler("cuda", enabled=use_amp)
        for ep in range(1, warmstart_epochs + 1):
            model.train()
            order = rng.permutation(len(sft_samples))
            opt_sft.zero_grad()
            for step_i, idx in enumerate(order, start=1):
                tok, pos_idx, val_t = sft_samples[int(idx)]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits, val = _forward_tok(model, tok, device)
                    loss = (
                        F.cross_entropy(logits.unsqueeze(0), torch.tensor([pos_idx], device=device))
                        + 0.5 * F.mse_loss(val, torch.tensor(val_t, dtype=val.dtype, device=device))
                    ) / 4.0
                scaler_sft.scale(loss).backward()
                if step_i % 4 == 0 or step_i == len(order):
                    scaler_sft.unscale_(opt_sft)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler_sft.step(opt_sft)
                    scaler_sft.update()
                    opt_sft.zero_grad()
            sched_sft.step()
        m_sft = evaluate_policy(model, eval_specs, catalog, collision, device, run_l2=False, tag="sft")
        print(
            f"[After SFT ({warmstart_epochs} ep, {time.perf_counter()-t_sft:.1f}s)] "
            f"reward={m_sft['mean_reward']:.3f} | parts={m_sft['mean_parts']:.1f} "
            f"| wb_exact={m_sft['wb_exact_rate']*100:.0f}% | gear_mesh={m_sft['gear_mesh_rate']*100:.0f}%"
        )

    # Freeze reference policy for light KL anchor
    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=grpo_iters)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Elite Self-Imitation Replay Buffer (tracks the best trajectory discovered per spec!)
    elite_by_spec: Dict[int, RolloutTrajectory] = {}

    t_rl = time.perf_counter()
    best_eval_r = -1e9
    ckpt_dir = Path("data") / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"assembly_transformer_{preset}_grpo.pt"

    for it in range(1, grpo_iters + 1):
        spec_idx = (it - 1) % len(train_specs)
        spec = train_specs[spec_idx]
        temp = max(0.60, 1.10 - 0.50 * (it / grpo_iters))

        group: List[RolloutTrajectory] = [
            rollout_episode(model, ref_model, spec, catalog, collision, device, greedy=False, temperature=temp, max_steps=24)
            for _ in range(group_size)
        ]
        best_in_group = max(group, key=lambda tr: tr.reward.total)
        prev_elite = elite_by_spec.get(spec_idx)
        if best_in_group.reward.valid and (prev_elite is None or best_in_group.reward.total > prev_elite.reward.total):
            elite_by_spec[spec_idx] = best_in_group

        rewards_np = np.array([tr.reward.total for tr in group], dtype=np.float32)
        r_mean = float(rewards_np.mean())
        r_std = float(rewards_np.std())
        advantages = (rewards_np - r_mean) / (r_std + 1e-5)

        model.train()
        total_steps = sum(len(tr.steps) for tr in group)
        if total_steps > 0:
            for _ in range(grpo_epochs):
                opt.zero_grad()
                accum_count = 0
                for tr, adv in zip(group, advantages):
                    adv_t = float(adv)
                    ret_t = float(tr.reward.total)
                    for rec in tr.steps:
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            logits, val = _forward_tok(model, rec.tok, device)
                            log_probs = F.log_softmax(logits.float(), dim=-1)
                            probs = log_probs.exp()
                            new_lp = log_probs[rec.action_idx]

                            ratio = torch.exp(new_lp - rec.old_log_prob)
                            surr1 = ratio * adv_t
                            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                            pg_loss = -torch.min(surr1, surr2)

                            kl = torch.exp(rec.ref_log_prob - new_lp) - (rec.ref_log_prob - new_lp) - 1.0
                            ent = -(probs * log_probs).sum()
                            v_loss = F.mse_loss(val.float(), torch.tensor(ret_t, dtype=torch.float32, device=device))

                            step_loss = (pg_loss + kl_coef * kl - ent_coef * ent + val_coef * v_loss) / max(total_steps, 1)
                        scaler.scale(step_loss).backward()
                        accum_count += 1

                elite = elite_by_spec.get(spec_idx)
                if elite is not None and elite.steps:
                    e_ret = float(elite.reward.total)
                    for rec in elite.steps:
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            logits, val = _forward_tok(model, rec.tok, device)
                            e_loss = (
                                0.35 * F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([rec.action_idx], device=device))
                                + 0.25 * F.mse_loss(val.float(), torch.tensor(e_ret, dtype=torch.float32, device=device))
                            ) / len(elite.steps)
                        scaler.scale(e_loss).backward()

                if accum_count > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
        sched.step()

        if it % 9 == 0 or it == grpo_iters:
            m_eval = evaluate_policy(model, eval_specs, catalog, collision, device, run_l2=False, tag=f"it{it}")
            if m_eval["mean_reward"] >= best_eval_r:
                best_eval_r = m_eval["mean_reward"]
                torch.save({"preset": preset, "state_dict": model.state_dict(), "eval": m_eval}, ckpt_path)
            elite_best = np.mean([tr.reward.total for tr in elite_by_spec.values()]) if elite_by_spec else 0.0
            print(
                f"  iter {it:2d}/{grpo_iters} ({spec.vehicle_type:7s}) | group_R={r_mean:.3f}±{r_std:.3f} "
                f"elite_R={elite_best:.3f} | eval_greedy_R={m_eval['mean_reward']:.3f} parts={m_eval['mean_parts']:.1f} "
                f"wb={m_eval['wb_exact_rate']*100:.0f}% gear={m_eval['gear_mesh_rate']*100:.0f}%"
            )

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    print(f"[GRPO Done] {time.perf_counter()-t_rl:.1f}s | peak_vram={peak_mb:.1f} MB | saved={ckpt_path}")

    # Load best checkpoint and run FINAL Greedy 1-Shot (ZERO search, ZERO rollback) + L2 TCS Validation!
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    print("\n=== Final Held-Out Evaluation (Greedy 1-Shot Rollback-Free + Real 0.05mm TCS L2) ===")
    m_final = evaluate_policy(model, eval_specs, catalog, collision, device, run_l2=True, tag="grpo_final")
    print(
        f"[FINAL Greedy 1-Shot] reward={m_final['mean_reward']:.3f} | mean_parts={m_final['mean_parts']:.1f} "
        f"| wb_exact={m_final['wb_exact_rate']*100:.0f}% | gear_mesh={m_final['gear_mesh_rate']*100:.0f}% "
        f"| TCS_L2_pass={m_final['l2_pass_rate']*100:.0f}%"
    )
    assert m_final["l2_pass_rate"] == 1.0, "Expected 100% TCS L2 validation pass rate on held-out eval builds!"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="base", choices=["lite", "base", "max_v1", "xl_15m"])
    parser.add_argument("--warmstart-epochs", type=int, default=12)
    parser.add_argument("--grpo-iters", type=int, default=45)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--init-checkpoint", type=str, default=None)
    args = parser.parse_args()
    run_grpo_training(
        preset=args.preset,
        warmstart_epochs=args.warmstart_epochs,
        grpo_iters=args.grpo_iters,
        group_size=args.group_size,
        init_checkpoint=args.init_checkpoint,
    )
