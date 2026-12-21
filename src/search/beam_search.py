"""Beam Search supporting both heuristic baseline and neural (AssemblyTransformer) guidance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from env.assembly_env import AssemblyEnv, EnvState, GoalSpec
from env.catalog import PartCatalog
from env.collision_fast import FastCollisionChecker
from env.macro_actions import MacroAction
from reward.structural import RewardBreakdown, evaluate_assembly_reward

ScorerFn = Callable[[EnvState, Sequence[MacroAction]], Tuple[np.ndarray, float]]


def heuristic_scorer(state: EnvState, actions: Sequence[MacroAction]) -> Tuple[np.ndarray, float]:
    """4-stage twin-deck baseline heuristic (no neural network) for benchmarking & warm-start."""
    wb_mm = state.goal.wheelbase_l * 8.0
    target_rear_x = -wb_mm * 0.5
    scores = np.zeros(len(actions), dtype=np.float32)
    done_kinds = {a.kind for a in state.action_history}

    for i, a in enumerate(actions):
        p = a.param_dict()
        if a.kind == "INIT_TWIN_RAILS":
            scores[i] = 2.8 if a.primary_part_id == "tcx-std-bm-15" else 1.8
        elif a.kind == "ADD_UPPER_BODY_RAILS":
            scores[i] = 3.5
        elif a.kind == "ADD_SIDE_SKIRTS":
            scores[i] = 2.8
        elif a.kind == "BRIDGE_CROSS_AXLE":
            deck = p.get("deck", "lower")
            if deck == "upper":
                scores[i] = 2.2
            else:
                near_gear = state.goal.drive_mode == "gear_rear" and abs(a.target_xyz[0] - (target_rear_x + 16.0)) <= 4.0
                # Reserve lower holes 0, 2, 12, 14 for nose/hood/engine-deck/wing!
                h = int(p.get("hole_idx", 7))
                reserved = h in (0, 2, 12, 14)
                scores[i] = -2.0 if (a.near_wheel_zone or near_gear or reserved) else 1.3
        elif a.kind == "INSTALL_GEAR_INPUT":
            err = abs(a.target_xyz[0] - (target_rear_x + 16.0))
            ratio_bonus = 0.2 if p.get("ratio") == "3to1" else 0.0
            scores[i] = 3.5 - err / 6.0 + ratio_bonus
        elif a.kind == "MOUNT_AXLE_WHEEL_SET":
            target_x = wb_mm * 0.5 if p.get("tag") == "front" else target_rear_x
            err = abs(a.target_xyz[0] - target_x)
            scores[i] = 3.8 - err / 6.0
        elif a.kind == "MOUNT_WHEEL_ARCHES":
            scores[i] = 3.2 if p.get("hole_f") == 4 else 2.4
        elif a.kind == "MOUNT_FRONT_NOSE_SPLITTER":
            scores[i] = 3.1
        elif a.kind == "MOUNT_SCULPTED_HOOD":
            scores[i] = 3.1 if p.get("hole_idx") == 2 else 2.2
        elif a.kind == "MOUNT_CANOPY":
            # Prefer upper holes 5..9 (centered) or lower 4..8
            target_h = 5 if p.get("deck") == "upper" else 4
            scores[i] = 3.3 - abs(int(p.get("hole_f", 5)) - target_h) * 0.6
        elif a.kind == "MOUNT_REAR_ENGINE_DECK":
            scores[i] = 3.0 if p.get("hole_idx") == 12 else 2.0
        elif a.kind == "MOUNT_SYMMETRIC_SIDE_PANELS":
            scores[i] = 2.4 - abs(a.target_xyz[0]) / 40.0
        elif a.kind == "MOUNT_FRONT_HEADLIGHTS":
            scores[i] = 2.2 + a.target_xyz[0] / 80.0
        elif a.kind == "MOUNT_ROLLBAR":
            scores[i] = 3.0 if state.goal.vehicle_type == "offroad" else 0.4
        elif a.kind == "MOUNT_REAR_WING":
            scores[i] = 0.3 if state.goal.vehicle_type == "offroad" else (3.1 - a.target_xyz[0] / 80.0)
        elif a.kind == "FINISH_STAGE":
            if state.stage_idx == 0:
                if state.goal.twin_deck and state.meta.get("has_upper_rails") and "ADD_SIDE_SKIRTS" in done_kinds:
                    scores[i] = 2.6
                elif not state.goal.twin_deck:
                    cross_cnt = sum(1 for h in state.action_history if h.kind in ("INIT_TWIN_RAILS", "BRIDGE_CROSS_AXLE"))
                    scores[i] = 2.0 if cross_cnt >= 2 else 0.1
                else:
                    scores[i] = 0.0
            elif state.stage_idx == 1:
                has_gear = state.meta.get("gear_input_hole") is not None
                scores[i] = 2.8 if (has_gear or state.goal.drive_mode != "gear_rear") else -1.0
            elif state.stage_idx == 3:
                body_keys = (
                    "MOUNT_WHEEL_ARCHES",
                    "MOUNT_FRONT_NOSE_SPLITTER",
                    "MOUNT_SCULPTED_HOOD",
                    "MOUNT_CANOPY",
                    "MOUNT_REAR_ENGINE_DECK",
                    "MOUNT_REAR_WING",
                    "MOUNT_ROLLBAR",
                    "MOUNT_SYMMETRIC_SIDE_PANELS",
                    "MOUNT_FRONT_HEADLIGHTS",
                )
                body_cnt = sum(1 for k in body_keys if k in done_kinds)
                need = 7 if (state.meta.get("has_upper_rails") and abs(state.goal.rail_z_mm - 24.0) < 0.1) else 3
                scores[i] = 3.5 if body_cnt >= need else -1.0
            else:
                scores[i] = 2.8
    return scores, 0.0


@dataclass
class SearchResult:
    best_state: Optional[EnvState]
    best_reward: Optional[RewardBreakdown]
    expanded_nodes: int
    completed_candidates: int


def run_beam_search(
    goal: GoalSpec,
    catalog: PartCatalog,
    collision: FastCollisionChecker,
    scorer: ScorerFn = heuristic_scorer,
    beam_width: int = 4,
    max_steps: int = 24,
    value_weight: float = 0.5,
) -> SearchResult:
    """Run staged Beam Search with optional Value-guided ranking."""
    env = AssemblyEnv(catalog=catalog, collision=collision)
    root = env.reset(goal)

    beam: List[Tuple[float, EnvState]] = [(0.0, root)]
    completed: List[Tuple[RewardBreakdown, EnvState]] = []
    expanded = 0

    for _ in range(max_steps):
        if not beam:
            break
        next_beam: List[Tuple[float, EnvState]] = []
        for cum_score, st in beam:
            env.restore(st)
            if env.done:
                rb = evaluate_assembly_reward(st, catalog, collision)
                completed.append((rb, st))
                continue
            legal = env.legal_actions()
            if not legal:
                continue
            expanded += 1
            action_scores, state_val = scorer(st, legal)
            order = np.argsort(-action_scores)[:beam_width]
            for idx in order:
                env.restore(st)
                _, is_done = env.step(legal[int(idx)])
                child_snap = env.snapshot()
                child_score = cum_score + float(action_scores[int(idx)]) + value_weight * float(state_val)
                if is_done:
                    rb = evaluate_assembly_reward(child_snap, catalog, collision)
                    completed.append((rb, child_snap))
                else:
                    next_beam.append((child_score, child_snap))

        next_beam.sort(key=lambda item: item[0], reverse=True)
        beam = next_beam[:beam_width]

    if not completed:
        return SearchResult(None, None, expanded, 0)
    completed.sort(key=lambda item: item[0].total, reverse=True)
    best_rb, best_st = completed[0]
    return SearchResult(best_st, best_rb, expanded, len(completed))
