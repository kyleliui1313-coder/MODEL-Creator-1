"""Assembly-level structural, drivetrain, parameter-conformity, and 3-View Silhouette IoU Reward.

Matches BUILDING_AGENT.md priorities:
  1. Hard physical gate (valid interfaces, 0 L1 collisions, single connected component)
  2. Structural rigidity (twin-deck closed loops, cross-braces, lateral symmetry)
  3. Spec & functional conformity (exact wheelbase, 4 grounded wheels, meshing 2L gear reduction)
  4. 3-View Silhouette IoU (Side X-Y, Top X-Z, Front Z-Y visual morphology fidelity!)
  5. Bodywork completeness & parsimony (clean 100-150+ part twin-deck builds)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from env.assembly_env import EnvState
from env.catalog import PartCatalog
from env.collision_fast import FastCollisionChecker
from env.geometry import assembly_connectivity, validate_interfaces
from .silhouette import SilhouetteScorer

_CACHED_SILHOUETTE: Optional[SilhouetteScorer] = None


def _get_silhouette_scorer(catalog: PartCatalog, collision: FastCollisionChecker) -> SilhouetteScorer:
    global _CACHED_SILHOUETTE
    if _CACHED_SILHOUETTE is None:
        _CACHED_SILHOUETTE = SilhouetteScorer(catalog, collision)
    return _CACHED_SILHOUETTE


@dataclass(frozen=True)
class RewardBreakdown:
    valid: bool
    total: float
    structural: float
    spec_fit: float
    drivetrain: float
    silhouette_iou: float
    completeness: float
    parsimony: float
    measured_wheelbase_l: float
    part_count: int
    notes: Tuple[str, ...] = ()


def evaluate_assembly_reward(
    state: EnvState,
    catalog: PartCatalog,
    collision: FastCollisionChecker,
) -> RewardBreakdown:
    """Compute scalar assembly-level reward in [-1.0, 1.0]."""
    notes: List[str] = []
    if not state.instances:
        return RewardBreakdown(False, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, ("empty",))

    iface_errs = validate_interfaces(state.instances, state.connections, catalog.ports_lookup)
    if iface_errs:
        return RewardBreakdown(False, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, len(state.instances), tuple(iface_errs[:3]))

    if collision.find_collisions(state.instances, state.connections):
        return RewardBreakdown(False, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, len(state.instances), ("L1_collision",))

    groups, _ = assembly_connectivity(state.instances, state.connections)
    if len(groups) != 1:
        return RewardBreakdown(False, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, len(state.instances), ("disconnected",))

    # 1. Structural rigidity (twin-deck frames + cross-braces + closed cycles + lateral symmetry)
    cross_braces = sum(1 for a in state.action_history if a.kind in ("INIT_TWIN_RAILS", "BRIDGE_CROSS_AXLE"))
    has_upper = bool(state.meta.get("has_upper_rails"))
    brace_score = min(1.0, (cross_braces + (1 if has_upper else 0)) / 3.0)
    cyc = max(0, len(state.connections) - len(state.instances) + 1)
    cycle_score = min(1.0, cyc / 14.0)
    zs = np.array([i.position[2] for i in state.instances], dtype=np.float64)
    sym_score = float(np.exp(-abs(float(zs.mean())) / 8.0))
    r_struct = 0.35 * brace_score + 0.40 * cycle_score + 0.25 * sym_score

    # 2. Spec conformity (exact wheelbase + coplanar grounded 4 wheels)
    front_tires = [i for i in state.instances if i.id.startswith("front-tire-")]
    rear_tires = [i for i in state.instances if i.id.startswith("rear-tire-")]
    measured_wb_l = 0.0
    if len(front_tires) == 2 and len(rear_tires) == 2:
        fx = float(np.mean([i.position[0] for i in front_tires]))
        rx = float(np.mean([i.position[0] for i in rear_tires]))
        measured_wb_l = abs(fx - rx) / 8.0
        wb_err = abs(measured_wb_l - state.goal.wheelbase_l)
        wb_score = float(np.exp(-wb_err / 1.5))
        ty = [i.position[1] for i in front_tires + rear_tires]
        level_score = 1.0 if (max(ty) - min(ty)) < 0.05 else 0.0
        r_spec = 0.80 * wb_score + 0.20 * level_score
    else:
        r_spec = 0.0
        notes.append("missing_wheels")

    # 3. Drivetrain functionality (meshing 2L gear reduction)
    if state.goal.drive_mode == "gear_rear":
        if state.meta.get("gear_meshed"):
            r_drive = 1.0
        elif state.meta.get("gear_input_hole") is not None:
            r_drive = 0.25
            notes.append("gear_unmeshed")
        else:
            r_drive = 0.0
            notes.append("missing_gear")
    else:
        r_drive = 1.0 if state.meta.get("gear_input_hole") is None else 0.5

    # 4. 3-View Silhouette IoU (Side X-Y, Top X-Z, Front Z-Y visual resemblance!)
    sil = _get_silhouette_scorer(catalog, collision)
    r_sil, _, _, _ = sil.score_3view_iou(state.instances, state.goal.vehicle_type)

    # 5. Full Twin-Deck Vehicle Completeness
    kinds = {a.kind for a in state.action_history}
    is_z24 = abs(state.goal.rail_z_mm - 24.0) < 0.1
    has_wheels = len(front_tires) == 2 and len(rear_tires) == 2
    if state.goal.twin_deck and is_z24:
        if state.goal.vehicle_type == "offroad":
            r_comp = (
                (0.15 if has_wheels else 0.0)
                + (0.15 if has_upper else 0.0)
                + (0.15 if "MOUNT_WHEEL_ARCHES" in kinds else 0.0)
                + (0.15 if "MOUNT_CANOPY" in kinds else 0.0)
                + (0.12 if "MOUNT_SCULPTED_HOOD" in kinds else 0.0)
                + (0.10 if "MOUNT_FRONT_NOSE_SPLITTER" in kinds else 0.0)
                + (0.10 if "MOUNT_ROLLBAR" in kinds else 0.0)
                + (0.08 if "ADD_SIDE_SKIRTS" in kinds else 0.0)
            )
        else:
            r_comp = (
                (0.15 if has_wheels else 0.0)
                + (0.13 if has_upper else 0.0)
                + (0.14 if "MOUNT_WHEEL_ARCHES" in kinds else 0.0)
                + (0.14 if "MOUNT_CANOPY" in kinds else 0.0)
                + (0.12 if "MOUNT_SCULPTED_HOOD" in kinds else 0.0)
                + (0.10 if "MOUNT_FRONT_NOSE_SPLITTER" in kinds else 0.0)
                + (0.10 if "MOUNT_REAR_ENGINE_DECK" in kinds else 0.0)
                + (0.07 if "MOUNT_REAR_WING" in kinds else 0.0)
                + (0.05 if "ADD_SIDE_SKIRTS" in kinds else 0.0)
            )
    else:
        r_comp = (
            (0.30 if has_wheels else 0.0)
            + (0.25 if "MOUNT_SYMMETRIC_SIDE_PANELS" in kinds else 0.0)
            + (0.20 if ("MOUNT_FRONT_HEADLIGHTS" in kinds or "MOUNT_FRONT_NOSE_SPLITTER" in kinds) else 0.0)
            + (0.25 if ("MOUNT_REAR_WING" in kinds or "MOUNT_ROLLBAR" in kinds) else 0.0)
        )

    # 6. Parsimony (clean 80-160 part builds)
    n_parts = len(state.instances)
    r_pars = 1.0 if n_parts <= 165 else max(0.3, 1.0 - (n_parts - 165) / 100.0)

    total = (
        0.18 * r_struct
        + 0.24 * r_spec
        + 0.16 * r_drive
        + 0.16 * r_sil
        + 0.20 * r_comp
        + 0.06 * r_pars
    )
    return RewardBreakdown(
        valid=True,
        total=float(total),
        structural=float(r_struct),
        spec_fit=float(r_spec),
        drivetrain=float(r_drive),
        silhouette_iou=float(r_sil),
        completeness=float(r_comp),
        parsimony=float(r_pars),
        measured_wheelbase_l=measured_wb_l,
        part_count=n_parts,
        notes=tuple(notes),
    )
