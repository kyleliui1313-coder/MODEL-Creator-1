"""4-Stage Headless Assembly Environment (100-150+ part Twin-Deck capable, O(1) snapshot).

Stages:
  0: chassis       -> Lower twin rails, optional twin-deck upper rails + side skirts, cross-braces
  1: drivetrain    -> 2L-pitch meshing input spur gear stage (couples with Stage 2 rear axle!)
  2: running_gear  -> Front & rear axles + retention bushes + driven meshing gear + wheels/tires
  3: bodywork      -> 4-corner wheel arches, front splitter+headlights, 5-wide sculpted hood,
                      4-point canopy, rear engine deck & louvers, rear wing + LED taillight bar, rollbar
  4: done          -> Terminal state ready for 3-View Silhouette + Structural Reward & L2 export
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .catalog import PartCatalog
from .collision_fast import FastCollisionChecker
from .exporter import build_tcs_document
from .geometry import Mate, PartInstance, free_ports, validate_interfaces
from .macro_actions import (
    BEAM_HOLES,
    GEAR_PAIRS_2L,
    WHEEL_KITS,
    ExpansionResult,
    MacroAction,
    expand_macro_action,
)

STAGES = ("chassis", "drivetrain", "running_gear", "bodywork", "done")
STAGE_TO_IDX = {s: i for i, s in enumerate(STAGES)}

VEHICLE_TYPES = ("formula", "gt", "offroad", "kart")
VEHICLE_TYPE_TO_IDX = {v: i for i, v in enumerate(VEHICLE_TYPES)}


@dataclass
class GoalSpec:
    vehicle_type: str = "gt"  # formula | gt | offroad | kart
    wheelbase_l: int = 12  # hole distance between front & rear axles (6..14)
    track_width_l: int = 7  # odd in [5, 9] (7 -> rails at Z = ±24 mm)
    chassis_height_l: int = 3  # Y = chassis_height_l * 8 mm
    drive_mode: str = "gear_rear"  # freewheel | gear_rear
    twin_deck: bool = True  # Enable 100-150+ part twin-deck full bodywork builds!
    color_scheme: Dict[str, str] = field(
        default_factory=lambda: {
            "chassis": "#242930",
            "primary": "#c82428",
            "accent": "#c8cfd6",
            "canopy": "#2a3b4c",
            "lamp": "#eceff2",
        }
    )
    inventory: Optional[Dict[str, int]] = None

    def validate(self) -> List[str]:
        errs: List[str] = []
        if self.vehicle_type not in VEHICLE_TYPES:
            errs.append(f"Unsupported vehicle_type: {self.vehicle_type}")
        if not (6 <= self.wheelbase_l <= 14):
            errs.append(f"wheelbase_l must be in [6, 14], got {self.wheelbase_l}")
        if not (5 <= self.track_width_l <= 9) or (self.track_width_l % 2 == 0):
            errs.append(f"track_width_l must be odd in [5, 9], got {self.track_width_l}")
        if not (2 <= self.chassis_height_l <= 6):
            errs.append(f"chassis_height_l must be in [2, 6], got {self.chassis_height_l}")
        if self.drive_mode not in ("freewheel", "gear_rear"):
            errs.append(f"Unsupported drive_mode: {self.drive_mode}")
        return errs

    @property
    def rail_z_mm(self) -> float:
        return (self.track_width_l - 1) * 4.0

    @property
    def chassis_y_mm(self) -> float:
        return self.chassis_height_l * 8.0

    @property
    def wheel_kit(self) -> str:
        if self.vehicle_type == "offroad":
            return "offroad"
        if self.vehicle_type == "kart":
            return "kart"
        return "f1"

    @property
    def preferred_canopy(self) -> str:
        return "tcx-std-bd-cnp-cb5" if self.vehicle_type == "offroad" else "tcx-std-bd-cnp-gt5"

    @property
    def preferred_arch(self) -> str:
        return "tcx-std-bd-arch-ol" if self.vehicle_type == "offroad" else "tcx-std-bd-arch-sm"


@dataclass
class EnvState:
    goal: GoalSpec
    stage_idx: int
    step_idx: int
    instances: List[PartInstance]
    connections: List[Mate]
    meta: Dict[str, Any]
    remaining_inventory: Optional[Dict[str, int]]
    action_history: List[MacroAction]


class AssemblyEnv:
    """Deterministic 4-stage Headless Assembly Environment for 100-150+ part builds."""

    def __init__(
        self,
        catalog: Optional[PartCatalog] = None,
        collision: Optional[FastCollisionChecker] = None,
    ) -> None:
        self.catalog = catalog or PartCatalog(include_ldraw=False)
        self.collision = collision or FastCollisionChecker(self.catalog)
        self.state: Optional[EnvState] = None

    def reset(self, goal: GoalSpec) -> EnvState:
        errs = goal.validate()
        if errs:
            raise ValueError("GoalSpec lint failed: " + "; ".join(errs))
        self.state = EnvState(
            goal=goal,
            stage_idx=0,
            step_idx=0,
            instances=[],
            connections=[],
            meta={"wheel_holes": [], "gear_meshed": False, "has_upper_rails": False},
            remaining_inventory=dict(goal.inventory) if goal.inventory is not None else None,
            action_history=[],
        )
        return self.state

    def snapshot(self) -> EnvState:
        assert self.state is not None
        return copy.deepcopy(self.state)

    def restore(self, snap: EnvState) -> None:
        self.state = copy.deepcopy(snap)

    @property
    def stage_name(self) -> str:
        assert self.state is not None
        return STAGES[self.state.stage_idx]

    @property
    def done(self) -> bool:
        assert self.state is not None
        return self.stage_name == "done"

    def _free_rail_hole_indices(self, deck: str = "lower") -> List[int]:
        assert self.state is not None
        st = self.state
        rl_id = st.meta.get("upper_rail_l_id" if deck == "upper" else "rail_l_id")
        rr_id = st.meta.get("upper_rail_r_id" if deck == "upper" else "rail_r_id")
        if not rl_id or not rr_id:
            return []
        by_id = {i.id: i for i in st.instances}
        if rl_id not in by_id or rr_id not in by_id:
            return []
        rl, rr = by_id[rl_id], by_id[rr_id]
        free_l = {p.group for p in free_ports(rl, by_id, st.connections, self.catalog.ports_lookup)}
        free_r = {p.group for p in free_ports(rr, by_id, st.connections, self.catalog.ports_lookup)}
        both_free = free_l & free_r
        indices = []
        for g in both_free:
            if g.startswith("hole-"):
                try:
                    indices.append(int(g.split("-")[1]))
                except ValueError:
                    pass
        return sorted(indices)

    def _hole_world_x(self, hole_idx: int) -> float:
        assert self.state is not None
        n = int(self.state.meta.get("beam_holes", 15))
        return ((n - 1) * 0.5 - hole_idx) * 8.0

    def _inventory_allows(self, used: Dict[str, int]) -> bool:
        assert self.state is not None
        inv = self.state.remaining_inventory
        if inv is None:
            return True
        return all(inv.get(pid, 0) >= cnt for pid, cnt in used.items())

    def _validate_candidate(self, action: MacroAction) -> Optional[ExpansionResult]:
        assert self.state is not None
        st = self.state
        exp = expand_macro_action(
            action=action,
            instances=st.instances,
            connections=st.connections,
            meta=st.meta,
            catalog=self.catalog,
            colors=st.goal.color_scheme,
            step_idx=st.step_idx,
        )
        if exp is None:
            return None
        if not self._inventory_allows(exp.used_parts):
            return None
        if not exp.new_instances:
            return exp

        all_insts = st.instances + exp.new_instances
        all_conns = st.connections + exp.new_connections
        if validate_interfaces(all_insts, all_conns, self.catalog.ports_lookup):
            return None

        new_ids = {i.id for i in exp.new_instances}
        if self.collision.find_collisions(all_insts, all_conns, new_instance_ids=new_ids):
            return None
        return exp

    def legal_actions(self) -> List[MacroAction]:
        """Generate all L1-verified legal MacroActions for the current stage."""
        assert self.state is not None
        st = self.state
        stage = self.stage_name
        raw_candidates: List[MacroAction] = []

        if stage == "done":
            return []

        if stage == "chassis":
            if not st.instances:
                for beam_id in ("tcx-std-bm-11", "tcx-std-bm-13", "tcx-std-bm-15"):
                    n = BEAM_HOLES[beam_id]
                    if n < st.goal.wheelbase_l + 3:
                        continue
                    mid = n // 2
                    raw_candidates.append(
                        MacroAction(
                            kind="INIT_TWIN_RAILS",
                            params=(
                                ("beam_id", beam_id),
                                ("rail_z", st.goal.rail_z_mm),
                                ("y", st.goal.chassis_y_mm),
                                ("tie_hole", mid),
                            ),
                            primary_part_id=beam_id,
                            est_part_count=3,
                            closes_loop=True,
                            target_xyz=(0.0, st.goal.chassis_y_mm, 0.0),
                        )
                    )
            else:
                free_holes = self._free_rail_hole_indices("lower")
                target_front_x = st.goal.wheelbase_l * 4.0
                target_rear_x = -st.goal.wheelbase_l * 4.0
                cross_count = sum(1 for a in st.action_history if a.kind in ("INIT_TWIN_RAILS", "BRIDGE_CROSS_AXLE"))
                done_kinds = {a.kind for a in st.action_history}

                # Twin-deck upper body rails (14 parts) -> unlocks 110-150+ part full vehicles!
                if st.goal.twin_deck and not st.meta.get("has_upper_rails") and int(st.meta.get("beam_holes", 0)) >= 13:
                    mid = int(st.meta["beam_holes"]) // 2
                    for pf, pr in [(mid - 1, mid + 1)]:
                        if pf in free_holes and pr in free_holes:
                            raw_candidates.append(
                                MacroAction(
                                    kind="ADD_UPPER_BODY_RAILS",
                                    params=(("post_f", pf), ("post_r", pr)),
                                    primary_part_id=str(st.meta["beam_id"]),
                                    est_part_count=14,
                                    closes_loop=True,
                                    target_xyz=(0.0, st.goal.chassis_y_mm + 16.0, 0.0),
                                )
                            )

                # Side skirts spanning riser posts (6 parts)
                if st.meta.get("has_upper_rails") and "ADD_SIDE_SKIRTS" not in done_kinds:
                    raw_candidates.append(
                        MacroAction(
                            kind="ADD_SIDE_SKIRTS",
                            params=(),
                            primary_part_id="tcx-std-bm-03",
                            est_part_count=6,
                            closes_loop=True,
                            target_xyz=(0.0, st.goal.chassis_y_mm + 8.0, st.goal.rail_z_mm + 16.0),
                        )
                    )

                # Lower-deck cross-axle braces (keep budget tight so bodywork holes stay open!)
                if cross_count < 3:
                    for h in free_holes:
                        hx = self._hole_world_x(h)
                        near_wheel = min(abs(hx - target_front_x), abs(hx - target_rear_x)) <= 8.5
                        raw_candidates.append(
                            MacroAction(
                                kind="BRIDGE_CROSS_AXLE",
                                params=(("hole_idx", h), ("with_bushes", st.goal.track_width_l >= 7), ("deck", "lower")),
                                primary_part_id=f"tcx-std-ax-{st.goal.track_width_l}l",
                                est_part_count=3 if st.goal.track_width_l >= 7 else 1,
                                closes_loop=True,
                                target_xyz=(hx, st.goal.chassis_y_mm, 0.0),
                                near_wheel_zone=near_wheel,
                            )
                        )

                # Upper-deck cross-axle anti-twist tie (3 parts)
                if st.meta.get("has_upper_rails") and cross_count < 4:
                    upper_free = self._free_rail_hole_indices("upper")
                    for h in upper_free:
                        if 6 <= h <= 8:
                            hx = self._hole_world_x(h)
                            raw_candidates.append(
                                MacroAction(
                                    kind="BRIDGE_CROSS_AXLE",
                                    params=(("hole_idx", h), ("with_bushes", st.goal.track_width_l >= 7), ("deck", "upper")),
                                    primary_part_id=f"tcx-std-ax-{st.goal.track_width_l}l",
                                    est_part_count=3,
                                    closes_loop=True,
                                    target_xyz=(hx, st.goal.chassis_y_mm + 16.0, 0.0),
                                )
                            )

                if cross_count >= 2 or st.meta.get("has_upper_rails"):
                    raw_candidates.append(MacroAction(kind="FINISH_STAGE"))

        elif stage == "drivetrain":
            has_gear = st.meta.get("gear_input_hole") is not None
            if st.goal.drive_mode == "gear_rear" and not has_gear:
                free_holes = self._free_rail_hole_indices("lower")
                n = int(st.meta["beam_holes"])
                mid = (n - 1) * 0.5
                for h in free_holes:
                    if h >= mid:
                        for ratio_key in ("3to1", "1to1"):
                            in_gear_id = GEAR_PAIRS_2L[ratio_key][0]
                            raw_candidates.append(
                                MacroAction(
                                    kind="INSTALL_GEAR_INPUT",
                                    params=(("hole_idx", h), ("ratio", ratio_key)),
                                    primary_part_id=in_gear_id,
                                    est_part_count=4,
                                    closes_loop=True,
                                    target_xyz=(self._hole_world_x(h), st.goal.chassis_y_mm, 0.0),
                                )
                            )
            raw_candidates.append(MacroAction(kind="FINISH_STAGE"))

        elif stage == "running_gear":
            free_holes = self._free_rail_hole_indices("lower")
            wheel_holes = list(st.meta.get("wheel_holes", []))
            tags_done = {t for t, _, _ in wheel_holes}
            kit = st.goal.wheel_kit
            axle_l = st.goal.track_width_l + (9 if kit == "offroad" else 7)
            axle_id = f"tcx-std-ax-{min(16, axle_l)}l"
            if axle_id not in self.catalog.parts:
                axle_id = "tcx-std-ax-14l"
            rim_id, _, _ = WHEEL_KITS[kit]
            n = int(st.meta["beam_holes"])
            mid = (n - 1) * 0.5

            if "front" not in tags_done:
                for h in free_holes:
                    if h < mid - 1.5:
                        raw_candidates.append(
                            MacroAction(
                                kind="MOUNT_AXLE_WHEEL_SET",
                                params=(
                                    ("hole_idx", h),
                                    ("wheel_kit", kit),
                                    ("axle_id", axle_id),
                                    ("tag", "front"),
                                ),
                                primary_part_id=rim_id,
                                est_part_count=7,
                                closes_loop=True,
                                target_xyz=(self._hole_world_x(h), st.goal.chassis_y_mm, 0.0),
                                near_wheel_zone=True,
                            )
                        )
            elif "rear" not in tags_done:
                for h in free_holes:
                    if h > mid + 1.5:
                        raw_candidates.append(
                            MacroAction(
                                kind="MOUNT_AXLE_WHEEL_SET",
                                params=(
                                    ("hole_idx", h),
                                    ("wheel_kit", kit),
                                    ("axle_id", axle_id),
                                    ("tag", "rear"),
                                ),
                                primary_part_id=rim_id,
                                est_part_count=8,
                                closes_loop=True,
                                target_xyz=(self._hole_world_x(h), st.goal.chassis_y_mm, 0.0),
                                near_wheel_zone=True,
                            )
                        )
            else:
                raw_candidates.append(MacroAction(kind="FINISH_STAGE"))

        elif stage == "bodywork":
            lower_free = self._free_rail_hole_indices("lower")
            upper_free = self._free_rail_hole_indices("upper")
            has_upper = bool(st.meta.get("has_upper_rails"))
            done_kinds = {a.kind for a in st.action_history}
            is_z24 = abs(st.goal.rail_z_mm - 24.0) < 0.1

            # 1. 4-Corner Wheel Arches on upper rails (8 parts), aligned +3/-3 holes from mounted wheels
            if has_upper and "MOUNT_WHEEL_ARCHES" not in done_kinds:
                arch_id = st.goal.preferred_arch
                wh = dict((t, h) for t, h, _ in st.meta.get("wheel_holes", []))
                arch_pairs = [(4, 10), (3, 11)]
                if "front" in wh and "rear" in wh:
                    pair_dyn = (wh["front"] + 3, wh["rear"] - 3)
                    if pair_dyn not in arch_pairs and pair_dyn[0] < pair_dyn[1]:
                        arch_pairs.insert(0, pair_dyn)
                for hf, hr in arch_pairs:
                    if hf in upper_free and hr in upper_free:
                        raw_candidates.append(
                            MacroAction(
                                kind="MOUNT_WHEEL_ARCHES",
                                params=(("arch_id", arch_id), ("hole_f", hf), ("hole_r", hr)),
                                primary_part_id=arch_id,
                                est_part_count=8,
                                closes_loop=False,
                                target_xyz=(0.0, st.goal.chassis_y_mm + 16.0, st.goal.rail_z_mm + 16.0),
                            )
                        )

            # 2. Front Nose Splitter + Twin Headlights (9 parts)
            if is_z24 and "MOUNT_FRONT_NOSE_SPLITTER" not in done_kinds and "MOUNT_FRONT_HEADLIGHTS" not in done_kinds:
                deck = "upper" if (has_upper and st.goal.vehicle_type == "offroad") else "lower"
                pool = upper_free if deck == "upper" else lower_free
                if 0 in pool:
                    raw_candidates.append(
                        MacroAction(
                            kind="MOUNT_FRONT_NOSE_SPLITTER",
                            params=(("hole_idx", 0), ("deck", deck)),
                            primary_part_id="tcx-std-bm-07",
                            est_part_count=9,
                            closes_loop=True,
                            target_xyz=(self._hole_world_x(0) + 8.0, st.goal.chassis_y_mm + (16.0 if deck == "upper" else 0.0), 0.0),
                        )
                    )

            # 3. 5-Wide Sculpted Sloped Hood (13 parts)
            if is_z24 and "MOUNT_SCULPTED_HOOD" not in done_kinds:
                deck = "upper" if (has_upper and st.goal.vehicle_type == "offroad") else "lower"
                pool = upper_free if deck == "upper" else lower_free
                for h in (2, 3):
                    if h in pool:
                        raw_candidates.append(
                            MacroAction(
                                kind="MOUNT_SCULPTED_HOOD",
                                params=(("hole_idx", h), ("deck", deck), ("style", st.goal.vehicle_type)),
                                primary_part_id="tcx-std-bd-bow-4x1",
                                est_part_count=13,
                                closes_loop=True,
                                target_xyz=(self._hole_world_x(h), st.goal.chassis_y_mm + (24.0 if deck == "upper" else 16.0), 0.0),
                            )
                        )

            # 4. 4-Point Cockpit Canopy (9 parts, on upper deck when available else lower deck!)
            if is_z24 and "MOUNT_CANOPY" not in done_kinds:
                cnp_id = st.goal.preferred_canopy
                deck = "upper" if has_upper else "lower"
                pool = upper_free if has_upper else lower_free
                for h in pool:
                    if (h + 4) in pool:
                        hx = 0.5 * (self._hole_world_x(h) + self._hole_world_x(h + 4))
                        raw_candidates.append(
                            MacroAction(
                                kind="MOUNT_CANOPY",
                                params=(("canopy_id", cnp_id), ("hole_f", h), ("deck", deck)),
                                primary_part_id=cnp_id,
                                est_part_count=9,
                                closes_loop=True,
                                target_xyz=(hx, st.goal.chassis_y_mm + (32.0 if has_upper else 16.0), 0.0),
                            )
                        )

            # 5. Rear Engine Deck & Radiator Louvers (13 parts, sits on upper rail above 24t gear!)
            if is_z24 and "MOUNT_REAR_ENGINE_DECK" not in done_kinds:
                deck = "upper" if has_upper else "lower"
                pool = upper_free if has_upper else lower_free
                for h in (11, 12):
                    if h in pool:
                        raw_candidates.append(
                            MacroAction(
                                kind="MOUNT_REAR_ENGINE_DECK",
                                params=(("hole_idx", h), ("deck", deck)),
                                primary_part_id="tcx-std-bd-grl-3x1",
                                est_part_count=13,
                                closes_loop=True,
                                target_xyz=(self._hole_world_x(h), st.goal.chassis_y_mm + (32.0 if has_upper else 16.0), 0.0),
                            )
                        )

            # 6. Symmetric Side Panels (6 parts, used when single-deck / kart / formula)
            if not has_upper and "MOUNT_SYMMETRIC_SIDE_PANELS" not in done_kinds:
                panel_id = "tcx-std-bd-flt-5x1" if st.goal.vehicle_type == "offroad" else "tcx-std-bd-crv-5x1"
                if panel_id in self.catalog.parts:
                    for h in lower_free:
                        if (h + 4) in lower_free:
                            hx = 0.5 * (self._hole_world_x(h) + self._hole_world_x(h + 4))
                            raw_candidates.append(
                                MacroAction(
                                    kind="MOUNT_SYMMETRIC_SIDE_PANELS",
                                    params=(("panel_id", panel_id), ("hole_a", h), ("hole_b", h + 4)),
                                    primary_part_id=panel_id,
                                    est_part_count=6,
                                    closes_loop=True,
                                    target_xyz=(hx, st.goal.chassis_y_mm, st.goal.rail_z_mm + 8.0),
                                )
                            )

            # 7. Compact Front Headlights (fallback when track_width_l < 7 or splitter not mounted)
            if "MOUNT_FRONT_HEADLIGHTS" not in done_kinds and "MOUNT_FRONT_NOSE_SPLITTER" not in done_kinds and lower_free:
                for h in lower_free[:2]:
                    raw_candidates.append(
                        MacroAction(
                            kind="MOUNT_FRONT_HEADLIGHTS",
                            params=(("hole_idx", h),),
                            primary_part_id="tcx-std-bd-lamp-r",
                            est_part_count=6,
                            closes_loop=False,
                            target_xyz=(self._hole_world_x(h) + 8.0, st.goal.chassis_y_mm, 0.0),
                        )
                    )

            # 8. Tubular Rollbar (5 parts)
            if is_z24 and "MOUNT_ROLLBAR" not in done_kinds:
                deck = "upper" if has_upper else "lower"
                pool = upper_free if has_upper else lower_free
                for h in pool:
                    if self._hole_world_x(h) <= -16.0:
                        raw_candidates.append(
                            MacroAction(
                                kind="MOUNT_ROLLBAR",
                                params=(("hole_idx", h), ("deck", deck)),
                                primary_part_id="tcx-std-su-rb5",
                                est_part_count=5,
                                closes_loop=True,
                                target_xyz=(self._hole_world_x(h), st.goal.chassis_y_mm + (32.0 if has_upper else 24.0), 0.0),
                            )
                        )

            # 9. Rear Wing + optional integrated LED Taillight Bar (15 parts when twin-deck GT!)
            wing_id = "tcx-std-bd-wng-11l" if st.goal.track_width_l >= 7 else "tcx-std-bd-wng-9l"
            if "MOUNT_REAR_WING" not in done_kinds and wing_id in self.catalog.parts:
                for h in lower_free[-2:]:
                    with_tl = is_z24 and has_upper and st.goal.vehicle_type != "offroad"
                    pylon_id = "tcx-std-bm-06" if has_upper else "tcx-std-bm-05"
                    raw_candidates.append(
                        MacroAction(
                            kind="MOUNT_REAR_WING",
                            params=(("wing_id", wing_id), ("pylon_id", pylon_id), ("hole_idx", h), ("with_taillight", with_tl)),
                            primary_part_id=wing_id,
                            est_part_count=15 if with_tl else 7,
                            closes_loop=True,
                            target_xyz=(self._hole_world_x(h), st.goal.chassis_y_mm + (40.0 if has_upper else 32.0), 0.0),
                        )
                    )

            raw_candidates.append(MacroAction(kind="FINISH_STAGE"))

        legal: List[MacroAction] = []
        for cand in raw_candidates:
            if self._validate_candidate(cand) is not None:
                legal.append(cand)
        return legal

    def step(self, action: MacroAction) -> Tuple[EnvState, bool]:
        assert self.state is not None
        exp = self._validate_candidate(action)
        if exp is None:
            raise ValueError(f"Illegal macro action: {action}")
        st = self.state
        if action.kind == "FINISH_STAGE":
            st.stage_idx = min(st.stage_idx + 1, len(STAGES) - 1)
        else:
            st.instances.extend(exp.new_instances)
            st.connections.extend(exp.new_connections)
            st.meta.update(exp.meta_updates)
            if st.remaining_inventory is not None:
                for pid, cnt in exp.used_parts.items():
                    st.remaining_inventory[pid] = st.remaining_inventory.get(pid, 0) - cnt
        st.action_history.append(action)
        st.step_idx += 1
        return st, self.done

    def export_tcs_document(self, name: Optional[str] = None) -> Dict[str, Any]:
        assert self.state is not None
        st = self.state
        title = name or f"ModelCreator-{st.goal.vehicle_type.upper()}-WB{st.goal.wheelbase_l}L"
        return build_tcs_document(title, st.instances, st.connections)
