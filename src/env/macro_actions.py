"""Hierarchical Macro Actions (18 structural primitives) for 100-150+ part Twin-Deck vehicles.

Supports 4-stage builds (chassis -> drivetrain -> running_gear -> bodywork) with:
  - Twin-deck upper + lower 15L rails (doubles mounting capacity to 30 hole pairs!)
  - Side skirt sill beams, 4-corner flared wheel arches, front nose splitter + headlights,
    5-wide sculpted sloped hood, upper-deck 4-point canopy, rear engine deck with radiator
    louvers, rear GT wing + integrated LED taillight bar, rollbar, exhausts, and side panels.
  - True 2L-pitch meshing spur gear drivetrain (22.5/11.25 deg half-tooth phasing) + retention bushes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .catalog import PART_GEOM_FEAT_DIM, PartCatalog
from .geometry import (
    Endpoint,
    Mate,
    PartInstance,
    compatible,
    mate_error,
    mating_world,
    port_world,
    shaft_length,
    solve_mate,
)

MACRO_KINDS = [
    "INIT_TWIN_RAILS",
    "ADD_UPPER_BODY_RAILS",
    "ADD_SIDE_SKIRTS",
    "BRIDGE_CROSS_AXLE",
    "ADD_SYMMETRIC_SIDE_BEAM",
    "INSTALL_GEAR_INPUT",
    "MOUNT_AXLE_WHEEL_SET",
    "MOUNT_WHEEL_ARCHES",
    "MOUNT_FRONT_NOSE_SPLITTER",
    "MOUNT_SCULPTED_HOOD",
    "MOUNT_CANOPY",
    "MOUNT_REAR_ENGINE_DECK",
    "MOUNT_SYMMETRIC_SIDE_PANELS",
    "MOUNT_FRONT_HEADLIGHTS",
    "MOUNT_REAR_EXHAUSTS",
    "MOUNT_ROLLBAR",
    "MOUNT_REAR_WING",
    "FINISH_STAGE",
]
MACRO_KIND_TO_IDX = {k: i for i, k in enumerate(MACRO_KINDS)}

# Action feature vector dim:
# 18 macro kind one-hot + 32 primary part geom features + 14 spatial/goal-alignment features = 64
ACTION_FEAT_DIM = len(MACRO_KINDS) + PART_GEOM_FEAT_DIM + 14

BEAM_HOLES: Dict[str, int] = {
    "tcx-std-bm-03": 3,
    "tcx-std-bm-04": 4,
    "tcx-std-bm-05": 5,
    "tcx-std-bm-06": 6,
    "tcx-std-bm-07": 7,
    "tcx-std-bm-09": 9,
    "tcx-std-bm-11": 11,
    "tcx-std-bm-13": 13,
    "tcx-std-bm-15": 15,
}

WHEEL_KITS: Dict[str, Tuple[str, str, float]] = {
    "f1": ("tcx-std-wh-f1", "tcx-std-tr-f1", 21.5),
    "kart": ("tcx-std-wh-kart", "tcx-std-tr-kart", 15.0),
    "offroad": ("tcx-std-wh-off", "tcx-std-tr-off", 28.0),
}

GEAR_PAIRS_2L: Dict[str, Tuple[str, str]] = {
    "3to1": ("tcx-std-gr-8t", "tcx-std-gr-24t"),
    "1to1": ("tcx-std-gr-16t", "tcx-std-gr-16t"),
}


@dataclass(frozen=True)
class MacroAction:
    kind: str
    params: Tuple[Tuple[str, object], ...] = ()
    primary_part_id: Optional[str] = None
    est_part_count: int = 0
    closes_loop: bool = False
    target_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    near_wheel_zone: bool = False

    def param_dict(self) -> Dict[str, object]:
        return dict(self.params)

    def to_feature_vector(self, catalog: PartCatalog, goal_wheelbase_mm: float, goal_track_mm: float) -> np.ndarray:
        vec = np.zeros(ACTION_FEAT_DIM, dtype=np.float32)
        vec[MACRO_KIND_TO_IDX[self.kind]] = 1.0
        offset = len(MACRO_KINDS)
        if self.primary_part_id and self.primary_part_id in catalog.parts:
            vec[offset : offset + PART_GEOM_FEAT_DIM] = catalog.parts[self.primary_part_id].geom_features
        tail = offset + PART_GEOM_FEAT_DIM
        fx = goal_wheelbase_mm * 0.5
        rx = -goal_wheelbase_mm * 0.5
        gx = rx + 16.0
        tx = self.target_xyz[0]
        vec[tail + 0] = tx / 100.0
        vec[tail + 1] = self.target_xyz[1] / 100.0
        vec[tail + 2] = self.target_xyz[2] / 100.0
        vec[tail + 3] = min(self.est_part_count, 20) / 20.0
        vec[tail + 4] = 1.0 if self.closes_loop else 0.0
        vec[tail + 5] = 1.0 if self.near_wheel_zone else 0.0
        vec[tail + 6] = (tx - fx) / 40.0
        vec[tail + 7] = (tx - rx) / 40.0
        vec[tail + 8] = (tx - gx) / 40.0
        vec[tail + 9] = 1.0 if abs(tx - fx) < 1.0 else 0.0
        vec[tail + 10] = 1.0 if abs(tx - rx) < 1.0 else 0.0
        vec[tail + 11] = 1.0 if abs(tx - gx) < 1.0 else 0.0
        vec[tail + 12] = abs(self.target_xyz[2]) / max(goal_track_mm * 0.5, 16.0)
        vec[tail + 13] = 1.0 if self.kind != "FINISH_STAGE" else 0.0
        return vec


@dataclass
class ExpansionResult:
    new_instances: List[PartInstance] = field(default_factory=list)
    new_connections: List[Mate] = field(default_factory=list)
    used_parts: Dict[str, int] = field(default_factory=dict)
    meta_updates: Dict[str, object] = field(default_factory=dict)


def _add_part_count(counts: Dict[str, int], part_id: str) -> None:
    counts[part_id] = counts.get(part_id, 0) + 1


def _solve_axle_slide_for_target_hole(
    axle_part_id: str,
    axle_inst: PartInstance,
    hole_inst: PartInstance,
    hole_port_id: str,
    catalog: PartCatalog,
) -> Optional[Tuple[str, float]]:
    hp = catalog.ports_lookup[hole_inst.part_id][hole_port_id]
    _, h_norm, _ = port_world(hp, hole_inst)
    if shaft_length(axle_part_id) is None:
        return None
    by_id = {axle_inst.id: axle_inst, hole_inst.id: hole_inst}
    for ap in catalog.ports_for(axle_part_id):
        if not compatible(ap, hp):
            continue
        _, a_norm, _ = port_world(ap, axle_inst)
        if float(np.dot(a_norm, h_norm)) > -0.999:
            continue
        a_anchor = mating_world(ap, axle_inst)
        h_anchor = mating_world(hp, hole_inst)
        delta = h_anchor - a_anchor
        slide = float(np.dot(delta, a_norm))
        residual = float(np.linalg.norm(delta - a_norm * slide))
        if residual > 0.02:
            continue
        test_mate = Mate(
            id="__probe",
            a=Endpoint(axle_inst.id, ap.id),
            b=Endpoint(hole_inst.id, hole_port_id),
            slide=round(slide, 6),
        )
        try:
            dist, dot, phase = mate_error(test_mate, by_id, catalog.ports_lookup)
            if dist <= 0.02 and dot <= -0.999 and phase <= 0.001:
                return ap.id, round(slide, 6)
        except Exception:
            continue
    return None


def _solve_part_on_axle_at_z(
    part_id: str,
    bore_port_id: str,
    axle_inst: PartInstance,
    target_z: float,
    catalog: PartCatalog,
) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float], str, float]]:
    ax_p0 = catalog.ports_lookup[axle_inst.part_id]["axle-0"]
    bp = catalog.ports_lookup[part_id][bore_port_id]
    p0, _ = solve_mate(bp, ax_p0, axle_inst, twist_degrees=0.0, slide=0.0)
    p1, _ = solve_mate(bp, ax_p0, axle_inst, twist_degrees=0.0, slide=-1.0)
    dz_per_slide = p0[2] - p1[2]
    if abs(dz_per_slide) < 0.5:
        return None
    slide = round((target_z - p0[2]) / dz_per_slide, 6)
    pos, rot = solve_mate(bp, ax_p0, axle_inst, twist_degrees=0.0, slide=slide)
    return pos, rot, "axle-0", slide


def _select_flush_tie_axle(rail_z_mm: float) -> Optional[str]:
    need_l = int(round((2.0 * rail_z_mm) / 8.0)) + 1
    part_id = f"tcx-std-ax-{need_l}l"
    return part_id if shaft_length(part_id) is not None else None


def expand_macro_action(
    action: MacroAction,
    instances: Sequence[PartInstance],
    connections: Sequence[Mate],
    meta: Dict[str, object],
    catalog: PartCatalog,
    colors: Dict[str, str],
    step_idx: int,
) -> Optional[ExpansionResult]:
    """Deterministically expand any of the 18 MacroActions into atomic PartInstances + Mates."""
    p = action.param_dict()
    by_id: Dict[str, PartInstance] = {i.id: i for i in instances}
    res = ExpansionResult()
    prefix = f"s{step_idx}"
    chassis_color = colors.get("chassis", "#242930")
    primary_color = colors.get("primary", "#c82428")
    accent_color = colors.get("accent", "#c8cfd6")
    canopy_color = colors.get("canopy", "#2a3b4c")
    lamp_color = colors.get("lamp", "#eceff2")
    tire_color = "#1b1f24"
    pin_color = "#22262c"

    def _add_inst(inst: PartInstance) -> None:
        res.new_instances.append(inst)
        by_id[inst.id] = inst
        _add_part_count(res.used_parts, inst.part_id)

    def _add_mate(
        mate_id: str,
        inst_a: str,
        port_a: str,
        inst_b: str,
        port_b: str,
        slide: Optional[float] = None,
    ) -> bool:
        m = Mate(
            id=mate_id,
            a=Endpoint(inst_a, port_a),
            b=Endpoint(inst_b, port_b),
            slide=slide,
        )
        try:
            dist, dot, phase = mate_error(m, by_id, catalog.ports_lookup)
        except Exception:
            return False
        if dist > 0.02 or dot > -0.999 or phase > 0.001:
            return False
        res.new_connections.append(m)
        return True

    if action.kind == "FINISH_STAGE":
        return res

    # ------------------------------------------------------------------
    # 1. INIT_TWIN_RAILS (3 parts)
    # ------------------------------------------------------------------
    if action.kind == "INIT_TWIN_RAILS":
        beam_id = str(p["beam_id"])
        rail_z = float(p["rail_z"])
        y = float(p["y"])
        tie_hole = int(p["tie_hole"])
        tie_axle_id = _select_flush_tie_axle(rail_z)
        if tie_axle_id is None or tie_axle_id not in catalog.parts:
            return None

        rail_l = PartInstance("chassis-rail-L", beam_id, (0.0, y, -rail_z), (90.0, 90.0, 0.0), chassis_color)
        _add_inst(rail_l)

        ax_p0 = catalog.ports_lookup[tie_axle_id]["axle-0"]
        rl_hole = catalog.ports_lookup[beam_id][f"hole-{tie_hole}-top"]
        ax_pos, ax_rot = solve_mate(ax_p0, rl_hole, rail_l, twist_degrees=0.0, slide=0.0)
        tie_ax = PartInstance(f"{prefix}-tie-ax", tie_axle_id, ax_pos, ax_rot, chassis_color)
        _add_inst(tie_ax)
        if not _add_mate(f"{prefix}-m-l", tie_ax.id, "axle-0", rail_l.id, rl_hole.id):
            return None

        slide_r = -(2.0 * rail_z)
        rr_hole = catalog.ports_lookup[beam_id][f"hole-{tie_hole}-top"]
        rr_pos, rr_rot = solve_mate(rr_hole, ax_p0, tie_ax, twist_degrees=0.0, slide=slide_r)
        rail_r = PartInstance("chassis-rail-R", beam_id, rr_pos, rr_rot, chassis_color)
        _add_inst(rail_r)
        if not _add_mate(f"{prefix}-m-r", rail_r.id, rr_hole.id, tie_ax.id, "axle-0", slide=slide_r):
            return None

        res.meta_updates = {
            "rail_l_id": rail_l.id,
            "rail_r_id": rail_r.id,
            "beam_id": beam_id,
            "beam_holes": BEAM_HOLES[beam_id],
            "rail_z": rail_z,
            "chassis_y": y,
        }
        return res

    # ------------------------------------------------------------------
    # 2. ADD_UPPER_BODY_RAILS (14 parts): Twin-deck upper 15L rails at Y0 + 16 mm!
    #    Matches build-std220-showcase.mjs lines 56-69 (100% L2 verified!)
    # ------------------------------------------------------------------
    if action.kind == "ADD_UPPER_BODY_RAILS":
        post_f = int(p.get("post_f", 6))
        post_r = int(p.get("post_r", 8))
        rail_l = by_id.get(str(meta.get("rail_l_id", "")))
        rail_r = by_id.get(str(meta.get("rail_r_id", "")))
        if rail_l is None or rail_r is None:
            return None
        beam_id = rail_l.part_id
        pin_id = "tcx-std-pn-2l"
        post_id = "tcx-std-bm-03"
        pin_l = catalog.ports_lookup[pin_id]["pin-left"]
        pin_r = catalog.ports_lookup[pin_id]["pin-right"]

        for side, rail, out_face, tw in [("L", rail_l, "bottom", -90.0), ("R", rail_r, "top", 90.0)]:
            rp_f = catalog.ports_lookup[beam_id][f"hole-{post_f}-{out_face}"]
            rp_r = catalog.ports_lookup[beam_id][f"hole-{post_r}-{out_face}"]
            pf_pos, pf_rot = solve_mate(pin_l, rp_f, rail)
            pr_pos, pr_rot = solve_mate(pin_l, rp_r, rail)
            pF = PartInstance(f"post-pf-{side}", pin_id, pf_pos, pf_rot, pin_color)
            pR = PartInstance(f"post-pr-{side}", pin_id, pr_pos, pr_rot, pin_color)
            _add_inst(pF)
            _add_inst(pR)
            if not _add_mate(f"{prefix}-mpf-{side}", pF.id, "pin-left", rail.id, rp_f.id):
                return None
            if not _add_mate(f"{prefix}-mpr-{side}", pR.id, "pin-left", rail.id, rp_r.id):
                return None

            post_h2 = catalog.ports_lookup[post_id]["hole-2-bottom"]
            pf_bpos, pf_brot = solve_mate(post_h2, pin_r, pF, twist_degrees=tw)
            pr_bpos, pr_brot = solve_mate(post_h2, pin_r, pR, twist_degrees=tw)
            postF = PartInstance(f"post-f-{side}", post_id, pf_bpos, pf_brot, primary_color)
            postR = PartInstance(f"post-r-{side}", post_id, pr_bpos, pr_brot, primary_color)
            _add_inst(postF)
            _add_inst(postR)
            if not _add_mate(f"{prefix}-mbf-{side}", postF.id, "hole-2-bottom", pF.id, "pin-right"):
                return None
            if not _add_mate(f"{prefix}-mbr-{side}", postR.id, "hole-2-bottom", pR.id, "pin-right"):
                return None

            post_h0 = catalog.ports_lookup[post_id]["hole-0-bottom"]
            upf_pos, upf_rot = solve_mate(pin_l, post_h0, postF)
            upr_pos, upr_rot = solve_mate(pin_l, post_h0, postR)
            uPinF = PartInstance(f"up-pf-{side}", pin_id, upf_pos, upf_rot, pin_color)
            uPinR = PartInstance(f"up-pr-{side}", pin_id, upr_pos, upr_rot, pin_color)
            _add_inst(uPinF)
            _add_inst(uPinR)
            if not _add_mate(f"{prefix}-mupf-{side}", uPinF.id, "pin-left", postF.id, "hole-0-bottom"):
                return None
            if not _add_mate(f"{prefix}-mupr-{side}", uPinR.id, "pin-left", postR.id, "hole-0-bottom"):
                return None

            ur_f = catalog.ports_lookup[beam_id][f"hole-{post_f}-{out_face}"]
            ur_r = catalog.ports_lookup[beam_id][f"hole-{post_r}-{out_face}"]
            ur_pos, ur_rot = solve_mate(ur_f, pin_r, uPinF, twist_degrees=tw)
            upRail = PartInstance(f"upper-rail-{side}", beam_id, ur_pos, ur_rot, primary_color)
            _add_inst(upRail)
            if not _add_mate(f"{prefix}-murf-{side}", upRail.id, ur_f.id, uPinF.id, "pin-right"):
                return None
            if not _add_mate(f"{prefix}-murr-{side}", upRail.id, ur_r.id, uPinR.id, "pin-right"):
                return None

        res.meta_updates = {
            "upper_rail_l_id": "upper-rail-L",
            "upper_rail_r_id": "upper-rail-R",
            "has_upper_rails": True,
            "post_f": post_f,
            "post_r": post_r,
        }
        return res

    # ------------------------------------------------------------------
    # 3. ADD_SIDE_SKIRTS (6 parts): Sill beams spanning the riser posts at Z = ±40!
    # ------------------------------------------------------------------
    if action.kind == "ADD_SIDE_SKIRTS":
        if not meta.get("has_upper_rails"):
            return None
        pin_id = "tcx-std-pn-2l"
        skirt_id = "tcx-std-bm-03"
        pin_l = catalog.ports_lookup[pin_id]["pin-left"]
        pin_r = catalog.ports_lookup[pin_id]["pin-right"]
        post_h1 = catalog.ports_lookup["tcx-std-bm-03"]["hole-1-top"]

        for side, tw in [("L", -90.0), ("R", 90.0)]:
            postF = by_id.get(f"post-f-{side}")
            postR = by_id.get(f"post-r-{side}")
            if postF is None or postR is None:
                return None
            pf_pos, pf_rot = solve_mate(pin_l, post_h1, postF)
            pr_pos, pr_rot = solve_mate(pin_l, post_h1, postR)
            spF = PartInstance(f"skirt-pf-{side}", pin_id, pf_pos, pf_rot, pin_color)
            spR = PartInstance(f"skirt-pr-{side}", pin_id, pr_pos, pr_rot, pin_color)
            _add_inst(spF)
            _add_inst(spR)
            if not _add_mate(f"{prefix}-mspf-{side}", spF.id, "pin-left", postF.id, "hole-1-top"):
                return None
            if not _add_mate(f"{prefix}-mspr-{side}", spR.id, "pin-left", postR.id, "hole-1-top"):
                return None

            sk_h2 = catalog.ports_lookup[skirt_id]["hole-2-bottom"]
            sk_pos, sk_rot = solve_mate(sk_h2, pin_r, spF, twist_degrees=tw)
            skirt = PartInstance(f"skirt-{side}", skirt_id, sk_pos, sk_rot, primary_color)
            _add_inst(skirt)
            if not _add_mate(f"{prefix}-mskf-{side}", skirt.id, "hole-2-bottom", spF.id, "pin-right"):
                return None
            if not _add_mate(f"{prefix}-mskr-{side}", skirt.id, "hole-0-bottom", spR.id, "pin-right"):
                return None
        return res

    # ------------------------------------------------------------------
    # 4. BRIDGE_CROSS_AXLE (1 or 3 parts, lower or upper deck!)
    # ------------------------------------------------------------------
    if action.kind == "BRIDGE_CROSS_AXLE":
        hole_idx = int(p["hole_idx"])
        with_bushes = bool(p.get("with_bushes", True))
        deck = str(p.get("deck", "lower"))
        rl_key = "upper_rail_l_id" if deck == "upper" else "rail_l_id"
        rr_key = "upper_rail_r_id" if deck == "upper" else "rail_r_id"
        rail_l = by_id.get(str(meta.get(rl_key, "")))
        rail_r = by_id.get(str(meta.get(rr_key, "")))
        if rail_l is None or rail_r is None:
            return None
        rail_z = float(meta["rail_z"])  # type: ignore[arg-type]
        tie_axle_id = _select_flush_tie_axle(rail_z)
        if tie_axle_id is None or tie_axle_id not in catalog.parts:
            return None

        rl_port = catalog.ports_lookup[rail_l.part_id][f"hole-{hole_idx}-top"]
        ax_p0 = catalog.ports_lookup[tie_axle_id]["axle-0"]
        ax_pos, ax_rot = solve_mate(ax_p0, rl_port, rail_l, twist_degrees=0.0, slide=0.0)
        ax = PartInstance(f"{prefix}-cross-ax-{deck}-{hole_idx}", tie_axle_id, ax_pos, ax_rot, chassis_color)
        _add_inst(ax)
        if not _add_mate(f"{prefix}-m-l", ax.id, "axle-0", rail_l.id, rl_port.id):
            return None
        match_r = _solve_axle_slide_for_target_hole(tie_axle_id, ax, rail_r, f"hole-{hole_idx}-top", catalog)
        if match_r is None:
            return None
        ap_r, slide_r = match_r
        if not _add_mate(f"{prefix}-m-r", ax.id, ap_r, rail_r.id, f"hole-{hole_idx}-top", slide=slide_r):
            return None

        if with_bushes and rail_z >= 16.0 and "tcx-std-bs-1l" in catalog.parts:
            bush_z = rail_z - 8.0
            for side_tag, bz in [("L", -bush_z), ("R", +bush_z)]:
                solved = _solve_part_on_axle_at_z("tcx-std-bs-1l", "socket-front", ax, bz, catalog)
                if solved is None:
                    return None
                bpos, brot, b_ap, b_slide = solved
                bush = PartInstance(f"{prefix}-cbush-{side_tag}", "tcx-std-bs-1l", bpos, brot, accent_color)
                _add_inst(bush)
                if not _add_mate(f"{prefix}-mcb-{side_tag}", bush.id, "socket-front", ax.id, b_ap, slide=b_slide):
                    return None
        return res

    # ------------------------------------------------------------------
    # 5. ADD_SYMMETRIC_SIDE_BEAM (6 parts)
    # ------------------------------------------------------------------
    if action.kind == "ADD_SYMMETRIC_SIDE_BEAM":
        beam_id = str(p["beam_id"])
        hole_a = int(p["hole_a"])
        hole_b = int(p["hole_b"])
        side_out = bool(p.get("outer", False))
        span = abs(hole_b - hole_a)
        sub_holes = BEAM_HOLES[beam_id]
        if span <= 0 or span >= sub_holes:
            return None
        rail_l = by_id.get(str(meta.get("rail_l_id", "")))
        rail_r = by_id.get(str(meta.get("rail_r_id", "")))
        if rail_l is None or rail_r is None:
            return None

        pin_id = "tcx-std-pn-2l"
        pin_l_port = catalog.ports_lookup[pin_id]["pin-left"]
        pin_r_port = catalog.ports_lookup[pin_id]["pin-right"]

        for side_tag, rail, face in [
            ("L", rail_l, "bottom" if side_out else "top"),
            ("R", rail_r, "top" if side_out else "bottom"),
        ]:
            rp_a = catalog.ports_lookup[rail.part_id][f"hole-{hole_a}-{face}"]
            rp_b = catalog.ports_lookup[rail.part_id][f"hole-{hole_b}-{face}"]
            pa_pos, pa_rot = solve_mate(pin_l_port, rp_a, rail)
            pb_pos, pb_rot = solve_mate(pin_l_port, rp_b, rail)
            pin_a = PartInstance(f"{prefix}-p{side_tag}a", pin_id, pa_pos, pa_rot, pin_color)
            pin_b = PartInstance(f"{prefix}-p{side_tag}b", pin_id, pb_pos, pb_rot, pin_color)
            _add_inst(pin_a)
            _add_inst(pin_b)
            if not _add_mate(f"{prefix}-mp{side_tag}a", pin_a.id, "pin-left", rail.id, rp_a.id):
                return None
            if not _add_mate(f"{prefix}-mp{side_tag}b", pin_b.id, "pin-left", rail.id, rp_b.id):
                return None

            beam_inst: Optional[PartInstance] = None
            beam_port_a, beam_port_b = "hole-0-top", f"hole-{span}-top"
            for twist in (0.0, 90.0, 180.0, 270.0):
                for face_sub in ("top", "bottom"):
                    bpa, bpb = f"hole-0-{face_sub}", f"hole-{span}-{face_sub}"
                    sp_a = catalog.ports_lookup[beam_id][bpa]
                    b_pos, b_rot = solve_mate(sp_a, pin_r_port, pin_a, twist_degrees=twist)
                    cand = PartInstance(f"{prefix}-sb-{side_tag}", beam_id, b_pos, b_rot, chassis_color)
                    by_id[cand.id] = cand
                    probe = Mate("__p", Endpoint(cand.id, bpb), Endpoint(pin_b.id, "pin-right"))
                    try:
                        dist, dot, phase = mate_error(probe, by_id, catalog.ports_lookup)
                        if dist <= 0.02 and dot <= -0.999 and phase <= 0.001:
                            beam_inst = cand
                            beam_port_a, beam_port_b = bpa, bpb
                            break
                    except Exception:
                        pass
                    del by_id[cand.id]
                if beam_inst is not None:
                    break
            if beam_inst is None:
                return None
            del by_id[beam_inst.id]
            _add_inst(beam_inst)
            if not _add_mate(f"{prefix}-mb{side_tag}a", beam_inst.id, beam_port_a, pin_a.id, "pin-right"):
                return None
            if not _add_mate(f"{prefix}-mb{side_tag}b", beam_inst.id, beam_port_b, pin_b.id, "pin-right"):
                return None
        return res

    # ------------------------------------------------------------------
    # 6. INSTALL_GEAR_INPUT (4 parts, exact 22.5 / 11.25 deg tooth phase!)
    # ------------------------------------------------------------------
    if action.kind == "INSTALL_GEAR_INPUT":
        hole_idx = int(p["hole_idx"])
        ratio_key = str(p.get("ratio", "3to1"))
        if ratio_key not in GEAR_PAIRS_2L:
            return None
        in_gear_id, driven_gear_id = GEAR_PAIRS_2L[ratio_key]
        rail_l = by_id.get(str(meta.get("rail_l_id", "")))
        rail_r = by_id.get(str(meta.get("rail_r_id", "")))
        if rail_l is None or rail_r is None:
            return None
        rail_z = float(meta["rail_z"])  # type: ignore[arg-type]
        tie_axle_id = _select_flush_tie_axle(rail_z)
        if tie_axle_id is None or tie_axle_id not in catalog.parts or in_gear_id not in catalog.parts:
            return None

        mesh_twist = 22.5 if ratio_key == "3to1" else 11.25
        rl_port = catalog.ports_lookup[rail_l.part_id][f"hole-{hole_idx}-top"]
        ax_p0 = catalog.ports_lookup[tie_axle_id]["axle-0"]
        ax_pos, ax_rot = solve_mate(ax_p0, rl_port, rail_l, twist_degrees=mesh_twist, slide=0.0)
        ax = PartInstance("input-axle", tie_axle_id, ax_pos, ax_rot, chassis_color)
        _add_inst(ax)
        if not _add_mate(f"{prefix}-m-in-l", ax.id, "axle-0", rail_l.id, rl_port.id):
            return None
        match_r = _solve_axle_slide_for_target_hole(tie_axle_id, ax, rail_r, f"hole-{hole_idx}-top", catalog)
        if match_r is None:
            return None
        ap_r, slide_r = match_r
        if not _add_mate(f"{prefix}-m-in-r", ax.id, ap_r, rail_r.id, f"hole-{hole_idx}-top", slide=slide_r):
            return None

        solved_g = _solve_part_on_axle_at_z(in_gear_id, "socket-front", ax, 0.0, catalog)
        if solved_g is None:
            return None
        gpos, grot, g_ap, g_slide = solved_g
        gear = PartInstance("input-gear", in_gear_id, gpos, grot, "#d9822b")
        _add_inst(gear)
        if not _add_mate(f"{prefix}-m-ingear", gear.id, "socket-front", ax.id, g_ap, slide=g_slide):
            return None

        if rail_z >= 16.0 and "tcx-std-bs-1l" in catalog.parts:
            for side_tag, bz in [("L", -8.0), ("R", +8.0)]:
                solved_b = _solve_part_on_axle_at_z("tcx-std-bs-1l", "socket-front", ax, bz, catalog)
                if solved_b is None:
                    return None
                bpos, brot, b_ap, b_slide = solved_b
                bush = PartInstance(f"input-bush-{side_tag}", "tcx-std-bs-1l", bpos, brot, accent_color)
                _add_inst(bush)
                if not _add_mate(f"{prefix}-m-inb-{side_tag}", bush.id, "socket-front", ax.id, b_ap, slide=b_slide):
                    return None

        res.meta_updates = {
            "gear_input_hole": hole_idx,
            "gear_driven_part_id": driven_gear_id,
            "gear_ratio": ratio_key,
        }
        return res

    # ------------------------------------------------------------------
    # 7. MOUNT_AXLE_WHEEL_SET (7-8 parts each -> 15 parts for 4 wheels + driven gear)
    # ------------------------------------------------------------------
    if action.kind == "MOUNT_AXLE_WHEEL_SET":
        hole_idx = int(p["hole_idx"])
        wheel_kit = str(p["wheel_kit"])
        axle_id = str(p["axle_id"])
        tag = str(p["tag"])
        rim_id, tire_id, _ = WHEEL_KITS[wheel_kit]
        rail_l = by_id.get(str(meta.get("rail_l_id", "")))
        rail_r = by_id.get(str(meta.get("rail_r_id", "")))
        if rail_l is None or rail_r is None:
            return None
        rail_z = float(meta["rail_z"])  # type: ignore[arg-type]
        ax_len = shaft_length(axle_id)
        if ax_len is None or ax_len < 2.0 * rail_z + 24.0:
            return None

        rl_port = catalog.ports_lookup[rail_l.part_id][f"hole-{hole_idx}-top"]
        ax_p0 = catalog.ports_lookup[axle_id]["axle-0"]
        probe_pos, _ = solve_mate(ax_p0, rl_port, rail_l, twist_degrees=0.0, slide=0.0)
        slide_l = round(-probe_pos[2], 6)
        ax_pos, ax_rot = solve_mate(ax_p0, rl_port, rail_l, twist_degrees=0.0, slide=slide_l)
        if abs(ax_pos[2]) > 0.02:
            slide_l = round(probe_pos[2], 6)
            ax_pos, ax_rot = solve_mate(ax_p0, rl_port, rail_l, twist_degrees=0.0, slide=slide_l)
        if abs(ax_pos[2]) > 0.02:
            return None

        axle = PartInstance(f"{tag}-axle", axle_id, ax_pos, ax_rot, chassis_color)
        _add_inst(axle)
        if not _add_mate(f"{tag}-m-ax-l", axle.id, "axle-0", rail_l.id, rl_port.id, slide=slide_l):
            return None

        match_r = _solve_axle_slide_for_target_hole(axle_id, axle, rail_r, f"hole-{hole_idx}-top", catalog)
        if match_r is None:
            return None
        ap_r, slide_r = match_r
        if not _add_mate(f"{tag}-m-ax-r", axle.id, ap_r, rail_r.id, f"hole-{hole_idx}-top", slide=slide_r):
            return None

        gear_meshed = bool(meta.get("gear_meshed", False))
        gear_in_hole = meta.get("gear_input_hole")
        driven_gear_id = meta.get("gear_driven_part_id")
        if (
            tag == "rear"
            and isinstance(gear_in_hole, int)
            and isinstance(driven_gear_id, str)
            and abs(hole_idx - gear_in_hole) == 2
            and driven_gear_id in catalog.parts
        ):
            solved_dg = _solve_part_on_axle_at_z(driven_gear_id, "socket-front", axle, 0.0, catalog)
            if solved_dg is not None:
                dgpos, dgrot, dg_ap, dg_slide = solved_dg
                dgear = PartInstance("driven-gear", driven_gear_id, dgpos, dgrot, "#d9822b")
                _add_inst(dgear)
                if _add_mate(f"{tag}-m-dgear", dgear.id, "socket-front", axle.id, dg_ap, slide=dg_slide):
                    gear_meshed = True

        if rail_z >= 16.0 and "tcx-std-bs-1l" in catalog.parts:
            bush_z = rail_z - 8.0
            for side_tag, bz in [("L", -bush_z), ("R", +bush_z)]:
                solved_b = _solve_part_on_axle_at_z("tcx-std-bs-1l", "socket-front", axle, bz, catalog)
                if solved_b is not None:
                    bpos, brot, b_ap, b_slide = solved_b
                    bush = PartInstance(f"{tag}-bush-{side_tag}", "tcx-std-bs-1l", bpos, brot, accent_color)
                    _add_inst(bush)
                    if not _add_mate(f"{tag}-m-bush-{side_tag}", bush.id, "socket-front", axle.id, b_ap, slide=b_slide):
                        return None

        half_ax = ax_len * 0.5
        rim_bore_l = catalog.ports_lookup[rim_id]["bore-a"]
        rim_bore_r = catalog.ports_lookup[rim_id]["bore-b"]
        for side_tag, bore_port, target_z in [
            ("L", rim_bore_l, -(half_ax - 4.0)),
            ("R", rim_bore_r, +(half_ax - 4.0)),
        ]:
            solved_r = _solve_part_on_axle_at_z(rim_id, bore_port.id, axle, target_z, catalog)
            if solved_r is None:
                return None
            r_pos, r_rot, r_ap, rim_slide = solved_r
            rim = PartInstance(f"{tag}-rim-{side_tag}", rim_id, r_pos, r_rot, accent_color)
            _add_inst(rim)
            if not _add_mate(f"{tag}-m-rim-{side_tag}", rim.id, bore_port.id, axle.id, r_ap, slide=rim_slide):
                return None

            rim_seat = catalog.ports_lookup[rim_id]["tyre-seat"]
            tire_seat = catalog.ports_lookup[tire_id]["tyre-seat"]
            t_pos, t_rot = solve_mate(tire_seat, rim_seat, rim)
            tire = PartInstance(f"{tag}-tire-{side_tag}", tire_id, t_pos, t_rot, tire_color)
            _add_inst(tire)
            if not _add_mate(f"{tag}-m-tire-{side_tag}", tire.id, "tyre-seat", rim.id, "tyre-seat"):
                return None

        mounted = list(meta.get("wheel_holes", []))  # type: ignore[arg-type]
        mounted.append((tag, hole_idx, wheel_kit))
        res.meta_updates = {"wheel_holes": mounted, "gear_meshed": gear_meshed}
        return res

    # ------------------------------------------------------------------
    # 8. MOUNT_WHEEL_ARCHES (8 parts): 4-corner outward-flaring wheel arches on upper rails!
    # ------------------------------------------------------------------
    if action.kind == "MOUNT_WHEEL_ARCHES":
        if not meta.get("has_upper_rails"):
            return None
        arch_id = str(p.get("arch_id", "tcx-std-bd-arch-sm"))
        hole_f = int(p.get("hole_f", 4))
        hole_r = int(p.get("hole_r", 10))
        if arch_id not in catalog.parts:
            return None
        pin_id = "tcx-std-pn-2l"
        pin_l = catalog.ports_lookup[pin_id]["pin-left"]
        pin_r = catalog.ports_lookup[pin_id]["pin-right"]

        for side, out_face, tw in [("L", "bottom", -90.0), ("R", "top", 90.0)]:
            up_rail = by_id.get(f"upper-rail-{side}")
            if up_rail is None:
                return None
            # Front arch
            fp = catalog.ports_lookup[up_rail.part_id][f"hole-{hole_f}-{out_face}"]
            ppos, prot = solve_mate(pin_l, fp, up_rail)
            fa_pin = PartInstance(f"{prefix}-fap-{side}", pin_id, ppos, prot, pin_color)
            _add_inst(fa_pin)
            if not _add_mate(f"{prefix}-mfap-{side}", fa_pin.id, "pin-left", up_rail.id, fp.id):
                return None
            f_port_name = "rear-bot-neg" if side == "L" else "front-bot-neg"
            apos, arot = solve_mate(catalog.ports_lookup[arch_id][f_port_name], pin_r, fa_pin, twist_degrees=tw)
            fa = PartInstance(f"{prefix}-arch-f-{side}", arch_id, apos, arot, primary_color)
            _add_inst(fa)
            if not _add_mate(f"{prefix}-mfa-{side}", fa.id, f_port_name, fa_pin.id, "pin-right"):
                return None

            # Rear arch
            rp = catalog.ports_lookup[up_rail.part_id][f"hole-{hole_r}-{out_face}"]
            rppos, rprot = solve_mate(pin_l, rp, up_rail)
            ra_pin = PartInstance(f"{prefix}-rap-{side}", pin_id, rppos, rprot, pin_color)
            _add_inst(ra_pin)
            if not _add_mate(f"{prefix}-mrap-{side}", ra_pin.id, "pin-left", up_rail.id, rp.id):
                return None
            r_port_name = "front-bot-neg" if side == "L" else "rear-bot-neg"
            rapos, rarot = solve_mate(catalog.ports_lookup[arch_id][r_port_name], pin_r, ra_pin, twist_degrees=tw)
            ra = PartInstance(f"{prefix}-arch-r-{side}", arch_id, rapos, rarot, primary_color)
            _add_inst(ra)
            if not _add_mate(f"{prefix}-mra-{side}", ra.id, r_port_name, ra_pin.id, "pin-right"):
                return None
        return res

    # ------------------------------------------------------------------
    # 9. MOUNT_FRONT_NOSE_SPLITTER (9 parts): 7L front lip/bullbar + twin headlights!
    # ------------------------------------------------------------------
    if action.kind == "MOUNT_FRONT_NOSE_SPLITTER":
        hole_idx = int(p.get("hole_idx", 0))
        deck = str(p.get("deck", "lower"))
        rl_key = "upper_rail_l_id" if deck == "upper" else "rail_l_id"
        rr_key = "upper_rail_r_id" if deck == "upper" else "rail_r_id"
        rail_l = by_id.get(str(meta.get(rl_key, "")))
        rail_r = by_id.get(str(meta.get(rr_key, "")))
        if rail_l is None or rail_r is None or abs(float(meta.get("rail_z", 0.0)) - 24.0) > 0.1:
            return None

        perp_id = "tcx-std-pn-perp"
        pin_id = "tcx-std-pn-2l"
        lip_id = "tcx-std-bm-07"
        lamp_id = "tcx-std-bd-lamp-r"
        perp_pin = catalog.ports_lookup[perp_id]["pin-end"]
        perp_ha = catalog.ports_lookup[perp_id]["hole-a"]
        pin_l = catalog.ports_lookup[pin_id]["pin-left"]
        pin_r = catalog.ports_lookup[pin_id]["pin-right"]

        bmp_pins: Dict[str, PartInstance] = {}
        for side, rail, in_face in [("L", rail_l, "top"), ("R", rail_r, "bottom")]:
            rp = catalog.ports_lookup[rail.part_id][f"hole-{hole_idx}-{in_face}"]
            ppos, prot = solve_mate(perp_pin, rp, rail, twist_degrees=0.0)
            np_inst = PartInstance(f"{prefix}-np-{side}", perp_id, ppos, prot, pin_color)
            _add_inst(np_inst)
            if not _add_mate(f"{prefix}-mnp-{side}", np_inst.id, "pin-end", rail.id, rp.id):
                return None
            bpos, brot = solve_mate(pin_l, perp_ha, np_inst)
            bp = PartInstance(f"{prefix}-bmpp-{side}", pin_id, bpos, brot, pin_color)
            _add_inst(bp)
            if not _add_mate(f"{prefix}-mbmpp-{side}", bp.id, "pin-left", np_inst.id, "hole-a"):
                return None
            bmp_pins[side] = bp

        lpos, lrot = solve_mate(catalog.ports_lookup[lip_id]["hole-5-bottom"], pin_r, bmp_pins["L"], twist_degrees=0.0)
        lip = PartInstance(f"{prefix}-front-lip", lip_id, lpos, lrot, chassis_color)
        _add_inst(lip)
        if not _add_mate(f"{prefix}-mlip-L", lip.id, "hole-5-bottom", bmp_pins["L"].id, "pin-right"):
            return None
        if not _add_mate(f"{prefix}-mlip-R", lip.id, "hole-1-bottom", bmp_pins["R"].id, "pin-right"):
            return None

        lamp_back = catalog.ports_lookup[lamp_id]["mount-back"]
        for side, lhole in [("L", "hole-6-top"), ("R", "hole-0-top")]:
            hp_pos, hp_rot = solve_mate(pin_l, catalog.ports_lookup[lip_id][lhole], lip)
            hp = PartInstance(f"{prefix}-hlp-{side}", pin_id, hp_pos, hp_rot, pin_color)
            _add_inst(hp)
            if not _add_mate(f"{prefix}-mhlp-{side}", hp.id, "pin-left", lip.id, lhole):
                return None
            dpos, drot = solve_mate(lamp_back, pin_r, hp)
            lamp = PartInstance(f"{prefix}-lamp-{side}", lamp_id, dpos, drot, lamp_color)
            _add_inst(lamp)
            if not _add_mate(f"{prefix}-mlamp-{side}", lamp.id, "mount-back", hp.id, "pin-right"):
                return None
        return res

    # ------------------------------------------------------------------
    # 10. MOUNT_SCULPTED_HOOD (13 parts): 5-wide carrier bar + 5 curved bow/slope hood panels!
    # ------------------------------------------------------------------
    if action.kind == "MOUNT_SCULPTED_HOOD":
        hole_idx = int(p.get("hole_idx", 2))
        deck = str(p.get("deck", "lower"))
        style = str(p.get("style", "gt"))
        rl_key = "upper_rail_l_id" if deck == "upper" else "rail_l_id"
        rr_key = "upper_rail_r_id" if deck == "upper" else "rail_r_id"
        rail_l = by_id.get(str(meta.get(rl_key, "")))
        rail_r = by_id.get(str(meta.get(rr_key, "")))
        if rail_l is None or rail_r is None or abs(float(meta.get("rail_z", 0.0)) - 24.0) > 0.1:
            return None

        perp_id = "tcx-std-pn-perp"
        pin3_id = "tcx-std-pn-3l"
        pin2_id = "tcx-std-pn-2l"
        bar_id = "tcx-std-bm-05"
        perp_pin = catalog.ports_lookup[perp_id]["pin-end"]
        perp_ha = catalog.ports_lookup[perp_id]["hole-a"]
        p3_l = catalog.ports_lookup[pin3_id]["pin-left"]
        p3_m = catalog.ports_lookup[pin3_id]["pin-middle"]
        p3_r = catalog.ports_lookup[pin3_id]["pin-right"]
        p2_l = catalog.ports_lookup[pin2_id]["pin-left"]
        p2_r = catalog.ports_lookup[pin2_id]["pin-right"]

        up3: Dict[str, PartInstance] = {}
        for side, rail, in_face, tw in [("L", rail_l, "top", 90.0), ("R", rail_r, "bottom", -90.0)]:
            rp = catalog.ports_lookup[rail.part_id][f"hole-{hole_idx}-{in_face}"]
            ppos, prot = solve_mate(perp_pin, rp, rail, twist_degrees=tw)
            hp_perp = PartInstance(f"{prefix}-hp-{side}", perp_id, ppos, prot, pin_color)
            _add_inst(hp_perp)
            if not _add_mate(f"{prefix}-mhp-{side}", hp_perp.id, "pin-end", rail.id, rp.id):
                return None
            upos, urot = solve_mate(p3_l, perp_ha, hp_perp)
            p3 = PartInstance(f"{prefix}-h3-{side}", pin3_id, upos, urot, pin_color)
            _add_inst(p3)
            if not _add_mate(f"{prefix}-mh3-{side}", p3.id, "pin-left", hp_perp.id, "hole-a"):
                return None
            up3[side] = p3

        bpos, brot = solve_mate(catalog.ports_lookup[bar_id]["hole-4-bottom"], p3_m, up3["L"], twist_degrees=0.0)
        hbar = PartInstance(f"{prefix}-hood-bar", bar_id, bpos, brot, chassis_color)
        _add_inst(hbar)
        if not _add_mate(f"{prefix}-mhb-L", hbar.id, "hole-4-bottom", up3["L"].id, "pin-middle"):
            return None
        if not _add_mate(f"{prefix}-mhb-R", hbar.id, "hole-0-bottom", up3["R"].id, "pin-middle"):
            return None

        outer_pid = "tcx-std-bd-slp-3x1" if style == "offroad" else "tcx-std-bd-bow-4x1"
        mid_pid = "tcx-std-bd-slp-3x1" if style == "offroad" else "tcx-std-bd-slp-4x1"
        # Outer 2 panels sit directly on 3L pins
        for side, pid_u, tw_p in [("R", "R", -90.0), ("L", "L", 90.0)]:
            spos, srot = solve_mate(catalog.ports_lookup[outer_pid]["y-0-bottom"], p3_r, up3[pid_u], twist_degrees=tw_p)
            sp = PartInstance(f"{prefix}-hood-{side}", outer_pid, spos, srot, primary_color)
            _add_inst(sp)
            if not _add_mate(f"{prefix}-mhood-{side}", sp.id, "y-0-bottom", up3[pid_u].id, "pin-right"):
                return None
        # Inner 3 panels sit on 2L pins along hood-bar holes 1, 2, 3
        for hi, part_choice, col_choice in [
            (1, outer_pid, primary_color),
            (2, mid_pid, chassis_color),
            (3, outer_pid, primary_color),
        ]:
            p2pos, p2rot = solve_mate(p2_l, catalog.ports_lookup[bar_id][f"hole-{hi}-top"], hbar)
            hp2 = PartInstance(f"{prefix}-hpin-{hi}", pin2_id, p2pos, p2rot, pin_color)
            _add_inst(hp2)
            if not _add_mate(f"{prefix}-mhpin-{hi}", hp2.id, "pin-left", hbar.id, f"hole-{hi}-top"):
                return None
            spos, srot = solve_mate(catalog.ports_lookup[part_choice]["y-0-bottom"], p2_r, hp2, twist_degrees=90.0)
            sp = PartInstance(f"{prefix}-hood-{hi}", part_choice, spos, srot, col_choice)
            _add_inst(sp)
            if not _add_mate(f"{prefix}-mhood-{hi}", sp.id, "y-0-bottom", hp2.id, "pin-right"):
                return None
        return res

    # ------------------------------------------------------------------
    # 11. MOUNT_CANOPY (9 parts): 4-point simultaneous closure on upper or lower deck!
    # ------------------------------------------------------------------
    if action.kind == "MOUNT_CANOPY":
        canopy_id = str(p["canopy_id"])
        hole_f = int(p["hole_f"])
        hole_r = hole_f + 4
        deck = str(p.get("deck", "upper" if meta.get("has_upper_rails") else "lower"))
        rl_key = "upper_rail_l_id" if deck == "upper" else "rail_l_id"
        rr_key = "upper_rail_r_id" if deck == "upper" else "rail_r_id"
        rail_l = by_id.get(str(meta.get(rl_key, "")))
        rail_r = by_id.get(str(meta.get(rr_key, "")))
        if rail_l is None or rail_r is None or canopy_id not in catalog.parts:
            return None
        if abs(float(meta.get("rail_z", 0.0)) - 24.0) > 0.1:
            return None

        perp_id = "tcx-std-pn-perp"
        pin_id = "tcx-std-pn-2l"
        perp_pin = catalog.ports_lookup[perp_id]["pin-end"]
        perp_hole = catalog.ports_lookup[perp_id]["hole-a"]
        pin_l = catalog.ports_lookup[pin_id]["pin-left"]
        pin_r = catalog.ports_lookup[pin_id]["pin-right"]

        up_pins: Dict[str, PartInstance] = {}
        corners = [
            ("FL", rail_l, f"hole-{hole_f}-top", 90.0),
            ("RL", rail_l, f"hole-{hole_r}-top", 90.0),
            ("FR", rail_r, f"hole-{hole_f}-bottom", -90.0),
            ("RR", rail_r, f"hole-{hole_r}-bottom", -90.0),
        ]
        for corner, rail, rport_id, twist_p in corners:
            rp = catalog.ports_lookup[rail.part_id][rport_id]
            ppos, prot = solve_mate(perp_pin, rp, rail, twist_degrees=twist_p)
            perp = PartInstance(f"{prefix}-cperp-{corner}", perp_id, ppos, prot, pin_color)
            _add_inst(perp)
            if not _add_mate(f"{prefix}-mcp-{corner}", perp.id, "pin-end", rail.id, rp.id):
                return None

            upos, urot = solve_mate(pin_l, perp_hole, perp)
            up = PartInstance(f"{prefix}-cup-{corner}", pin_id, upos, urot, pin_color)
            _add_inst(up)
            if not _add_mate(f"{prefix}-mcu-{corner}", up.id, "pin-left", perp.id, "hole-a"):
                return None
            up_pins[corner] = up

        m1 = catalog.ports_lookup[canopy_id]["mount-1-bottom"]
        cpos, crot = solve_mate(m1, pin_r, up_pins["FL"], twist_degrees=90.0)
        canopy = PartInstance(f"{prefix}-canopy", canopy_id, cpos, crot, canopy_color)
        _add_inst(canopy)
        for corner, mp in [("FL", "mount-1-bottom"), ("FR", "mount-0-bottom"), ("RL", "mount-3-bottom"), ("RR", "mount-2-bottom")]:
            if not _add_mate(f"{prefix}-mcnp-{corner}", canopy.id, mp, up_pins[corner].id, "pin-right"):
                return None
        return res

    # ------------------------------------------------------------------
    # 12. MOUNT_REAR_ENGINE_DECK (13 parts): 5L deck bar + 2 bows + 3 radiator grilles!
    # ------------------------------------------------------------------
    if action.kind == "MOUNT_REAR_ENGINE_DECK":
        hole_idx = int(p.get("hole_idx", 12))
        deck = str(p.get("deck", "upper" if meta.get("has_upper_rails") else "lower"))
        rl_key = "upper_rail_l_id" if deck == "upper" else "rail_l_id"
        rr_key = "upper_rail_r_id" if deck == "upper" else "rail_r_id"
        rail_l = by_id.get(str(meta.get(rl_key, "")))
        rail_r = by_id.get(str(meta.get(rr_key, "")))
        if rail_l is None or rail_r is None or abs(float(meta.get("rail_z", 0.0)) - 24.0) > 0.1:
            return None

        perp_id = "tcx-std-pn-perp"
        pin3_id = "tcx-std-pn-3l"
        pin2_id = "tcx-std-pn-2l"
        bar_id = "tcx-std-bm-05"
        bow_id = "tcx-std-bd-bow-2x1"
        grl_id = "tcx-std-bd-grl-3x1"
        perp_pin = catalog.ports_lookup[perp_id]["pin-end"]
        perp_ha = catalog.ports_lookup[perp_id]["hole-a"]
        p3_l = catalog.ports_lookup[pin3_id]["pin-left"]
        p3_m = catalog.ports_lookup[pin3_id]["pin-middle"]
        p3_r = catalog.ports_lookup[pin3_id]["pin-right"]
        p2_l = catalog.ports_lookup[pin2_id]["pin-left"]
        p2_r = catalog.ports_lookup[pin2_id]["pin-right"]

        up3: Dict[str, PartInstance] = {}
        for side, rail, in_face, tw in [("L", rail_l, "top", 90.0), ("R", rail_r, "bottom", -90.0)]:
            rp = catalog.ports_lookup[rail.part_id][f"hole-{hole_idx}-{in_face}"]
            ppos, prot = solve_mate(perp_pin, rp, rail, twist_degrees=tw)
            dp_perp = PartInstance(f"{prefix}-dkp-{side}", perp_id, ppos, prot, pin_color)
            _add_inst(dp_perp)
            if not _add_mate(f"{prefix}-mdkp-{side}", dp_perp.id, "pin-end", rail.id, rp.id):
                return None
            upos, urot = solve_mate(p3_l, perp_ha, dp_perp)
            p3 = PartInstance(f"{prefix}-dk3-{side}", pin3_id, upos, urot, pin_color)
            _add_inst(p3)
            if not _add_mate(f"{prefix}-mdk3-{side}", p3.id, "pin-left", dp_perp.id, "hole-a"):
                return None
            up3[side] = p3

        bpos, brot = solve_mate(catalog.ports_lookup[bar_id]["hole-4-bottom"], p3_m, up3["L"], twist_degrees=0.0)
        dbar = PartInstance(f"{prefix}-deck-bar", bar_id, bpos, brot, chassis_color)
        _add_inst(dbar)
        if not _add_mate(f"{prefix}-mdkb-L", dbar.id, "hole-4-bottom", up3["L"].id, "pin-middle"):
            return None
        if not _add_mate(f"{prefix}-mdkb-R", dbar.id, "hole-0-bottom", up3["R"].id, "pin-middle"):
            return None

        for side, tw_b in [("R", 90.0), ("L", -90.0)]:
            spos, srot = solve_mate(catalog.ports_lookup[bow_id]["y-0-bottom"], p3_r, up3[side], twist_degrees=tw_b)
            sp = PartInstance(f"{prefix}-dkbow-{side}", bow_id, spos, srot, primary_color)
            _add_inst(sp)
            if not _add_mate(f"{prefix}-mdkbow-{side}", sp.id, "y-0-bottom", up3[side].id, "pin-right"):
                return None

        for hi in (1, 2, 3):
            p2pos, p2rot = solve_mate(p2_l, catalog.ports_lookup[bar_id][f"hole-{hi}-top"], dbar)
            dp2 = PartInstance(f"{prefix}-dkpin-{hi}", pin2_id, p2pos, p2rot, pin_color)
            _add_inst(dp2)
            if not _add_mate(f"{prefix}-mdkpin-{hi}", dp2.id, "pin-left", dbar.id, f"hole-{hi}-top"):
                return None
            gpos, grot = solve_mate(catalog.ports_lookup[grl_id]["hole-1-bottom"], p2_r, dp2, twist_degrees=-90.0)
            grl = PartInstance(f"{prefix}-dkgrl-{hi}", grl_id, gpos, grot, chassis_color)
            _add_inst(grl)
            if not _add_mate(f"{prefix}-mdkgrl-{hi}", grl.id, "hole-1-bottom", dp2.id, "pin-right"):
                return None
        return res

    # ------------------------------------------------------------------
    # 13. MOUNT_SYMMETRIC_SIDE_PANELS (6 parts)
    # ------------------------------------------------------------------
    if action.kind == "MOUNT_SYMMETRIC_SIDE_PANELS":
        panel_id = str(p["panel_id"])
        hole_a = int(p["hole_a"])
        hole_b = int(p["hole_b"])
        rail_l = by_id.get(str(meta.get("rail_l_id", "")))
        rail_r = by_id.get(str(meta.get("rail_r_id", "")))
        if rail_l is None or rail_r is None or panel_id not in catalog.parts:
            return None

        pin_id = "tcx-std-pn-2l"
        pin_l_port = catalog.ports_lookup[pin_id]["pin-left"]
        pin_r_port = catalog.ports_lookup[pin_id]["pin-right"]

        for side_tag, rail, out_face in [("L", rail_l, "bottom"), ("R", rail_r, "top")]:
            rp_a = catalog.ports_lookup[rail.part_id][f"hole-{hole_a}-{out_face}"]
            rp_b = catalog.ports_lookup[rail.part_id][f"hole-{hole_b}-{out_face}"]
            pa_pos, pa_rot = solve_mate(pin_l_port, rp_a, rail)
            pb_pos, pb_rot = solve_mate(pin_l_port, rp_b, rail)
            pin_a = PartInstance(f"{prefix}-pp{side_tag}a", pin_id, pa_pos, pa_rot, pin_color)
            pin_b = PartInstance(f"{prefix}-pp{side_tag}b", pin_id, pb_pos, pb_rot, pin_color)
            _add_inst(pin_a)
            _add_inst(pin_b)
            if not _add_mate(f"{prefix}-mpp{side_tag}a", pin_a.id, "pin-left", rail.id, rp_a.id):
                return None
            if not _add_mate(f"{prefix}-mpp{side_tag}b", pin_b.id, "pin-left", rail.id, rp_b.id):
                return None

            panel_inst: Optional[PartInstance] = None
            p_a_id, p_b_id = "", ""
            port_pairs = [
                ("base-0-bottom", "base-1-bottom"),
                ("base-1-bottom", "base-0-bottom"),
                ("base-0-bottom", "base-2-bottom"),
                ("base-2-bottom", "base-0-bottom"),
                ("hole-0-bottom", "hole-1-bottom"),
                ("hole-1-bottom", "hole-0-bottom"),
            ]
            for pa_name, pb_name in port_pairs:
                if pa_name not in catalog.ports_lookup[panel_id] or pb_name not in catalog.ports_lookup[panel_id]:
                    continue
                for twist in (0.0, 90.0, 180.0, 270.0):
                    sp_a = catalog.ports_lookup[panel_id][pa_name]
                    pos, rot = solve_mate(sp_a, pin_r_port, pin_a, twist_degrees=twist)
                    cand = PartInstance(f"{prefix}-panel-{side_tag}", panel_id, pos, rot, primary_color)
                    by_id[cand.id] = cand
                    probe = Mate("__p", Endpoint(cand.id, pb_name), Endpoint(pin_b.id, "pin-right"))
                    try:
                        dist, dot, phase = mate_error(probe, by_id, catalog.ports_lookup)
                        if dist <= 0.02 and dot <= -0.999 and phase <= 0.001:
                            panel_inst = cand
                            p_a_id, p_b_id = pa_name, pb_name
                            break
                    except Exception:
                        pass
                    del by_id[cand.id]
                if panel_inst is not None:
                    break
            if panel_inst is None:
                return None
            del by_id[panel_inst.id]
            _add_inst(panel_inst)
            if not _add_mate(f"{prefix}-mpn{side_tag}a", panel_inst.id, p_a_id, pin_a.id, "pin-right"):
                return None
            if not _add_mate(f"{prefix}-mpn{side_tag}b", panel_inst.id, p_b_id, pin_b.id, "pin-right"):
                return None
        return res

    # ------------------------------------------------------------------
    # 14 & 15. MOUNT_FRONT_HEADLIGHTS / MOUNT_REAR_EXHAUSTS (6 parts)
    # ------------------------------------------------------------------
    if action.kind in ("MOUNT_FRONT_HEADLIGHTS", "MOUNT_REAR_EXHAUSTS"):
        hole_idx = int(p["hole_idx"])
        is_front = action.kind == "MOUNT_FRONT_HEADLIGHTS"
        detail_id = "tcx-std-bd-lamp-r" if is_front else "tcx-std-bd-exh-2"
        detail_color = lamp_color if is_front else accent_color
        rail_l = by_id.get(str(meta.get("rail_l_id", "")))
        rail_r = by_id.get(str(meta.get("rail_r_id", "")))
        if rail_l is None or rail_r is None or detail_id not in catalog.parts:
            return None

        perp_id = "tcx-std-pn-perp"
        pin_id = "tcx-std-pn-2l"
        perp_pin = catalog.ports_lookup[perp_id]["pin-end"]
        perp_hole_name = "hole-a" if is_front else "hole-b"
        perp_hole = catalog.ports_lookup[perp_id][perp_hole_name]
        pin_l = catalog.ports_lookup[pin_id]["pin-left"]
        pin_r = catalog.ports_lookup[pin_id]["pin-right"]
        detail_back = catalog.ports_lookup[detail_id]["mount-back"]

        for side_tag, rail, in_face in [("L", rail_l, "top"), ("R", rail_r, "bottom")]:
            rp = catalog.ports_lookup[rail.part_id][f"hole-{hole_idx}-{in_face}"]
            ppos, prot = solve_mate(perp_pin, rp, rail, twist_degrees=0.0)
            perp = PartInstance(f"{prefix}-dp-{side_tag}", perp_id, ppos, prot, pin_color)
            _add_inst(perp)
            if not _add_mate(f"{prefix}-mdp-{side_tag}", perp.id, "pin-end", rail.id, rp.id):
                return None

            upos, urot = solve_mate(pin_l, perp_hole, perp)
            dp_pin = PartInstance(f"{prefix}-dpin-{side_tag}", pin_id, upos, urot, pin_color)
            _add_inst(dp_pin)
            if not _add_mate(f"{prefix}-mdpin-{side_tag}", dp_pin.id, "pin-left", perp.id, perp_hole_name):
                return None

            dpos, drot = solve_mate(detail_back, pin_r, dp_pin)
            det = PartInstance(f"{prefix}-det-{side_tag}", detail_id, dpos, drot, detail_color)
            _add_inst(det)
            if not _add_mate(f"{prefix}-mdet-{side_tag}", det.id, "mount-back", dp_pin.id, "pin-right"):
                return None
        return res

    # ------------------------------------------------------------------
    # 16. MOUNT_ROLLBAR (5 parts)
    # ------------------------------------------------------------------
    if action.kind == "MOUNT_ROLLBAR":
        hole_idx = int(p["hole_idx"])
        deck = str(p.get("deck", "upper" if meta.get("has_upper_rails") else "lower"))
        rl_key = "upper_rail_l_id" if deck == "upper" else "rail_l_id"
        rr_key = "upper_rail_r_id" if deck == "upper" else "rail_r_id"
        rb_id = "tcx-std-su-rb5"
        rail_l = by_id.get(str(meta.get(rl_key, "")))
        rail_r = by_id.get(str(meta.get(rr_key, "")))
        if rail_l is None or rail_r is None or rb_id not in catalog.parts:
            return None
        if abs(float(meta.get("rail_z", 0.0)) - 24.0) > 0.1:
            return None

        perp_id = "tcx-std-pn-perp"
        pin_id = "tcx-std-pn-2l"
        perp_pin = catalog.ports_lookup[perp_id]["pin-end"]
        perp_hole = catalog.ports_lookup[perp_id]["hole-b"]
        pin_l = catalog.ports_lookup[pin_id]["pin-left"]
        pin_r = catalog.ports_lookup[pin_id]["pin-right"]

        rb_pins: Dict[str, PartInstance] = {}
        for side_tag, rail, in_face in [("L", rail_l, "top"), ("R", rail_r, "bottom")]:
            rp = catalog.ports_lookup[rail.part_id][f"hole-{hole_idx}-{in_face}"]
            ppos, prot = solve_mate(perp_pin, rp, rail, twist_degrees=0.0)
            perp = PartInstance(f"{prefix}-rbp-{side_tag}", perp_id, ppos, prot, pin_color)
            _add_inst(perp)
            if not _add_mate(f"{prefix}-mrbp-{side_tag}", perp.id, "pin-end", rail.id, rp.id):
                return None
            upos, urot = solve_mate(pin_l, perp_hole, perp)
            pin = PartInstance(f"{prefix}-rbpin-{side_tag}", pin_id, upos, urot, pin_color)
            _add_inst(pin)
            if not _add_mate(f"{prefix}-mrbpin-{side_tag}", pin.id, "pin-left", perp.id, "hole-b"):
                return None
            rb_pins[side_tag] = pin

        rb_pos, rb_rot = solve_mate(
            catalog.ports_lookup[rb_id]["foot-l-pos"], pin_r, rb_pins["L"], twist_degrees=90.0
        )
        rb = PartInstance(f"{prefix}-rollbar", rb_id, rb_pos, rb_rot, primary_color)
        _add_inst(rb)
        if not _add_mate(f"{prefix}-mrb-L", rb.id, "foot-l-pos", rb_pins["L"].id, "pin-right"):
            return None
        if not _add_mate(f"{prefix}-mrb-R", rb.id, "foot-r-pos", rb_pins["R"].id, "pin-right"):
            return None
        return res

    # ------------------------------------------------------------------
    # 17. MOUNT_REAR_WING (7 parts, or 15 parts with integrated LED taillight bar!)
    # ------------------------------------------------------------------
    if action.kind == "MOUNT_REAR_WING":
        wing_id = str(p["wing_id"])
        pylon_id = str(p.get("pylon_id", "tcx-std-bm-05"))
        hole_idx = int(p["hole_idx"])
        with_taillight = bool(p.get("with_taillight", False))
        rail_l = by_id.get(str(meta.get("rail_l_id", "")))
        rail_r = by_id.get(str(meta.get("rail_r_id", "")))
        if rail_l is None or rail_r is None or wing_id not in catalog.parts:
            return None
        pylon_holes = BEAM_HOLES.get(pylon_id, 5)
        pin_id = "tcx-std-pn-2l"
        pin_l = catalog.ports_lookup[pin_id]["pin-left"]
        pin_r = catalog.ports_lookup[pin_id]["pin-right"]

        wp_ids: Dict[str, PartInstance] = {}
        pylons: Dict[str, PartInstance] = {}
        for side_tag, rail, in_face, p_face, twist_up in [
            ("L", rail_l, "top", "top", 90.0),
            ("R", rail_r, "bottom", "bottom", -90.0),
        ]:
            rp = catalog.ports_lookup[rail.part_id][f"hole-{hole_idx}-{in_face}"]
            ppos, prot = solve_mate(pin_l, rp, rail)
            bp = PartInstance(f"{prefix}-wpin-{side_tag}", pin_id, ppos, prot, pin_color)
            _add_inst(bp)
            if not _add_mate(f"{prefix}-mwpin-{side_tag}", bp.id, "pin-left", rail.id, rp.id):
                return None

            bot_hole = f"hole-{pylon_holes - 1}-{p_face}"
            py_pos, py_rot = solve_mate(catalog.ports_lookup[pylon_id][bot_hole], pin_r, bp, twist_degrees=twist_up)
            pylon = PartInstance(f"{prefix}-pylon-{side_tag}", pylon_id, py_pos, py_rot, chassis_color)
            _add_inst(pylon)
            if not _add_mate(f"{prefix}-mpy-{side_tag}", pylon.id, bot_hole, bp.id, "pin-right"):
                return None
            pylons[side_tag] = pylon

            top_hole = f"hole-0-{p_face}"
            wp_pos, wp_rot = solve_mate(pin_l, catalog.ports_lookup[pylon_id][top_hole], pylon)
            wp = PartInstance(f"{prefix}-wtop-{side_tag}", pin_id, wp_pos, wp_rot, pin_color)
            _add_inst(wp)
            if not _add_mate(f"{prefix}-mwtop-{side_tag}", wp.id, "pin-left", pylon.id, top_hole):
                return None
            wp_ids[side_tag] = wp

        wing_inst: Optional[PartInstance] = None
        w_l_port, w_r_port = "pylon-l-pos", "pylon-r-neg"
        for wl, wr in [("pylon-l-pos", "pylon-r-neg"), ("pylon-l-neg", "pylon-r-pos")]:
            if wl not in catalog.ports_lookup[wing_id] or wr not in catalog.ports_lookup[wing_id]:
                continue
            for twist in (0.0, 90.0, 180.0, 270.0):
                wpos, wrot = solve_mate(catalog.ports_lookup[wing_id][wl], pin_r, wp_ids["L"], twist_degrees=twist)
                cand = PartInstance(f"{prefix}-wing", wing_id, wpos, wrot, chassis_color)
                by_id[cand.id] = cand
                probe = Mate("__w", Endpoint(cand.id, wr), Endpoint(wp_ids["R"].id, "pin-right"))
                try:
                    dist, dot, phase = mate_error(probe, by_id, catalog.ports_lookup)
                    if dist <= 0.02 and dot <= -0.999 and phase <= 0.001:
                        wing_inst = cand
                        w_l_port, w_r_port = wl, wr
                        break
                except Exception:
                    pass
                del by_id[cand.id]
            if wing_inst is not None:
                break
        if wing_inst is None:
            return None
        del by_id[wing_inst.id]
        _add_inst(wing_inst)
        if not _add_mate(f"{prefix}-mwl", wing_inst.id, w_l_port, wp_ids["L"].id, "pin-right"):
            return None
        if not _add_mate(f"{prefix}-mwr", wing_inst.id, w_r_port, wp_ids["R"].id, "pin-right"):
            return None

        # Optional integrated rear LED taillight carrier bar (+8 parts -> 15 parts total!)
        if with_taillight and abs(float(meta.get("rail_z", 0.0)) - 24.0) < 0.1:
            perp_id = "tcx-std-pn-perp"
            rbar_id = "tcx-std-bm-07"
            tl_id = "tcx-std-bd-lamp-3l"
            perp_pin = catalog.ports_lookup[perp_id]["pin-end"]
            perp_hb = catalog.ports_lookup[perp_id]["hole-b"]
            rb_pins: Dict[str, PartInstance] = {}
            tl_h = f"hole-{pylon_holes - 2}"
            for side, p_face, tw_tp in [("L", "top", 90.0), ("R", "bottom", -90.0)]:
                py = pylons[side]
                tp_pos, tp_rot = solve_mate(perp_pin, catalog.ports_lookup[pylon_id][f"{tl_h}-{p_face}"], py, twist_degrees=tw_tp)
                tp = PartInstance(f"{prefix}-tlp-{side}", perp_id, tp_pos, tp_rot, pin_color)
                _add_inst(tp)
                if not _add_mate(f"{prefix}-mtlp-{side}", tp.id, "pin-end", py.id, f"{tl_h}-{p_face}"):
                    return None
                rbp_pos, rbp_rot = solve_mate(pin_l, perp_hb, tp)
                rbp = PartInstance(f"{prefix}-tlbp-{side}", pin_id, rbp_pos, rbp_rot, pin_color)
                _add_inst(rbp)
                if not _add_mate(f"{prefix}-mtlbp-{side}", rbp.id, "pin-left", tp.id, "hole-b"):
                    return None
                rb_pins[side] = rbp

            rpos, rrot = solve_mate(catalog.ports_lookup[rbar_id]["hole-6-bottom"], pin_r, rb_pins["L"], twist_degrees=180.0)
            rbar = PartInstance(f"{prefix}-rear-bar", rbar_id, rpos, rrot, chassis_color)
            _add_inst(rbar)
            if not _add_mate(f"{prefix}-mrbar-L", rbar.id, "hole-6-bottom", rb_pins["L"].id, "pin-right"):
                return None
            if not _add_mate(f"{prefix}-mrbar-R", rbar.id, "hole-0-bottom", rb_pins["R"].id, "pin-right"):
                return None

            tl_pins: Dict[str, PartInstance] = {}
            for side, rhole in [("L", "hole-4-top"), ("R", "hole-2-top")]:
                lp_pos, lp_rot = solve_mate(pin_l, catalog.ports_lookup[rbar_id][rhole], rbar)
                lp = PartInstance(f"{prefix}-tllp-{side}", pin_id, lp_pos, lp_rot, pin_color)
                _add_inst(lp)
                if not _add_mate(f"{prefix}-mtllp-{side}", lp.id, "pin-left", rbar.id, rhole):
                    return None
                tl_pins[side] = lp

            tl_pos, tl_rot = solve_mate(catalog.ports_lookup[tl_id]["mount-r-back"], pin_r, tl_pins["L"], twist_degrees=-90.0)
            tl = PartInstance(f"{prefix}-tail-lamp", tl_id, tl_pos, tl_rot, "#d92626")
            _add_inst(tl)
            if not _add_mate(f"{prefix}-mtl-L", tl.id, "mount-r-back", tl_pins["L"].id, "pin-right"):
                return None
            if not _add_mate(f"{prefix}-mtl-R", tl.id, "mount-l-back", tl_pins["R"].id, "pin-right"):
                return None
        return res

    return None
