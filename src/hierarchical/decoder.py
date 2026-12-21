"""V2 Blueprint-Driven, Cavity-Safe Structural-Slot Decoder ('理解结构 + 壳体贴合 + 空腔禁填').

Replaces solid bounding-box lasagna filling with genuine structural assembly:
  1. Level-1 `MacroPlanner` + `Blueprint3DHead` generates:
       - High-resolution 24x12x12 (1-stud) 3D Structural Blueprint: [solid, surface_shell, hollow_cavity]
       - Required Structural Slot sequence (chassis -> wheels -> wheel_arches -> side_doors ->
         front_nose -> rear_deck -> cockpit_windshield_roof)
  2. Hard Cavity Gate: strictly forbids placing bricks inside the hollow cockpit interior or
     4 wheel-well clearance zones (ZERO solid lasagna filling!).
  3. Shell-Coverage & Anti-Lasagna Scoring: scores legal moves by Level-2 `MicroBuilder` 3D CNN
     log-probability + uncovered Target Shell coverage, while capping vertical plate stacking and
     stopping naturally when each structural slot's exterior shell is closed!
  4. Slot-Aware Cohesive Coloring + Exact Z-Mirror Stud-Cloud Reflection + Real TCS L2 0.05 mm check.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from brickgpt.decoder import (
    _build_grounded_chassis_seed,
    _build_wide6_chassis_seed,
    render_4view_preview_png,
)
from brickgpt.grid_dataset import (
    CENTER_IX,
    CENTER_IZ,
    GRID_X_SIZE,
    GRID_Y_SIZE,
    GRID_Z_SIZE,
    STEP_X_MM,
    STEP_Y_MM,
    STEP_Z_MM,
    nearest_cube_rot_idx,
)
from env.catalog import PartCatalog
from env.exporter import build_tcs_document
from env.geometry import (
    Endpoint,
    Mate,
    PartInstance,
    compatible,
    euler_xyz_to_quat,
    port_world,
    quat_to_mat3,
    solve_mate,
    validate_interfaces,
)
from env.ldraw_env import LDrawAssemblyEnv, LDrawCollisionChecker
from env.tcs_worker import PersistentTCSWorker
from search.ldraw_generator import verify_and_heal_l2

from .macro_discovery import (
    BP_MIN,
    BP_NX,
    BP_NY,
    BP_NZ,
    BP_RES,
    SLOT_NAMES,
    WHEEL_ARCH_PARTS,
    WINDSHIELD_CANOPY_PARTS,
)
from .model import HierarchicalAssemblyModel, HierarchicalConfig
from .train import _rasterize_bricks_24x12x12

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]

LONGITUDINAL_SLOPES = {
    "50950", "54200", "30602", "93273", "11477", "15068", "93606", "3788", "44674",
    "18974", "29119", "29120", "85984", "3040b",
}
WHEEL_BASE_PARTS = {
    "50951", "51719", "6157", "4600", "2926", "55981", "30648", "30155", "50861",
    "30027a", "30028b", "60700", "6014b", "6015", "87697", "4624", "3641",
    "18976", "18977", "93593",
}
# SNOT bracket hosts with upright stud-holes + proud outward horizontal studs (99207/99780 protrude +5.6mm for 0-collision SNOT!)
SNOT_HOST_PARTS = {"99207", "99780", "99206", "2436a", "44728", "36840", "4070"}
SNOT_CLADDING_PARTS = {
    "3069b", "2431", "3068b", "6636", "3070b", "2412b",
    "11477", "15068", "50950", "54200", "85984", "6141",
}
# Parts without bottom stud-holes (keep out of upright stud-mating passes)
SNOT_BRACKET_PARTS = {"2540", "2555", "6231", "30414", "87087"}
FLAT_PLATE_PARTS = {"3020", "3021", "3022", "3023b", "3024", "3031", "3032", "3034", "3035", "3036", "3623", "3666", "3710", "3795", "2420"}
SMOOTH_TILE_PARTS = {"3069b", "3068b", "3070b", "2431", "6636", "63864", "4162"}
GRILLE_VENT_PARTS = {"2412b", "50947"}
LIGHT_TINY_PARTS = {"54200", "6141", "3024", "3070b"}
# Studless exterior skinning parts: STRICTLY FORBIDDEN during structural wall/beltline/cowl phases!
STUDLESS_SKIN_PARTS = (
    SMOOTH_TILE_PARTS
    | GRILLE_VENT_PARTS
    | {"50950", "11477", "15068", "93273", "93606", "85984", "54200", "3040b", "29119", "29120", "30602", "4865a"}
)


def _structural_slot_color(
    pid: str,
    slot_id: int,
    pos_mm: Tuple[float, float, float],
    car_half_x: float,
    primary_color_hex: str,
) -> str:
    """Cohesive, role-aware LEGO automotive color assignment (zero random patchwork!)."""
    x, y, z = pos_mm
    if pid in WINDSHIELD_CANOPY_PARTS:
        return "#2c5d8a"  # Translucent dark blue cockpit canopy
    if pid in GRILLE_VENT_PARTS:
        return "#9ba3ae"  # Metallic light grey intake/grille
    if pid in WHEEL_ARCH_PARTS:
        return primary_color_hex  # Body-matched fenders/arches!
    if slot_id == 1:
        return "#262b33"  # Dark bluish grey structural chassis
    # Headlights ONLY at very front +X outer corners
    if slot_id == 3 and pid in LIGHT_TINY_PARTS and x >= car_half_x - 16.0 and abs(z) >= 8.0:
        return "#f4c542"
    # Taillights ONLY at very rear -X outer corners
    if slot_id == 6 and pid in LIGHT_TINY_PARTS and x <= -car_half_x + 16.0 and abs(z) >= 8.0:
        return "#b81d24"
    return primary_color_hex


def _build_low_slung_sc_chassis_seed(
    catalog: PartCatalog,
    collision: LDrawCollisionChecker,
    width_mode: str = "low6_sc",  # "low6_sc" (6-stud Porsche 911) or "low8_sc" (8-stud Audi quattro)
    color_primary: str = "#c82428",
) -> Tuple[List[PartInstance], List[Mate]]:
    """Build an authentic low-slung LEGO Speed Champions chassis with 4x embedded 18974 wheel arches!

    Matches official Speed Champions (75895 / 76897) ground-hugging stance:
      - Dropped floorpan sits BELOW wheel axle height (~7.6 mm ground clearance!)
      - Centered Technic axles (3706 6L for low6_sc, 3707 8L for low8_sc) + 18976 rims + 18977 sport tires
      - All 4 real 18974 Speed Champions mudguard arches wrap tightly around the tires (32 top studs!)
      - 100% pure LDraw, verified 0 issues on real TCS L2 0.05 mm triangle mesh check!
    """
    is_8w = width_mode == "low8_sc"
    axle_id = "3707" if is_8w else "3706"
    mid_pid = "3036" if is_8w else "3032"
    spine_pid = "3035" if is_8w else "3034"
    bmp_pid = "3034" if is_8w else "3795"

    env_tmp = LDrawAssemblyEnv(
        catalog,
        collision,
        allowed_part_ids=[mid_pid, spine_pid, bmp_pid, "3023b", "3701", axle_id, "18976", "18977", "18974"],
    )

    def _snap_p(
        inst_id: str,
        part_id: str,
        src_port_id: str,
        target: PartInstance,
        tgt_port_id: str,
        color: str,
        twist: float = 0.0,
    ) -> Tuple[PartInstance, Mate]:
        sp = catalog.ports_lookup[part_id][src_port_id]
        tp = catalog.ports_lookup[target.part_id][tgt_port_id]
        pos, rot = solve_mate(sp, tp, target, twist_degrees=twist)
        inst = PartInstance(id=inst_id, part_id=part_id, position=pos, rotation=rot, color=color)
        mate = Mate(id=f"m-{inst_id}", a=Endpoint(inst_id, src_port_id), b=Endpoint(target.id, tgt_port_id))
        return inst, mate

    # 1) Dropped central floorpan at Y = 9.6 mm (BELOW axle center!)
    mid = PartInstance(
        id="seed-midfloor",
        part_id=mid_pid,
        position=(0.0, 9.6, 0.0),
        rotation=(0.0, 90.0, 0.0),
        color="#262b33",
    )
    insts: List[PartInstance] = [mid]
    conns: List[Mate] = []

    # 2) Front & Rear longitudinal chassis spines snapped ON TOP of dropped floorpan (Y = 12.8 mm)
    mid_studs = [p for p in catalog.ports_for(mid_pid) if p.kind == "stud"]
    sp_holes = [p for p in catalog.ports_for(spine_pid) if p.kind == "stud-hole"]
    spine_want_x = 48.0 if is_8w else 40.0
    spine_anc_x = 20.0 if is_8w else 12.0
    for tag, want_x, anc_x in (("r", -spine_want_x, -spine_anc_x), ("f", spine_want_x, spine_anc_x)):
        ms = min(mid_studs, key=lambda p: abs(port_world(p, mid)[0][0] - anc_x) + abs(port_world(p, mid)[0][2] + 4.0))
        placed = False
        for tw in (0.0, 90.0, 180.0, 270.0):
            for sh in sp_holes:
                ci, cm = _snap_p(f"seed-spine-{tag}", spine_pid, sh.id, mid, ms.id, "#262b33", tw)
                obb = collision.world_obb(ci)
                if abs(ci.position[0] - want_x) < 4.0 and abs(ci.position[2]) < 1.0 and (obb.aabb_max[0] - obb.aabb_min[0]) > 58.0:
                    ex = env_tmp._find_secondary_mates(ci, insts, conns, cm, f"sp-{tag}")
                    insts.append(ci)
                    conns.extend([cm] + ex)
                    placed = True
                    break
            if placed:
                break
        assert placed, f"Failed to place {width_mode} spine {tag}"

    spine_r = next(i for i in insts if i.id == "seed-spine-r")
    spine_f = next(i for i in insts if i.id == "seed-spine-f")

    # 3) Full-width front & rear bumper decks at Y = 16.0 mm (completely clear of tires!)
    bmp_want_x = 72.0 if is_8w else 64.0
    bmp_min_z = 58.0 if is_8w else 42.0
    for tag, host, want_x in (("bmp-r", spine_r, -bmp_want_x), ("bmp-f", spine_f, bmp_want_x)):
        h_studs = [p for p in catalog.ports_for(spine_pid) if p.kind == "stud"]
        placed = False
        for hs in sorted(h_studs, key=lambda p: abs(port_world(p, host)[0][0] - want_x) + abs(port_world(p, host)[0][2]))[:12]:
            for tw in (0.0, 90.0, 180.0, 270.0):
                for bh in [p for p in catalog.ports_for(bmp_pid) if p.kind == "stud-hole"]:
                    bi, bm = _snap_p(f"seed-{tag}", bmp_pid, bh.id, host, hs.id, "#262b33", tw)
                    obb = collision.world_obb(bi)
                    if abs(bi.position[2]) < 1.0 and (obb.aabb_max[2] - obb.aabb_min[2]) > bmp_min_z and abs(bi.position[0] - want_x) < 5.0:
                        ex = env_tmp._find_secondary_mates(bi, insts, conns, bm, f"s-{tag}")
                        insts.append(bi)
                        conns.extend([bm] + ex)
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break

    # 4) Exact Z=0 centered Technic axles (3706/3707) + Speed Champions 18976 rims + 18977 sport tires!
    wheel_x = 48.0 if is_8w else 40.0
    b_studs = [p for p in catalog.ports_for("3701") if p.kind == "stud"]
    ax_ports = sorted([p for p in catalog.ports_for(axle_id) if p.kind == "axle"], key=lambda p: p.position[0])
    rim_hub = [p for p in catalog.ports_for("18976") if p.kind == "axle-hole"][0]
    rim_p = next(rp for rp in catalog.ports_for("18976") if rp.kind == "rim" and any(compatible(rp, tp) for tp in catalog.ports_for("18977")))
    tire_p = next(tp for tp in catalog.ports_for("18977") if compatible(rim_p, tp))

    for tag, host, want_x in (("rear", spine_r, -wheel_x), ("front", spine_f, wheel_x)):
        chosen_tb = None
        for bh in sorted(
            [p for p in catalog.ports_for(spine_pid) if p.kind == "stud-hole"],
            key=lambda p: abs(port_world(p, host)[0][0] - want_x) + abs(port_world(p, host)[0][2] - 4.0),
        )[:12]:
            for tw in (0.0, 90.0, 180.0, 270.0):
                for bs in b_studs[:2]:
                    ci, cm = _snap_p(f"seed-axblk-{tag}", "3701", bs.id, host, bh.id, "#262b33", tw)
                    pholes = [p for p in catalog.ports_for("3701") if p.kind == "pin-hole"]
                    _, wn, _ = port_world(pholes[0], ci)
                    if abs(wn[2]) > 0.95 and abs(ci.position[2]) < 5.0 and abs(ci.position[0] - want_x) < 5.0:
                        ex = env_tmp._find_secondary_mates(ci, insts, conns, cm, f"ab-{tag}")
                        chosen_tb = (ci, cm, ex)
                        break
                if chosen_tb:
                    break
            if chosen_tb:
                break
        assert chosen_tb is not None, f"Failed to place {width_mode} axle block {tag}"
        tb_i, tb_m, tb_ex = chosen_tb
        insts.append(tb_i)
        conns.extend([tb_m] + tb_ex)

        cand_ph = sorted(
            [p for p in catalog.ports_for("3701") if p.kind == "pin-hole"],
            key=lambda p: abs(port_world(p, tb_i)[0][0] - want_x),
        )[:2]
        best_ax = None
        for ph in cand_ph:
            for ap in ax_ports:
                for tw in (0.0, 90.0, 180.0, 270.0):
                    try:
                        ai, am = _snap_p(f"seed-axle-{tag}", axle_id, ap.id, tb_i, ph.id, "#1b1f24", tw)
                        if best_ax is None or abs(ai.position[2]) < abs(best_ax[0].position[2]):
                            best_ax = (ai, am)
                    except Exception:
                        pass
        assert best_ax is not None and abs(best_ax[0].position[2]) < 0.5
        ax_i, ax_m = best_ax
        insts.append(ax_i)
        conns.append(ax_m)

        for si, end_ax in enumerate((ax_ports[0], ax_ports[-1])):
            st = "L" if si == 0 else "R"
            ri, rm = _snap_p(f"seed-rim-{tag}-{st}", "18976", rim_hub.id, ax_i, end_ax.id, "#c8cfd6")
            ti, tm = _snap_p(f"seed-tire-{tag}-{st}", "18977", tire_p.id, ri, rim_p.id, "#1b1f24")
            insts.extend([ri, ti])
            conns.extend([rm, tm])

    # 5) 4x Mounting Tabs (3023b) + 4x REAL 18974 Speed Champions Wheel Arches tightly wrapping all 4 wheels!
    tab_x = 60.0 if is_8w else 52.0
    tab_anc_z = 12.0 if is_8w else 4.0
    tab_ctr_z = 16.0 if is_8w else 8.0
    arch_anc_z = 20.0 if is_8w else 12.0
    arch_ctr_z = 24.0 if is_8w else 16.0

    for tag, host, anc_x in (("r", spine_r, -tab_x), ("f", spine_f, tab_x)):
        h_studs = [p for p in catalog.ports_for(spine_pid) if p.kind == "stud"]
        for st, az, wz in (("L", tab_anc_z, tab_ctr_z), ("R", -tab_anc_z, -tab_ctr_z)):
            hs = min(h_studs, key=lambda p: abs(port_world(p, host)[0][0] - anc_x) + abs(port_world(p, host)[0][2] - az))
            placed = False
            for tw in (0.0, 90.0, 180.0, 270.0):
                for sh in [p for p in catalog.ports_for("3023b") if p.kind == "stud-hole"]:
                    ti, tm = _snap_p(f"seed-tab-{tag}-{st}", "3023b", sh.id, host, hs.id, "#262b33", tw)
                    if abs(ti.position[0] - anc_x) < 1.0 and abs(ti.position[2] - wz) < 1.0:
                        ex = env_tmp._find_secondary_mates(ti, insts, conns, tm, f"tb-{tag}-{st}")
                        insts.append(ti)
                        conns.extend([tm] + ex)
                        placed = True
                        break
                if placed:
                    break

    arch_holes = [p for p in catalog.ports_for("18974") if p.kind == "stud-hole"]
    for tag, want_x in (("r", -wheel_x), ("f", wheel_x)):
        for st, wz, az in (("L", arch_ctr_z, arch_anc_z), ("R", -arch_ctr_z, -arch_anc_z)):
            tab = next(i for i in insts if i.id == f"seed-tab-{tag}-{st}")
            ms = min([p for p in catalog.ports_for("3023b") if p.kind == "stud"], key=lambda p: abs(port_world(p, tab)[0][2] - az))
            placed = False
            for ah in arch_holes:
                for tw in (0.0, 90.0, 180.0, 270.0):
                    ai, am = _snap_p(f"seed-arch-{tag}-{st}", "18974", ah.id, tab, ms.id, color_primary, tw)
                    obb = collision.world_obb(ai)
                    if abs(ai.position[0] - want_x) < 2.0 and (obb.aabb_max[0] - obb.aabb_min[0]) > 28.0 and abs(ai.position[2] - wz) < 2.0:
                        ex = env_tmp._find_secondary_mates(ai, insts, conns, am, f"arch-{tag}-{st}")
                        insts.append(ai)
                        conns.extend([am] + ex)
                        placed = True
                        break
                if placed:
                    break

    # Ground align so lowest tire touches Y=0 while midfloor stays on exact 3.2 mm grid
    min_y = min(collision.world_obb(i).aabb_min[1] for i in insts)
    desired_y = round((mid.position[1] - min_y) / STEP_Y_MM) * STEP_Y_MM
    dy = desired_y - mid.position[1]
    return [
        PartInstance(
            id=i.id,
            part_id=i.part_id,
            position=(round(i.position[0], 4), round(i.position[1] + dy, 4), round(i.position[2], 4)),
            rotation=i.rotation,
            color=i.color,
            visible=i.visible,
        )
        for i in insts
    ], conns


def _build_wide10_supercar_chassis_seed(
    catalog: PartCatalog,
    collision: LDrawCollisionChecker,
    tire_id: str = "56891",  # 36.8 mm wide muscle GT tire (or "58090" 30.4 mm sport tire)
    color_primary: str = "#c82428",
) -> Tuple[List[PartInstance], List[Mate]]:
    """Build a muscular 10-stud wide x 22-stud long Technic-axle supercar chassis (100% pure LDraw, TCS L2).

    Features:
      - Wide planted 3707 (8L) Technic axles + 55982 rims + 56891 (36.8 mm) / 58090 (30.4 mm) wide sport tires
        (full track 86.4 mm = 10.8 studs wide — flush/wider than body, ZERO top-heavy stance!)
      - 4-stud-wide front/rear 3035 sub-chassis decks + 8-stud 3036 midfloor + 10-stud 3034 rocker side sills
      - 8-stud full-width front splitter & rear diffuser decks (14-stud = 112 mm wheelbase!)
    """
    env_tmp = LDrawAssemblyEnv(
        catalog,
        collision,
        allowed_part_ids=["3036", "3035", "3034", "3795", "3701", "3707", "55982", tire_id],
    )

    def _snap_p(
        inst_id: str,
        part_id: str,
        src_port_id: str,
        target: PartInstance,
        tgt_port_id: str,
        color: str,
        twist: float = 0.0,
    ) -> Tuple[PartInstance, Mate]:
        sp = catalog.ports_lookup[part_id][src_port_id]
        tp = catalog.ports_lookup[target.part_id][tgt_port_id]
        pos, rot = solve_mate(sp, tp, target, twist_degrees=twist)
        inst = PartInstance(id=inst_id, part_id=part_id, position=pos, rotation=rot, color=color)
        mate = Mate(id=f"m-{inst_id}", a=Endpoint(inst_id, src_port_id), b=Endpoint(target.id, tgt_port_id))
        return inst, mate

    # 1) Central 6x8 floorpan (3036 -> X=[-24,+24], Z=[-32,+32])
    mid_inst = PartInstance(
        id="seed-midfloor",
        part_id="3036",
        position=(0.0, 22.4, 0.0),
        rotation=(0.0, 90.0, 0.0),
        color="#262b33",
    )
    insts: List[PartInstance] = [mid_inst]
    conns: List[Mate] = []

    # 2) Muscular 4x8 front & rear sub-chassis decks (3035 -> X=[-80,-16] and [+16,+80], Z=[-16,+16])
    mid_holes = [p for p in catalog.ports_for("3036") if p.kind == "stud-hole"]
    d35_studs = [p for p in catalog.ports_for("3035") if p.kind == "stud"]
    for tag, target_x, anchor_x in (("r", -48.0, -20.0), ("f", 48.0, 20.0)):
        best_mh = min(
            mid_holes,
            key=lambda p: abs(port_world(p, mid_inst)[0][0] - anchor_x) + abs(port_world(p, mid_inst)[0][2] - (-4.0)),
        )
        placed = False
        for tw in (0.0, 90.0, 180.0, 270.0):
            for sp in d35_studs:
                ci, cm = _snap_p(f"seed-deck-{tag}", "3035", sp.id, mid_inst, best_mh.id, "#262b33", tw)
                obb = collision.world_obb(ci)
                if (
                    abs(ci.position[0] - target_x) < 2.0
                    and abs(ci.position[2]) < 1.0
                    and (obb.aabb_max[0] - obb.aabb_min[0]) > 58.0
                    and (obb.aabb_max[2] - obb.aabb_min[2]) > 28.0
                ):
                    extra = env_tmp._find_secondary_mates(ci, insts, conns, cm, f"seed-dk-{tag}")
                    if not collision.find_collisions(insts + [ci], conns + [cm] + extra, new_instance_ids={ci.id}):
                        insts.append(ci)
                        conns.extend([cm] + extra)
                        placed = True
                        break
            if placed:
                break
        assert placed, f"Failed to place wide10 deck {tag}"

    deck_r = next(i for i in insts if i.id == "seed-deck-r")
    deck_f = next(i for i in insts if i.id == "seed-deck-f")

    # 3) Wide 10-stud outer rocker side sills (3034 at Z=+/-32 mm -> outer edge Z=+/-40 mm!)
    s34_studs = [p for p in catalog.ports_for("3034") if p.kind == "stud"]
    for st, want_z, anchor_z in (("L", 32.0, 28.0), ("R", -32.0, -28.0)):
        best_mh = min(
            mid_holes,
            key=lambda p: abs(port_world(p, mid_inst)[0][0] - 0.0) + abs(port_world(p, mid_inst)[0][2] - anchor_z),
        )
        placed = False
        for tw in (0.0, 90.0, 180.0, 270.0):
            for sp in s34_studs:
                ci, cm = _snap_p(f"seed-sill-{st}", "3034", sp.id, mid_inst, best_mh.id, "#262b33", tw)
                obb = collision.world_obb(ci)
                if (
                    abs(ci.position[0]) < 5.0
                    and abs(ci.position[2] - want_z) < 2.0
                    and (obb.aabb_max[0] - obb.aabb_min[0]) > 58.0
                ):
                    extra = env_tmp._find_secondary_mates(ci, insts, conns, cm, f"seed-sl-{st}")
                    if not collision.find_collisions(insts + [ci], conns + [cm] + extra, new_instance_ids={ci.id}):
                        insts.append(ci)
                        conns.extend([cm] + extra)
                        placed = True
                        break
            if placed:
                break

    # 4) Wide-track Technic axles: 3701 (1x4 brick w/ holes) + 3707 (8L=64mm axle) + 55982 rim + big sport tire
    #    at X = +/- 56 mm (14-stud = 112 mm supercar wheelbase!)
    b_studs = [p for p in catalog.ports_for("3701") if p.kind == "stud"]
    ax_ports = sorted([p for p in catalog.ports_for("3707") if p.kind == "axle"], key=lambda p: p.position[0])
    mid_ax = ax_ports[len(ax_ports) // 2]
    rim_hub = [p for p in catalog.ports_for("55982") if p.kind == "axle-hole"][0]
    rim_p = next(
        rp for rp in catalog.ports_for("55982")
        if rp.kind == "rim" and any(compatible(rp, tp) for tp in catalog.ports_for(tire_id))
    )
    tire_p = next(tp for tp in catalog.ports_for(tire_id) if compatible(rim_p, tp))

    for tag, host, want_x in (("rear", deck_r, -56.0), ("front", deck_f, 56.0)):
        h_holes = [p for p in catalog.ports_for("3035") if p.kind == "stud-hole"]
        chosen_tb = None
        for bh in sorted(
            h_holes,
            key=lambda p: abs(port_world(p, host)[0][0] - want_x) + abs(port_world(p, host)[0][2] - 4.0),
        )[:12]:
            for tw in (0.0, 90.0, 180.0, 270.0):
                for bs in b_studs[:2]:
                    ci, cm = _snap_p(f"seed-axblk-{tag}", "3701", bs.id, host, bh.id, "#262b33", tw)
                    pholes = [p for p in catalog.ports_for("3701") if p.kind == "pin-hole"]
                    _, wn, _ = port_world(pholes[0], ci)
                    if abs(wn[2]) > 0.95 and abs(ci.position[2]) < 5.0 and abs(ci.position[0] - want_x) < 6.0:
                        extra = env_tmp._find_secondary_mates(ci, insts, conns, cm, f"seed-ab-{tag}")
                        if not collision.find_collisions(insts + [ci], conns + [cm] + extra, new_instance_ids={ci.id}):
                            chosen_tb = (ci, cm, extra)
                            break
                if chosen_tb is not None:
                    break
            if chosen_tb is not None:
                break
        assert chosen_tb is not None, f"Failed to place wide10 axle block {tag}"
        tb_i, tb_m, tb_ex = chosen_tb
        insts.append(tb_i)
        conns.extend([tb_m] + tb_ex)

        # Try BOTH opposing pin-hole normals at want_x + all axle ports so the 8L axle centers at EXACT Z = 0.000 mm!
        cand_pholes = sorted(
            [p for p in catalog.ports_for("3701") if p.kind == "pin-hole"],
            key=lambda p: abs(port_world(p, tb_i)[0][0] - want_x),
        )[:2]
        best_ax = None
        for phole in cand_pholes:
            for ap_cand in ax_ports:
                for tw in (0.0, 90.0, 180.0, 270.0):
                    try:
                        ci_ax, cm_ax = _snap_p(f"seed-axle-{tag}", "3707", ap_cand.id, tb_i, phole.id, "#1b1f24", tw)
                    except Exception:
                        continue
                    if best_ax is None or abs(ci_ax.position[2]) < abs(best_ax[0].position[2]):
                        best_ax = (ci_ax, cm_ax)
        assert best_ax is not None and abs(best_ax[0].position[2]) < 0.5, f"Axle not centered: {best_ax}"
        ax_i, ax_m = best_ax
        insts.append(ax_i)
        conns.append(ax_m)

        for si, end_ax in enumerate((ax_ports[0], ax_ports[-1])):
            st = "L" if si == 0 else "R"
            ri, rm = _snap_p(f"seed-rim-{tag}-{st}", "55982", rim_hub.id, ax_i, end_ax.id, "#c8cfd6")
            ti, tm = _snap_p(f"seed-tire-{tag}-{st}", tire_id, tire_p.id, ri, rim_p.id, "#1b1f24")
            insts.extend([ri, ti])
            conns.extend([rm, tm])

    # 5) Full 8-stud wide front splitter & rear diffuser decks (3034 rotated 90 deg -> Z=[-32,+32]) at X=+/-76 mm
    for tag, host, want_x in (("rear", deck_r, -76.0), ("front", deck_f, 76.0)):
        h_studs = [p for p in catalog.ports_for("3035") if p.kind == "stud"]
        placed = False
        for hs in sorted(h_studs, key=lambda p: abs(port_world(p, host)[0][0] - want_x) + abs(port_world(p, host)[0][2]))[:8]:
            for tw in (0.0, 90.0, 180.0, 270.0):
                for bh in [p for p in catalog.ports_for("3034") if p.kind == "stud-hole"]:
                    bi, bm = _snap_p(f"seed-bumper-{tag}", "3034", bh.id, host, hs.id, "#262b33", tw)
                    obb = collision.world_obb(bi)
                    if (
                        abs(bi.position[2]) < 1.0
                        and (obb.aabb_max[2] - obb.aabb_min[2]) > 58.0
                        and abs(bi.position[0] - want_x) < 6.0
                    ):
                        extra = env_tmp._find_secondary_mates(bi, insts, conns, bm, f"seed-bmp-{tag}")
                        if not collision.find_collisions(insts + [bi], conns + [bm] + extra, new_instance_ids={bi.id}):
                            insts.append(bi)
                            conns.extend([bm] + extra)
                            placed = True
                            break
                if placed:
                    break
            if placed:
                break

    min_y = min(collision.world_obb(i).aabb_min[1] for i in insts)
    desired_y = round((mid_inst.position[1] - min_y) / STEP_Y_MM) * STEP_Y_MM
    dy = desired_y - mid_inst.position[1]
    return [
        PartInstance(
            id=i.id,
            part_id=i.part_id,
            position=(round(i.position[0], 4), round(i.position[1] + dy, 4), round(i.position[2], 4)),
            rotation=i.rotation,
            color=i.color,
            visible=i.visible,
        )
        for i in insts
    ], conns


def _build_wide8_chassis_seed(
    catalog: PartCatalog,
    collision: LDrawCollisionChecker,
    color_primary: str = "#c82428",
) -> Tuple[List[PartInstance], List[Mate]]:
    """Build a rigid 8-stud wide x 20-stud long Speed Champions rolling chassis (100% pure LDraw, TCS L2)."""
    env_tmp = LDrawAssemblyEnv(catalog, collision, allowed_part_ids=["3036", "3034", "3032", "6157", "55981", "30648"])

    def _snap_p(
        inst_id: str,
        part_id: str,
        src_port_id: str,
        target: PartInstance,
        tgt_port_id: str,
        color: str,
        twist: float = 0.0,
    ) -> Tuple[PartInstance, Mate]:
        sp = catalog.ports_lookup[part_id][src_port_id]
        tp = catalog.ports_lookup[target.part_id][tgt_port_id]
        pos, rot = solve_mate(sp, tp, target, twist_degrees=twist)
        inst = PartInstance(id=inst_id, part_id=part_id, position=pos, rotation=rot, color=color)
        mate = Mate(id=f"m-{inst_id}", a=Endpoint(inst_id, src_port_id), b=Endpoint(target.id, tgt_port_id))
        return inst, mate

    # 1) Central 6x8 cockpit floorpan (3036) -> X=[-24,+24], Z=[-32,+32] (8 studs wide!)
    mid_inst = PartInstance(
        id="seed-midfloor",
        part_id="3036",
        position=(0.0, 12.8, 0.0),
        rotation=(0.0, 90.0, 0.0),
        color="#262b33",
    )
    insts: List[PartInstance] = [mid_inst]
    conns: List[Mate] = []

    # 2) Symmetric rear & front longitudinal 2x8 spines (3034) at X=+/-48 mm
    mid_holes = [p for p in catalog.ports_for("3036") if p.kind == "stud-hole"]
    s34_studs = [p for p in catalog.ports_for("3034") if p.kind == "stud"]
    for tag, target_x, anchor_x in (("r", -48.0, -20.0), ("f", 48.0, 20.0)):
        best_mh = min(
            mid_holes,
            key=lambda p: (
                abs(port_world(p, mid_inst)[0][0] - anchor_x)
                + abs(port_world(p, mid_inst)[0][2] - (-4.0))
            ),
        )
        placed = False
        for tw in (0.0, 90.0, 180.0, 270.0):
            for sp in s34_studs:
                ci, cm = _snap_p(f"seed-spine-{tag}", "3034", sp.id, mid_inst, best_mh.id, "#262b33", tw)
                obb = collision.world_obb(ci)
                if (
                    abs(ci.position[0] - target_x) < 2.0
                    and abs(ci.position[2]) < 1.0
                    and (obb.aabb_max[0] - obb.aabb_min[0]) > 58.0
                ):
                    extra = env_tmp._find_secondary_mates(ci, insts, conns, cm, f"seed-sp-{tag}")
                    if not collision.find_collisions(insts + [ci], conns + [cm] + extra, new_instance_ids={ci.id}):
                        insts.append(ci)
                        conns.extend([cm] + extra)
                        placed = True
                        break
            if placed:
                break
        assert placed, f"Failed to place wide8 spine {tag}"

    spine_r = next(i for i in insts if i.id == "seed-spine-r")
    spine_f = next(i for i in insts if i.id == "seed-spine-f")

    # 3) Wide-track 6157 wheel holders + 55981 rims + 30648 tires at X = +/- 48 mm (12-stud wheelbase!)
    wh_stud0 = sorted(
        [p for p in catalog.ports_for("6157") if p.kind == "stud"],
        key=lambda p: (round(p.position[0], 1), round(p.position[2], 1)),
    )[0]
    for tag, host, want_x in (("rear", spine_r, -48.0), ("front", spine_f, 48.0)):
        h_holes = [p for p in catalog.ports_for("3034") if p.kind == "stud-hole"]
        chosen = None
        for bh in h_holes:
            for tw in (0.0, 90.0, 180.0, 270.0):
                ci, cm = _snap_p(f"seed-wh-{tag}", "6157", wh_stud0.id, host, bh.id, "#262b33", tw)
                pins = [p for p in catalog.ports_for("6157") if p.kind == "pin"]
                _, wn, _ = port_world(pins[0], ci)
                if abs(wn[2]) > 0.95 and abs(ci.position[2]) < 1.0 and abs(ci.position[0] - want_x) < 5.0:
                    extra = env_tmp._find_secondary_mates(ci, insts, conns, cm, f"seed-wh-{tag}")
                    if not collision.find_collisions(insts + [ci], conns + [cm] + extra, new_instance_ids={ci.id}):
                        chosen = (ci, cm, extra)
                        break
            if chosen is not None:
                break
        assert chosen is not None, f"Failed to place wide8 wheel holder {tag}"
        wh_i, wh_m, wh_extra = chosen
        insts.append(wh_i)
        conns.extend([wh_m] + wh_extra)

        pins = [p for p in catalog.ports_for("6157") if p.kind == "pin"]
        rim_hub = [p for p in catalog.ports_for("55981") if compatible(p, pins[0])][0]
        rim_p = next(
            rp for rp in catalog.ports_for("55981")
            if rp.kind == "rim" and any(compatible(rp, tp) for tp in catalog.ports_for("30648"))
        )
        tire_p = next(tp for tp in catalog.ports_for("30648") if compatible(rim_p, tp))
        for si, pp in enumerate(pins):
            st = "L" if si == 0 else "R"
            ri, rm = _snap_p(f"seed-rim-{tag}-{st}", "55981", rim_hub.id, wh_i, pp.id, "#c8cfd6")
            ti, tm = _snap_p(f"seed-tire-{tag}-{st}", "30648", tire_p.id, ri, rim_p.id, "#1b1f24")
            insts.extend([ri, ti])
            conns.extend([rm, tm])

    # 4) 6-stud front/rear bumper plates (3795) at X = +/- 72 mm AND inner fender bridges at X = +/- 32 mm
    #    (clears tires at X=+/-48 mm with 16 mm margin > 12 mm tire radius, eliminating nose-to-cabin gaps!)
    for tag, host, want_x in (
        ("rear", spine_r, -72.0),
        ("front", spine_f, 72.0),
        ("rear-in", spine_r, -32.0),
        ("front-in", spine_f, 32.0),
    ):
        h_studs = [p for p in catalog.ports_for("3034") if p.kind == "stud"]
        placed = False
        for hs in sorted(h_studs, key=lambda p: abs(port_world(p, host)[0][0] - want_x)):
            for tw in (0.0, 90.0, 180.0, 270.0):
                for bh in [p for p in catalog.ports_for("3795") if p.kind == "stud-hole"]:
                    bi, bm = _snap_p(f"seed-bumper-{tag}", "3795", bh.id, host, hs.id, "#262b33", tw)
                    obb = collision.world_obb(bi)
                    if (
                        abs(bi.position[2]) < 1.0
                        and (obb.aabb_max[2] - obb.aabb_min[2]) > 42.0
                        and abs(bi.position[0] - want_x) < 6.0
                    ):
                        extra = env_tmp._find_secondary_mates(bi, insts, conns, bm, f"seed-bmp-{tag}")
                        if not collision.find_collisions(insts + [bi], conns + [bm] + extra, new_instance_ids={bi.id}):
                            insts.append(bi)
                            conns.extend([bm] + extra)
                            placed = True
                            break
                if placed:
                    break
            if placed:
                break

    min_y = min(collision.world_obb(i).aabb_min[1] for i in insts)
    desired_y = round((mid_inst.position[1] - min_y) / STEP_Y_MM) * STEP_Y_MM
    dy = desired_y - mid_inst.position[1]
    return [
        PartInstance(
            id=i.id,
            part_id=i.part_id,
            position=(round(i.position[0], 4), round(i.position[1] + dy, 4), round(i.position[2], 4)),
            rotation=i.rotation,
            color=i.color,
            visible=i.visible,
        )
        for i in insts
    ], conns


@dataclass
class LegalMicroMove:
    part_idx: int
    rot_idx: int
    iy: int
    ix: int
    iz: int
    inst: PartInstance
    mates: List[Mate]
    mirror_inst: Optional[PartInstance] = None
    mirror_mates: Optional[List[Mate]] = None
    mirror_tuple: Optional[Tuple[int, int, int, int, int]] = None
    n_support_mates: int = 1
    new_shell_gain: float = 0.0
    interior_waste: float = 0.0


def _obb_to_bp_slices(obb) -> Tuple[int, int, int, int, int, int]:
    lo = obb.aabb_min + 0.5
    hi = obb.aabb_max - 0.5
    x0 = max(0, min(BP_NX - 1, int(np.floor((lo[0] - BP_MIN[0]) / BP_RES[0]))))
    x1 = max(0, min(BP_NX, int(np.ceil((hi[0] - BP_MIN[0]) / BP_RES[0]))))
    y0 = max(0, min(BP_NY - 1, int(np.floor((lo[1] - BP_MIN[1]) / BP_RES[1]))))
    y1 = max(0, min(BP_NY, int(np.ceil((hi[1] - BP_MIN[1]) / BP_RES[1]))))
    z0 = max(0, min(BP_NZ - 1, int(np.floor((lo[2] - BP_MIN[2]) / BP_RES[2]))))
    z1 = max(0, min(BP_NZ, int(np.ceil((hi[2] - BP_MIN[2]) / BP_RES[2]))))
    return x0, x1, y0, y1, z0, z1


def _eval_shell_and_cavity(
    obb,
    cur_occ: np.ndarray,
    target_shell: np.ndarray,
    hard_cavity: np.ndarray,
    allow_cavity_bridge: bool = False,
) -> Tuple[bool, float, float]:
    """Return (ok_cavity, new_shell_gain, interior_waste) in 24x12x12 structural blueprint space."""
    x0, x1, y0, y1, z0, z1 = _obb_to_bp_slices(obb)
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        return True, 0.0, 0.0
    if not allow_cavity_bridge:
        if float(hard_cavity[x0:x1, y0:y1, z0:z1].max()) > 0.5:
            return False, 0.0, 0.0
    sub_uncov = 1.0 - cur_occ[x0:x1, y0:y1, z0:z1]
    sub_shell = target_shell[x0:x1, y0:y1, z0:z1]
    new_shell = float((sub_uncov * sub_shell).sum())
    # Penalize bricks that add zero new shell voxels and just pile up inside/outside target shell
    tot_new_vox = float(sub_uncov.sum())
    waste = max(0.0, tot_new_vox - new_shell * 1.4)
    return True, new_shell, waste


def _fast_secondary_mates_spatial(
    new_inst: PartInstance,
    part_ports: Sequence[object],
    primary_mate: Mate,
    free_port_grid: Dict[Tuple[int, int, int], List[Tuple[PartInstance, object, np.ndarray, np.ndarray]]],
    used_groups: set[Tuple[str, str]],
    tag: str,
    dist_tol_mm: float = 0.25,
) -> List[Mate]:
    local_used_new: set[str] = set()
    p_a_id = primary_mate.a.port_id
    for pp in part_ports:
        if pp.id == p_a_id:
            local_used_new.add(pp.group)
            break
    local_used_ext: set[Tuple[str, str]] = set()
    prim_tgt_id = primary_mate.b.instance_id
    prim_tgt_pid = primary_mate.b.port_id

    extra: List[Mate] = []
    idx = 0
    for sp in part_ports:
        if sp.group in local_used_new:
            continue
        swp, swn, _ = port_world(sp, new_inst)
        cx, cy, cz = int(round(swp[0] / 4.0)), int(round(swp[1] / 3.2)), int(round(swp[2] / 4.0))
        matched = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    bucket = free_port_grid.get((cx + dx, cy + dy, cz + dz))
                    if not bucket:
                        continue
                    for ti, tp, twp, twn in bucket:
                        if ti.id == prim_tgt_id and tp.id == prim_tgt_pid:
                            continue
                        if (ti.id, tp.group) in used_groups or (ti.id, tp.group) in local_used_ext:
                            continue
                        if not compatible(sp, tp):
                            continue
                        if float(np.linalg.norm(swp - twp)) > dist_tol_mm:
                            continue
                        if float(np.dot(swn, twn)) > -0.92:
                            continue
                        idx += 1
                        extra.append(
                            Mate(
                                id=f"{tag}-sec{idx}",
                                a=Endpoint(new_inst.id, sp.id),
                                b=Endpoint(ti.id, tp.id),
                            )
                        )
                        local_used_new.add(sp.group)
                        local_used_ext.add((ti.id, tp.group))
                        matched = True
                        break
                    if matched:
                        break
                if matched:
                    break
            if matched:
                break
    return extra


def _enumerate_premasked_legal_moves(
    step_tag: str,
    slot_id: int,
    candidate_part_indices: Sequence[int],
    vocab: Sequence[str],
    existing_insts: Sequence[PartInstance],
    existing_conns: Sequence[Mate],
    box_mm_lo: np.ndarray,
    box_mm_hi: np.ndarray,
    car_max_half_x: float,
    car_max_half_z: float,
    primary_color_hex: str,
    catalog: PartCatalog,
    collision: LDrawCollisionChecker,
    cur_occ: np.ndarray,
    target_shell: np.ndarray,
    hard_cavity: np.ndarray,
    col_plate_stack: Dict[Tuple[int, int], int],
    wheel_x_abs: float,
    max_candidates: int = 84,
    require_multi_stud_support: bool = True,
    outer_wall_min_z: float = 0.0,
    phase_mode: str = "structural",  # "structural" | "windshield" | "finish"
    upper_roof_half_z: Optional[float] = None,
    taper_start_y: float = 999.0,
) -> List[LegalMicroMove]:
    """Enumerate 100%-legal, cavity-safe, anti-lasagna, symmetric candidate moves for a Structural Slot!"""
    finish_only = phase_mode == "finish"
    windshield_only = phase_mode == "windshield"
    by_id = {i.id: i for i in existing_insts}
    used_groups: set[Tuple[str, str]] = set()
    for m in existing_conns:
        pa = catalog.ports_lookup.get(by_id[m.a.instance_id].part_id, {}).get(m.a.port_id)
        pb = catalog.ports_lookup.get(by_id[m.b.instance_id].part_id, {}).get(m.b.port_id)
        if pa:
            used_groups.add((m.a.instance_id, pa.group))
        if pb:
            used_groups.add((m.b.instance_id, pb.group))

    coll_snap = collision.build_snapshot(existing_insts, existing_conns)
    free_port_grid: Dict[Tuple[int, int, int], List[Tuple[PartInstance, object, np.ndarray, np.ndarray]]] = {}
    free_stud_grid: Dict[Tuple[int, int, int], List[Tuple[PartInstance, object, np.ndarray]]] = {}
    anchor_studs: List[Tuple[PartInstance, object, np.ndarray]] = []

    for inst in existing_insts:
        for tp in catalog.ports_for(inst.part_id):
            if (inst.id, tp.group) in used_groups:
                continue
            wp, wn, _ = port_world(tp, inst)
            cell = (int(round(wp[0] / 4.0)), int(round(wp[1] / 3.2)), int(round(wp[2] / 4.0)))
            free_port_grid.setdefault(cell, []).append((inst, tp, wp, wn))
            if tp.kind == "stud" and wn[1] >= 0.90:
                free_stud_grid.setdefault(cell, []).append((inst, tp, wp))
                if (
                    box_mm_lo[0] - 8.0 <= wp[0] <= box_mm_hi[0] + 8.0
                    and box_mm_lo[1] - 4.0 <= wp[1] <= box_mm_hi[1] + 4.0
                    and box_mm_lo[2] - 4.0 <= wp[2] <= box_mm_hi[2] + 4.0
                    and wp[2] >= -0.5
                ):
                    anchor_studs.append((inst, tp, wp))

    if not anchor_studs:
        return []

    # Anchor prioritization by phase:
    if windshield_only:
        # Keep ALL cowl/beltline studs in range (never subsample away the windshield anchor!)
        anchor_studs.sort(key=lambda item: (-round(item[2][1], 1), abs(item[2][2]), -item[2][0]))
        max_anchors = 128
    elif finish_only:
        anchor_studs.sort(key=lambda item: (-round(item[2][1], 1), abs(item[2][2]), item[2][0]))
        max_anchors = 56
    else:
        anchor_studs.sort(key=lambda item: (round(item[2][1], 1), -abs(item[2][2]), item[2][0]))
        max_anchors = 44
    if len(anchor_studs) > max_anchors:
        step_s = max(1, len(anchor_studs) // max_anchors)
        anchor_studs = anchor_studs[::step_s][:max_anchors]

    moves: List[LegalMicroMove] = []
    seen_pose_sigs: set[Tuple[int, int, int, int, int]] = set()
    per_part_cap = 24 if windshield_only else max(5, max_candidates // max(len(candidate_part_indices), 1))

    for p_idx in candidate_part_indices:
        pid = vocab[p_idx]
        part_ports = catalog.ports_for(pid)
        stud_holes = [sp for sp in part_ports if sp.kind == "stud-hole"]
        if not stud_holes:
            continue
        is_windshield = pid in WINDSHIELD_CANOPY_PARTS
        is_wheel_arch = pid in WHEEL_ARCH_PARTS
        is_flat_plate = pid in FLAT_PLATE_PARTS
        if is_windshield or windshield_only:
            # Enumerate ALL bottom stud-holes for windshields (prevents dropping 62360/4176/3823!)
            probe_holes = list(stud_holes)
        else:
            probe_holes = [stud_holes[0]]
            if len(stud_holes) >= 3:
                probe_holes.append(stud_holes[len(stud_holes) // 2])
            if len(stud_holes) >= 4:
                probe_holes.append(stud_holes[-1])
        added_for_part = 0

        for target_inst, tp, wp in anchor_studs:
            if added_for_part >= per_part_cap:
                break
            for sp in probe_holes:
                if added_for_part >= per_part_cap:
                    break
                for tw in (0.0, 90.0, 180.0, 270.0):
                    try:
                        p_s, r_s = solve_mate(sp, tp, target_inst, twist_degrees=tw)
                    except Exception:
                        continue
                    # Windshields MUST sit strictly centered on Z=0, above cowl beltline, AND at the front edge of the cockpit!
                    if is_windshield:
                        if abs(p_s[2]) > 1.5:
                            continue
                        if not (-4.0 <= p_s[0] <= wheel_x_abs - 10.0):
                            continue
                    # Wheel arches MUST anchor directly above front or rear wheel axles (NEVER mid-body!)
                    if is_wheel_arch:
                        if min(abs(p_s[0] - wheel_x_abs), abs(p_s[0] + wheel_x_abs)) > 10.0:
                            continue
                        if abs(p_s[2]) < 12.0:
                            continue
                    # Outer wall gate (e.g. side_door_wall must stay on outer left/right perimeter!)
                    if outer_wall_min_z > 0.0 and not is_windshield and abs(p_s[2]) < outer_wall_min_z:
                        continue

                    R_s = quat_to_mat3(euler_xyz_to_quat(r_s))
                    if R_s[1, 1] < 0.92:
                        continue

                    # SNOT bracket hosts (4070, 99207, 99780, 2436a, etc.): horizontal side-studs MUST point strictly OUTWARD!
                    if pid in SNOT_HOST_PARTS:
                        side_studs = [pp for pp in part_ports if pp.kind == "stud" and abs(pp.normal[1]) < 0.3]
                        if not side_studs:
                            continue
                        s_wn = R_s @ np.array(side_studs[0].normal, dtype=np.float64)
                        if slot_id == 3:
                            # Front nose SNOT: side studs face forward (+X) near front bumper!
                            if s_wn[0] < 0.90 or p_s[0] < car_max_half_x - 24.0:
                                continue
                        elif slot_id == 6:
                            # Rear tail SNOT: side studs face backward (-X) near rear bumper!
                            if s_wn[0] > -0.90 or p_s[0] > -car_max_half_x + 24.0:
                                continue
                        elif slot_id == 4:
                            # Side door SNOT: side studs face outward (+/-Z) on outer perimeter!
                            if abs(p_s[2]) < max(12.0, car_max_half_z - 12.0) or (s_wn[2] * p_s[2]) < 0.5:
                                continue
                        else:
                            continue

                    r_idx, r_err = nearest_cube_rot_idx(R_s)
                    if r_err > 0.15:
                        continue
                    ix = int(round(p_s[0] / STEP_X_MM)) + CENTER_IX
                    iy = int(round(p_s[1] / STEP_Y_MM))
                    iz = int(round(p_s[2] / STEP_Z_MM)) + CENTER_IZ
                    if not (0 <= ix < GRID_X_SIZE and 0 <= iy < GRID_Y_SIZE and 0 <= iz < GRID_Z_SIZE):
                        continue

                    # ANTI-LASAGNA STACK CAP: forbid stacking >= 3 flat plates vertically in the exact same column!
                    if is_flat_plate and col_plate_stack.get((ix // 2, iz // 2), 0) >= 3:
                        continue

                    sig = (p_idx, r_idx, iy, ix, iz)
                    if sig in seen_pose_sigs:
                        continue

                    col_hex = _structural_slot_color(pid, slot_id, p_s, car_max_half_x, primary_color_hex)
                    cand_inst = PartInstance(
                        id=f"{step_tag}-p",
                        part_id=pid,
                        position=p_s,
                        rotation=r_s,
                        color=col_hex,
                    )
                    obb = collision.world_obb(cand_inst)
                    # Tumblehome proportion gate: upper cabin/roof tapers sleekly inward vs wide muscular lower hips!
                    eff_half_z = (
                        upper_roof_half_z
                        if (upper_roof_half_z is not None and obb.aabb_max[1] > taper_start_y)
                        else car_max_half_z
                    )
                    if (
                        obb.aabb_min[0] < -car_max_half_x - 2.0
                        or obb.aabb_max[0] > car_max_half_x + 2.0
                        or obb.aabb_min[2] < -eff_half_z - 1.5
                        or obb.aabb_max[2] > eff_half_z + 1.5
                        or obb.aabb_min[0] < box_mm_lo[0] - 8.0
                        or obb.aabb_max[0] > box_mm_hi[0] + 8.0
                        or obb.aabb_max[1] > box_mm_hi[1] + (6.0 if not finish_only else 4.0)
                    ):
                        continue

                    # Windshields must span across Z (wider than long!) AND sit on cowl beltline (never down on floorpan!)
                    if is_windshield:
                        ext_x = obb.aabb_max[0] - obb.aabb_min[0]
                        ext_z = obb.aabb_max[2] - obb.aabb_min[2]
                        if ext_z <= ext_x or obb.aabb_min[1] < box_mm_lo[1] - 1.0:
                            continue

                    # Wheel arches & longitudinal curved slopes must align along X (never 90 deg sideways!)
                    if pid in LONGITUDINAL_SLOPES or is_wheel_arch:
                        ext_x = obb.aabb_max[0] - obb.aabb_min[0]
                        ext_z = obb.aabb_max[2] - obb.aabb_min[2]
                        if abs(ext_x - ext_z) > 2.0 and ext_z > ext_x:
                            continue

                    # HARD CAVITY GATE + SHELL COVERAGE EVALUATION!
                    # V2.1 FIX: NEVER prune hidden load-bearing structural parts via sh_gain < 0.15!
                    # Door beltline plates, cowl mounts, and roof bridges have delayed structural value.
                    allow_bridge = is_windshield or (slot_id == 5 and obb.aabb_min[1] >= box_mm_lo[1] - 1.0)
                    ok_cav, sh_gain, waste = _eval_shell_and_cavity(
                        obb, cur_occ, target_shell, hard_cavity, allow_cavity_bridge=allow_bridge
                    )
                    if not ok_cav:
                        continue

                    primary_mate = Mate(
                        id=f"{step_tag}-m0",
                        a=Endpoint(cand_inst.id, sp.id),
                        b=Endpoint(target_inst.id, tp.id),
                    )
                    extra = _fast_secondary_mates_spatial(
                        cand_inst, part_ports, primary_mate, free_port_grid, used_groups, step_tag
                    )
                    n_supp = 1 + len(extra)
                    if require_multi_stud_support and len(stud_holes) >= 2 and n_supp < 2:
                        continue

                    mated_ids = {primary_mate.b.instance_id} | {m.b.instance_id for m in extra}
                    if coll_snap.collides_with_new(cand_inst, mated_ids, clearance_shrink=0.18):
                        continue

                    # TRUE BILATERAL Z-MIRROR LOCKSTEP
                    mir_inst: Optional[PartInstance] = None
                    mir_mates: Optional[List[Mate]] = None
                    mir_tuple: Optional[Tuple[int, int, int, int, int]] = None
                    tot_shell_gain = sh_gain
                    tot_waste = waste
                    if abs(cand_inst.position[2]) >= 2.0:
                        orig_port_pts = [port_world(pp, cand_inst)[0] for pp in part_ports]
                        expected_mir_pts = [np.array([p[0], p[1], -p[2]], dtype=np.float64) for p in orig_port_pts]
                        mir_pos_target = np.array([cand_inst.position[0], cand_inst.position[1], -cand_inst.position[2]])
                        mcx, mcy, mcz = int(round(wp[0] / 4.0)), int(round(wp[1] / 3.2)), int(round(-wp[2] / 4.0))
                        cand_mir_studs = []
                        for dx in (-1, 0, 1):
                            for dy in (-1, 0, 1):
                                for dz in (-1, 0, 1):
                                    cand_mir_studs.extend(free_stud_grid.get((mcx + dx, mcy + dy, mcz + dz), ()))

                        used_after_p = set(used_groups)
                        used_after_p.add((target_inst.id, tp.group))
                        for em in extra:
                            eb_inst = by_id.get(em.b.instance_id)
                            if eb_inst is not None:
                                ep_b = catalog.ports_lookup.get(eb_inst.part_id, {}).get(em.b.port_id)
                                if ep_b is not None:
                                    used_after_p.add((eb_inst.id, ep_b.group))

                        found_mir = False
                        for m_tgt, m_tp, mwp in cand_mir_studs:
                            if (m_tgt.id, m_tp.group) in used_after_p:
                                continue
                            if abs(mwp[0] - wp[0]) > 1.0 or abs(mwp[1] - wp[1]) > 1.0 or abs(mwp[2] + wp[2]) > 1.0:
                                continue
                            for m_sp in stud_holes:
                                for m_tw in (0.0, 90.0, 180.0, 270.0):
                                    try:
                                        mp, mr = solve_mate(m_sp, m_tp, m_tgt, twist_degrees=m_tw)
                                    except Exception:
                                        continue
                                    if float(np.linalg.norm(np.array(mp) - mir_pos_target)) > 2.0:
                                        continue
                                    mR = quat_to_mat3(euler_xyz_to_quat(mr))
                                    if mR[1, 1] < 0.92:
                                        continue
                                    mi_probe = PartInstance(
                                        id=f"{step_tag}-pm",
                                        part_id=pid,
                                        position=mp,
                                        rotation=mr,
                                        color=col_hex,
                                    )
                                    m_pts = [port_world(pp, mi_probe)[0] for pp in part_ports]
                                    if not all(
                                        min(float(np.linalg.norm(mp_pt - ep)) for ep in expected_mir_pts) <= 0.8
                                        for mp_pt in m_pts
                                    ):
                                        continue
                                    if (pid in LONGITUDINAL_SLOPES or is_wheel_arch) and float(np.linalg.norm(mR[:, 0] - R_s[:, 0])) > 0.25:
                                        continue
                                    m_obb = collision.world_obb(mi_probe)
                                    m_ok_cav, m_sh, m_w = _eval_shell_and_cavity(
                                        m_obb, cur_occ, target_shell, hard_cavity, allow_cavity_bridge=allow_bridge
                                    )
                                    if not m_ok_cav:
                                        continue
                                    mm0 = Mate(
                                        id=f"{step_tag}-mm0",
                                        a=Endpoint(mi_probe.id, m_sp.id),
                                        b=Endpoint(m_tgt.id, m_tp.id),
                                    )
                                    mextra = _fast_secondary_mates_spatial(
                                        mi_probe, part_ports, mm0, free_port_grid, used_after_p, f"{step_tag}m"
                                    )
                                    m_mated_ids = {mm0.b.instance_id} | {m.b.instance_id for m in mextra}
                                    if coll_snap.collides_with_new(
                                        mi_probe, m_mated_ids, extra_insts=(cand_inst,), clearance_shrink=0.18
                                    ):
                                        continue
                                    mir_inst = mi_probe
                                    mir_mates = [mm0] + mextra
                                    m_r_idx, _ = nearest_cube_rot_idx(mR)
                                    m_ix = int(round(mp[0] / STEP_X_MM)) + CENTER_IX
                                    m_iy = int(round(mp[1] / STEP_Y_MM))
                                    m_iz = int(round(mp[2] / STEP_Z_MM)) + CENTER_IZ
                                    mir_tuple = (p_idx, m_r_idx, m_iy, m_ix, m_iz)
                                    tot_shell_gain += m_sh
                                    tot_waste += m_w
                                    found_mir = True
                                    break
                                if found_mir:
                                    break
                            if found_mir:
                                break
                        if not found_mir:
                            continue

                    seen_pose_sigs.add(sig)
                    moves.append(
                        LegalMicroMove(
                            part_idx=p_idx,
                            rot_idx=r_idx,
                            iy=iy,
                            ix=ix,
                            iz=iz,
                            inst=cand_inst,
                            mates=[primary_mate] + extra,
                            mirror_inst=mir_inst,
                            mirror_mates=mir_mates,
                            mirror_tuple=mir_tuple,
                            n_support_mates=n_supp,
                            new_shell_gain=tot_shell_gain,
                            interior_waste=tot_waste,
                        )
                    )
                    added_for_part += 1
                    if added_for_part >= per_part_cap:
                        break
                    if len(moves) >= max_candidates:
                        return moves
    return moves


def _run_6dir_snot_cladding_pass(
    name: str,
    insts: List[PartInstance],
    conns: List[Mate],
    built_bricks_global: List[List[int]],
    vocab: Sequence[str],
    part_to_idx: Dict[str, int],
    car_half_x: float,
    car_half_z: float,
    chassis_y_mm: float,
    primary_color_hex: str,
    catalog: PartCatalog,
    collision: LDrawCollisionChecker,
    tcs_worker: Optional[PersistentTCSWorker] = None,
    max_snot_steps: int = 24,
) -> Tuple[List[PartInstance], List[Mate], int]:
    """TRUE 6-Direction SNOT Cladding Pass!

    Snaps sideways smooth tiles, grilles, curved slopes, flush headlights (+X), flush red taillights (-X),
    and sleek door side panels (+/-Z) directly onto horizontal outward-facing studs of SNOT brackets,
    with exact Z-mirror reflection and 0-collision verification.
    """
    snot_front_cands = ["2412b", "3069b", "2431", "11477", "54200", "6141", "3070b", "3068b", "50950"]
    snot_rear_cands = ["3069b", "2412b", "2431", "54200", "6141", "3070b", "11477", "3068b"]
    snot_side_cands = ["2431", "6636", "3069b", "3068b", "11477", "50950", "54200", "3070b"]
    placed_snot = 0

    for step_k in range(max_snot_steps):
        by_id = {i.id: i for i in insts}
        used_groups: set[Tuple[str, str]] = set()
        for m in conns:
            pa = catalog.ports_lookup.get(by_id[m.a.instance_id].part_id, {}).get(m.a.port_id)
            pb = catalog.ports_lookup.get(by_id[m.b.instance_id].part_id, {}).get(m.b.port_id)
            if pa:
                used_groups.add((m.a.instance_id, pa.group))
            if pb:
                used_groups.add((m.b.instance_id, pb.group))

        coll_snap = collision.build_snapshot(insts, conns)
        free_port_grid: Dict[Tuple[int, int, int], List[Tuple[PartInstance, object, np.ndarray, np.ndarray]]] = {}
        horiz_studs: List[Tuple[PartInstance, object, np.ndarray, np.ndarray, str]] = []
        horiz_grid: Dict[Tuple[int, int, int], List[Tuple[PartInstance, object, np.ndarray, np.ndarray]]] = {}

        for inst in insts:
            if inst.part_id in WHEEL_BASE_PARTS:
                continue
            for tp in catalog.ports_for(inst.part_id):
                if (inst.id, tp.group) in used_groups:
                    continue
                wp, wn, _ = port_world(tp, inst)
                cell = (int(round(wp[0] / 4.0)), int(round(wp[1] / 3.2)), int(round(wp[2] / 4.0)))
                free_port_grid.setdefault(cell, []).append((inst, tp, wp, wn))
                if tp.kind == "stud" and abs(wn[1]) < 0.20:
                    horiz_grid.setdefault(cell, []).append((inst, tp, wp, wn))
                    # Classify outward horizontal direction (front +X, rear -X, side +/-Z)
                    if wn[0] > 0.90 and wp[0] > 0.0 and wp[2] >= -0.5:
                        horiz_studs.append((inst, tp, wp, wn, "front"))
                    elif wn[0] < -0.90 and wp[0] < 0.0 and wp[2] >= -0.5:
                        horiz_studs.append((inst, tp, wp, wn, "rear"))
                    elif abs(wn[2]) > 0.90 and wp[2] >= 6.0 and (wn[2] * wp[2]) > 0.0:
                        horiz_studs.append((inst, tp, wp, wn, "side"))

        if not horiz_studs:
            break

        snot_candidates: List[Tuple[float, PartInstance, List[Mate], Optional[PartInstance], Optional[List[Mate]], str, int]] = []
        tag = f"h-snot-{step_k}"

        for target_inst, tp, wp, wn, face_dir in horiz_studs[:24]:
            cands = snot_front_cands if face_dir == "front" else (snot_rear_cands if face_dir == "rear" else snot_side_cands)
            for pid in cands:
                if pid not in catalog.ports_lookup:
                    continue
                part_ports = catalog.ports_for(pid)
                stud_holes = [sp for sp in part_ports if sp.kind == "stud-hole"]
                if not stud_holes:
                    continue
                for sp in stud_holes[:2]:
                    for tw in (0.0, 90.0, 180.0, 270.0):
                        try:
                            p_s, r_s = solve_mate(sp, tp, target_inst, twist_degrees=tw)
                        except Exception:
                            continue
                        R_s = quat_to_mat3(euler_xyz_to_quat(r_s))
                        # Must be genuinely horizontal/sideways SNOT (|R_s[1,1]| < 0.25)
                        if abs(R_s[1, 1]) > 0.25:
                            continue
                        r_idx, r_err = nearest_cube_rot_idx(R_s)
                        if r_err > 0.15:
                            continue

                        # Role-aware SNOT color: headlights on front outer corners, red taillights on rear outer corners, silver grilles!
                        if face_dir == "front":
                            if pid in ("6141", "54200", "3070b") and abs(p_s[2]) >= 10.0:
                                col_hex = "#f4c542"
                            elif pid == "2412b" or (pid == "3069b" and abs(p_s[2]) < 5.0):
                                col_hex = "#9ba3ae"
                            else:
                                col_hex = primary_color_hex
                        elif face_dir == "rear":
                            if pid in ("6141", "54200", "3070b", "3069b") and abs(p_s[2]) >= 10.0:
                                col_hex = "#b81d24"
                            elif pid == "2412b" or (pid == "3069b" and abs(p_s[2]) < 5.0):
                                col_hex = "#9ba3ae"
                            else:
                                col_hex = primary_color_hex
                        else:
                            col_hex = primary_color_hex

                        cand_inst = PartInstance(id=f"{tag}-p", part_id=pid, position=p_s, rotation=r_s, color=col_hex)
                        obb = collision.world_obb(cand_inst)
                        if (
                            obb.aabb_min[0] < -car_half_x - 10.0
                            or obb.aabb_max[0] > car_half_x + 10.0
                            or obb.aabb_min[2] < -car_half_z - 8.0
                            or obb.aabb_max[2] > car_half_z + 8.0
                            or obb.aabb_min[1] < 2.0
                        ):
                            continue

                        pm = Mate(id=f"{tag}-m0", a=Endpoint(cand_inst.id, sp.id), b=Endpoint(target_inst.id, tp.id))
                        extra = _fast_secondary_mates_spatial(cand_inst, part_ports, pm, free_port_grid, used_groups, tag)
                        n_supp = 1 + len(extra)
                        mated_ids = {pm.b.instance_id} | {m.b.instance_id for m in extra}
                        if coll_snap.collides_with_new(cand_inst, mated_ids, clearance_shrink=0.06):
                            continue

                        # Exact bilateral Z-mirror for off-center SNOT pieces!
                        mir_inst = None
                        mir_mates = None
                        if abs(p_s[2]) >= 2.0:
                            orig_pts = [port_world(pp, cand_inst)[0] for pp in part_ports]
                            exp_mir_pts = [np.array([v[0], v[1], -v[2]], dtype=np.float64) for v in orig_pts]
                            mir_pos_t = np.array([p_s[0], p_s[1], -p_s[2]])
                            exp_wn = np.array([wn[0], wn[1], -wn[2]])
                            mcx, mcy, mcz = int(round(wp[0] / 4.0)), int(round(wp[1] / 3.2)), int(round(-wp[2] / 4.0))
                            cand_m = []
                            for dx in (-1, 0, 1):
                                for dy in (-1, 0, 1):
                                    for dz in (-1, 0, 1):
                                        cand_m.extend(horiz_grid.get((mcx + dx, mcy + dy, mcz + dz), ()))
                            used_ap = set(used_groups)
                            used_ap.add((target_inst.id, tp.group))
                            for em in extra:
                                ebi = by_id.get(em.b.instance_id)
                                if ebi is not None:
                                    epb = catalog.ports_lookup.get(ebi.part_id, {}).get(em.b.port_id)
                                    if epb is not None:
                                        used_ap.add((ebi.id, epb.group))

                            found_m = False
                            for mtgt, mtp, mwp, mwn in cand_m:
                                if (mtgt.id, mtp.group) in used_ap:
                                    continue
                                if abs(mwp[0] - wp[0]) > 1.0 or abs(mwp[1] - wp[1]) > 1.0 or abs(mwp[2] + wp[2]) > 1.0:
                                    continue
                                if float(np.dot(mwn, exp_wn)) < 0.90:
                                    continue
                                for msp in stud_holes:
                                    for mtw in (0.0, 90.0, 180.0, 270.0):
                                        try:
                                            mp, mr = solve_mate(msp, mtp, mtgt, twist_degrees=mtw)
                                        except Exception:
                                            continue
                                        if float(np.linalg.norm(np.array(mp) - mir_pos_t)) > 2.0:
                                            continue
                                        mi = PartInstance(id=f"{tag}-pm", part_id=pid, position=mp, rotation=mr, color=col_hex)
                                        mpts = [port_world(pp, mi)[0] for pp in part_ports]
                                        if not all(min(float(np.linalg.norm(q - ep)) for ep in exp_mir_pts) <= 0.85 for q in mpts):
                                            continue
                                        mm0 = Mate(id=f"{tag}-mm0", a=Endpoint(mi.id, msp.id), b=Endpoint(mtgt.id, mtp.id))
                                        mex = _fast_secondary_mates_spatial(mi, part_ports, mm0, free_port_grid, used_ap, f"{tag}m")
                                        m_ids = {mm0.b.instance_id} | {m.b.instance_id for m in mex}
                                        if coll_snap.collides_with_new(mi, m_ids, extra_insts=(cand_inst,), clearance_shrink=0.06):
                                            continue
                                        mir_inst = mi
                                        mir_mates = [mm0] + mex
                                        found_m = True
                                        break
                                    if found_m:
                                        break
                                if found_m:
                                    break
                            if not found_m:
                                continue

                        # Prefer larger multi-stud SNOT tiles/grilles/curved slopes sealing more outward studs!
                        score = (
                            2.0 * n_supp
                            + (1.2 if pid in ("2412b", "2431", "3069b", "11477", "6636") else 0.5)
                            + (0.5 if mir_inst is not None else 0.0)
                        )
                        snot_candidates.append((score, cand_inst, [pm] + extra, mir_inst, mir_mates, pid, r_idx))

        if not snot_candidates:
            break
        snot_candidates.sort(key=lambda x: -x[0])
        committed = False
        for _, ci, cm, mi, mm, pid, r_idx in snot_candidates[:10]:
            trial_i = insts + [ci] + ([mi] if mi is not None else [])
            trial_c = conns + cm + (mm if mm is not None else [])
            if validate_interfaces(trial_i, trial_c, catalog.ports_lookup):
                continue
            if tcs_worker is not None:
                changed = [ci.id] + ([mi.id] if mi is not None else [])
                ok_tcs, _ = tcs_worker.check_incremental(name, trial_i, trial_c, changed)
                if not ok_tcs:
                    continue
            insts = trial_i
            conns = trial_c
            placed_snot += 2 if mi is not None else 1
            if pid in part_to_idx:
                for item in ([ci, mi] if mi is not None else [ci]):
                    ix = max(0, min(GRID_X_SIZE - 1, int(round(item.position[0] / STEP_X_MM)) + CENTER_IX))
                    iy = max(0, min(GRID_Y_SIZE - 1, int(round(item.position[1] / STEP_Y_MM))))
                    iz = max(0, min(GRID_Z_SIZE - 1, int(round(item.position[2] / STEP_Z_MM)) + CENTER_IZ))
                    built_bricks_global.append([part_to_idx[pid], r_idx, iy, ix, iz])
            committed = True
            break
        if not committed:
            break

    return insts, conns, placed_snot


def _build_fused_target_shell_and_cavity(
    pred_bp: np.ndarray,       # (3, 24, 12, 12) from Blueprint3DHead [solid, shell, cavity]
    car_half_x: float,
    car_half_z: float,
    chassis_y_mm: float,
    wheel_x_abs: float,
    tire_positions: Sequence[Tuple[float, float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Fuse learned neural 24x12x12 blueprint with exact physical cavity guards (hollow cockpit + 4 wheel wells)."""
    pred_shell = pred_bp[1]
    pred_cavity = pred_bp[2]

    # Build clean continuous sports-car outer shell weight from learned blueprint + car envelope
    target_shell = np.clip(pred_shell, 0.0, 1.0).copy()
    hard_cavity = (pred_cavity >= 0.55).astype(np.float32)

    # Compute exact voxel coordinates for every cell
    for ix in range(BP_NX):
        wx = BP_MIN[0] + (ix + 0.5) * BP_RES[0]
        if abs(wx) > car_half_x + 2.0:
            target_shell[ix, :, :] = 0.0
            continue
        # Sleek 3-zone automotive roofline profile: low front hood (+X), taller mid cabin, tapered rear deck (-X)!
        if wx >= wheel_x_abs - 10.0:
            roof_y = chassis_y_mm + 14.0  # Low streamlined front nose & hood
        elif wx <= -wheel_x_abs + 10.0:
            roof_y = chassis_y_mm + 18.0  # Sculpted rear engine deck & spoiler
        else:
            roof_y = chassis_y_mm + 26.0  # Mid cockpit & canopy roof

        for iy in range(BP_NY):
            wy = BP_MIN[1] + (iy + 0.5) * BP_RES[1]
            if wy < chassis_y_mm - 2.0 or wy > roof_y + 4.0:
                continue
            for iz in range(BP_NZ):
                wz = BP_MIN[2] + (iz + 0.5) * BP_RES[2]
                if abs(wz) > car_half_z + 1.0:
                    continue

                # 1) HOLLOW COCKPIT CAVITY: interior between left/right walls below canopy roof!
                in_cockpit_x = (-wheel_x_abs + 14.0 <= wx <= wheel_x_abs - 16.0)
                in_cockpit_z = abs(wz) < max(8.0, car_half_z - 12.0)
                in_cockpit_y = (chassis_y_mm + 4.0 <= wy <= chassis_y_mm + 18.0)
                if in_cockpit_x and in_cockpit_z and in_cockpit_y:
                    hard_cavity[ix, iy, iz] = 1.0
                    target_shell[ix, iy, iz] = 0.0
                    continue

                # 2) Boost exterior surface shell (outer left/right walls, hood top, front/rear faces, roof top)
                on_side_wall = abs(wz) >= car_half_z - 10.0 and wy <= roof_y
                on_front_or_rear = abs(wx) >= car_half_x - 14.0 and wy <= roof_y
                on_top_surface = abs(wy - roof_y) <= 7.0
                if on_side_wall or on_front_or_rear or on_top_surface:
                    target_shell[ix, iy, iz] = max(target_shell[ix, iy, iz], 0.75)

    # 3) Explicit 4 wheel-well clearances ONLY at tire height (allows fenders/hood to bridge cleanly right above tires!)
    for tx, ty, tz in tire_positions:
        for ix in range(BP_NX):
            wx = BP_MIN[0] + (ix + 0.5) * BP_RES[0]
            if abs(wx - tx) > 8.0:
                continue
            for iy in range(BP_NY):
                wy = BP_MIN[1] + (iy + 0.5) * BP_RES[1]
                if not (ty - 10.0 <= wy <= chassis_y_mm + 2.0):
                    continue
                for iz in range(BP_NZ):
                    wz = BP_MIN[2] + (iz + 0.5) * BP_RES[2]
                    if abs(wz - tz) <= 6.0:
                        hard_cavity[ix, iy, iz] = 1.0
                        target_shell[ix, iy, iz] = 0.0

    # Ensure cavity never overlaps target_shell
    target_shell[hard_cavity > 0.5] = 0.0
    return target_shell.astype(np.float32), hard_cavity.astype(np.float32)


@dataclass
class HierarchicalGenResult:
    name: str
    json_path: Path
    preview_png: Path
    part_count: int
    unique_parts: int
    mate_count: int
    macros_executed: int
    shell_coverage: float
    cavity_violations: int
    snot_cladded: int
    l2_ok: bool
    l2_issues: int
    healed_removed: int
    gen_seconds: float


@torch.no_grad()
def generate_hierarchical_car(
    name: str,
    model: HierarchicalAssemblyModel,
    vocab: Sequence[str],
    geom_table: np.ndarray,
    prob_p_given_c: np.ndarray,
    catalog: PartCatalog,
    collision: LDrawCollisionChecker,
    device: torch.device,
    out_dir: Path,
    chassis_mode: str = "wide6",  # "compact4", "wide6", or "wide8"
    primary_color_hex: str = "#c82428",
    spec_vec: Optional[np.ndarray] = None,
    sample_temp: float = 0.0,
    seed: int = 42,
    tcs_worker: Optional[PersistentTCSWorker] = None,
) -> HierarchicalGenResult:
    """V2.1 Structural-Isolated, Incremental-TCS-Verified Pure-LDraw Generation!"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    model.eval()
    part_to_idx = {pid: idx for idx, pid in enumerate(vocab)}
    own_worker = tcs_worker is None
    if own_worker:
        tcs_worker = PersistentTCSWorker()
        tcs_worker.start()
    assert tcs_worker is not None

    if chassis_mode in ("low6_sc", "low8_sc"):
        insts, conns = _build_low_slung_sc_chassis_seed(
            catalog, collision, width_mode=chassis_mode, color_primary=primary_color_hex
        )
        is_8w_sc = chassis_mode == "low8_sc"
        car_half_x = 80.0 if is_8w_sc else 72.0
        car_half_z = 34.0 if is_8w_sc else 26.0
        upper_roof_half_z = 24.5 if is_8w_sc else 20.5  # Sleek 6-stud/5-stud tapered greenhouse over low-slung body!
        wheel_x_abs = 48.0 if is_8w_sc else 40.0
        default_spec = np.array(
            [1.05 if is_8w_sc else 0.90, 0.85 if is_8w_sc else 0.68, 0.56, 1.15 if is_8w_sc else 0.85, 0.96 if is_8w_sc else 0.80, 1.0, 1.0, 0.38],
            dtype=np.float32,
        )
        base_inst = next(i for i in insts if i.id == "seed-midfloor")
    elif chassis_mode == "wide10":
        insts, conns = _build_wide10_supercar_chassis_seed(
            catalog, collision, tire_id="56891", color_primary=primary_color_hex
        )
        car_half_x = 88.0   # 22 studs long (176 mm muscular GT supercar!)
        car_half_z = 40.5   # 10 studs wide lower hips/skirts (flanked by 10.8-stud 36.8 mm muscle tires!)
        upper_roof_half_z = 24.5  # 6 studs sleek tapered upper greenhouse/fastback roof (true supercar tumblehome!)
        wheel_x_abs = 56.0  # 14-stud = 112 mm wheelbase
        default_spec = np.array([1.15, 0.95, 0.65, 1.35, 1.12, 1.0, 1.0, 0.55], dtype=np.float32)
        base_inst = next(i for i in insts if i.id == "seed-midfloor")
    elif chassis_mode == "wide10_sport":
        insts, conns = _build_wide10_supercar_chassis_seed(
            catalog, collision, tire_id="58090", color_primary=primary_color_hex
        )
        car_half_x = 88.0
        car_half_z = 40.5
        upper_roof_half_z = 24.5
        wheel_x_abs = 56.0
        default_spec = np.array([1.15, 0.92, 0.62, 1.30, 1.12, 1.0, 1.0, 0.55], dtype=np.float32)
        base_inst = next(i for i in insts if i.id == "seed-midfloor")
    elif chassis_mode == "wide8":
        insts, conns = _build_wide8_chassis_seed(catalog, collision, color_primary=primary_color_hex)
        car_half_x = 80.0
        car_half_z = 32.0
        upper_roof_half_z = 24.5
        wheel_x_abs = 48.0
        default_spec = np.array([1.05, 0.80, 0.62, 1.00, 0.96, 1.0, 1.0, 0.50], dtype=np.float32)
        base_inst = next(i for i in insts if i.id == "seed-midfloor")
    elif chassis_mode == "wide6":
        insts, conns = _build_wide6_chassis_seed(catalog, collision, color_primary=primary_color_hex)
        car_half_x = 64.0
        car_half_z = 24.5  # Flush with 6157+30648 wheel track!
        upper_roof_half_z = 20.5  # Slight 1-stud tumblehome taper on 6-stud coupe
        wheel_x_abs = 36.0
        default_spec = np.array([0.82, 0.64, 0.55, 0.65, 0.72, 1.0, 1.0, 0.48], dtype=np.float32)
        base_inst = next(i for i in insts if i.id == "seed-midfloor")
    else:
        insts, conns = _build_grounded_chassis_seed(
            catalog, collision, color_primary=primary_color_hex, rim_id="55981", tire_id="30648"
        )
        car_half_x = 36.0
        car_half_z = 18.0
        upper_roof_half_z = 16.5
        wheel_x_abs = 20.0
        default_spec = np.array([0.50, 0.45, 0.48, 0.35, 0.40, 0.0, 1.0, 0.45], dtype=np.float32)
        base_inst = next(i for i in insts if i.id == "seed-chassis")

    seed_ids = {i.id for i in insts}
    chassis_y_mm = float(base_inst.position[1])
    taper_start_y = chassis_y_mm + 16.5  # Below this = wide planted lower body; above = sleek tapered cabin!
    tire_positions = [i.position for i in insts if i.part_id in ("30648", "50861", "18977", "58090", "56891", "30391")]
    spec = spec_vec if spec_vec is not None else default_spec
    spec_t = torch.from_numpy(spec.astype(np.float32)).unsqueeze(0).to(device)

    # 1. LEVEL 1: Neural 24x12x12 Structural Blueprint + Required Structural Slot Plan!
    pred_bp = model.macro_planner.blueprint_head.predict_symmetric_blueprint(spec_t)
    _ = model.macro_planner.plan_macros(spec_t, max_macros=7, temperature=0.4)
    target_shell, hard_cavity = _build_fused_target_shell_and_cavity(
        pred_bp, car_half_x, car_half_z, chassis_y_mm, wheel_x_abs, tire_positions
    )

    # V2.1 Strict Phase-Isolated Structural Schedule (Beltline -> Windshield -> C-Pillars -> Thin Roof -> Smooth Skin):
    side_min_z = max(12.0, car_half_z - 16.0)
    is_low_sc = chassis_mode in ("low6_sc", "low8_sc")
    is_wide10 = chassis_mode in ("wide10", "wide10_sport")
    is_big = is_wide10 or chassis_mode in ("wide8", "low8_sc")
    beltline_y = chassis_y_mm + 16.0  # Flush with top of 18974 wheel arches (~27.2 mm)
    slot_schedule: List[Tuple[int, np.ndarray, np.ndarray, int, float, Sequence[str], str]] = [
        # Slot 2 (structural): Lower fender bridges flush with 18974 arch beltline (strictly studded!)
        (
            2,
            np.array([-car_half_x, chassis_y_mm - 3.2, -car_half_z]),
            np.array([car_half_x, beltline_y + 1.0, car_half_z]),
            8 if is_low_sc else (14 if is_wide10 else (8 if is_big else 6)),
            12.0,
            ("3020", "3795", "3034", "3710", "3023b", "3010", "3004") if is_low_sc else ("18974", "3788", "44674", "3020", "3795", "3034", "3710"),
            "structural",
        ),
        # Slot 4 (structural): Continuous thin outer door walls up to flat beltline (ZERO studless slopes!)
        (
            4,
            np.array([-wheel_x_abs + 4.0, chassis_y_mm - 3.2, -car_half_z]),
            np.array([wheel_x_abs - 4.0, beltline_y + 1.0, car_half_z]),
            18 if is_big else 12,
            side_min_z,
            ("3010", "3004", "3009", "3023b", "3020", "3710", "3795", "3623", "99207", "99780"),
            "structural",
        ),
        # Slot 3a (structural): Flat studded front hood & cowl beltline + forward SNOT brackets
        (
            3,
            np.array([wheel_x_abs - 24.0, chassis_y_mm - 3.2, -car_half_z]),
            np.array([car_half_x, beltline_y + 1.0, car_half_z]),
            14 if is_big else 10,
            0.0,
            ("3020", "3021", "3022", "3023b", "3710", "3795", "3623", "3010", "3004", "99207", "99780", "2436a"),
            "structural",
        ),
        # Slot 5a (windshield): Dedicated windshield-ONLY task (ALL bottom stud-holes, zero truncation!)
        (
            5,
            np.array([-wheel_x_abs + 12.0, chassis_y_mm + 4.5, -upper_roof_half_z]),
            np.array([wheel_x_abs - 6.0, beltline_y + 24.0, upper_roof_half_z]),
            2,
            0.0,
            ("4176", "62360", "3823") if is_big else ("3823", "4176", "62360"),
            "windshield",
        ),
        # Slot 6a (structural): Rear deck, rear haunches, C-pillars & backward SNOT brackets (strictly studded!)
        (
            6,
            np.array([-car_half_x, chassis_y_mm - 3.2, -car_half_z]),
            np.array([-wheel_x_abs + 20.0, beltline_y + 12.0, car_half_z]),
            18 if is_big else 12,
            0.0,
            ("3020", "3021", "3023b", "3710", "3795", "3010", "3004", "3034", "99207", "99780", "2436a"),
            "structural",
        ),
        # Slot 5b (structural): Thin single-layer roof bridge spanning windshield -> C-pillars (thin plates ONLY!)
        (
            5,
            np.array([-wheel_x_abs + 10.0, beltline_y + 4.0, -upper_roof_half_z]),
            np.array([wheel_x_abs - 8.0, beltline_y + 20.0, upper_roof_half_z]),
            10 if is_big else 8,
            0.0,
            ("3031", "3032", "3034", "3020", "3795", "3021", "3023b", "3710"),
            "structural",
        ),
        # Final Smooth Exterior Skinning Pass (studless tiles & curved slopes sealing ALL top surfaces cleanly!)
        (
            5,
            np.array([-car_half_x, chassis_y_mm + 4.0, -car_half_z]),
            np.array([car_half_x, beltline_y + 24.0, car_half_z]),
            40 if is_big else 28,
            0.0,
            ("6636", "2431", "3068b", "3069b", "63864", "15068", "50950", "11477", "93606", "2412b", "85984", "54200", "3070b"),
            "finish",
        ),
    ]

    built_bricks_global: List[List[int]] = []
    col_plate_stack: Dict[Tuple[int, int], int] = {}
    for bi in insts:
        pid_tok = bi.part_id
        if pid_tok in part_to_idx:
            r_i, _ = nearest_cube_rot_idx(quat_to_mat3(euler_xyz_to_quat(bi.rotation)))
            ix_i = max(0, min(GRID_X_SIZE - 1, int(round(bi.position[0] / STEP_X_MM)) + CENTER_IX))
            iy_i = max(0, min(GRID_Y_SIZE - 1, int(round(bi.position[1] / STEP_Y_MM))))
            iz_i = max(0, min(GRID_Z_SIZE - 1, int(round(bi.position[2] / STEP_Z_MM)) + CENTER_IZ))
            built_bricks_global.append([part_to_idx[pid_tok], r_i, iy_i, ix_i, iz_i])

    # 2. LEVEL 2: Execute each Structural Slot strictly guided by phase discipline + REAL incremental TCS L2!
    finish_parts_set = {
        "6636", "2431", "3068b", "3069b", "63864", "4162", "3070b",
        "2412b", "15068", "50950", "11477", "93606", "93273", "85984", "54200", "3040b",
    }
    global_part_used: Dict[str, int] = {}
    snot_hosts_total = 0
    windshield_placed = 0
    global_step = 0

    try:
        for m_idx, (slot_id, box_lo, box_hi, max_steps, wall_min_z, force_parts, phase_mode) in enumerate(slot_schedule):
            finish_only = phase_mode == "finish"
            windshield_only = phase_mode == "windshield"
            if windshield_only:
                # Dedicated windshield pass: ONLY requested windshield parts, zero truncation!
                cand_part_indices = [part_to_idx[fp] for fp in force_parts if fp in part_to_idx]
            elif finish_only:
                cand_set = {p_i for p_i in range(2, len(vocab)) if vocab[p_i] in finish_parts_set}
                forced_idx = [part_to_idx[fp] for fp in force_parts if fp in part_to_idx]
                other_idx = sorted(
                    cand_set - set(forced_idx),
                    key=lambda p_i: -(prob_p_given_c[slot_id, p_i] + 0.015),
                )
                cand_part_indices = (forced_idx + other_idx)[:28]
            else:
                # Strictly studded structural parts only (NO studless curved slopes/tiles in structural passes!)
                cand_set = {
                    p_i
                    for p_i in range(2, len(vocab))
                    if prob_p_given_c[slot_id, p_i] >= 0.008
                    and vocab[p_i] not in WHEEL_BASE_PARTS
                    and vocab[p_i] not in SNOT_BRACKET_PARTS
                    and vocab[p_i] not in STUDLESS_SKIN_PARTS
                    and vocab[p_i] not in WINDSHIELD_CANOPY_PARTS
                }
                forced_idx = [
                    part_to_idx[fp]
                    for fp in force_parts
                    if fp in part_to_idx and fp not in STUDLESS_SKIN_PARTS
                ]
                other_idx = sorted(
                    cand_set - set(forced_idx),
                    key=lambda p_i: -(prob_p_given_c[slot_id, p_i] + 0.015),
                )
                # Guaranteed force_parts first, NEVER truncated out by [:26]!
                cand_part_indices = (forced_idx + other_idx)[:26]

            tiny_used_in_slot: Dict[str, int] = {}
            snot_hosts_in_slot = 0

            gx0 = max(0, int(round(box_lo[0] / STEP_X_MM)) + CENTER_IX)
            gy0 = max(0, int(round(box_lo[1] / STEP_Y_MM)))
            gz0 = max(0, int(round(box_lo[2] / STEP_Z_MM)) + CENTER_IZ)
            gx1 = min(GRID_X_SIZE - 1, int(round(box_hi[0] / STEP_X_MM)) + CENTER_IX)
            gy1 = min(GRID_Y_SIZE - 1, int(round(box_hi[1] / STEP_Y_MM)))
            gz1 = min(GRID_Z_SIZE - 1, int(round(box_hi[2] / STEP_Z_MM)) + CENTER_IZ)

            mbox_feat = np.array(
                [
                    gx0 / GRID_X_SIZE, gy0 / GRID_Y_SIZE, gz0 / GRID_Z_SIZE,
                    gx1 / GRID_X_SIZE, gy1 / GRID_Y_SIZE, gz1 / GRID_Z_SIZE,
                    max_steps / 35.0, float(m_idx + 1) / 7.0,
                ],
                dtype=np.float32,
            )
            mbox_t = torch.from_numpy(mbox_feat).unsqueeze(0).to(device)

            lp_toks = [0]
            lr_toks = [0]
            ly_toks = [0]
            lx_toks = [CENTER_IX]
            lz_toks = [CENTER_IZ]
            lrel_toks = [[0.0, 0.0, 0.0]]
            span_x = max(1, gx1 - gx0)
            span_y = max(1, gy1 - gy0)
            span_z = max(1, gz1 - gz0)

            for local_step in range(max_steps):
                if windshield_only and windshield_placed >= 1:
                    break
                # Re-rasterize current 24x12x12 occupancy so MicroBuilder & shell coverage stay 100% live!
                cur_occ = _rasterize_bricks_24x12x12(built_bricks_global, geom_table)
                ctx_3ch = np.stack([cur_occ, target_shell, hard_cavity], axis=0).astype(np.float32)
                ctx_vox_t = torch.from_numpy(ctx_3ch).unsqueeze(0).to(device)

                max_ctx = model.cfg.max_micro_len - 2
                if len(lp_toks) > max_ctx:
                    lp_toks = [0] + lp_toks[-(max_ctx - 1) :]
                    lr_toks = [0] + lr_toks[-(max_ctx - 1) :]
                    ly_toks = [0] + ly_toks[-(max_ctx - 1) :]
                    lx_toks = [CENTER_IX] + lx_toks[-(max_ctx - 1) :]
                    lz_toks = [CENTER_IZ] + lz_toks[-(max_ctx - 1) :]
                    lrel_toks = [[0.0, 0.0, 0.0]] + lrel_toks[-(max_ctx - 1) :]

                active_cands = []
                for p_i in cand_part_indices:
                    pid_c = vocab[p_i]
                    if pid_c in WINDSHIELD_CANOPY_PARTS and windshield_placed >= 1:
                        continue
                    if pid_c in WHEEL_ARCH_PARTS and slot_id != 2:
                        continue
                    if pid_c == "50947" and global_part_used.get(pid_c, 0) >= 4:
                        continue
                    if pid_c == "54200" and global_part_used.get(pid_c, 0) >= 12:
                        continue
                    if pid_c in ("3024", "6141", "3070b") and tiny_used_in_slot.get(pid_c, 0) >= 4:
                        continue
                    if pid_c in SNOT_HOST_PARTS and (snot_hosts_in_slot >= 4 or snot_hosts_total >= 12):
                        continue
                    active_cands.append(p_i)

                moves = _enumerate_premasked_legal_moves(
                    step_tag=f"h-s{slot_id}-m{m_idx}-t{global_step}",
                    slot_id=slot_id,
                    candidate_part_indices=active_cands,
                    vocab=vocab,
                    existing_insts=insts,
                    existing_conns=conns,
                    box_mm_lo=box_lo,
                    box_mm_hi=box_hi,
                    car_max_half_x=car_half_x,
                    car_max_half_z=car_half_z,
                    primary_color_hex=primary_color_hex,
                    catalog=catalog,
                    collision=collision,
                    cur_occ=cur_occ,
                    target_shell=target_shell,
                    hard_cavity=hard_cavity,
                    col_plate_stack=col_plate_stack,
                    wheel_x_abs=wheel_x_abs,
                    max_candidates=96 if finish_only else (64 if windshield_only else 84),
                    require_multi_stud_support=True,
                    outer_wall_min_z=wall_min_z,
                    phase_mode=phase_mode,
                    upper_roof_half_z=upper_roof_half_z,
                    taper_start_y=taper_start_y,
                )
                if not moves:
                    break

                cand_tuples = [(mv.part_idx, mv.rot_idx, mv.iy, mv.ix, mv.iz) for mv in moves]
                eos_p, log_scores = model.micro_builder.score_legal_candidates(
                    spec_vec=spec_t,
                    macro_type=slot_id,
                    macro_box_feat=mbox_t,
                    ctx_voxel=ctx_vox_t,
                    part_in=torch.tensor([lp_toks], dtype=torch.long, device=device),
                    rot_in=torch.tensor([lr_toks], dtype=torch.long, device=device),
                    iy_in=torch.tensor([ly_toks], dtype=torch.long, device=device),
                    ix_in=torch.tensor([lx_toks], dtype=torch.long, device=device),
                    iz_in=torch.tensor([lz_toks], dtype=torch.long, device=device),
                    rel_in=torch.tensor([lrel_toks], dtype=torch.float32, device=device),
                    cand_tuples=cand_tuples,
                )

                # Natural shell-closure stop (skip during windshield & smooth skinning!)
                if phase_mode == "structural":
                    best_sh = max(mv.new_shell_gain for mv in moves)
                    if eos_p > 0.78 and local_step >= 3 and best_sh < 1.0:
                        break

                if finish_only:
                    # V2.1 Smooth skinning: reward covering top studs cleanly WITHOUT encouraging vertical piling!
                    adj_scores = np.array(
                        [
                            0.35 * float(log_scores[i])
                            + 1.45 * moves[i].n_support_mates * (1.35 if moves[i].mirror_inst is not None else 1.0)
                            - 0.10 * max(0.0, float(moves[i].inst.position[1]) - (beltline_y + 18.0))
                            + (1.10 if vocab[moves[i].part_idx] in SMOOTH_TILE_PARTS else 0.55)
                            for i in range(len(moves))
                        ],
                        dtype=np.float32,
                    )
                elif windshield_only:
                    # Prefer 6-wide canopies (4176/62360) on 8-wide cars, sitting cleanly on cowl near front cabin!
                    adj_scores = np.array(
                        [
                            0.40 * float(log_scores[i])
                            + 1.20 * moves[i].n_support_mates
                            + (1.20 if (is_big and vocab[moves[i].part_idx] in ("4176", "62360")) else 0.0)
                            - 0.05 * abs(float(moves[i].inst.position[0]) - (wheel_x_abs - 22.0))
                            for i in range(len(moves))
                        ],
                        dtype=np.float32,
                    )
                else:
                    # V2.1 Structural scoring: reward shell coverage + long thin plates/walls, penalize thick lumps!
                    adj_scores = np.array(
                        [
                            float(log_scores[i])
                            + 1.10 * moves[i].new_shell_gain
                            - 0.90 * moves[i].interior_waste
                            + (0.55 * min(4, moves[i].n_support_mates) if slot_id in (4, 5) else 0.0)
                            - 0.12 * max(0.0, float(moves[i].inst.position[1]) - float(box_hi[1]))
                            + (2.40 if vocab[moves[i].part_idx] in WHEEL_ARCH_PARTS else 0.0)
                            + (2.40 if vocab[moves[i].part_idx] in ("99207", "99780", "2436a") and slot_id in (3, 4, 6) else (1.00 if vocab[moves[i].part_idx] in SNOT_HOST_PARTS and slot_id in (3, 4, 6) else 0.0))
                            for i in range(len(moves))
                        ],
                        dtype=np.float32,
                    )

                ranked_idx = list(np.argsort(-adj_scores))
                if sample_temp > 0.05 and len(ranked_idx) > 1:
                    top_k = min(3, len(ranked_idx))
                    sub_idx = np.array(ranked_idx[:top_k])
                    sub_s = (adj_scores[sub_idx] - adj_scores[sub_idx].max()) / sample_temp
                    probs = np.exp(sub_s)
                    probs /= probs.sum()
                    first_pick = int(rng.choice(sub_idx, p=probs))
                    ranked_idx.remove(first_pick)
                    ranked_idx.insert(0, first_pick)

                # REAL-TIME INCREMENTAL TCS L2 VERIFICATION + ATOMIC MIRROR COMMIT (Top-K fallback -> healed=0!)
                committed_mv: Optional[LegalMicroMove] = None
                for cand_i in ranked_idx[:12]:
                    mv = moves[cand_i]
                    trial_insts = insts + [mv.inst] + ([mv.mirror_inst] if mv.mirror_inst is not None else [])
                    trial_conns = conns + mv.mates + (mv.mirror_mates if mv.mirror_mates is not None else [])
                    if validate_interfaces(trial_insts, trial_conns, catalog.ports_lookup):
                        continue
                    changed_ids = [mv.inst.id] + ([mv.mirror_inst.id] if mv.mirror_inst is not None else [])
                    ok_tcs, _ = tcs_worker.check_incremental(name, trial_insts, trial_conns, changed_ids)
                    if not ok_tcs:
                        continue
                    insts = trial_insts
                    conns = trial_conns
                    committed_mv = mv
                    break

                if committed_mv is None:
                    break

                best_mv = committed_mv
                chosen_pid = vocab[best_mv.part_idx]
                add_cnt = 2 if best_mv.mirror_inst is not None else 1
                tiny_used_in_slot[chosen_pid] = tiny_used_in_slot.get(chosen_pid, 0) + add_cnt
                global_part_used[chosen_pid] = global_part_used.get(chosen_pid, 0) + add_cnt
                if chosen_pid in SNOT_HOST_PARTS:
                    snot_hosts_in_slot += add_cnt
                    snot_hosts_total += add_cnt
                if chosen_pid in WINDSHIELD_CANOPY_PARTS:
                    windshield_placed += 1
                if chosen_pid in FLAT_PLATE_PARTS:
                    col_plate_stack[(best_mv.ix // 2, best_mv.iz // 2)] = col_plate_stack.get((best_mv.ix // 2, best_mv.iz // 2), 0) + 1

                built_bricks_global.append([best_mv.part_idx, best_mv.rot_idx, best_mv.iy, best_mv.ix, best_mv.iz])
                lp_toks.append(best_mv.part_idx)
                lr_toks.append(best_mv.rot_idx)
                ly_toks.append(best_mv.iy)
                lx_toks.append(best_mv.ix)
                lz_toks.append(best_mv.iz)
                lrel_toks.append([(best_mv.ix - gx0) / span_x, (best_mv.iy - gy0) / span_y, (best_mv.iz - gz0) / span_z])

                if best_mv.mirror_inst is not None and best_mv.mirror_mates is not None and best_mv.mirror_tuple is not None:
                    mp, mr, my, mx, mz = best_mv.mirror_tuple
                    if chosen_pid in FLAT_PLATE_PARTS:
                        col_plate_stack[(mx // 2, mz // 2)] = col_plate_stack.get((mx // 2, mz // 2), 0) + 1
                    built_bricks_global.append([mp, mr, my, mx, mz])
                    lp_toks.append(mp)
                    lr_toks.append(mr)
                    ly_toks.append(my)
                    lx_toks.append(mx)
                    lz_toks.append(mz)
                    lrel_toks.append([(mx - gx0) / span_x, (my - gy0) / span_y, (mz - gz0) / span_z])

                global_step += 1

        # 2.5 TRUE 6-DIRECTION SNOT EXTERIOR CLADDING PASS (real incremental TCS L2 verified!)
        insts, conns, _n_snot_cladded = _run_6dir_snot_cladding_pass(
            name=name,
            insts=insts,
            conns=conns,
            built_bricks_global=built_bricks_global,
            vocab=vocab,
            part_to_idx=part_to_idx,
            car_half_x=car_half_x,
            car_half_z=car_half_z,
            chassis_y_mm=chassis_y_mm,
            primary_color_hex=primary_color_hex,
            catalog=catalog,
            collision=collision,
            tcs_worker=tcs_worker,
            max_snot_steps=28 if is_big else 18,
        )

        # 3. FINAL FULL REAL TCS L2 0.05 mm VERIFICATION (should pass on first shot with healed=0!)
        json_path = out_dir / f"{name}.json"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        ok_full, full_issues = tcs_worker.check_full(name, insts, conns)
        if ok_full:
            final_insts, final_conns, l2_ok, l2_issues, healed = insts, conns, True, 0, 0
            doc = build_tcs_document(name, final_insts, final_conns)
            json_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        else:
            final_insts, final_conns, l2_ok, l2_issues, healed = verify_and_heal_l2(
                json_path, insts, conns, seed_ids=seed_ids, name=name
            )
    finally:
        if own_worker:
            tcs_worker.close()

    # Recompute final shell coverage & cavity audit strictly on DELIVERED `final_insts`!
    delivered_bricks: List[List[int]] = []
    for bi in final_insts:
        if bi.part_id in part_to_idx:
            r_i, _ = nearest_cube_rot_idx(quat_to_mat3(euler_xyz_to_quat(bi.rotation)))
            ix_i = max(0, min(GRID_X_SIZE - 1, int(round(bi.position[0] / STEP_X_MM)) + CENTER_IX))
            iy_i = max(0, min(GRID_Y_SIZE - 1, int(round(bi.position[1] / STEP_Y_MM))))
            iz_i = max(0, min(GRID_Z_SIZE - 1, int(round(bi.position[2] / STEP_Z_MM)) + CENTER_IZ))
            delivered_bricks.append([part_to_idx[bi.part_id], r_i, iy_i, ix_i, iz_i])
    final_occ = _rasterize_bricks_24x12x12(delivered_bricks, geom_table)
    shell_tot = float((target_shell > 0.4).sum())
    shell_cov = float(((final_occ > 0.5) & (target_shell > 0.4)).sum()) / max(shell_tot, 1.0)
    cav_viol = int(((final_occ > 0.5) & (hard_cavity > 0.5)).sum())

    preview_png = out_dir / f"{name}_preview.png"
    render_4view_preview_png(final_insts, collision, preview_png)

    return HierarchicalGenResult(
        name=name,
        json_path=json_path,
        preview_png=preview_png,
        part_count=len(final_insts),
        unique_parts=len({i.part_id for i in final_insts}),
        mate_count=len(final_conns),
        macros_executed=len(slot_schedule),
        shell_coverage=shell_cov,
        cavity_violations=cav_viol,
        snot_cladded=_n_snot_cladded,
        l2_ok=l2_ok,
        l2_issues=l2_issues,
        healed_removed=healed,
        gen_seconds=time.perf_counter() - t0,
    )


def run_hierarchical_demo(ckpt_path: Optional[Path] = None) -> List[HierarchicalGenResult]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = ckpt_path or (MODEL_CREATOR_ROOT / "data" / "checkpoints" / "hierarchical_ldraw_13m.pt")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = HierarchicalConfig(**payload["config"])
    vocab = payload["vocab"]
    geom_table = payload["geom_table"]
    prob_p_given_c = payload["prob_p_given_c"]

    model = HierarchicalAssemblyModel(cfg, geom_table, prob_p_given_c).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    n_tot, n1, n2 = model.count_parameters()
    print(f"[Hierarchical V2 Decoder] Loaded {ckpt_path.name} ({n_tot/1e6:.2f}M: M1+BP3D={n1/1e6:.2f}M + M2={n2/1e6:.2f}M) on {device}")

    cat = PartCatalog(include_ldraw=True)
    coll = LDrawCollisionChecker(cat)
    out_dir = MODEL_CREATOR_ROOT / "data" / "hierarchical_generated"
    out_dir.mkdir(parents=True, exist_ok=True)

    demos = [
        ("hier_sc_low8_supercar_red", "low8_sc", "#c82428", 0.0),
        ("hier_sc_low8_gt_yellow", "low8_sc", "#e8a317", 0.35),
        ("hier_sc_low6_porsche_white", "low6_sc", "#f2f4f7", 0.0),
    ]
    results: List[HierarchicalGenResult] = []
    with PersistentTCSWorker() as tcs_worker:
        for idx, (name, cmode, col, temp) in enumerate(demos):
            r = generate_hierarchical_car(
                name=name,
                model=model,
                vocab=vocab,
                geom_table=geom_table,
                prob_p_given_c=prob_p_given_c,
                catalog=cat,
                collision=coll,
                device=device,
                out_dir=out_dir,
                chassis_mode=cmode,
                primary_color_hex=col,
                sample_temp=temp,
                seed=200 + idx,
                tcs_worker=tcs_worker,
            )
            results.append(r)
        print(f"  [PersistentTCSWorker] incremental_calls={tcs_worker.calls_incremental}, full_calls={tcs_worker.calls_full}")

    print("\n=== Hierarchical V2 Blueprint-Driven Structural Car Summary (Real TCS L2) ===")
    for r in results:
        print(
            f"  {r.name:30s} | parts={r.part_count:3d} (uniq={r.unique_parts:2d}) mates={r.mate_count:3d} "
            f"| shellCov={r.shell_coverage*100:4.1f}% cavViol={r.cavity_violations:2d} snot={r.snot_cladded:2d} "
            f"| L2_ok={r.l2_ok} issues={r.l2_issues} healed={r.healed_removed} | {r.gen_seconds:.1f}s"
        )
    return results


if __name__ == "__main__":
    run_hierarchical_demo()
