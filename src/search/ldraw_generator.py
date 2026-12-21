"""Pure-LDraw Open-Ended Vehicle Generator driven by 15.39M AssemblyTransformer.

Zero tcx-std templates! Uses 100% native LDraw community parts via:
  1. AssemblyTransformer Pointer Head -> selects Top-P active frontier ports.
  2. LDrawAssemblyEnv Deterministic Harness -> enumerates L1-verified legal LDraw placements
     (SNAP_PART + JOIN_WITH_PIN auto-inserting 2780 pins + automatic multi-port loop closure).
  3. AssemblyTransformer Policy Cross-Attention + 3-View Silhouette Guidance + Bilateral Mirroring.
  4. Real TCS L2 0.05 mm LDraw mesh verification (`bridge/verify_with_tcs.mjs`) with surgical rollback.
"""

from __future__ import annotations

import copy
import json
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from env.assembly_env import GoalSpec
from env.catalog import PartCatalog
from env.exporter import build_tcs_document
from env.geometry import (
    Endpoint,
    Mate,
    PartInstance,
    assembly_connectivity,
    compatible,
    free_ports,
    port_world,
    solve_mate,
    validate_interfaces,
)
from env.ldraw_env import LDrawAction, LDrawAssemblyEnv, LDrawCollisionChecker
from model.assembly_transformer import AssemblyTransformer, build_model
from model.tokenizer import tokenize_assembly

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]

# General-purpose pure-LDraw core palettes (all 100% TCS-renderable + ported!)
LDRAW_SYSTEM_CAR_PALETTE: List[str] = [
    "3020", "3021", "3022", "3023", "3024", "3710", "3666", "3034",
    "2420", "50950", "54200", "6141", "3069b", "2412b", "2431",
    "3004", "3005", "4070", "2436a", "6231", "3010", "3003",
]

LDRAW_TECHNIC_CAR_PALETTE: List[str] = [
    "32278", "32525", "40490", "32524", "32316", "32523",
    "32526", "32140", "32009", "32013", "32016", "42003",
    "3705", "3706", "32073", "3713", "64683", "64391",
]


def _dilate_2d(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    out = mask.copy()
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.zeros_like(mask)
            sx0 = max(0, dx)
            sx1 = mask.shape[0] + min(0, dx)
            sy0 = max(0, dy)
            sy1 = mask.shape[1] + min(0, dy)
            tx0 = max(0, -dx)
            tx1 = mask.shape[0] + min(0, -dx)
            ty0 = max(0, -dy)
            ty1 = mask.shape[1] + min(0, -dy)
            if sx1 > sx0 and sy1 > sy0:
                shifted[sx0:sx1, sy0:sy1] = mask[tx0:tx1, ty0:ty1]
                out |= shifted
    return out


class FixedSilhouetteTarget:
    """Anchored 3-view (Side X-Y, Top X-Z, Front Z-Y) silhouette target for incremental LDraw growth."""

    def __init__(
        self,
        target_instances: Sequence[PartInstance],
        collision: LDrawCollisionChecker,
        res_mm: float = 4.0,
        pad_mm: float = 24.0,
    ) -> None:
        self.collision = collision
        self.res_mm = res_mm
        obbs = [collision.world_obb(i) for i in target_instances]
        lo = np.min([o.aabb_min for o in obbs], axis=0) - pad_mm
        hi = np.max([o.aabb_max for o in obbs], axis=0) + pad_mm
        self.origin = lo
        dims = np.maximum(np.ceil((hi - lo) / res_mm).astype(int), 4)
        self.nx, self.ny, self.nz = int(dims[0]), int(dims[1]), int(dims[2])

        self.target_side, self.target_top, self.target_front = self.rasterize(target_instances)
        self.allowed_side = _dilate_2d(self.target_side, 1)
        self.allowed_top = _dilate_2d(self.target_top, 1)
        self.allowed_front = _dilate_2d(self.target_front, 1)
        self.target_lo = np.min([o.aabb_min for o in obbs], axis=0)
        self.target_hi = np.max([o.aabb_max for o in obbs], axis=0)

    def _inst_slices(self, inst: PartInstance) -> Tuple[int, int, int, int, int, int]:
        o = self.collision.world_obb(inst)
        x0 = max(0, min(self.nx - 1, int(np.floor((o.aabb_min[0] - self.origin[0]) / self.res_mm))))
        x1 = max(0, min(self.nx, int(np.ceil((o.aabb_max[0] - self.origin[0]) / self.res_mm))))
        y0 = max(0, min(self.ny - 1, int(np.floor((o.aabb_min[1] - self.origin[1]) / self.res_mm))))
        y1 = max(0, min(self.ny, int(np.ceil((o.aabb_max[1] - self.origin[1]) / self.res_mm))))
        z0 = max(0, min(self.nz - 1, int(np.floor((o.aabb_min[2] - self.origin[2]) / self.res_mm))))
        z1 = max(0, min(self.nz, int(np.ceil((o.aabb_max[2] - self.origin[2]) / self.res_mm))))
        return x0, x1, y0, y1, z0, z1

    def rasterize(
        self,
        instances: Sequence[PartInstance],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        side = np.zeros((self.nx, self.ny), dtype=bool)
        top = np.zeros((self.nx, self.nz), dtype=bool)
        front = np.zeros((self.nz, self.ny), dtype=bool)
        for inst in instances:
            x0, x1, y0, y1, z0, z1 = self._inst_slices(inst)
            if x1 > x0 and y1 > y0:
                side[x0:x1, y0:y1] = True
            if x1 > x0 and z1 > z0:
                top[x0:x1, z0:z1] = True
            if z1 > z0 and y1 > y0:
                front[z0:z1, y0:y1] = True
        return side, top, front

    def score_masks(
        self,
        side: np.ndarray,
        top: np.ndarray,
        front: np.ndarray,
    ) -> Tuple[float, float, float, float]:
        def _iou(a: np.ndarray, b: np.ndarray) -> float:
            u = float(np.logical_or(a, b).sum())
            return float(np.logical_and(a, b).sum()) / u if u > 0.0 else 0.0

        s_iou = _iou(side, self.target_side)
        t_iou = _iou(top, self.target_top)
        f_iou = _iou(front, self.target_front)
        mean = 0.45 * s_iou + 0.30 * t_iou + 0.25 * f_iou
        return mean, s_iou, t_iou, f_iou

    def score_instances(self, instances: Sequence[PartInstance]) -> Tuple[float, float, float, float]:
        return self.score_masks(*self.rasterize(instances))

    def candidate_delta(
        self,
        cur_masks: Tuple[np.ndarray, np.ndarray, np.ndarray],
        new_insts: Sequence[PartInstance],
    ) -> Tuple[float, float, float]:
        """Return (delta_iou, new_inside_pixels, outside_spill_pixels) for placing new_insts."""
        c_side, c_top, c_front = cur_masks
        base_iou = self.score_masks(c_side, c_top, c_front)[0]
        n_side = c_side.copy()
        n_top = c_top.copy()
        n_front = c_front.copy()

        new_in = 0.0
        spill = 0.0
        for inst in new_insts:
            x0, x1, y0, y1, z0, z1 = self._inst_slices(inst)
            if x1 > x0 and y1 > y0:
                add_s = ~n_side[x0:x1, y0:y1]
                new_in += 1.2 * float(np.logical_and(add_s, self.target_side[x0:x1, y0:y1]).sum())
                spill += 1.2 * float(np.logical_and(add_s, ~self.allowed_side[x0:x1, y0:y1]).sum())
                n_side[x0:x1, y0:y1] = True
            if x1 > x0 and z1 > z0:
                add_t = ~n_top[x0:x1, z0:z1]
                new_in += 1.0 * float(np.logical_and(add_t, self.target_top[x0:x1, z0:z1]).sum())
                spill += 1.0 * float(np.logical_and(add_t, ~self.allowed_top[x0:x1, z0:z1]).sum())
                n_top[x0:x1, z0:z1] = True
            if z1 > z0 and y1 > y0:
                add_f = ~n_front[z0:z1, y0:y1]
                new_in += 0.9 * float(np.logical_and(add_f, self.target_front[z0:z1, y0:y1]).sum())
                spill += 0.9 * float(np.logical_and(add_f, ~self.allowed_front[z0:z1, y0:y1]).sum())
                n_front[z0:z1, y0:y1] = True

        new_iou = self.score_masks(n_side, n_top, n_front)[0]
        return new_iou - base_iou, new_in, spill

    def uncovered_centroid_mm(self, cur_masks: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> Optional[np.ndarray]:
        """Compute approximate 3D centroid of uncovered target silhouette voxels."""
        c_side, c_top, _ = cur_masks
        unc_s = np.logical_and(self.target_side, ~c_side)
        unc_t = np.logical_and(self.target_top, ~c_top)
        xs, ys = np.where(unc_s)
        _, zs = np.where(unc_t)
        if len(xs) == 0:
            return None
        cx = self.origin[0] + (float(xs.mean()) + 0.5) * self.res_mm
        cy = self.origin[1] + (float(ys.mean()) + 0.5) * self.res_mm
        cz = (
            self.origin[2] + (float(zs.mean()) + 0.5) * self.res_mm
            if len(zs) > 0
            else 0.5 * (self.target_lo[2] + self.target_hi[2])
        )
        return np.array([cx, cy, cz], dtype=np.float64)


def _snap(
    catalog: PartCatalog,
    inst_id: str,
    part_id: str,
    src_port_id: str,
    target_inst: PartInstance,
    tgt_port_id: str,
    color: str,
    twist_deg: float = 0.0,
) -> Tuple[PartInstance, Mate]:
    sp = catalog.ports_lookup[part_id][src_port_id]
    tp = catalog.ports_lookup[target_inst.part_id][tgt_port_id]
    pos, rot = solve_mate(sp, tp, target_inst, twist_degrees=twist_deg)
    inst = PartInstance(id=inst_id, part_id=part_id, position=pos, rotation=rot, color=color)
    mate = Mate(id=f"m-{inst_id}", a=Endpoint(inst_id, src_port_id), b=Endpoint(target_inst.id, tgt_port_id))
    return inst, mate


def build_pure_ldraw_system_seed(
    catalog: PartCatalog,
    collision: LDrawCollisionChecker,
    primary_color: str = "#c82428",
    rim_id: str = "55981",
    tire_id: str = "30648",
) -> Tuple[List[PartInstance], List[Mate], GoalSpec]:
    """Build a verified 11-part 100% pure-LDraw System Speed-Champions rolling chassis seed."""
    # Base 2x8 chassis plate (3034) centered at origin along X
    base = PartInstance(id="seed-chassis", part_id="3034", position=(0.0, 14.0, 0.0), rotation=(0.0, 0.0, 0.0), color="#2b313a")
    insts = [base]
    conns: List[Mate] = []

    # Find underside stud-holes near front (+X) and rear (-X) of 3034 to attach 4600/6157 wheel holders
    base_holes = [p for p in catalog.ports_for("3034") if p.kind == "stud-hole"]
    base_holes_x = sorted(base_holes, key=lambda p: (round(p.position[0], 1), round(p.position[2], 1)))
    rear_hole = [p for p in base_holes_x if abs(p.position[0] - (-20.0)) < 1.0 and abs(p.position[2] - (-4.0)) < 1.0][0]
    front_hole = [p for p in base_holes_x if abs(p.position[0] - 20.0) < 1.0 and abs(p.position[2] - (-4.0)) < 1.0][0]

    wh_id = "4600" if "4600" in catalog.ports_lookup else "6157"
    wh_studs = [p for p in catalog.ports_for(wh_id) if p.kind == "stud"]
    wh_stud0 = sorted(wh_studs, key=lambda p: (round(p.position[0], 1), round(p.position[2], 1)))[0]

    env_tmp = LDrawAssemblyEnv(catalog, collision, allowed_part_ids=["3034", wh_id, rim_id, tire_id])
    goal = GoalSpec(vehicle_type="gt", wheelbase_l=6, track_width_l=5, chassis_height_l=2, drive_mode="freewheel")

    for tag, b_hole in (("rear", rear_hole), ("front", front_hole)):
        chosen_wh = None
        for tw in (0.0, 90.0, 180.0, 270.0):
            cand_inst, cand_mate = _snap(catalog, f"seed-wh-{tag}", wh_id, wh_stud0.id, base, b_hole.id, "#353b45", tw)
            pin_ports = [p for p in catalog.ports_for(wh_id) if p.kind == "pin"]
            if pin_ports:
                _, wn, _ = port_world(pin_ports[0], cand_inst)
                if abs(wn[2]) > 0.95 and abs(cand_inst.position[2]) < 1.0:
                    chosen_wh = (cand_inst, cand_mate)
                    break
        assert chosen_wh is not None, f"Could not orient {wh_id} wheel holder for {tag}"
        wh_inst, wh_mate = chosen_wh
        extra = env_tmp._find_secondary_mates(wh_inst, insts, conns, wh_mate, f"seed-{tag}")
        insts.append(wh_inst)
        conns.extend([wh_mate] + extra)

        # Mount rims + tires on both pin ports of wheel holder using compatible()
        pin_ports = [p for p in catalog.ports_for(wh_id) if p.kind == "pin"]
        rim_hub = [p for p in catalog.ports_for(rim_id) if compatible(p, pin_ports[0])][0]
        rim_port = next(
            rp for rp in catalog.ports_for(rim_id)
            if rp.kind == "rim" and any(compatible(rp, tp) for tp in catalog.ports_for(tire_id))
        )
        tire_port = next(tp for tp in catalog.ports_for(tire_id) if compatible(rim_port, tp))
        for side_i, pp in enumerate(pin_ports):
            side_tag = "L" if side_i == 0 else "R"
            rim_inst, rim_mate = _snap(catalog, f"seed-rim-{tag}-{side_tag}", rim_id, rim_hub.id, wh_inst, pp.id, "#c8cfd6")
            tire_inst, tire_mate = _snap(catalog, f"seed-tire-{tag}-{side_tag}", tire_id, tire_port.id, rim_inst, rim_port.id, "#1b1f24")
            insts.extend([rim_inst, tire_inst])
            conns.extend([rim_mate, tire_mate])

    return insts, conns, goal


def extract_heldout_ldraw_seed(
    graph_path: Path,
    catalog: PartCatalog,
    seed_fraction: float = 0.28,
) -> Tuple[List[PartInstance], List[Mate], List[PartInstance], Dict[str, int], GoalSpec, int]:
    """Load an unseen held-out LDraw car and split into (rolling_chassis_seed, full_target, remaining_bom, goal, sym_axis)."""
    raw = json.loads(graph_path.read_text(encoding="utf-8"))
    all_insts = [PartInstance.from_tcs_dict(d) for d in raw["instances"]]
    all_conns = [Mate.from_tcs_dict(d) for d in raw["connections"]]
    by_id = {i.id: i for i in all_insts}

    # Determine symmetry axis (the shorter horizontal axis: 0=X or 2=Z)
    pts = np.array([i.position for i in all_insts], dtype=np.float64)
    ext = pts.max(axis=0) - pts.min(axis=0)
    sym_axis = 2 if ext[0] >= ext[2] else 0

    # Keep a connected bottom/chassis seed containing all wheels & tires + lowest connecting beams/plates
    adj: Dict[str, List[str]] = {i.id: [] for i in all_insts}
    for m in all_conns:
        if m.a.instance_id in adj and m.b.instance_id in adj:
            adj[m.a.instance_id].append(m.b.instance_id)
            adj[m.b.instance_id].append(m.a.instance_id)

    # Start BFS from lowest non-tire structural part (chassis plate / main beam)
    structural = [
        i for i in all_insts
        if (s := catalog.parts.get(i.part_id)) is None or s.canonical_category not in ("tire", "wheel")
    ]
    root = min(structural, key=lambda i: (i.position[1], abs(i.position[0]) + abs(i.position[2])))
    target_n = max(8, int(round(len(all_insts) * seed_fraction)))

    # Prioritize wheels, tires, wheel-holders, axles, and lowest Y parts in seed BFS
    seed_ids: List[str] = [root.id]
    seed_set = {root.id}
    while len(seed_ids) < target_n:
        frontier = set()
        for sid in seed_ids:
            for nb in adj[sid]:
                if nb not in seed_set:
                    frontier.add(nb)
        if not frontier:
            break

        def _seed_prio(iid: str) -> Tuple[int, float]:
            inst = by_id[iid]
            spec = catalog.parts.get(inst.part_id)
            cat = spec.canonical_category if spec else "other"
            if cat in ("wheel", "tire", "axle"):
                return (0, inst.position[1])
            if inst.part_id in ("6157", "4600", "3034", "32278", "12799", "64179"):
                return (1, inst.position[1])
            return (2, inst.position[1])

        nxt = min(frontier, key=_seed_prio)
        seed_ids.append(nxt)
        seed_set.add(nxt)

    # Ensure every mounted wheel also brings its paired tire (no half-bare wheels in seed!)
    changed = True
    while changed:
        changed = False
        for sid in list(seed_ids):
            sp = catalog.parts.get(by_id[sid].part_id)
            if sp and sp.canonical_category == "wheel":
                for nb in adj[sid]:
                    nsp = catalog.parts.get(by_id[nb].part_id)
                    if nb not in seed_set and nsp and nsp.canonical_category == "tire":
                        seed_ids.append(nb)
                        seed_set.add(nb)
                        changed = True

    seed_insts = [by_id[iid] for iid in seed_ids]
    seed_conns = [m for m in all_conns if m.a.instance_id in seed_set and m.b.instance_id in seed_set]
    rem_bom = Counter(i.part_id for i in all_insts if i.id not in seed_set)

    wb_l = max(6, min(14, int(round(max(ext[0], ext[2]) * 0.65 / 8.0))))
    tw_l = max(5, min(9, int(round(min(ext[0], ext[2]) * 0.75 / 8.0)) | 1))
    goal = GoalSpec(vehicle_type="gt", wheelbase_l=wb_l, track_width_l=tw_l, chassis_height_l=3, drive_mode="freewheel")
    return seed_insts, seed_conns, all_insts, dict(rem_bom), goal, sym_axis


@dataclass
class LDrawGenerationResult:
    name: str
    instances: List[PartInstance]
    connections: List[Mate]
    silhouette_iou: float
    side_iou: float
    top_iou: float
    front_iou: float
    part_count: int
    unique_parts: int
    steps_taken: int
    gen_seconds: float
    l2_ok: bool = False
    l2_issues: int = -1
    healed_removed: int = 0


def verify_and_heal_l2(
    doc_path: Path,
    instances: List[PartInstance],
    connections: List[Mate],
    seed_ids: set[str],
    name: str,
    max_heal_rounds: int = 5,
) -> Tuple[List[PartInstance], List[Mate], bool, int, int]:
    """Run REAL TCS L2 0.05 mm mesh verification; surgically prune colliding leaves if needed."""
    cur_insts = list(instances)
    cur_conns = list(connections)
    total_removed = 0

    for round_idx in range(max_heal_rounds + 1):
        doc = build_tcs_document(name, cur_insts, cur_conns)
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

        res = subprocess.run(
            ["node", "bridge/verify_with_tcs.mjs", str(doc_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(MODEL_CREATOR_ROOT),
        )
        try:
            payload = json.loads(res.stdout)
        except Exception:
            return cur_insts, cur_conns, False, -1, total_removed

        ok = bool(payload.get("ok", False))
        issues = payload.get("issues", [])
        if ok or round_idx == max_heal_rounds:
            return cur_insts, cur_conns, ok, len(issues), total_removed

        # Identify colliding instance IDs and prune the latest-added non-seed instance per collision
        order_idx = {inst.id: idx for idx, inst in enumerate(cur_insts)}
        to_remove: set[str] = set()
        for iss in issues:
            iids = iss.get("instanceIds") or []
            if not iids:
                for k in ("instanceId", "a", "b"):
                    v = iss.get(k)
                    if isinstance(v, str) and v in order_idx:
                        iids.append(v)
            removable = [iid for iid in iids if iid in order_idx and iid not in seed_ids]
            if removable:
                victim = max(removable, key=lambda iid: order_idx[iid])
                to_remove.add(victim)

        if not to_remove:
            return cur_insts, cur_conns, False, len(issues), total_removed

        # Remove colliding instances + any leaves that become disconnected from the seed component
        kept_insts = [i for i in cur_insts if i.id not in to_remove]
        kept_ids = {i.id for i in kept_insts}
        kept_conns = [m for m in cur_conns if m.a.instance_id in kept_ids and m.b.instance_id in kept_ids]
        groups, _ = assembly_connectivity(kept_insts, kept_conns)
        if len(groups) > 1:
            # Keep the connected component containing the seed parts
            main_group = max(groups, key=lambda g: (sum(1 for x in g if x in seed_ids), len(g)))
            main_set = set(main_group)
            kept_insts = [i for i in kept_insts if i.id in main_set]
            kept_conns = [m for m in kept_conns if m.a.instance_id in main_set and m.b.instance_id in main_set]

        total_removed += len(cur_insts) - len(kept_insts)
        cur_insts, cur_conns = kept_insts, kept_conns

    return cur_insts, cur_conns, False, -1, total_removed


@torch.no_grad()
def generate_ldraw_vehicle(
    name: str,
    model: AssemblyTransformer,
    catalog: PartCatalog,
    collision: LDrawCollisionChecker,
    device: torch.device,
    goal: GoalSpec,
    seed_instances: Sequence[PartInstance],
    seed_connections: Sequence[Mate],
    silhouette_target: FixedSilhouetteTarget,
    allowed_parts: Sequence[str],
    inventory: Optional[Dict[str, int]] = None,
    max_steps: int = 38,
    target_parts: int = 56,
    top_p_ports: int = 8,
    max_cands_per_step: int = 56,
    enable_mirror: bool = True,
    sym_axis: int = 2,
    w_policy: float = 0.25,
    w_sil: float = 6.0,
    w_spill: float = 0.08,
    out_path: Optional[Path] = None,
) -> LDrawGenerationResult:
    """Autonomously assemble a 100% pure-LDraw vehicle using Pointer + Policy + Silhouette Guidance."""
    t0 = time.perf_counter()
    model.eval()

    # Keep only renderable & ported LDraw parts (exclude pure fasteners from primary candidate list;
    # JOIN_WITH_PIN auto-inserts 2780 pins whenever two Technic pin-holes connect!)
    renderable = set(collision._multi_boxes.keys())
    clean_parts = [
        pid for pid in allowed_parts
        if pid in renderable and pid in catalog.ports_lookup
        and not ((sp := catalog.parts.get(pid)) is not None and sp.is_foldable_fastener)
    ]
    if not clean_parts:
        clean_parts = [pid for pid in LDRAW_SYSTEM_CAR_PALETTE if pid in renderable]

    env = LDrawAssemblyEnv(catalog, collision, allowed_part_ids=clean_parts)
    env.reset_from_seed(goal, seed_instances, seed_connections, inventory=inventory)
    seed_ids = {i.id for i in seed_instances}
    wb_mm = goal.wheelbase_l * 8.0
    track_mm = goal.track_width_l * 8.0

    steps_taken = 0
    stagnant_steps = 0

    for step in range(max_steps):
        assert env.state is not None
        if len(env.state.instances) >= target_parts:
            break

        cur_masks = silhouette_target.rasterize(env.state.instances)
        cur_iou = silhouette_target.score_masks(*cur_masks)[0]

        # 1. Run 15.39M AssemblyTransformer backbone -> Pointer logits over active frontier ports!
        frac = min(1.0, len(env.state.instances) / max(target_parts, 1))
        stage_idx = 0 if frac < 0.30 else (1 if frac < 0.55 else (2 if frac < 0.80 else 3))
        tok = tokenize_assembly(
            instances=env.state.instances,
            connections=env.state.connections,
            goal=goal,
            stage_idx=stage_idx,
            step_idx=min(step, 40),
            legal_actions=[],
            catalog=catalog,
            fold_fasteners=True,
            max_port_tokens=96,
        )
        if not tok.frontier_ports:
            break

        encoded, val_t, port_logits_t = model.encode_state(
            goal_feat=torch.from_numpy(tok.goal_feat).unsqueeze(0).to(device),
            part_feats=torch.from_numpy(tok.part_feats).unsqueeze(0).to(device),
            port_feats=torch.from_numpy(tok.port_feats).unsqueeze(0).to(device),
            token_coords=torch.from_numpy(tok.token_coords).unsqueeze(0).to(device),
            token_types=torch.from_numpy(tok.token_types).unsqueeze(0).to(device),
            mate_adj=torch.from_numpy(tok.mate_adj).unsqueeze(0).to(device),
        )
        p_logits = port_logits_t.squeeze(0).detach().cpu().numpy()
        top_neural_idx = np.argsort(-p_logits)[:top_p_ports].tolist()

        # Supplement with 3 frontier ports nearest the uncovered silhouette region (prevents local stall!)
        chosen_idx: List[int] = list(top_neural_idx)
        unc_center = silhouette_target.uncovered_centroid_mm(cur_masks)
        if unc_center is not None:
            dists = []
            for fi, (f_inst, f_port) in enumerate(tok.frontier_ports):
                wp, _, _ = port_world(f_port, f_inst)
                dists.append((float(np.linalg.norm(wp - unc_center)), fi))
            dists.sort(key=lambda x: x[0])
            for _, fi in dists[:4]:
                if fi not in chosen_idx:
                    chosen_idx.append(fi)

        anchor_ports = env.expand_port_group_faces([tok.frontier_ports[fi] for fi in chosen_idx])

        # Order candidate parts: prioritize remaining inventory (if BOM) or diverse vehicle parts
        if env.state.remaining_inventory is not None:
            avail_parts = [
                pid for pid in clean_parts if env.state.remaining_inventory.get(pid, 0) > 0
            ]
            # Sort larger/structural parts earlier in early steps, detail/slope parts later
            avail_parts.sort(
                key=lambda pid: (
                    -env.state.remaining_inventory.get(pid, 0),
                    -len(catalog.ports_for(pid)),
                )
            )
            cand_part_ids = avail_parts[:14]
        else:
            # Rotate / prioritize larger parts early, slopes/tiles/lights later
            if frac < 0.65:
                cand_part_ids = clean_parts[:14]
            else:
                cand_part_ids = clean_parts[6:] + clean_parts[:6]
                cand_part_ids = cand_part_ids[:14]

        if not cand_part_ids:
            break

        # 2. Deterministic LDraw Harness enumerates L1-valid legal placements
        legal = env.enumerate_candidates_for_ports(
            anchor_ports=anchor_ports[:14],
            candidate_part_ids=cand_part_ids,
            twists=(0.0, 90.0, 180.0, 270.0),
            max_candidates=max_cands_per_step,
            allow_auto_pin=True,
        )
        if not legal:
            # Fallback: probe all frontier ports
            all_anchors = env.expand_port_group_faces(tok.frontier_ports[:24])
            legal = env.enumerate_candidates_for_ports(
                anchor_ports=all_anchors,
                candidate_part_ids=cand_part_ids,
                twists=(0.0, 90.0, 180.0, 270.0),
                max_candidates=max_cands_per_step,
                allow_auto_pin=True,
            )
        if not legal:
            break

        # 3. Neural Policy Cross-Attention scores all legal LDraw actions in one GPU pass!
        a_feats = np.stack(
            [a.to_feature_vector(catalog, wb_mm, track_mm) for a in legal],
            axis=0,
        )
        a_logits = model.score_actions(
            encoded,
            torch.from_numpy(a_feats).unsqueeze(0).to(device),
        ).squeeze(0)
        log_probs = F.log_softmax(a_logits, dim=-1).detach().cpu().numpy()

        # 4. Combine Neural Policy + 3-View Silhouette Coverage Gain - Spill + Structural Loop Closure
        best_score = -1e9
        best_act: Optional[LDrawAction] = None
        best_delta_iou = -1.0
        best_placed_pos = (0.0, 0.0, 0.0)

        for idx, act in enumerate(legal):
            exp = env.expand_action(act, check_collision=False)
            if exp is None:
                continue
            new_insts, _, closes_loop = exp
            d_iou, new_in, spill = silhouette_target.candidate_delta(cur_masks, new_insts)

            # Reject severe outside-envelope spill once we have any inside-envelope option
            sym_bonus = 0.03 if abs(new_insts[-1].position[sym_axis]) < 2.0 else 0.0
            loop_bonus = 0.06 * min(act.extra_mates_count, 3) if closes_loop else 0.0
            total_s = (
                w_policy * float(log_probs[idx])
                + w_sil * d_iou
                + 0.015 * new_in
                - w_spill * spill
                + loop_bonus
                + sym_bonus
            )
            if total_s > best_score:
                best_score = total_s
                best_act = act
                best_delta_iou = d_iou
                best_placed_pos = new_insts[-1].position

        if best_act is None:
            break

        # Stop cleanly if best action stops improving silhouette for 4 consecutive steps
        if best_delta_iou <= 0.0005 and len(env.state.instances) >= max(24, int(target_parts * 0.65)):
            stagnant_steps += 1
            if stagnant_steps >= 4:
                break
        else:
            stagnant_steps = 0

        env.step(best_act)
        steps_taken += 1

        # 5. Optional Automatic Bilateral Symmetry Mirroring!
        if enable_mirror and len(env.state.instances) < target_parts:
            mir = env.find_symmetric_mirror_action(best_act, best_placed_pos, mirror_axis=sym_axis)
            if mir is not None:
                exp_m = env.expand_action(mir, check_collision=False)
                if exp_m is not None:
                    cur_masks2 = silhouette_target.rasterize(env.state.instances)
                    _, new_in_m, spill_m = silhouette_target.candidate_delta(cur_masks2, exp_m[0])
                    if new_in_m >= spill_m:
                        env.step(mir)

    assert env.state is not None
    final_insts = list(env.state.instances)
    final_conns = list(env.state.connections)
    l2_ok = False
    l2_issues = -1
    healed_removed = 0

    if out_path is not None:
        final_insts, final_conns, l2_ok, l2_issues, healed_removed = verify_and_heal_l2(
            out_path, final_insts, final_conns, seed_ids=seed_ids, name=name
        )

    mean_iou, s_iou, t_iou, f_iou = silhouette_target.score_instances(final_insts)
    return LDrawGenerationResult(
        name=name,
        instances=final_insts,
        connections=final_conns,
        silhouette_iou=mean_iou,
        side_iou=s_iou,
        top_iou=t_iou,
        front_iou=f_iou,
        part_count=len(final_insts),
        unique_parts=len({i.part_id for i in final_insts}),
        steps_taken=steps_taken,
        gen_seconds=time.perf_counter() - t0,
        l2_ok=l2_ok,
        l2_issues=l2_issues,
        healed_removed=healed_removed,
    )


def run_demo_suite(ckpt_path: Optional[Path] = None, preset: str = "xl_15m") -> List[LDrawGenerationResult]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    catalog = PartCatalog(include_ldraw=True)
    collision = LDrawCollisionChecker(catalog)

    model = build_model(preset).to(device)
    if ckpt_path is None:
        cand1 = MODEL_CREATOR_ROOT / "data" / "checkpoints" / f"assembly_transformer_{preset}_ldraw_native.pt"
        cand2 = MODEL_CREATOR_ROOT / "data" / "checkpoints" / f"assembly_transformer_{preset}_ldraw_pretrain.pt"
        ckpt_path = cand1 if cand1.exists() else cand2
    if ckpt_path.exists():
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        print(f"[Generator] Loaded {ckpt_path.name} ({model.count_parameters()/1e6:.2f}M params) on {device}")

    out_dir = MODEL_CREATOR_ROOT / "data" / "ldraw_generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: List[LDrawGenerationResult] = []

    # 1. Held-out Unseen System Rally Sprinter (8120) — BOM + Silhouette Neural Synthesis
    p_8120 = MODEL_CREATOR_ROOT / "data" / "ldraw_graphs" / "tier2" / "ldraw_8120-1_0.json"
    if p_8120.exists():
        seed_i, seed_c, full_i, bom, goal, sym_ax = extract_heldout_ldraw_seed(p_8120, catalog, seed_fraction=0.26)
        sil_t = FixedSilhouetteTarget(full_i, collision)
        res = generate_ldraw_vehicle(
            name="LDraw-Neural-Rally-8120",
            model=model,
            catalog=catalog,
            collision=collision,
            device=device,
            goal=goal,
            seed_instances=seed_i,
            seed_connections=seed_c,
            silhouette_target=sil_t,
            allowed_parts=list(bom.keys()),
            inventory=bom,
            max_steps=36,
            target_parts=len(full_i),
            sym_axis=sym_ax,
            out_path=out_dir / "ldraw_neural_rally_8120.json",
        )
        results.append(res)

    # 2. Held-out Unseen System Ferrari FXX (30195) — BOM + Silhouette Neural Synthesis
    p_30195 = MODEL_CREATOR_ROOT / "data" / "ldraw_graphs" / "tier2" / "ldraw_30195-1_0.json"
    if p_30195.exists():
        seed_i, seed_c, full_i, bom, goal, sym_ax = extract_heldout_ldraw_seed(p_30195, catalog, seed_fraction=0.25)
        sil_t = FixedSilhouetteTarget(full_i, collision)
        res = generate_ldraw_vehicle(
            name="LDraw-Neural-Supercar-30195",
            model=model,
            catalog=catalog,
            collision=collision,
            device=device,
            goal=goal,
            seed_instances=seed_i,
            seed_connections=seed_c,
            silhouette_target=sil_t,
            allowed_parts=list(bom.keys()),
            inventory=bom,
            max_steps=40,
            target_parts=len(full_i),
            sym_axis=sym_ax,
            out_path=out_dir / "ldraw_neural_supercar_30195.json",
        )
        results.append(res)

    # 3. Held-out Unseen Technic WHACK! (42072) — Pure-LDraw Technic Beam/Pin Synthesis!
    p_42072 = MODEL_CREATOR_ROOT / "data" / "ldraw_graphs" / "tier1" / "ldraw_42072-1_0.json"
    if p_42072.exists():
        seed_i, seed_c, full_i, bom, goal, sym_ax = extract_heldout_ldraw_seed(p_42072, catalog, seed_fraction=0.24)
        sil_t = FixedSilhouetteTarget(full_i, collision)
        res = generate_ldraw_vehicle(
            name="LDraw-Neural-Technic-42072",
            model=model,
            catalog=catalog,
            collision=collision,
            device=device,
            goal=goal,
            seed_instances=seed_i,
            seed_connections=seed_c,
            silhouette_target=sil_t,
            allowed_parts=list(bom.keys()),
            inventory=bom,
            max_steps=45,
            target_parts=95,
            sym_axis=sym_ax,
            out_path=out_dir / "ldraw_neural_technic_42072.json",
        )
        results.append(res)

    # 4. Open-Palette Pure-LDraw System Speed-Racer (NO BOM! Free choice from 22 LDraw parts!)
    if p_30195.exists():
        seed_i, seed_c, goal = build_pure_ldraw_system_seed(catalog, collision)
        # Align 30195 silhouette onto our programmatic 11-part rolling chassis seed!
        raw_ref = json.loads(p_30195.read_text(encoding="utf-8"))
        ref_insts = [PartInstance.from_tcs_dict(d) for d in raw_ref["instances"]]
        # Align centers of reference car and seed chassis
        ref_pts = np.array([i.position for i in ref_insts], dtype=np.float64)
        seed_pts = np.array([i.position for i in seed_i], dtype=np.float64)
        # Rotate reference 90 deg around Y if its long axis is Z instead of X
        ref_ext = ref_pts.max(axis=0) - ref_pts.min(axis=0)
        aligned_ref = []
        if ref_ext[2] > ref_ext[0]:
            # Swap X and Z positions for target silhouette orientation
            for ri in ref_insts:
                aligned_ref.append(
                    PartInstance(
                        id=ri.id,
                        part_id=ri.part_id,
                        position=(ri.position[2], ri.position[1], ri.position[0]),
                        rotation=(ri.rotation[0], ri.rotation[1] + 90.0, ri.rotation[2]),
                        color=ri.color,
                    )
                )
        else:
            aligned_ref = ref_insts
        apts = np.array([i.position for i in aligned_ref], dtype=np.float64)
        dx = float(seed_pts[:, 0].mean() - apts[:, 0].mean())
        dy = float(seed_pts[:, 1].min() - apts[:, 1].min())
        dz = float(seed_pts[:, 2].mean() - apts[:, 2].mean())
        shifted_ref = [
            PartInstance(
                id=ri.id,
                part_id=ri.part_id,
                position=(ri.position[0] + dx, ri.position[1] + dy, ri.position[2] + dz),
                rotation=ri.rotation,
                color=ri.color,
            )
            for ri in aligned_ref
        ]
        sil_open = FixedSilhouetteTarget(shifted_ref, collision)
        res = generate_ldraw_vehicle(
            name="LDraw-OpenPalette-SpeedRacer",
            model=model,
            catalog=catalog,
            collision=collision,
            device=device,
            goal=goal,
            seed_instances=seed_i,
            seed_connections=seed_c,
            silhouette_target=sil_open,
            allowed_parts=LDRAW_SYSTEM_CAR_PALETTE,
            inventory=None,  # OPEN-ENDED: unlimited palette!
            max_steps=38,
            target_parts=52,
            sym_axis=2,
            out_path=out_dir / "ldraw_open_speedracer.json",
        )
        results.append(res)

    print("\n=== Pure-LDraw Neural Generation Summary (100% Native LDraw + Real TCS L2) ===")
    for r in results:
        print(
            f"  {r.name:28s} | parts={r.part_count:3d} (uniq={r.unique_parts:2d}) | "
            f"3view_IoU={r.silhouette_iou:.3f} (S={r.side_iou:.2f} T={r.top_iou:.2f} F={r.front_iou:.2f}) | "
            f"L2_ok={r.l2_ok} issues={r.l2_issues} healed={r.healed_removed} | {r.gen_seconds:.1f}s"
        )
    return results


if __name__ == "__main__":
    run_demo_suite()
