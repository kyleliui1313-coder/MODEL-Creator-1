"""V3 Master Corpus Builder: 100%-coverage vocab, 3.2 mm Multi-View Depth Maps,
5-Phase Connection-Graph Topological Serialization & Sub-Module Motif Mining.

Processes the 51 pristine TCS-L2-verified master cars (`Cars50-JSON` + `GT8.json`) with:
  - 100.0% part vocabulary coverage (zero dropped parts!)
  - Exact 3.2 mm vertical-precision multi-view surface fields:
      * Top Heightmap H(x, z):    (48, 24) at 4 mm X/Z resolution, height in mm / 80.0
      * Side Profile W(x, y):     (48, 24) at 4 mm X x 3.2 mm Y resolution, |Z| in mm / 48.0
      * Front Depth F(y, z):      (24, 24) at 3.2 mm Y x 4 mm Z resolution, +X in mm / 104.0
      * Rear Depth R(y, z):       (24, 24) at 3.2 mm Y x 4 mm Z resolution, -X in mm / 104.0
      * Coarse 3D Blueprint:      (3, 24, 12, 12) [solid, exterior_shell, hollow_cavity]
  - Exact atomic Z-mirror pair grouping + 5-phase connected-from-chassis topological build order
  - Strict set-level train/val split (46 train / 5 stratified diverse val cars)
  - Automatic connected-graph sub-module motif extraction (`v3_motifs.json`)
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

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
from env.geometry import PartInstance, euler_xyz_to_quat, quat_to_mat3
from env.ldraw_env import LDrawCollisionChecker

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]
CARS50_DIR = MODEL_CREATOR_ROOT.parent / "artifacts" / "Cars50-JSON"
APEX50_DIR = Path(r"D:\work\toycreator_x\artifacts\Apex50-JSON")
VISTA50_DIR = Path(r"D:\work\toycreator_x\artifacts\Vista50-JSON")
GT8_PATH = MODEL_CREATOR_ROOT.parent / "artifacts" / "GT8" / "GT8.json"
OUT_NPZ = MODEL_CREATOR_ROOT / "data" / "preprocessed" / "v3_master_dataset.npz"
OUT_META = MODEL_CREATOR_ROOT / "data" / "preprocessed" / "v3_master_meta.json"
OUT_MOTIFS = MODEL_CREATOR_ROOT / "data" / "preprocessed" / "v3_motifs.json"

# Multi-View 3.2 mm Surface Grid Constants
MV_NX = 48        # X in [-96, +96] mm at 4.0 mm/cell
MV_NY = 24        # Y in [0, 76.8] mm at 3.2 mm/cell (exact 1-plate vertical resolution!)
MV_NZ = 24        # Z in [-48, +48] mm at 4.0 mm/cell
MV_X_MIN = -96.0
MV_Y_MIN = 0.0
MV_Z_MIN = -48.0
MV_DX = 4.0
MV_DY = 3.2
MV_DZ = 4.0

# Coarse 3D Context Grid (same as V2 for full comparability)
BP_NX, BP_NY, BP_NZ = 24, 12, 12
BP_MIN = np.array([-96.0, 0.0, -48.0], dtype=np.float32)
BP_RES = np.array([8.0, 6.4, 8.0], dtype=np.float32)

# Canonical Automotive Structural Part Roles
WHEEL_CHASSIS_PARTS = {
    "18976", "18977", "55982", "58090", "3706", "3707", "3705", "3701",
    "18974", "62361", "3788", "44674", "55981", "30648", "50951", "51719",
}
CANOPY_PARTS = {"4176", "41751", "62360", "3823", "92583", "65633", "2437"}
SNOT_HOST_PARTS = {"44728", "99207", "99780", "99781", "99206", "2436a", "36840", "4070", "87087", "30414"}
SMOOTH_SKIN_PARTS = {
    "3069b", "3068b", "3070b", "2431", "6636", "63864", "4162", "2412b", "98138",
    "11477", "15068", "93606", "50950", "93273", "85984", "54200", "3040b", "3039",
    "3068bp81", "3068bp87", "44126", "4150p01", "50943", "43712", "98281",
}
SEAT_PARTS = {"4079"}

# 5 Engineering Build Phases:
#   0 = chassis_wheels (seed)
#   1 = beltline_structure (+ SNOT host brackets + interior seats, studded!)
#   2 = canopy_roof (windshields/canopies + upper roof plates)
#   3 = exterior_skin (upright smooth tiles, curved slopes, rear wing)
#   4 = snot_6dir_fascia (sideways |R[1,1]| < 0.25 grilles, lights, side door panels!)
PHASE_NAMES = [
    "chassis_wheels",
    "beltline_structure",
    "canopy_roof",
    "exterior_skin",
    "snot_6dir_fascia",
]


def part_role_id(pid: str, is_sideways: bool = False) -> int:
    if pid in WHEEL_CHASSIS_PARTS:
        return 0
    if is_sideways:
        return 5
    if pid in SNOT_HOST_PARTS:
        return 2
    if pid in CANOPY_PARTS:
        return 3
    if pid in SMOOTH_SKIN_PARTS or pid.startswith("3068b") or pid.startswith("3069b"):
        return 4
    return 1


def classify_phase(pid: str, pos: Sequence[float], R: np.ndarray, beltline_y: float) -> int:
    """Assign each part in a master car to one of the 5 clean engineering build phases."""
    if pid in WHEEL_CHASSIS_PARTS:
        return 0
    if abs(float(R[1, 1])) < 0.25:
        return 4  # 6-direction sideways SNOT cladding!
    if pid in CANOPY_PARTS:
        return 2
    is_skin = (pid in SMOOTH_SKIN_PARTS or pid.startswith("3068b") or pid.startswith("3069b"))
    if is_skin:
        return 3
    # Upper roof structural plates above beltline belong to Phase 2 (canopy_roof)
    if float(pos[1]) >= beltline_y + 10.0 and pid not in SNOT_HOST_PARTS:
        return 2
    return 1


def rasterize_multiview_from_boxes(
    boxes_min: np.ndarray,  # (N, 3) mm
    boxes_max: np.ndarray,  # (N, 3) mm
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize exact 3.2 mm Multi-View Surface Depth Maps + 24x12x12 solid occupancy from world AABBs.

    Returns:
      top_h:   (48, 24) normalized [0, 1] top height (mm / 80.0)
      side_w:  (48, 24) normalized [0, 1] outer |Z| width (mm / 48.0)
      front_d: (24, 24) normalized [0, 1] front +X reach ((x + 96) / 192.0 where >0 else 0)
      rear_d:  (24, 24) normalized [0, 1] rear -X reach ((96 - x) / 192.0 where >0 else 0)
      occ_3d:  (24, 12, 12) binary solid occupancy
    """
    top_h = np.zeros((MV_NX, MV_NZ), dtype=np.float32)
    side_w = np.zeros((MV_NX, MV_NY), dtype=np.float32)
    front_d = np.zeros((MV_NY, MV_NZ), dtype=np.float32)
    rear_d = np.zeros((MV_NY, MV_NZ), dtype=np.float32)
    occ_3d = np.zeros((BP_NX, BP_NY, BP_NZ), dtype=np.float32)

    for k in range(len(boxes_min)):
        b0 = boxes_min[k]
        b1 = boxes_max[k]
        ix0 = max(0, int(np.floor((b0[0] - MV_X_MIN + 0.4) / MV_DX)))
        ix1 = min(MV_NX, int(np.ceil((b1[0] - MV_X_MIN - 0.4) / MV_DX)))
        iy0 = max(0, int(np.floor((b0[1] - MV_Y_MIN + 0.3) / MV_DY)))
        iy1 = min(MV_NY, int(np.ceil((b1[1] - MV_Y_MIN - 0.3) / MV_DY)))
        iz0 = max(0, int(np.floor((b0[2] - MV_Z_MIN + 0.4) / MV_DZ)))
        iz1 = min(MV_NZ, int(np.ceil((b1[2] - MV_Z_MIN - 0.4) / MV_DZ)))
        if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
            continue

        h_norm = float(np.clip(b1[1] / 80.0, 0.0, 1.0))
        top_h[ix0:ix1, iz0:iz1] = np.maximum(top_h[ix0:ix1, iz0:iz1], h_norm)

        z_abs = float(np.clip(max(abs(b0[2]), abs(b1[2])) / 48.0, 0.0, 1.0))
        side_w[ix0:ix1, iy0:iy1] = np.maximum(side_w[ix0:ix1, iy0:iy1], z_abs)

        f_norm = float(np.clip((b1[0] + 96.0) / 192.0, 0.0, 1.0))
        front_d[iy0:iy1, iz0:iz1] = np.maximum(front_d[iy0:iy1, iz0:iz1], f_norm)

        r_norm = float(np.clip((96.0 - b0[0]) / 192.0, 0.0, 1.0))
        rear_d[iy0:iy1, iz0:iz1] = np.maximum(rear_d[iy0:iy1, iz0:iz1], r_norm)

        bx0 = max(0, int(np.floor((b0[0] - BP_MIN[0] + 0.5) / BP_RES[0])))
        bx1 = min(BP_NX, int(np.ceil((b1[0] - BP_MIN[0] - 0.5) / BP_RES[0])))
        by0 = max(0, int(np.floor((b0[1] - BP_MIN[1] + 0.4) / BP_RES[1])))
        by1 = min(BP_NY, int(np.ceil((b1[1] - BP_MIN[1] - 0.4) / BP_RES[1])))
        bz0 = max(0, int(np.floor((b0[2] - BP_MIN[2] + 0.5) / BP_RES[2])))
        bz1 = min(BP_NZ, int(np.ceil((b1[2] - BP_MIN[2] - 0.5) / BP_RES[2])))
        if bx1 > bx0 and by1 > by0 and bz1 > bz0:
            occ_3d[bx0:bx1, by0:by1, bz0:bz1] = 1.0

    return top_h, side_w, front_d, rear_d, occ_3d


def compute_shell_and_cavity(occ_3d: np.ndarray) -> np.ndarray:
    """Compute 3-channel (3, 24, 12, 12) [solid, exterior_shell, hollow_cavity] blueprint."""
    solid = (occ_3d > 0.5).astype(np.float32)
    padded = np.pad(solid, 1, mode="constant", constant_values=0.0)
    nbrs = (
        padded[:-2, 1:-1, 1:-1] + padded[2:, 1:-1, 1:-1]
        + padded[1:-1, :-2, 1:-1] + padded[1:-1, 2:, 1:-1]
        + padded[1:-1, 1:-1, :-2] + padded[1:-1, 1:-1, 2:]
    )
    shell = ((solid > 0.5) & (nbrs < 6.0)).astype(np.float32)
    # Hollow cavity: empty cells strictly enclosed inside the solid X/Y/Z envelope
    cavity = np.zeros_like(solid)
    xs, ys, zs = np.where(solid > 0.5)
    if len(xs) > 0:
        # Flood fill exterior empty cells from boundary
        visited = np.zeros((BP_NX, BP_NY, BP_NZ), dtype=bool)
        q: deque[Tuple[int, int, int]] = deque()
        for x in range(BP_NX):
            for y in range(BP_NY):
                for z in range(BP_NZ):
                    if (x in (0, BP_NX - 1) or y == BP_NY - 1 or z in (0, BP_NZ - 1)) and solid[x, y, z] < 0.5:
                        visited[x, y, z] = True
                        q.append((x, y, z))
        while q:
            cx, cy, cz = q.popleft()
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nx, ny, nz = cx + dx, cy + dy, cz + dz
                if 0 <= nx < BP_NX and 0 <= ny < BP_NY and 0 <= nz < BP_NZ:
                    if not visited[nx, ny, nz] and solid[nx, ny, nz] < 0.5:
                        visited[nx, ny, nz] = True
                        q.append((nx, ny, nz))
        cavity = ((solid < 0.5) & (~visited)).astype(np.float32)
    return np.stack([solid, shell, cavity], axis=0).astype(np.float32)


def build_part_geom_table(vocab: Sequence[str], catalog: PartCatalog, collision: LDrawCollisionChecker) -> np.ndarray:
    """Precompute exact rotated OBB [min_x, min_y, min_z, max_x, max_y, max_z] + port/role flags per (part, rot_idx).

    Shape: (V, 24, 10):
      [0:6] = local rotated AABB (min_xyz, max_xyz) in mm
      [6]   = n_up_studs (normal.y > 0.85)
      [7]   = n_side_studs (|normal.y| < 0.25)
      [8]   = n_stud_holes
      [9]   = is_studless_skin (1.0 if 0 up studs and 0 side studs else 0.0)
    """
    from brickgpt.grid_dataset import CUBE_EULERS_DEG, CUBE_ROTS

    V = len(vocab)
    table = np.zeros((V, 24, 10), dtype=np.float32)
    for pi in range(2, V):
        pid = vocab[pi]
        ports = catalog.ports_for(pid)
        for ri in range(24):
            R = CUBE_ROTS[ri]
            euler = CUBE_EULERS_DEG[ri]
            inst = PartInstance(id="p", part_id=pid, position=(0.0, 0.0, 0.0), rotation=euler, color="#888888")
            obb = collision.world_obb(inst)
            table[pi, ri, 0:3] = obb.aabb_min
            table[pi, ri, 3:6] = obb.aabb_max
            n_up, n_side, n_hole = 0, 0, 0
            for pt in ports:
                wn = R @ np.array(pt.normal, dtype=np.float64)
                if pt.kind == "stud":
                    if wn[1] > 0.85:
                        n_up += 1
                    elif abs(wn[1]) < 0.25:
                        n_side += 1
                elif pt.kind == "stud-hole":
                    n_hole += 1
            table[pi, ri, 6] = float(n_up)
            table[pi, ri, 7] = float(n_side)
            table[pi, ri, 8] = float(n_hole)
            table[pi, ri, 9] = 1.0 if (n_up == 0 and n_side == 0) else 0.0
    return table


def _extract_connected_motifs(
    cars_docs: Sequence[Tuple[str, dict]],
    max_motifs: int = 48,
) -> List[dict]:
    """Mine recurring 2-4 part connected SNOT & structural sub-modules from real connection graphs."""
    motif_counts: Counter[Tuple[str, ...]] = Counter()
    motif_examples: Dict[Tuple[str, ...], dict] = {}

    for car_name, doc in cars_docs:
        insts = doc.get("instances") or doc["assembly"]["instances"]
        conns = doc.get("connections") or doc["assembly"]["connections"]
        by_id = {i["id"]: i for i in insts}
        adj: Dict[str, set[str]] = defaultdict(set)
        for m in conns:
            a, b = m["a"]["instanceId"], m["b"]["instanceId"]
            if a in by_id and b in by_id:
                adj[a].add(b)
                adj[b].add(a)

        # Anchor on SNOT hosts (44728, 99207, 99780, 99781, 4070) and key structural hubs
        for inst in insts:
            pid = inst["partId"]
            if pid not in SNOT_HOST_PARTS:
                continue
            host_R = quat_to_mat3(euler_xyz_to_quat(tuple(inst["rotation"])))
            host_p = np.array(inst["position"], dtype=np.float64)
            # Collect sideways cladding children attached directly to this SNOT host
            snot_children = []
            for nid in adj.get(inst["id"], ()):
                nb = by_id[nid]
                nb_R = quat_to_mat3(euler_xyz_to_quat(tuple(nb["rotation"])))
                if abs(nb_R[1, 1]) < 0.25 and nb["partId"] not in WHEEL_CHASSIS_PARTS:
                    rel_p = host_R.T @ (np.array(nb["position"], dtype=np.float64) - host_p)
                    rel_R = host_R.T @ nb_R
                    rel_r_idx, _ = nearest_cube_rot_idx(rel_R)
                    snot_children.append((
                        nb["partId"],
                        rel_r_idx,
                        round(float(rel_p[0]), 1),
                        round(float(rel_p[1]), 1),
                        round(float(rel_p[2]), 1),
                    ))
            if not snot_children:
                continue
            snot_children.sort()
            sig = (pid,) + tuple(f"{c[0]}@{c[1]}:{c[2]},{c[3]},{c[4]}" for c in snot_children[:4])
            motif_counts[sig] += 1
            if sig not in motif_examples:
                motif_examples[sig] = {
                    "host_part": pid,
                    "children": [
                        {"part_id": c[0], "rel_rot_idx": c[1], "rel_pos_mm": [c[2], c[3], c[4]]}
                        for c in snot_children[:4]
                    ],
                    "example_car": car_name,
                }

    out = []
    for sig, cnt in motif_counts.most_common(max_motifs):
        if cnt < 2:
            continue
        item = dict(motif_examples[sig])
        item["count"] = int(cnt)
        out.append(item)
    return out


def _serialize_car_phases(
    insts: List[dict],
    conns: List[dict],
    part_to_idx: Dict[str, int],
    collision: LDrawCollisionChecker,
    rng: np.random.Generator,
    shuffle_within_layer: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Serialize a car into atomic symmetric steps ordered by 5 engineering phases & connectivity.

    Returns:
      steps_tok:   (S, 7) int32 = [part_idx, rot_idx, iy, ix, iz, phase_id, is_mirrored]
      steps_boxes: (S, 2, 6) float32 = primary + mirror world AABB [min_xyz, max_xyz] (second=zeros if centered)
      steps_pos:   (S, 3) float32 = primary world [x, y, z] mm
    """
    by_id = {i["id"]: i for i in insts}
    adj: Dict[str, set[str]] = defaultdict(set)
    for m in conns:
        a, b = m["a"]["instanceId"], m["b"]["instanceId"]
        if a in by_id and b in by_id:
            adj[a].add(b)
            adj[b].add(a)

    # Estimate beltline height from wheel arches (or 25.6 mm default)
    arch_ys = [i["position"][1] for i in insts if i["partId"] in ("18974", "62361")]
    beltline_y = float(np.median(arch_ys)) + 9.6 if arch_ys else 25.6

    # Pair off-center instances (+Z with exact -Z mirror) into atomic symmetric units
    used_ids: set[str] = set()
    units: List[Tuple[int, float, float, dict, Optional[dict]]] = []

    # Sort deterministically first
    sorted_insts = sorted(insts, key=lambda i: (round(i["position"][1], 1), -i["position"][2], i["position"][0], i["id"]))
    for inst in sorted_insts:
        iid = inst["id"]
        if iid in used_ids:
            continue
        p = np.array(inst["position"], dtype=np.float64)
        R = quat_to_mat3(euler_xyz_to_quat(tuple(inst["rotation"])))
        ph = classify_phase(inst["partId"], p, R, beltline_y)

        # Look for exact Z-mirror partner if |z| >= 2.0
        partner = None
        if abs(p[2]) >= 2.0:
            mp = np.array([p[0], p[1], -p[2]])
            best_d = 2.5
            for cand in sorted_insts:
                cid = cand["id"]
                if cid == iid or cid in used_ids or cand["partId"] != inst["partId"]:
                    continue
                d = float(np.linalg.norm(np.array(cand["position"], dtype=np.float64) - mp))
                if d < best_d:
                    best_d = d
                    partner = cand
        used_ids.add(iid)
        if partner is not None:
            used_ids.add(partner["id"])
            # Always use Z >= 0 as canonical primary side
            if partner["position"][2] > inst["position"][2]:
                inst, partner = partner, inst
        units.append((ph, float(inst["position"][1]), float(inst["position"][0]), inst, partner))

    # Order units by phase -> connected BFS layer -> Y -> optional randomized order within same phase+layer!
    # Phase 0 (chassis_wheels) forms the initial connected seed set
    placed_ids: set[str] = set()
    ordered_units: List[Tuple[int, dict, Optional[dict]]] = []
    remaining: Dict[int, List[Tuple[int, float, float, dict, Optional[dict]]]] = defaultdict(list)
    for u in units:
        if u[0] == 0:
            ordered_units.append((0, u[3], u[4]))
            placed_ids.add(u[3]["id"])
            if u[4] is not None:
                placed_ids.add(u[4]["id"])
        else:
            remaining[u[0]].append(u)

    for ph in (1, 2, 3, 4):
        pool = list(remaining.get(ph, []))
        while pool:
            # Prefer units directly connected to already-placed bricks
            conn_now = [
                u for u in pool
                if any(n in placed_ids for n in adj.get(u[3]["id"], ()))
                or (u[4] is not None and any(n in placed_ids for n in adj.get(u[4]["id"], ())))
            ]
            batch = conn_now if conn_now else pool
            if shuffle_within_layer:
                # Pick lowest Y band (+ small jitter) for valid randomized topological ordering!
                min_y = min(u[1] for u in batch)
                y_band = [u for u in batch if u[1] <= min_y + 6.4]
                pick = y_band[int(rng.integers(0, len(y_band)))]
            else:
                batch.sort(key=lambda u: (round(u[1], 1), -abs(u[3]["position"][2]), -u[2]))
                pick = batch[0]
            ordered_units.append((ph, pick[3], pick[4]))
            placed_ids.add(pick[3]["id"])
            if pick[4] is not None:
                placed_ids.add(pick[4]["id"])
            pool.remove(pick)

    steps_tok = []
    steps_boxes = []
    steps_pos = []
    for ph, pri, mir in ordered_units:
        pid = pri["partId"]
        if pid not in part_to_idx:
            continue
        p_idx = part_to_idx[pid]
        R = quat_to_mat3(euler_xyz_to_quat(tuple(pri["rotation"])))
        r_idx, _ = nearest_cube_rot_idx(R)
        x, y, z = pri["position"]
        ix = max(0, min(GRID_X_SIZE - 1, int(round(x / STEP_X_MM)) + CENTER_IX))
        iy = max(0, min(GRID_Y_SIZE - 1, int(round(y / STEP_Y_MM))))
        iz = max(0, min(GRID_Z_SIZE - 1, int(round(z / STEP_Z_MM)) + CENTER_IZ))

        pi_obj = PartInstance(id="a", part_id=pid, position=tuple(pri["position"]), rotation=tuple(pri["rotation"]), color="#888")
        obb1 = collision.world_obb(pi_obj)
        b_pair = np.zeros((2, 6), dtype=np.float32)
        b_pair[0, 0:3] = obb1.aabb_min
        b_pair[0, 3:6] = obb1.aabb_max
        is_mir = 0
        if mir is not None:
            is_mir = 1
            mi_obj = PartInstance(id="b", part_id=mir["partId"], position=tuple(mir["position"]), rotation=tuple(mir["rotation"]), color="#888")
            obb2 = collision.world_obb(mi_obj)
            b_pair[1, 0:3] = obb2.aabb_min
            b_pair[1, 3:6] = obb2.aabb_max

        steps_tok.append([p_idx, r_idx, iy, ix, iz, ph, is_mir])
        steps_boxes.append(b_pair)
        steps_pos.append([float(x), float(y), float(z)])

    return (
        np.array(steps_tok, dtype=np.int32),
        np.array(steps_boxes, dtype=np.float32),
        np.array(steps_pos, dtype=np.float32),
    )


def compute_car_spec_vec(insts: List[dict], boxes_min: np.ndarray, boxes_max: np.ndarray) -> np.ndarray:
    """Compute rich 12-dim controllable vehicle conditioning vector."""
    n = max(len(insts), 1)
    lo = boxes_min.min(axis=0)
    hi = boxes_max.max(axis=0)
    len_x = float(hi[0] - lo[0])
    height_y = float(hi[1] - lo[1])
    width_z = float(hi[2] - lo[2])

    tire_xs = [i["position"][0] for i in insts if i["partId"] in ("18977", "58090")]
    tire_zs = [i["position"][2] for i in insts if i["partId"] in ("18977", "58090")]
    wb = float(max(tire_xs) - min(tire_xs)) if tire_xs else 96.0
    tw = float(max(tire_zs) - min(tire_zs)) if tire_zs else 60.8

    pids = {i["partId"] for i in insts}
    has_canopy = 1.0 if (pids & CANOPY_PARTS) else 0.0
    is_open_top = 1.0 if (height_y < 44.0 and "4176" not in pids and "41751" not in pids and "92583" not in pids) else 0.0
    # Rear wing: high elevated element near rear (-X <= -55 mm, Y >= 44 mm)
    has_wing = 1.0 if any(i["position"][0] <= -52.0 and i["position"][1] >= 44.0 for i in insts) else 0.0
    smooth_n = sum(1 for i in insts if i["partId"] in SMOOTH_SKIN_PARTS or i["partId"].startswith("3068b"))
    snot_n = sum(
        1 for i in insts
        if abs(quat_to_mat3(euler_xyz_to_quat(tuple(i["rotation"])))[1, 1]) < 0.25
        and i["partId"] not in WHEEL_CHASSIS_PARTS
    )
    arch_wide = 1.0 if "62361" in pids else 0.0
    front_ys = [boxes_max[k, 1] for k in range(len(insts)) if boxes_max[k, 0] >= hi[0] - 24.0]
    front_h_ratio = (float(max(front_ys)) / max(height_y, 1.0)) if front_ys else 0.55

    return np.array(
        [
            len_x / 200.0,
            width_z / 80.0,
            height_y / 72.0,
            wb / 128.0,
            tw / 64.0,
            has_canopy,
            is_open_top,
            has_wing,
            smooth_n / n,
            min(1.0, snot_n / 50.0),
            arch_wide,
            min(1.0, front_h_ratio),
        ],
        dtype=np.float32,
    )


def build_v3_master_dataset(n_order_augs: int = 8, seed: int = 42) -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cat = PartCatalog(include_ldraw=True)
    coll = LDrawCollisionChecker(cat)

    # 1. Load all 50 Cars50 + GT8.json + 50 Apex50 + 50 Vista50 (151 pristine TCS-L2-verified master cars!)
    car_files = sorted(CARS50_DIR.rglob("*.json"))
    if GT8_PATH.exists():
        car_files.append(GT8_PATH)
    if APEX50_DIR.exists():
        car_files.extend(sorted(APEX50_DIR.rglob("*.json")))
    if VISTA50_DIR.exists():
        car_files.extend(sorted(VISTA50_DIR.rglob("*.json")))

    cars_docs: List[Tuple[str, dict]] = []
    part_counts = Counter()
    for fp in car_files:
        doc = json.loads(fp.read_text(encoding="utf-8"))
        insts = doc.get("instances") or doc["assembly"]["instances"]
        for i in insts:
            part_counts[i["partId"]] += 1
        cars_docs.append((fp.stem, doc))

    # 100.0% vocabulary coverage over ALL 151 master cars!
    vocab = ["<BOS>", "<EOS>"] + [p for p, _ in part_counts.most_common()]
    part_to_idx = {p: i for i, p in enumerate(vocab)}
    print(f"[V3 Dataset] Loaded {len(cars_docs)} pristine TCS-L2 master cars | vocab={len(vocab)} (100.0% coverage!)")

    geom_table = build_part_geom_table(vocab, cat, coll)

    # 2. Stratified set-level Train/Val split (hold out 15 diverse cars across Cars50 + Apex50 + Vista50 strictly for validation!)
    val_indices = {
        i for i in (1, 11, 21, 31, 41, 53, 63, 73, 83, 93, 103, 113, 123, 133, 143)
        if i < len(cars_docs)
    }
    train_cars_docs = [cars_docs[i] for i in range(len(cars_docs)) if i not in val_indices]
    val_cars_docs = [cars_docs[i] for i in range(len(cars_docs)) if i in val_indices]

    # 3. Mine connected-graph SNOT & structural sub-modules strictly from train cars
    motifs = _extract_connected_motifs(train_cars_docs, max_motifs=48)
    OUT_MOTIFS.parent.mkdir(parents=True, exist_ok=True)
    OUT_MOTIFS.write_text(json.dumps({"motifs": motifs, "count": len(motifs)}, indent=2), encoding="utf-8")
    print(f"[V3 Dataset] Mined {len(motifs)} recurring connected SNOT sub-modules -> {OUT_MOTIFS.name}")

    # 4. Build per-car Multi-View 3.2 mm surface targets & multi-order topological sequences
    car_names: List[str] = []
    car_is_val: List[int] = []
    car_specs: List[np.ndarray] = []
    car_top_h: List[np.ndarray] = []
    car_side_w: List[np.ndarray] = []
    car_front_d: List[np.ndarray] = []
    car_rear_d: List[np.ndarray] = []
    car_bp3: List[np.ndarray] = []

    # Sequence table: (car_id, seq_tok, seq_boxes, seq_pos)
    seq_car_ids: List[int] = []
    seq_is_val: List[int] = []
    seq_toks_list: List[np.ndarray] = []
    seq_boxes_list: List[np.ndarray] = []
    seq_pos_list: List[np.ndarray] = []

    for cid, (cname, doc) in enumerate(cars_docs):
        is_val = 1 if cid in val_indices else 0
        insts = doc.get("instances") or doc["assembly"]["instances"]
        conns = doc.get("connections") or doc["assembly"]["connections"]

        # Exact world boxes for full car
        bmins, bmaxs = [], []
        for i in insts:
            pi_obj = PartInstance(id="x", part_id=i["partId"], position=tuple(i["position"]), rotation=tuple(i["rotation"]), color="#888")
            obb = coll.world_obb(pi_obj)
            bmins.append(obb.aabb_min)
            bmaxs.append(obb.aabb_max)
        bmins_arr = np.array(bmins, dtype=np.float32)
        bmaxs_arr = np.array(bmaxs, dtype=np.float32)

        top_h, side_w, front_d, rear_d, occ_3d = rasterize_multiview_from_boxes(bmins_arr, bmaxs_arr)
        bp3 = compute_shell_and_cavity(occ_3d)
        spec = compute_car_spec_vec(insts, bmins_arr, bmaxs_arr)

        car_names.append(cname)
        car_is_val.append(is_val)
        car_specs.append(spec)
        car_top_h.append(top_h)
        car_side_w.append(side_w)
        car_front_d.append(front_d)
        car_rear_d.append(rear_d)
        car_bp3.append(bp3)

        # Canonical order + (n_order_augs - 1) valid randomized topological orders for train cars
        n_orders = 1 if is_val else n_order_augs
        for oi in range(n_orders):
            st, sb, sp = _serialize_car_phases(
                insts, conns, part_to_idx, coll, rng, shuffle_within_layer=(oi > 0)
            )
            seq_car_ids.append(cid)
            seq_is_val.append(is_val)
            seq_toks_list.append(st)
            seq_boxes_list.append(sb)
            seq_pos_list.append(sp)

    # Pack variable-length sequences cleanly using offsets
    max_seq = max(len(s) for s in seq_toks_list)
    n_seqs = len(seq_toks_list)
    seq_lens = np.array([len(s) for s in seq_toks_list], dtype=np.int32)
    seq_toks_pad = np.zeros((n_seqs, max_seq, 7), dtype=np.int32)
    seq_boxes_pad = np.zeros((n_seqs, max_seq, 2, 6), dtype=np.float32)
    seq_pos_pad = np.zeros((n_seqs, max_seq, 3), dtype=np.float32)
    for k in range(n_seqs):
        L = seq_lens[k]
        seq_toks_pad[k, :L] = seq_toks_list[k]
        seq_boxes_pad[k, :L] = seq_boxes_list[k]
        seq_pos_pad[k, :L] = seq_pos_list[k]

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        geom_table=geom_table,
        car_is_val=np.array(car_is_val, dtype=np.int32),
        car_specs=np.stack(car_specs, axis=0),
        car_top_h=np.stack(car_top_h, axis=0),
        car_side_w=np.stack(car_side_w, axis=0),
        car_front_d=np.stack(car_front_d, axis=0),
        car_rear_d=np.stack(car_rear_d, axis=0),
        car_bp3=np.stack(car_bp3, axis=0),
        seq_car_ids=np.array(seq_car_ids, dtype=np.int32),
        seq_is_val=np.array(seq_is_val, dtype=np.int32),
        seq_lens=seq_lens,
        seq_toks=seq_toks_pad,
        seq_boxes=seq_boxes_pad,
        seq_pos=seq_pos_pad,
    )

    meta = {
        "vocab": vocab,
        "vocab_size": len(vocab),
        "n_cars": len(cars_docs),
        "n_train_cars": len(train_cars_docs),
        "n_val_cars": len(val_cars_docs),
        "val_car_names": [car_names[i] for i in sorted(val_indices)],
        "car_names": car_names,
        "n_sequences": n_seqs,
        "max_seq_len": int(max_seq),
        "phase_names": PHASE_NAMES,
        "motif_count": len(motifs),
    }
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary stats
    phase_counts = Counter()
    for k in range(n_seqs):
        if seq_is_val[k] == 0:
            for t in range(seq_lens[k]):
                phase_counts[int(seq_toks_pad[k, t, 5])] += 1
    dt = time.perf_counter() - t0
    print(f"[V3 Dataset Done in {dt:.1f}s] saved={OUT_NPZ.name} | train_cars={len(train_cars_docs)}, val_cars={len(val_cars_docs)} ({meta['val_car_names']})")
    print(f"  sequences={n_seqs} (max_atomic_steps={max_seq}) | train_phase_steps={ {PHASE_NAMES[k]: v for k, v in sorted(phase_counts.items())} }")


if __name__ == "__main__":
    build_v3_master_dataset()
