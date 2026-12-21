"""Step 1 (V2): Structural-Slot & 24x12x12 Shell+Cavity Discovery for Pure-LDraw 4-Wheel Cars.

Upgrades raw coordinate K-Means into genuine **Structural & Functional Understanding**:
  1. Skips non-vehicle submodels (minifigs, drivers, accessories) & utility machinery
     (forklifts, garbage/snowplow trucks) so the car structural prior is razor-sharp.
  2. Canonical Front = +X alignment using windshield + steering wheel + low-nose cues
     (NEVER confuses front vs rear!).
  3. High-resolution 24x12x12 (1-stud horizontal = 8 mm, 2-plate vertical = 6.4 mm)
     3-channel Structural Blueprint per vehicle:
       - Channel 0: solid occupancy
       - Channel 1: outer visible surface shell (what exterior bodywork covers)
       - Channel 2: interior hollow cavity (cockpit interior + 4 wheel wells — DO NOT FILL!)
  4. 7 Structural Slots (0..6) discovered via pure geometry + topology + cavity + symmetry:
       0: wheel_ground         (grounded wheels/tires)
       1: chassis_root         (lowest load-bearing root floorpan & axles)
       2: wheel_arch_fender    (fenders & arches wrapping directly above the 4 wheel wells)
       3: front_nose_hood      (front +X closing hood, grille, bumper, headlights)
       4: side_door_wall       (left/right outer symmetric walls flanking the hollow cockpit)
       5: cockpit_canopy_roof  (centered windshield + roof bridging over cockpit cavity)
       6: rear_deck_wing       (rear -X closing trunk, diffuser, taillights & spoiler)
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from brickgpt.grid_dataset import (
    CENTER_IX,
    CENTER_IZ,
    GRID_X_SIZE,
    GRID_Y_SIZE,
    GRID_Z_SIZE,
    RAW_OMR_MODELS_ROOT,
    STEP_X_MM,
    STEP_Y_MM,
    STEP_Z_MM,
    canonicalize_system_car,
    classify_semantic_color,
    nearest_cube_rot_idx,
)
from data_pipeline.ldraw_parser import (
    build_ldraw_alias_map,
    parse_mpd_file,
    resolve_ldraw_part_id,
)
from env.catalog import PartCatalog
from env.geometry import PartInstance, euler_xyz_to_quat, mat3_to_euler_xyz_deg, quat_to_mat3
from env.ldraw_bounds import load_or_build_ldraw_multiboxes

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]
EXTRA_4WHEEL_OMR_DIR = MODEL_CREATOR_ROOT / "data" / "omr_4wheel_extra"
HF_4WHEEL_OMR_DIR = MODEL_CREATOR_ROOT / "data" / "omr_hf_4wheel"

# High-Resolution 24x12x12 Structural Blueprint Grid (8 mm = 1 stud horizontal, 6.4 mm = 2 plates vertical)
BP_NX, BP_NY, BP_NZ = 24, 12, 12
BP_MIN = np.array([-96.0, 0.0, -48.0], dtype=np.float64)
BP_RES = np.array([8.0, 6.4, 8.0], dtype=np.float64)

SLOT_NAMES: Tuple[str, ...] = (
    "wheel_ground",
    "chassis_root",
    "wheel_arch_fender",
    "front_nose_hood",
    "side_door_wall",
    "cockpit_canopy_roof",
    "rear_deck_wing",
)
N_STRUCTURAL_SLOTS = len(SLOT_NAMES)

SMOOTH_MODERN_PARTS = {
    "50950", "93273", "11477", "15068", "93606", "54200", "30602", "85984", "3040b",
    "3069b", "3068b", "2431", "3070b", "2412b", "6636", "63864", "4162",
    "4176", "3823", "2437", "62360", "3788", "44674", "50947",
    "18974", "29119", "29120", "24299", "24307",
}
WINDSHIELD_CANOPY_PARTS = {"4176", "3823", "62360", "2437", "50747", "4474", "65633", "98102"}
WHEEL_ARCH_PARTS = {"18974", "3788", "50745", "62361", "98282", "44674"}
STEERING_WHEEL_PARTS = {"3829c01", "30663", "2819", "73081"}

# Exclude heavy construction / utility vehicles from the passenger & sports car structural corpus
UTILITY_SKIP_PREFIXES = (
    "950-1", "850-1", "7991-1", "4432-1", "60083-1", "4208-1", "3179-1",
    "7630-1", "6614-1", "8848-1", "956-1", "7239", "7241", "7242", "7990",
    "7992", "7993", "7998", "60017", "60053", "60056", "60059", "60073",
    "60074", "60075", "60076", "60081", "60118", "60148", "60152", "60181",
)

_ROT_Y180_MAT = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)


def _enforce_canonical_front_pos_x(
    insts: List[PartInstance],
    cat: PartCatalog,
) -> List[PartInstance]:
    """Ensure car front faces +X and rear faces -X using windshield/steering/low-nose cues."""
    if not insts:
        return insts
    xs = np.array([i.position[0] for i in insts], dtype=np.float64)
    ys = np.array([i.position[1] for i in insts], dtype=np.float64)
    x_mid = 0.5 * (float(xs.min()) + float(xs.max()))

    vote = 0.0  # >0 means front is already +X, <0 means flip 180 deg around Y!
    # 1) Steering wheel sits in the front half of cockpit
    for i in insts:
        if i.part_id in STEERING_WHEEL_PARTS:
            vote += 2.5 if i.position[0] >= x_mid else -2.5
    # 2) Front windshield typically sits slightly forward of center (or rear cabin is higher than front hood)
    ws = [i for i in insts if i.part_id in WINDSHIELD_CANOPY_PARTS]
    if len(ws) == 1:
        if abs(ws[0].position[0] - x_mid) > 3.0:
            vote += 1.5 if ws[0].position[0] > x_mid else -1.5
    # 3) Lower front hood vs taller rear cabin/spoiler (compare upper 30% envelope height at front vs rear third)
    span_x = max(float(xs.max() - xs.min()), 16.0)
    front_mask = xs > (x_mid + 0.18 * span_x)
    rear_mask = xs < (x_mid - 0.18 * span_x)
    if np.any(front_mask) and np.any(rear_mask):
        f_top = float(np.percentile(ys[front_mask], 85))
        r_top = float(np.percentile(ys[rear_mask], 85))
        if abs(r_top - f_top) > 2.5:
            vote += 2.0 if f_top < r_top else -2.0

    if vote >= -0.1:
        return insts

    # Flip 180 deg around Y (around x=0, z=0)
    flipped: List[PartInstance] = []
    for i in insts:
        R_new = _ROT_Y180_MAT @ quat_to_mat3(euler_xyz_to_quat(i.rotation))
        flipped.append(
            PartInstance(
                id=i.id,
                part_id=i.part_id,
                position=(round(-i.position[0], 4), round(i.position[1], 4), round(-i.position[2], 4)),
                rotation=mat3_to_euler_xyz_deg(R_new),
                color=i.color,
                visible=i.visible,
            )
        )
    return flipped


def rasterize_blueprint_24x12x12(
    insts: Sequence[PartInstance],
    outer_boxes: Dict[str, object],
    cat: PartCatalog,
) -> np.ndarray:
    """Compute 3-channel (3, 24, 12, 12) Structural Blueprint: [solid, surface_shell, hollow_cavity]."""
    solid = np.zeros((BP_NX, BP_NY, BP_NZ), dtype=np.float32)
    wheel_pts: List[np.ndarray] = []

    for inst in insts:
        box = outer_boxes.get(inst.part_id)
        R = quat_to_mat3(euler_xyz_to_quat(inst.rotation))
        pos = np.array(inst.position, dtype=np.float64)
        if box is not None:
            ctr = R @ box.center + pos
            he = np.abs(R) @ box.half_extents
        else:
            ctr = pos
            he = np.array([4.0, 3.2, 4.0], dtype=np.float64)
        # Slightly tighten by 0.5 mm so adjacent bricks don't bleed into empty neighbor cells
        lo = ctr - np.maximum(he - 0.5, 0.5)
        hi = ctr + np.maximum(he - 0.5, 0.5)
        ix0 = max(0, min(BP_NX - 1, int(np.floor((lo[0] - BP_MIN[0]) / BP_RES[0]))))
        ix1 = max(0, min(BP_NX, int(np.ceil((hi[0] - BP_MIN[0]) / BP_RES[0]))))
        iy0 = max(0, min(BP_NY - 1, int(np.floor((lo[1] - BP_MIN[1]) / BP_RES[1]))))
        iy1 = max(0, min(BP_NY, int(np.ceil((hi[1] - BP_MIN[1]) / BP_RES[1]))))
        iz0 = max(0, min(BP_NZ - 1, int(np.floor((lo[2] - BP_MIN[2]) / BP_RES[2]))))
        iz1 = max(0, min(BP_NZ, int(np.ceil((hi[2] - BP_MIN[2]) / BP_RES[2]))))
        if ix1 > ix0 and iy1 > iy0 and iz1 > iz0:
            solid[ix0:ix1, iy0:iy1, iz0:iz1] = 1.0

        sp = cat.parts.get(inst.part_id)
        if sp is not None and sp.canonical_category in ("tire", "wheel"):
            wheel_pts.append(pos)

    # Channel 1: Surface Shell = solid voxels exposed to exterior on top/front/back/left/right
    shell = np.zeros_like(solid)
    pad = np.pad(solid, ((1, 1), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    nbr_sum = (
        pad[0:-2, 1:-1, 1:-1]
        + pad[2:, 1:-1, 1:-1]
        + pad[1:-1, 2:, 1:-1]
        + pad[1:-1, 1:-1, 0:-2]
        + pad[1:-1, 1:-1, 2:]
    )
    shell[(solid > 0.5) & (nbr_sum < 4.5)] = 1.0

    # Channel 2: Hollow Cavity = empty interior voxels enclosed inside the car's body walls
    #            (cockpit interior between left & right walls + 4 wheel-well clearance cavities!)
    cavity = np.zeros_like(solid)
    # 2a) Interior hollow space (empty cell bounded by solid on BOTH -Z and +Z, AND above a solid floor!)
    for ix in range(BP_NX):
        for iy in range(1, BP_NY):
            row_z = solid[ix, iy, :]
            occ_z = np.flatnonzero(row_z > 0.5)
            if len(occ_z) >= 2:
                z_lo, z_hi = int(occ_z[0]), int(occ_z[-1])
                for iz in range(z_lo + 1, z_hi):
                    if solid[ix, iy, iz] < 0.5 and np.any(solid[ix, :iy, iz] > 0.5):
                        cavity[ix, iy, iz] = 1.0
    # 2b) Also mark empty cells directly underneath a roof/canopy (hollow cockpit head-space)
    for ix in range(BP_NX):
        for iz in range(BP_NZ):
            col_y = solid[ix, :, iz]
            occ_y = np.flatnonzero(col_y > 0.5)
            if len(occ_y) >= 2:
                y_lo, y_hi = int(occ_y[0]), int(occ_y[-1])
                for iy in range(y_lo + 1, y_hi):
                    if solid[ix, iy, iz] < 0.5:
                        cavity[ix, iy, iz] = 1.0
    # 2c) Mark wheel-well clearance around the 4 wheels (so body plates never cut into tires!)
    for wp in wheel_pts:
        wx = int(np.floor((wp[0] - BP_MIN[0]) / BP_RES[0]))
        wy = int(np.floor((wp[1] - BP_MIN[1]) / BP_RES[1]))
        wz = int(np.floor((wp[2] - BP_MIN[2]) / BP_RES[2]))
        for dx in (-1, 0, 1):
            for dy in (0, 1):
                for dz in (0,):
                    gx, gy, gz = wx + dx, wy + dy, wz + dz
                    if 0 <= gx < BP_NX and 0 <= gy < BP_NY and 0 <= gz < BP_NZ and solid[gx, gy, gz] < 0.5:
                        cavity[gx, gy, gz] = 1.0

    return np.stack([solid, shell, cavity], axis=0)


def assign_structural_slots(
    instances: Sequence[PartInstance],
    cat: PartCatalog,
) -> List[int]:
    """Assign each brick in a canonicalized car to one of the 7 universal Structural Slots (0..6).

    Purely geometric + topological + port-category rules (zero hardcoded part-list lookup for chassis/doors/hood!):
      0: wheel_ground         - grounded rotating wheels/tires
      1: chassis_root         - lowest load-bearing root floorpan & axle holders
      2: wheel_arch_fender    - fenders/arches directly wrapping the 4 wheel wells
      3: front_nose_hood      - front (+X) closing nose, bumper, hood
      4: side_door_wall       - outer symmetric left/right walls flanking the hollow cockpit
      5: cockpit_canopy_roof  - windshields & upper roof canopy bridging over cockpit
      6: rear_deck_wing       - rear (-X) closing trunk, diffuser & spoiler
    """
    pts = np.array([i.position for i in instances], dtype=np.float64)
    x_min, x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
    y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    z_abs_max = max(float(np.abs(pts[:, 2]).max()), 12.0)
    span_x = max(x_max - x_min, 24.0)
    span_y = max(y_max - y_min, 16.0)

    # Locate front & rear wheel axle X coordinates
    wheel_insts = [
        i for i in instances
        if (sp := cat.parts.get(i.part_id)) is not None and sp.canonical_category in ("wheel", "tire")
    ]
    if wheel_insts:
        wpts = np.array([i.position for i in wheel_insts], dtype=np.float64)
        wx_rear = float(np.percentile(wpts[:, 0], 20))
        wx_front = float(np.percentile(wpts[:, 0], 80))
        wy_wheel = float(np.median(wpts[:, 1]))
    else:
        wx_rear = x_min + 0.25 * span_x
        wx_front = x_max - 0.25 * span_x
        wy_wheel = y_min + 8.0

    # Lowest non-wheel horizontal plate height = chassis root level
    non_wheel_ys = [
        i.position[1] for i in instances
        if not ((sp := cat.parts.get(i.part_id)) is not None and sp.canonical_category in ("wheel", "tire"))
    ]
    y_chassis = float(np.percentile(non_wheel_ys, 12)) if non_wheel_ys else (y_min + 8.0)
    y_upper = y_chassis + 0.52 * max(y_max - y_chassis, 16.0)
    z_wall_thresh = max(10.0, 0.45 * z_abs_max)

    slots: List[int] = []
    for inst in instances:
        pid = inst.part_id
        x, y, z = inst.position
        sp = cat.parts.get(pid)
        ccat = sp.canonical_category if sp is not None else "other"

        # 0: Grounded wheels & tires
        if ccat in ("wheel", "tire"):
            slots.append(0)
            continue

        # 5: Windshields & canopies ALWAYS belong to cockpit_canopy_roof
        if pid in WINDSHIELD_CANOPY_PARTS:
            slots.append(5)
            continue

        # 2: Explicit wheel arches or fender parts directly above the 4 wheel wells
        if pid in WHEEL_ARCH_PARTS:
            slots.append(2)
            continue

        # 1: Lowest load-bearing root floorpan / axle holders
        if y <= y_chassis + 4.0:
            slots.append(1)
            continue

        # 2: Parts hovering directly above a wheel well in the lower-mid body band
        near_wheel_x = min(abs(x - wx_front), abs(x - wx_rear)) <= 12.0
        if near_wheel_x and abs(z) >= z_wall_thresh * 0.85 and y <= wy_wheel + 18.0:
            slots.append(2)
            continue

        # 5: Upper cabin roof bridging above the cockpit between front & rear axles
        if y >= y_upper and (wx_rear - 10.0 <= x <= wx_front + 6.0):
            slots.append(5)
            continue

        # 3: Front nose & hood (+X ahead of cockpit)
        if x >= wx_front - 8.0:
            slots.append(3)
            continue

        # 6: Rear deck, diffuser & spoiler (-X behind cockpit)
        if x <= wx_rear + 8.0:
            slots.append(6)
            continue

        # 4: Mid-body left/right outer walls (doors & side skirts flanking cockpit cavity!)
        if abs(z) >= z_wall_thresh * 0.70 or y < y_upper:
            slots.append(4)
            continue

        slots.append(5)
    return slots


def run_macro_discovery(
    tier1_max_parts: int = 88,
    min_doc_freq: int = 5,
    n_macro_prototypes: int = N_STRUCTURAL_SLOTS,
    heldout_stems: Sequence[str] = ("75895-1", "75895-1_0", "76897-1", "6743-1_0", "8132-1_1", "8301-1_0"),
) -> Dict[str, object]:
    """Run V2 Structural-Slot + 24x12x12 Shell/Cavity Blueprint Discovery across all clean 4-wheel cars."""
    t0 = time.perf_counter()
    cat = PartCatalog(include_ldraw=True)
    cat_ids = set(cat.parts.keys())
    alias_map = build_ldraw_alias_map(cat_ids)
    outer_boxes, _ = load_or_build_ldraw_multiboxes(cat)
    renderable = set(outer_boxes.keys())

    # 1. Load & canonicalize ALL pure 4-wheel passenger/sport/racer System cars (NO minifigs, NO utility machinery!)
    source_files: List[Path] = []
    if HF_4WHEEL_OMR_DIR.exists():
        source_files.extend(sorted(HF_4WHEEL_OMR_DIR.rglob("*.mpd")))
    if EXTRA_4WHEEL_OMR_DIR.exists():
        source_files.extend(sorted(EXTRA_4WHEEL_OMR_DIR.rglob("*.mpd")))
    if RAW_OMR_MODELS_ROOT.exists():
        source_files.extend(sorted(RAW_OMR_MODELS_ROOT.rglob("*.mpd")))
        source_files.extend(sorted(RAW_OMR_MODELS_ROOT.rglob("*.ldr")))

    raw_models: List[Tuple[str, List[PartInstance], float]] = []
    seen_stems: set[str] = set()
    seen_base_sets: set[str] = set()
    total_freq: Counter = Counter()
    doc_freq: Counter = Counter()
    skipped_non_4w = 0
    skipped_utility = 0

    for fp in source_files:
        stem = fp.stem
        base_key = stem[:-2] if stem.endswith("_0") else stem
        if stem in seen_stems or base_key in seen_base_sets:
            continue
        if any(stem.startswith(pref) for pref in UTILITY_SKIP_PREFIXES):
            skipped_utility += 1
            continue
        try:
            _, step_parts = parse_mpd_file(fp, skip_non_vehicle_submodels=True)
        except Exception:
            continue
        insts: List[PartInstance] = []
        for sp in step_parts:
            orig_pid = sp.instance.part_id.lower()
            if orig_pid.startswith(("s\\", "s/", "48\\", "8\\")) or "stkr" in orig_pid:
                continue
            rpid = resolve_ldraw_part_id(orig_pid, cat_ids, alias_map)
            insts.append(
                PartInstance(
                    id=sp.instance.id,
                    part_id=rpid,
                    position=sp.instance.position,
                    rotation=sp.instance.rotation,
                    color=sp.instance.color,
                )
            )
        if len(insts) < 24 or len(insts) > 680:
            continue

        # STRICT 4-WHEEL CAR FILTER
        tires = [i for i in insts if (s := cat.parts.get(i.part_id)) and s.canonical_category == "tire"]
        wheels = [i for i in insts if (s := cat.parts.get(i.part_id)) and s.canonical_category == "wheel"]
        if len(tires) != 4 and len(wheels) != 4:
            skipped_non_4w += 1
            continue

        stud_r = sum(
            1 for i in insts if any(p.kind in ("stud", "stud-hole") for p in cat.ports_for(i.part_id))
        ) / len(insts)
        rend_r = sum(1 for i in insts if i.part_id in renderable) / len(insts)
        if stud_r < 0.45 or rend_r < 0.55:
            continue
        canon = canonicalize_system_car(insts, [], cat, outer_boxes)
        if canon is None:
            continue
        c_insts, _, _ = canon
        c_insts = _enforce_canonical_front_pos_x(c_insts, cat)

        pts = np.array([i.position for i in c_insts], dtype=np.float64)
        ext = pts.max(axis=0) - pts.min(axis=0)
        # Filter out tall boxy trucks/forklifts (require car-like proportions: length/height >= 1.45)
        if ext[1] > 88.0 or ext[0] > 310.0 or ext[2] > 180.0 or ext[0] < ext[2] * 1.18 or ext[0] < ext[1] * 1.45:
            skipped_non_4w += 1
            continue
        w_grp = [i for i in c_insts if (s := cat.parts.get(i.part_id)) and s.canonical_category == "tire"]
        if len(w_grp) != 4:
            w_grp = [i for i in c_insts if (s := cat.parts.get(i.part_id)) and s.canonical_category == "wheel"]
        if len(w_grp) == 4:
            wys = [i.position[1] for i in w_grp]
            if max(wys) - min(wys) > 8.0:
                skipped_non_4w += 1
                continue

        rot_ok = sum(
            1 for ci in c_insts if nearest_cube_rot_idx(quat_to_mat3(euler_xyz_to_quat(ci.rotation)))[1] < 0.14
        )
        if rot_ok / len(c_insts) < 0.78:
            continue

        smooth_r = sum(1 for ci in c_insts if ci.part_id in SMOOTH_MODERN_PARTS) / len(c_insts)
        # Filter out boxy 1970s-1990s low-smoothness town cars (<10% smooth parts and <80 bricks)
        # so the modern supercar/Speed Champions structural & SNOT prior is NOT diluted!
        if smooth_r < 0.10 and len(c_insts) < 85:
            skipped_utility += 1
            continue
        seen_stems.add(stem)
        seen_base_sets.add(base_key)
        raw_models.append((stem, c_insts, smooth_r))
        uniq_in_doc = set()
        for ci in c_insts:
            if ci.part_id in renderable and ci.part_id in cat.ports_lookup:
                total_freq[ci.part_id] += 1
                uniq_in_doc.add(ci.part_id)
        for pid in uniq_in_doc:
            doc_freq[pid] += 1

    # 2. Frequency-Tiered Modern Car Core Vocabulary
    total_placements = sum(total_freq.values())
    eligible = [(pid, total_freq[pid], doc_freq[pid]) for pid in total_freq if doc_freq[pid] >= min_doc_freq]
    eligible.sort(key=lambda x: (-x[1], -x[2]))
    tier1_parts = [pid for pid, _, _ in eligible[:tier1_max_parts]]

    for must in (
        "3023b", "3034", "3032", "3035", "3036", "3795",
        "6157", "4600", "55981", "30648", "30155", "50861",
        "18974", "3788", "18976", "18977", "11477", "15068", "93606",
        "29119", "29120", "24299", "24307",
        # Unlock ALL key Speed Champions SNOT bracket hosts for 6-direction sideways assembly!
        "4070", "99207", "99780", "99206", "2436a", "44728", "36840", "30414", "87087",
        "4176", "3823", "62360", "6636", "3069b", "3068b", "2431", "2412b",
    ):
        if must not in tier1_parts and must in renderable and must in cat.ports_lookup:
            tier1_parts.append(must)

    tier1_set = set(tier1_parts)
    tier1_placements = sum(total_freq[pid] for pid in tier1_parts)
    tier2_count = len(total_freq) - len([p for p in tier1_parts if p in total_freq])
    vocab = ["<BOS>", "<EOS>"] + tier1_parts
    part_to_idx = {pid: idx for idx, pid in enumerate(vocab)}

    # 3. Assign Structural Slots (0..6) + Compute 24x12x12 [solid, shell, cavity] Blueprints!
    heldout_set = set(heldout_stems)
    counts_c_p = np.zeros((N_STRUCTURAL_SLOTS, len(vocab)), dtype=np.float64)
    proto_boxes: Dict[int, List[Tuple[np.ndarray, np.ndarray, int]]] = defaultdict(list)
    slot_presence = Counter()
    assemblies_out: List[Dict[str, object]] = []
    blueprints_list: List[np.ndarray] = []

    for stem, c_insts, smooth_r in raw_models:
        kept = []
        for ci in c_insts:
            if ci.part_id not in tier1_set:
                continue
            _, r_err = nearest_cube_rot_idx(quat_to_mat3(euler_xyz_to_quat(ci.rotation)))
            if r_err > 0.25:
                continue
            ix = int(round(ci.position[0] / STEP_X_MM)) + CENTER_IX
            iy = int(round(ci.position[1] / STEP_Y_MM))
            iz = int(round(ci.position[2] / STEP_Z_MM)) + CENTER_IZ
            if 0 <= ix < GRID_X_SIZE and 0 <= iy < GRID_Y_SIZE and 0 <= iz < GRID_Z_SIZE:
                kept.append(ci)
        if len(kept) < 18:
            continue

        is_val = stem in heldout_set
        pts = np.array([i.position for i in kept], dtype=np.float64)
        obj_lo = pts.min(axis=0)
        obj_hi = pts.max(axis=0)
        obj_span = np.maximum(obj_hi - obj_lo, 8.0)
        ext = obj_hi - obj_lo

        # 3-channel 24x12x12 Structural Blueprint: [solid, surface_shell, hollow_cavity]
        bp_vol = rasterize_blueprint_24x12x12(kept, outer_boxes, cat)
        bp_idx = len(blueprints_list)
        blueprints_list.append(bp_vol.astype(np.uint8))

        wheels = [i for i in kept if (sp := cat.parts.get(i.part_id)) is not None and sp.canonical_category in ("wheel", "tire")]
        wx_span = float(max(w.position[0] for w in wheels) - min(w.position[0] for w in wheels)) if len(wheels) >= 2 else 64.0
        is_sport_low = 1.0 if (ext[0] / max(ext[1], 1.0)) >= 2.2 else 0.0
        spec_vec = [
            round(float(ext[0] / 160.0), 4),
            round(float(ext[2] / 80.0), 4),
            round(float(ext[1] / 64.0), 4),
            round(float(len(kept) / 180.0), 4),
            round(float(wx_span / 100.0), 4),
            1.0 if ext[2] >= 44.0 else 0.0,
            is_sport_low,
            round(float(smooth_r), 4),
        ]

        slot_ids = assign_structural_slots(kept, cat)
        by_slot: Dict[int, List[PartInstance]] = defaultdict(list)
        for ci, s_id in zip(kept, slot_ids):
            by_slot[s_id].append(ci)

        # Canonical build order: chassis_root(1) -> wheel_ground(0) -> wheel_arch(2) ->
        #   front_nose(3) -> side_doors(4) -> rear_deck(6) -> cockpit_canopy(5)!
        canonical_slot_order = [1, 0, 2, 3, 4, 6, 5]
        macros_dicts = []
        macro_centers = []
        for s_id in canonical_slot_order:
            sub = by_slot.get(s_id, [])
            if not sub:
                continue
            slot_presence[s_id] += 1
            spts = np.array([i.position for i in sub], dtype=np.float64)
            n_lo = (spts.min(axis=0) - obj_lo) / obj_span
            n_hi = (spts.max(axis=0) - obj_lo) / obj_span
            ctr = 0.5 * (n_lo + n_hi)
            parent_id = -1 if not macro_centers else int(np.argmin([float(np.linalg.norm(ctr - pc)) for pc in macro_centers]))
            macro_centers.append(ctr)

            bricks = []
            for si in sub:
                p_idx = part_to_idx[si.part_id]
                r_idx, _ = nearest_cube_rot_idx(quat_to_mat3(euler_xyz_to_quat(si.rotation)))
                ix = int(round(si.position[0] / STEP_X_MM)) + CENTER_IX
                iy = int(round(si.position[1] / STEP_Y_MM))
                iz = int(round(si.position[2] / STEP_Z_MM)) + CENTER_IZ
                c_idx = classify_semantic_color(si.color, si.part_id, si.position[0], cat)
                bricks.append([p_idx, r_idx, iy, ix, iz, c_idx])
                if not is_val:
                    counts_c_p[s_id, p_idx] += 1.0

            bricks.sort(key=lambda b: (b[2], b[3], b[4], b[0]))
            g_lo = [min(b[3] for b in bricks), min(b[2] for b in bricks), min(b[4] for b in bricks)]
            g_hi = [max(b[3] for b in bricks), max(b[2] for b in bricks), max(b[4] for b in bricks)]
            if not is_val:
                proto_boxes[s_id].append((n_lo, n_hi, len(bricks)))

            macros_dicts.append(
                {
                    "local_id": len(macros_dicts),
                    "macro_type": s_id,
                    "slot_name": SLOT_NAMES[s_id],
                    "norm_lo": [round(float(v), 4) for v in n_lo],
                    "norm_hi": [round(float(v), 4) for v in n_hi],
                    "grid_lo": g_lo,
                    "grid_hi": g_hi,
                    "parent_local_id": parent_id,
                    "bricks": bricks,
                }
            )

        assemblies_out.append(
            {
                "model_id": stem,
                "is_val": is_val,
                "bp_index": bp_idx,
                "spec_vec": spec_vec,
                "macros": macros_dicts,
            }
        )

    # Save compact 24x12x12 uint8 blueprints separately as .npz (fast & tiny!)
    bp_arr = np.stack(blueprints_list, axis=0) if blueprints_list else np.zeros((0, 3, BP_NX, BP_NY, BP_NZ), dtype=np.uint8)
    bp_path = MODEL_CREATOR_ROOT / "data" / "preprocessed" / "hierarchical_blueprints_24x12x12.npz"
    bp_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(bp_path, blueprints=bp_arr)

    prob_p_given_c = np.zeros_like(counts_c_p)
    macro_stats: Dict[int, Dict[str, object]] = {}
    n_models = max(len(assemblies_out), 1)
    for c in range(N_STRUCTURAL_SLOTS):
        tot = float(counts_c_p[c].sum())
        if tot > 0:
            prob_p_given_c[c] = counts_c_p[c] / tot
        boxes_c = proto_boxes.get(c, [])
        mean_lo = np.mean([b[0] for b in boxes_c], axis=0).round(2).tolist() if boxes_c else [0, 0, 0]
        mean_hi = np.mean([b[1] for b in boxes_c], axis=0).round(2).tolist() if boxes_c else [1, 1, 1]
        mean_n = round(float(np.mean([b[2] for b in boxes_c])), 1) if boxes_c else 0.0
        top_p = sorted(
            [(vocab[p], round(float(prob_p_given_c[c, p]), 3), int(counts_c_p[c, p])) for p in range(2, len(vocab)) if counts_c_p[c, p] > 0],
            key=lambda x: -x[1],
        )
        cum = 0.0
        n_for_85 = 0
        for _, pr, _ in top_p:
            cum += pr
            n_for_85 += 1
            if cum >= 0.85:
                break
        macro_stats[c] = {
            "slot_name": SLOT_NAMES[c],
            "presence_rate": round(slot_presence[c] / n_models, 3),
            "count_macros": len(boxes_c),
            "mean_bricks": mean_n,
            "mean_norm_lo": mean_lo,
            "mean_norm_hi": mean_hi,
            "parts_for_85pct_mass": n_for_85,
            "top_parts": top_p[:10],
        }

    part_specialization: Dict[str, List[Tuple[int, float]]] = {}
    for pid in ("50951", "51719", "6157", "3023b", "3020", "3034", "3795", "3788", "18974", "50950", "54200", "4176", "3823", "3069b", "3068b", "2431"):
        if pid in part_to_idx:
            p_idx = part_to_idx[pid]
            col = counts_c_p[:, p_idx]
            s = float(col.sum())
            if s > 0:
                part_specialization[pid] = sorted(
                    [(c, round(float(col[c] / s), 3)) for c in range(N_STRUCTURAL_SLOTS) if col[c] > 0],
                    key=lambda x: -x[1],
                )[:3]

    payload = {
        "created_seconds": round(time.perf_counter() - t0, 2),
        "n_models": len(assemblies_out),
        "n_train": sum(1 for a in assemblies_out if not a["is_val"]),
        "n_val": sum(1 for a in assemblies_out if a["is_val"]),
        "skipped_non_4wheel": skipped_non_4w,
        "skipped_utility": skipped_utility,
        "tier1_vocab_size": len(tier1_parts),
        "tier2_pruned_parts": tier2_count,
        "tier1_placement_coverage": round(tier1_placements / max(total_placements, 1), 4),
        "vocab": vocab,
        "slot_names": list(SLOT_NAMES),
        "n_macro_prototypes": N_STRUCTURAL_SLOTS,
        "blueprint_shape": [3, BP_NX, BP_NY, BP_NZ],
        "blueprint_npz": bp_path.name,
        "mean_shell_voxels": round(float(bp_arr[:, 1].sum(axis=(1, 2, 3)).mean()), 1) if len(bp_arr) else 0.0,
        "mean_cavity_voxels": round(float(bp_arr[:, 2].sum(axis=(1, 2, 3)).mean()), 1) if len(bp_arr) else 0.0,
        "prob_p_given_c": prob_p_given_c.tolist(),
        "macro_stats": macro_stats,
        "part_specialization": part_specialization,
        "assemblies": assemblies_out,
    }

    out_path = MODEL_CREATOR_ROOT / "data" / "preprocessed" / "hierarchical_ldraw_v1.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_macro_discovery()
    print(
        f"\n[Step 1 V2 Done in {res['created_seconds']}s] "
        f"models={res['n_models']} (train={res['n_train']}, val={res['n_val']}, skipped_util={res['skipped_utility']}) | "
        f"Tier-1 Core Vocab={res['tier1_vocab_size']} parts | Coverage={res['tier1_placement_coverage']*100:.1f}% | "
        f"24x12x12 Blueprint: avg_shell={res['mean_shell_voxels']} vox, avg_cavity={res['mean_cavity_voxels']} vox"
    )
    print("\n=== Discovered Structural Slots (Presence Rate + Spatial Anchors + Specialization) ===")
    for c, st in res["macro_stats"].items():
        top5 = [(p, f"{pr*100:.1f}%") for p, pr, _ in st["top_parts"][:6]]
        print(
            f"  Slot_{c} [{st['slot_name']:19s}]: req={st['presence_rate']*100:5.1f}% | avg={st['mean_bricks']:4.1f}p | "
            f"X=[{st['mean_norm_lo'][0]:.2f},{st['mean_norm_hi'][0]:.2f}] "
            f"Y=[{st['mean_norm_lo'][1]:.2f},{st['mean_norm_hi'][1]:.2f}] | top6={top5}"
        )
    print("\n=== Reverse Check P(Structural Slot | Small Part) ===")
    for pid, dist in res["part_specialization"].items():
        s = ", ".join(f"{SLOT_NAMES[c]}:{pr*100:.0f}%" for c, pr in dist)
        print(f"  part {pid:6s} -> {s}")
