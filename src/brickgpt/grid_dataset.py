"""Canonical 3D LEGO Grid Dataset Builder for BrickGPT-style Pure-LDraw System Cars.

Transforms local LDraw System cars (Tiny Turbos / Speed Champions / Racers) into
canonical bottom-to-top discrete 3D token sequences:
  brick_t = (part_idx, rot_24, iy, ix, iz, color_idx)
plus exact 3D coarse voxel occupancy conditioning (12 x 6 x 8) and rotated part
geometry descriptors so the Transformer explicitly sees part ID, exact 3D rotation,
and exact 3D bounding-box footprint at every step.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from data_pipeline.ldraw_parser import parse_mpd_file
from env.catalog import PartCatalog
from env.geometry import (
    Mate,
    PartInstance,
    euler_xyz_to_quat,
    mat3_to_euler_xyz_deg,
    quat_to_mat3,
)
from env.ldraw_bounds import load_or_build_ldraw_multiboxes

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]
STUDIO_ROOT = MODEL_CREATOR_ROOT.parent
RAW_OMR_MODELS_ROOT = STUDIO_ROOT / "research" / "tcs-vehicle-survey" / "parts-audit" / "models"

# Discrete 3D LEGO Grid Constants (expanded to support full 6-8 stud wide, 16-24 stud long supercars!)
STEP_X_MM = 4.0   # half-stud (exact for both odd & even stud parts)
STEP_Y_MM = 3.2   # 1 plate height
STEP_Z_MM = 4.0   # half-stud

GRID_X_SIZE = 80  # ix in [0..79], center = 40 -> +/- 160 mm (40 studs long!)
GRID_Y_SIZE = 32  # iy in [0..31] -> up to 102.4 mm (32 plates tall!)
GRID_Z_SIZE = 56  # iz in [0..55], center = 28 -> +/- 112 mm (28 studs wide!)
CENTER_IX = 40
CENTER_IZ = 28

# 3D Coarse Voxel Conditioning Grid (covering X: [-96, +96], Y: [0, 96], Z: [-64, +64] mm at 16 mm resolution)
VOX_NX, VOX_NY, VOX_NZ = 12, 6, 8
VOX_MIN = np.array([-96.0, 0.0, -64.0], dtype=np.float64)
VOX_RES = 16.0

# 8 Semantic LEGO Car Colors
SEMANTIC_PALETTE: List[str] = [
    "#c82428",  # 0: body primary (red / sport)
    "#f2f4f7",  # 1: body secondary / stripe (white)
    "#2f353f",  # 2: dark bluish grey chassis / wheel holders
    "#9ba3ae",  # 3: light bluish grey / silver rims / grille
    "#1b1f24",  # 4: black tires / bumpers / trim
    "#3a5f82",  # 5: trans-dark blue windshield / cockpit
    "#f4c542",  # 6: yellow / headlight accent
    "#b81d24",  # 7: translucent red taillight / rear accent
]
NUM_COLORS = len(SEMANTIC_PALETTE)


def build_cube_rotations() -> List[np.ndarray]:
    """Return the exact 24 rotation matrices of the 3D octahedral cube group SO(3)_cube."""
    axes = [
        np.array([1, 0, 0]),
        np.array([-1, 0, 0]),
        np.array([0, 1, 0]),
        np.array([0, -1, 0]),
        np.array([0, 0, 1]),
        np.array([0, 0, -1]),
    ]
    rots: List[np.ndarray] = []
    for x in axes:
        for y in axes:
            if abs(int(np.dot(x, y))) > 0:
                continue
            z = np.cross(x, y)
            rots.append(np.column_stack([x, y, z]).astype(np.float64))
    assert len(rots) == 24
    return rots


CUBE_ROTS: List[np.ndarray] = build_cube_rotations()
CUBE_EULERS_DEG: List[Tuple[float, float, float]] = [mat3_to_euler_xyz_deg(R) for R in CUBE_ROTS]


def nearest_cube_rot_idx(R: np.ndarray) -> Tuple[int, float]:
    best_idx = 0
    best_err = 1e9
    for idx, cr in enumerate(CUBE_ROTS):
        err = float(np.linalg.norm(R - cr))
        if err < best_err:
            best_err = err
            best_idx = idx
    return best_idx, best_err


# Precompute exact 180-deg Y-rotation lookup on CUBE_ROTS for lossless data augmentation
_ROT_Y180 = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
ROT_Y180_MAP: List[int] = [nearest_cube_rot_idx(_ROT_Y180 @ cr)[0] for cr in CUBE_ROTS]


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    s = hex_color.strip().lstrip("#")
    if len(s) != 6:
        return (128, 128, 128)
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return (128, 128, 128)


def classify_semantic_color(hex_color: str, part_id: str, rel_x: float, cat: PartCatalog) -> int:
    """Map raw LDraw hex color + part role into 8 clean semantic LEGO vehicle color slots."""
    spec = cat.parts.get(part_id)
    if spec is not None:
        if spec.canonical_category == "tire":
            return 4  # black
        if spec.canonical_category == "wheel":
            return 3  # light grey / silver rim
    if part_id in ("6157", "4600", "2926", "3034"):
        return 2  # dark chassis

    r, g, b = _hex_to_rgb(hex_color)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = max(r, g, b) - min(r, g, b)

    if part_id == "6141":
        if r > 150 and g < 80 and b < 80:
            return 7  # taillight red
        if r > 180 and g > 150:
            return 6  # headlight yellow/white
    if lum < 48:
        return 4  # black
    if sat < 28:
        if lum > 205:
            return 1  # white / secondary
        if lum > 130:
            return 3  # light grey
        return 2  # dark grey
    # Blue / cyan dark glass -> windshield if high or slope
    if b > r + 25 and b > g + 10 and lum < 160:
        return 5  # windshield / blue accent
    if r > 180 and g > 140 and b < 90:
        return 6  # yellow accent
    return 0  # primary body color


def _is_wheel_or_tire(part_id: str, cat: PartCatalog) -> bool:
    sp = cat.parts.get(part_id)
    return sp is not None and sp.canonical_category in ("wheel", "tire")


def canonicalize_system_car(
    instances: Sequence[PartInstance],
    connections: Sequence[Mate],
    catalog: PartCatalog,
    outer_boxes: Dict[str, object],
) -> Optional[Tuple[List[PartInstance], List[Mate], Tuple[float, float, float]]]:
    """Align a System LDraw car to canonical (+X front/back, +Y up, Z=0 symmetry plane) frame."""
    if not instances:
        return None
    # Pick reference horizontal plate to establish exact world Up (+Y) and horizontal axes
    ref_plates = [
        i for i in instances
        if i.part_id in ("3020", "3710", "3034", "3795", "6157", "3022", "3021", "3031", "3623")
    ]
    if not ref_plates:
        return None
    # Choose the lowest main chassis plate
    ref_plate = min(ref_plates, key=lambda i: i.position[1])
    R_ref = quat_to_mat3(euler_xyz_to_quat(ref_plate.rotation))
    R_align = R_ref.T  # brings ref_plate to Identity!

    # Check if studs point +Y after R_align (flip 180 around X if inverted)
    ref_studs = [p for p in catalog.ports_for(ref_plate.part_id) if p.kind == "stud"]
    if ref_studs:
        n_world = R_align @ (R_ref @ np.array(ref_studs[0].normal, dtype=np.float64))
        if n_world[1] < -0.5:
            R_flip_x = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
            R_align = R_flip_x @ R_align

    # Rotate all positions temporarily to check whether longitudinal span is X or Z
    pos_rot = np.array([R_align @ np.array(i.position, dtype=np.float64) for i in instances])
    ext = pos_rot.max(axis=0) - pos_rot.min(axis=0)
    if ext[2] > ext[0] + 1.0:
        # Rotate +90 deg around Y so car length is along X and width is along Z!
        R_y90 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        R_align = R_y90 @ R_align
        pos_rot = np.array([R_align @ np.array(i.position, dtype=np.float64) for i in instances])

    # Center X and Z around car midpoint, snapped to ref_plate's exact 4 mm stud grid!
    cx_raw = 0.5 * (float(pos_rot[:, 0].min()) + float(pos_rot[:, 0].max()))
    cz_raw = 0.5 * (float(pos_rot[:, 2].min()) + float(pos_rot[:, 2].max()))
    ref_p = R_align @ np.array(ref_plate.position, dtype=np.float64)

    # Shift cx/cz so ref_plate lands on an exact integer multiple of 4.0 mm!
    cx = ref_p[0] + round((cx_raw - ref_p[0]) / STEP_X_MM) * STEP_X_MM
    cz = ref_p[2] + round((cz_raw - ref_p[2]) / STEP_Z_MM) * STEP_Z_MM
    # Anchor Y so ref_plate sits on an exact integer multiple of 3.2 mm above ground (min_y >= 0)!
    min_y_box = min(
        float((R_align @ np.array(i.position))[1])
        - (float(outer_boxes[i.part_id].half_extents.max()) if i.part_id in outer_boxes else 4.0)
        for i in instances
    )
    y_shift = ref_p[1] - round((ref_p[1] - min_y_box) / STEP_Y_MM) * STEP_Y_MM

    # Orient car front toward +X using lower nose heuristic (front half typically lower than rear cabin/spoiler)
    xs_centered = pos_rot[:, 0] - cx
    ys_shifted = pos_rot[:, 1] - y_shift
    pos_half_y = float(ys_shifted[xs_centered > 4.0].mean()) if np.any(xs_centered > 4.0) else 0.0
    neg_half_y = float(ys_shifted[xs_centered < -4.0].mean()) if np.any(xs_centered < -4.0) else 0.0
    if pos_half_y > neg_half_y + 1.5:
        R_align = _ROT_Y180 @ R_align
        pos_rot = np.array([R_align @ np.array(i.position, dtype=np.float64) for i in instances])
        ref_p = R_align @ np.array(ref_plate.position, dtype=np.float64)
        cx_raw = 0.5 * (float(pos_rot[:, 0].min()) + float(pos_rot[:, 0].max()))
        cz_raw = 0.5 * (float(pos_rot[:, 2].min()) + float(pos_rot[:, 2].max()))
        cx = ref_p[0] + round((cx_raw - ref_p[0]) / STEP_X_MM) * STEP_X_MM
        cz = ref_p[2] + round((cz_raw - ref_p[2]) / STEP_Z_MM) * STEP_Z_MM

    out_insts: List[PartInstance] = []
    for inst in instances:
        p = R_align @ np.array(inst.position, dtype=np.float64)
        p_new = (round(float(p[0] - cx), 4), round(float(p[1] - y_shift), 4), round(float(p[2] - cz), 4))
        R_new = R_align @ quat_to_mat3(euler_xyz_to_quat(inst.rotation))
        eul_new = mat3_to_euler_xyz_deg(R_new)
        out_insts.append(
            PartInstance(
                id=inst.id,
                part_id=inst.part_id.lower(),
                position=p_new,
                rotation=eul_new,
                color=inst.color,
                visible=inst.visible,
            )
        )
    return out_insts, list(connections), (0.0, 0.0, 0.0)


@dataclass
class GridCarExample:
    model_id: str
    # Sequence of N bricks sorted strictly bottom-to-top (iy, ix, iz)
    part_ids: np.ndarray     # (N,) int64 in [2 .. V-1] (0=PAD/BOS, 1=EOS)
    rot_ids: np.ndarray      # (N,) int64 in [0 .. 23]
    iy: np.ndarray           # (N,) int64 in [0 .. GRID_Y_SIZE-1]
    ix: np.ndarray           # (N,) int64 in [0 .. GRID_X_SIZE-1]
    iz: np.ndarray           # (N,) int64 in [0 .. GRID_Z_SIZE-1]
    color_ids: np.ndarray    # (N,) int64 in [0 .. NUM_COLORS-1]
    # Conditioning
    spec_vec: np.ndarray     # (8,) float32 [len_studs, wid_studs, hgt_plates, n_parts, n_wheels, wheel_x_span, ...]
    voxel_grid: np.ndarray   # (VOX_NX, VOX_NY, VOX_NZ) float32 binary 3D occupancy
    # Original canonical instances for reference evaluation
    canonical_instances: List[PartInstance]


def compute_3d_voxel_grid(
    instances: Sequence[PartInstance],
    outer_boxes: Dict[str, object],
) -> np.ndarray:
    """Compute a 12 x 6 x 8 coarse 3D occupancy grid (12 mm voxels) from real LDraw bounds."""
    vox = np.zeros((VOX_NX, VOX_NY, VOX_NZ), dtype=np.float32)
    for inst in instances:
        lb = outer_boxes.get(inst.part_id)
        if lb is None:
            continue
        R = quat_to_mat3(euler_xyz_to_quat(inst.rotation))
        center = R @ lb.center + np.array(inst.position, dtype=np.float64)
        wh = np.abs(R) @ lb.half_extents
        lo = center - wh
        hi = center + wh
        x0 = max(0, min(VOX_NX - 1, int(np.floor((lo[0] - VOX_MIN[0]) / VOX_RES))))
        x1 = max(0, min(VOX_NX, int(np.ceil((hi[0] - VOX_MIN[0]) / VOX_RES))))
        y0 = max(0, min(VOX_NY - 1, int(np.floor((lo[1] - VOX_MIN[1]) / VOX_RES))))
        y1 = max(0, min(VOX_NY, int(np.ceil((hi[1] - VOX_MIN[1]) / VOX_RES))))
        z0 = max(0, min(VOX_NZ - 1, int(np.floor((lo[2] - VOX_MIN[2]) / VOX_RES))))
        z1 = max(0, min(VOX_NZ, int(np.ceil((hi[2] - VOX_MIN[2]) / VOX_RES))))
        if x1 > x0 and y1 > y0 and z1 > z0:
            vox[x0:x1, y0:y1, z0:z1] = 1.0
    return vox


def build_part_rot_geom_table(
    vocab: Sequence[str],
    outer_boxes: Dict[str, object],
) -> np.ndarray:
    """Precompute exact rotated 3D geometry descriptor (6-dim: half_extents_xyz + center_xyz in 20mm units)
    for every (vocab_idx, rot_24) pair! Shape: (len(vocab), 24, 6) float32."""
    V = len(vocab)
    table = np.zeros((V, 24, 6), dtype=np.float32)
    for v_idx, pid in enumerate(vocab):
        lb = outer_boxes.get(pid)
        if lb is None:
            continue
        for r_idx, R in enumerate(CUBE_ROTS):
            c_rot = R @ lb.center
            h_rot = np.abs(R) @ lb.half_extents
            table[v_idx, r_idx, 0:3] = (h_rot / 20.0).astype(np.float32)
            table[v_idx, r_idx, 3:6] = (c_rot / 20.0).astype(np.float32)
    return table


def build_system_car_dataset(
    catalog: PartCatalog,
    max_vocab_parts: int = 178,
    heldout_stems: Sequence[str] = ("75895-1_0", "6743-1_0", "8132-1_1", "8301-1_0"),
) -> Tuple[List[GridCarExample], List[GridCarExample], List[str], np.ndarray]:
    """Load, canonicalize, and quantize ALL clean local 4-8 stud LDraw System cars (up to 240 parts).

    Ingests directly from raw local OMR .mpd/.ldr files (capturing Speed Champions 75895 Porsche 911,
    Creator 4939/6743/5763/31072/31027 wide supercars, plus Racers/Tiny Turbos) so the 14.2M BrickGPT
    learns multi-width 6-8 stud high-detail LEGO vehicle design!
    """
    outer_boxes, _ = load_or_build_ldraw_multiboxes(catalog)
    renderable = set(outer_boxes.keys())

    # Pass 1: collect ALL clean axis-aligned System LDraw cars directly from raw .mpd/.ldr files!
    raw_cars: List[Tuple[str, List[PartInstance]]] = []
    seen_stems: set[str] = set()
    part_counts: Counter = Counter()

    source_files: List[Path] = []
    if RAW_OMR_MODELS_ROOT.exists():
        source_files.extend(sorted(RAW_OMR_MODELS_ROOT.rglob("*.mpd")))
        source_files.extend(sorted(RAW_OMR_MODELS_ROOT.rglob("*.ldr")))

    for fp in source_files:
        stem = fp.stem
        if stem in seen_stems:
            continue
        try:
            _, step_parts = parse_mpd_file(fp)
        except Exception:
            continue
        insts = [sp.instance for sp in step_parts]
        if len(insts) < 24 or len(insts) > 240:
            continue
        stud_r = sum(
            1 for i in insts if any(p.kind in ("stud", "stud-hole") for p in catalog.ports_for(i.part_id.lower()))
        ) / len(insts)
        rend_r = sum(1 for i in insts if i.part_id.lower() in renderable) / len(insts)
        if stud_r < 0.52 or rend_r < 0.72:
            continue
        canon = canonicalize_system_car(insts, [], catalog, outer_boxes)
        if canon is None:
            continue
        c_insts, _, _ = canon
        pts = np.array([i.position for i in c_insts], dtype=np.float64)
        ext = pts.max(axis=0) - pts.min(axis=0)
        # Filter out non-car tall vertical towers/cases (H > 22 plates = 70.4 mm) or giant dioramas (L > 30 studs)
        if ext[1] > 72.0 or ext[0] > 240.0 or ext[2] > 144.0:
            continue
        rot_ok = sum(
            1 for ci in c_insts if nearest_cube_rot_idx(quat_to_mat3(euler_xyz_to_quat(ci.rotation)))[1] < 0.14
        )
        if rot_ok / len(c_insts) < 0.80:
            continue
        seen_stems.add(stem)
        raw_cars.append((stem, c_insts))
        for ci in c_insts:
            if ci.part_id in renderable and ci.part_id in catalog.ports_lookup:
                part_counts[ci.part_id] += 1

    # Always ensure core 4-stud & 6-8 stud Speed-Champions chassis, wheel, slope & windshield parts are in vocab
    must_include = [
        "3034", "3035", "3032", "3036", "3033", "3029", "3030", "3028",
        "4600", "6157", "55981", "30648", "30155", "50861", "51719", "50951",
        "3020", "3710", "3795", "3021", "3022", "3023", "3024", "3623", "3666",
        "50950", "93273", "11477", "15068", "54200", "30602", "6141",
        "3788", "44674", "4176", "3823", "2437", "62360",
    ]
    top_parts = [pid for pid, _ in part_counts.most_common(max_vocab_parts)]
    for mp in must_include:
        if mp not in top_parts and mp in renderable and mp in catalog.ports_lookup:
            top_parts.append(mp)

    vocab = ["<BOS>", "<EOS>"] + top_parts
    part_to_idx = {pid: idx for idx, pid in enumerate(vocab)}

    # Pass 2: quantize every car into bottom-to-top discrete grid sequences
    train_exs: List[GridCarExample] = []
    val_exs: List[GridCarExample] = []
    heldout_set = set(heldout_stems)

    for stem, c_insts in raw_cars:
        rows: List[Tuple[int, int, int, int, int, int, PartInstance]] = []
        for ci in c_insts:
            if ci.part_id not in part_to_idx:
                continue
            p_idx = part_to_idx[ci.part_id]
            r_idx, r_err = nearest_cube_rot_idx(quat_to_mat3(euler_xyz_to_quat(ci.rotation)))
            if r_err > 0.25:
                continue
            ix = int(round(ci.position[0] / STEP_X_MM)) + CENTER_IX
            iy = int(round(ci.position[1] / STEP_Y_MM))
            iz = int(round(ci.position[2] / STEP_Z_MM)) + CENTER_IZ
            if not (0 <= ix < GRID_X_SIZE and 0 <= iy < GRID_Y_SIZE and 0 <= iz < GRID_Z_SIZE):
                continue
            c_idx = classify_semantic_color(ci.color, ci.part_id, ci.position[0], catalog)
            rows.append((iy, ix, iz, p_idx, r_idx, c_idx, ci))

        if len(rows) < 20:
            continue

        # STRICT Bottom-to-Top Raster Ordering: layer iy -> longitudinal ix -> lateral iz!
        rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))

        kept_insts = [r[6] for r in rows]
        pts = np.array([i.position for i in kept_insts], dtype=np.float64)
        ext = pts.max(axis=0) - pts.min(axis=0)
        wheels = [i for i in kept_insts if _is_wheel_or_tire(i.part_id, catalog)]
        w_span = (
            float(max(w.position[0] for w in wheels) - min(w.position[0] for w in wheels))
            if len(wheels) >= 2
            else ext[0] * 0.65
        )
        spec_vec = np.array(
            [
                ext[0] / 160.0,
                ext[2] / 80.0,
                ext[1] / 64.0,
                len(rows) / 150.0,
                min(len(wheels), 8) / 8.0,
                w_span / 100.0,
                1.0 if ext[2] >= 44.0 else 0.0,  # wide_car_flag (>= 5.5 studs wide!)
                1.0,  # has_voxel_flag (may be zeroed during CFG dropout)
            ],
            dtype=np.float32,
        )
        vox = compute_3d_voxel_grid(kept_insts, outer_boxes)
        ex = GridCarExample(
            model_id=stem,
            part_ids=np.array([r[3] for r in rows], dtype=np.int64),
            rot_ids=np.array([r[4] for r in rows], dtype=np.int64),
            iy=np.array([r[0] for r in rows], dtype=np.int64),
            ix=np.array([r[1] for r in rows], dtype=np.int64),
            iz=np.array([r[2] for r in rows], dtype=np.int64),
            color_ids=np.array([r[5] for r in rows], dtype=np.int64),
            spec_vec=spec_vec,
            voxel_grid=vox,
            canonical_instances=kept_insts,
        )
        if stem in heldout_set:
            val_exs.append(ex)
        else:
            train_exs.append(ex)

    geom_table = build_part_rot_geom_table(vocab, outer_boxes)
    return train_exs, val_exs, vocab, geom_table


def augment_grid_example(
    ex: GridCarExample,
    flip_y180: bool = False,
    dx_cells: int = 0,
    dz_cells: int = 0,
) -> Optional[GridCarExample]:
    """Apply lossless 180-deg yaw flip and/or discrete half-stud grid shift, then re-sort bottom-to-top."""
    ix = ex.ix.copy()
    iz = ex.iz.copy()
    iy = ex.iy.copy()
    rot = ex.rot_ids.copy()
    vox = ex.voxel_grid.copy()

    if flip_y180:
        ix = (2 * CENTER_IX) - ix
        iz = (2 * CENTER_IZ) - iz
        rot = np.array([ROT_Y180_MAP[int(r)] for r in rot], dtype=np.int64)
        vox = vox[::-1, :, ::-1].copy()

    ix = ix + dx_cells
    iz = iz + dz_cells
    if ix.min() < 0 or ix.max() >= GRID_X_SIZE or iz.min() < 0 or iz.max() >= GRID_Z_SIZE:
        return None

    # Shift 3D voxel conditioning grid by exact matching voxel offset (3 half-studs = 12 mm = 1 voxel!)
    dvx = int(round(dx_cells * STEP_X_MM / VOX_RES))
    dvz = int(round(dz_cells * STEP_Z_MM / VOX_RES))
    if dvx != 0 or dvz != 0:
        shifted_vox = np.zeros_like(vox)
        sx0 = max(0, dvx)
        sx1 = VOX_NX + min(0, dvx)
        sz0 = max(0, dvz)
        sz1 = VOX_NZ + min(0, dvz)
        tx0 = max(0, -dvx)
        tx1 = VOX_NX + min(0, -dvx)
        tz0 = max(0, -dvz)
        tz1 = VOX_NZ + min(0, -dvz)
        if sx1 > sx0 and sz1 > sz0:
            shifted_vox[sx0:sx1, :, sz0:sz1] = vox[tx0:tx1, :, tz0:tz1]
        vox = shifted_vox

    # Re-sort strictly bottom-to-top (iy, ix, iz, part_id) after coordinate transform!
    order = np.lexsort((ex.part_ids, iz, ix, iy))
    return GridCarExample(
        model_id=f"{ex.model_id}_aug_{int(flip_y180)}_{dx_cells}_{dz_cells}",
        part_ids=ex.part_ids[order],
        rot_ids=rot[order],
        iy=iy[order],
        ix=ix[order],
        iz=iz[order],
        color_ids=ex.color_ids[order],
        spec_vec=ex.spec_vec.copy(),
        voxel_grid=vox,
        canonical_instances=ex.canonical_instances,
    )
