"""Parse LDraw OMR .mpd/.ldr files and reconstruct explicit Mate graphs via KD-Tree.

Coordinate conversion matches web/src/connection-catalog.ts:
  (x, y, z)_LDU -> (0.4*x, -0.4*y, -0.4*z)_mm
  R_tcs = C @ R_ldraw @ C, where C = diag(1, -1, -1)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

from env.catalog import PartCatalog
from env.geometry import (
    Endpoint,
    Mate,
    PartInstance,
    add_occupancy,
    assembly_connectivity,
    compatible,
    euler_xyz_to_quat,
    mat3_to_euler_xyz_deg,
    mate_error,
    mate_occupancy,
    mating_world,
    occupancy_overlaps,
    port_world,
    quat_to_mat3,
    shaft_length,
)

# Reflection / axis-flip matrix from LDraw Y-down/Z-fwd to TCS Y-up/Z-back
_LDRAW_TO_TCS_FLIP = np.diag([1.0, -1.0, -1.0])


def build_ldraw_alias_map(catalog_ids: Sequence[str]) -> Dict[str, str]:
    """Build deterministic LDraw variant alias table (e.g. 3023 -> 3023b, 3069 -> 3069b)."""
    cat_set = {str(k).lower() for k in catalog_ids}
    alias: Dict[str, str] = {}
    # Prefer 'b' over 'a' for standard updated molds (e.g. 3023b, 3069b, 3068b, 3070b, 2412b)
    for k in sorted(cat_set, key=lambda s: (0 if s.endswith("b") else 1, s)):
        base = re.sub(r"[abc]$", "", k)
        if base and base != k and base not in cat_set and base not in alias:
            alias[base] = k
    # Explicit well-known official mold equivalences if base exists under another variant
    explicit = {
        "3023": "3023b",
        "3069": "3069b",
        "3068": "3068b",
        "3070": "3070b",
        "2412": "2412b",
        "3794": "3794a",
        "3040": "3040b",
        "3660": "3660a",
        "3062": "3062b",
        "4085": "4085c",
    }
    for src, dst in explicit.items():
        if src not in cat_set and dst in cat_set:
            alias[src] = dst
    return alias


def resolve_ldraw_part_id(
    part_id: str,
    catalog_ids: Set[str],
    alias_map: Optional[Dict[str, str]] = None,
) -> str:
    """Resolve an LDraw .dat stem (including printed/stickered/mold variants) to a TCS catalog ID if present."""
    pid = part_id.lower().strip()
    if pid in catalog_ids:
        return pid
    if alias_map and pid in alias_map:
        return alias_map[pid]
    # Strip printed/patterned suffixes like p01, pb01, d01, pr01, c01
    base = re.sub(r"(pb|pr|p|d|c)[0-9a-z]+$", "", pid)
    if base and base != pid:
        if base in catalog_ids:
            return base
        if alias_map and base in alias_map:
            return alias_map[base]
    return pid


@dataclass
class LDrawStepPart:
    instance: PartInstance
    step_index: int
    submodel: str


@dataclass
class ReconstructedGraph:
    name: str
    parts: List[LDrawStepPart]
    connections: List[Mate]
    port_coverage: float
    largest_component_ratio: float
    step_count: int


_NON_VEHICLE_SUBMODEL_KEYWORDS = (
    "minifig", "driver", "figure", "fig", "package", "accessory", "sign",
    "tree", "trophy", "stand", "podium", "barrier", "cone", "flag", "pit",
    "toolbox", "wrench", "camera", "lamp", "street",
)


def parse_mpd_file(
    mpd_path: Path,
    skip_non_vehicle_submodels: bool = False,
) -> Tuple[str, List[LDrawStepPart]]:
    """Parse an LDraw .mpd/.ldr file recursively, preserving 0 STEP indices."""
    lines = mpd_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    submodels: Dict[str, List[str]] = {}
    order: List[str] = []
    cur_name: Optional[str] = None

    for raw in lines:
        s = raw.strip()
        if s.upper().startswith("0 FILE "):
            cur_name = s[7:].strip().lower()
            if cur_name not in submodels:
                submodels[cur_name] = []
                order.append(cur_name)
        else:
            if cur_name is None:
                cur_name = mpd_path.name.lower()
                submodels[cur_name] = []
                order.append(cur_name)
            submodels[cur_name].append(s)

    if not order:
        return mpd_path.name.lower(), []
    root_name = order[0]
    out: List[LDrawStepPart] = []
    counter = 0

    def _walk(model_name: str, parent_R: np.ndarray, parent_t: np.ndarray, top_step: int, is_root: bool) -> None:
        nonlocal counter
        step = top_step
        for s in submodels.get(model_name, []):
            if not s:
                continue
            if s.upper() == "0 STEP":
                if is_root:
                    step += 1
                continue
            if not s.startswith("1 "):
                continue
            tokens = s.split()
            if len(tokens) < 15:
                continue
            try:
                t_local = np.array([float(tokens[2]), float(tokens[3]), float(tokens[4])], dtype=np.float64)
                R_local = np.array(
                    [
                        [float(tokens[5]), float(tokens[6]), float(tokens[7])],
                        [float(tokens[8]), float(tokens[9]), float(tokens[10])],
                        [float(tokens[11]), float(tokens[12]), float(tokens[13])],
                    ],
                    dtype=np.float64,
                )
            except ValueError:
                continue
            ref = " ".join(tokens[14:]).strip().lower()
            world_t = parent_R @ t_local + parent_t
            world_R = parent_R @ R_local

            if ref in submodels:
                # Recurse into internal .mpd submodels (including composite wheel/subassembly .dat files like '75892 - 18976c01.dat'),
                # skipping non-vehicle accessories (minifig/driver) and custom sticker sheets!
                if "stkr" in ref or "sticker" in ref:
                    continue
                if skip_non_vehicle_submodels and any(kw in ref for kw in _NON_VEHICLE_SUBMODEL_KEYWORDS):
                    continue
                # Avoid recursing into raw unofficial part primitives (e.g. '4-4cyli.dat') that don't start with set prefix
                # by only recursing .dat submodels that contain line-1 placements (not pure type-3/4 mesh polygons!)
                if not ref.endswith(".dat") or any(l.startswith("1 ") for l in submodels.get(ref, [])):
                    # If it's a pure unofficial mesh part (mostly type 3/4 polygons + s\ subparts), keep it as a leaf!
                    sub_lines = submodels.get(ref, [])
                    has_polys = any(l.startswith(("3 ", "4 ")) for l in sub_lines)
                    if not (ref.endswith(".dat") and has_polys):
                        _walk(ref, world_R, world_t, step, is_root=False)
                        continue

            part_id = Path(ref).stem.lower()
            # Convert LDraw LDU -> TCS mm & rotation
            pos_mm = (_LDRAW_TO_TCS_FLIP @ world_t) * 0.4
            R_tcs = _LDRAW_TO_TCS_FLIP @ world_R @ _LDRAW_TO_TCS_FLIP
            # Orthonormalize slight numerical drift
            u, _, vt = np.linalg.svd(R_tcs)
            R_ortho = u @ vt
            if np.linalg.det(R_ortho) < 0:
                u[:, -1] *= -1.0
                R_ortho = u @ vt
            rot_deg = mat3_to_euler_xyz_deg(R_ortho)

            counter += 1
            inst = PartInstance(
                id=f"ld-{counter:04d}",
                part_id=part_id,
                position=(round(float(pos_mm[0]), 6), round(float(pos_mm[1]), 6), round(float(pos_mm[2]), 6)),
                rotation=rot_deg,
                color="#7c8591",
            )
            out.append(LDrawStepPart(instance=inst, step_index=step, submodel=model_name))

    _walk(root_name, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 0, is_root=True)
    return root_name, out


def reconstruct_mates(
    parts: Sequence[LDrawStepPart],
    catalog: PartCatalog,
    dist_tol_mm: float = 0.25,
) -> ReconstructedGraph:
    """Infer explicit Mate edges from world-space port coincidences using KD-Tree."""
    instances = [p.instance for p in parts]
    by_id = {i.id: i for i in instances}

    covered = sum(1 for i in instances if i.part_id in catalog.ports_lookup)
    coverage = covered / max(len(instances), 1)

    # Collect all world-space mating anchors
    anchors: List[np.ndarray] = []
    normals: List[np.ndarray] = []
    meta_entries: List[Tuple[str, str, str]] = []  # (instance_id, part_id, port_id)

    for inst in instances:
        pdict = catalog.ports_lookup.get(inst.part_id)
        if not pdict:
            continue
        for port in pdict.values():
            anchors.append(mating_world(port, inst))
            _, wn, _ = port_world(port, inst)
            normals.append(wn)
            meta_entries.append((inst.id, inst.part_id, port.id))

    connections: List[Mate] = []
    used_occ: Dict[str, List] = {}
    mate_seq = 0

    def _try_commit_mate(cand: Mate, tol_dist: float) -> bool:
        try:
            dist, dot, phase = mate_error(cand, by_id, catalog.ports_lookup)
        except Exception:
            return False
        if dist > tol_dist or dot > -0.985 or phase > 0.05:
            return False
        occs = mate_occupancy(cand, by_id, catalog.ports_lookup)
        for o in occs:
            existing = used_occ.get(o.instance_id, [])
            if any(occupancy_overlaps(prev, o) for prev in existing):
                return False
        for o in occs:
            add_occupancy(used_occ, o)
        connections.append(cand)
        return True

    # Phase A: Exact anchor-to-anchor KD-Tree matching (pins, beams, studs, rims/tires, exact axles)
    if anchors:
        pts = np.stack(anchors, axis=0)
        tree = cKDTree(pts)
        pairs = tree.query_pairs(r=dist_tol_mm)
        scored_pairs = sorted(pairs, key=lambda ij: float(np.linalg.norm(pts[ij[0]] - pts[ij[1]])))
        for i_idx, j_idx in scored_pairs:
            ia_id, pa_id, port_a_id = meta_entries[i_idx]
            ib_id, pb_id, port_b_id = meta_entries[j_idx]
            if ia_id == ib_id:
                continue
            if float(np.dot(normals[i_idx], normals[j_idx])) > -0.985:
                continue
            pa = catalog.ports_lookup[pa_id][port_a_id]
            pb = catalog.ports_lookup[pb_id][port_b_id]
            if not compatible(pa, pb):
                continue
            mate_seq += 1
            cand = Mate(
                id=f"inf-{mate_seq:04d}",
                a=Endpoint(ia_id, port_a_id),
                b=Endpoint(ib_id, port_b_id),
            )
            _try_commit_mate(cand, dist_tol_mm)

    # Phase B: Axial-slide line-segment matching for plain cross-axles (catches arbitrary slide != 0!)
    shaft_instances = [inst for inst in instances if shaft_length(inst.part_id) is not None and inst.part_id in catalog.ports_lookup]
    if shaft_instances:
        # Collect all socket ports (axle-hole / pin-hole) across non-shaft parts
        socket_entries: List[Tuple[PartInstance, str, np.ndarray, np.ndarray]] = []
        for inst in instances:
            pdict = catalog.ports_lookup.get(inst.part_id)
            if not pdict:
                continue
            for port in pdict.values():
                if port.kind in ("axle-hole", "pin-hole"):
                    h_anc = mating_world(port, inst)
                    _, h_norm, _ = port_world(port, inst)
                    socket_entries.append((inst, port.id, h_anc, h_norm))

        for ax_inst in shaft_instances:
            ax_len = shaft_length(ax_inst.part_id)
            assert ax_len is not None
            half_len = ax_len * 0.5
            ax_ports = list(catalog.ports_lookup[ax_inst.part_id].values())
            if not ax_ports:
                continue
            R_ax = quat_to_mat3(euler_xyz_to_quat(ax_inst.rotation))
            ax_center = np.asarray(ax_inst.position, dtype=np.float64)
            ax_dir = R_ax[:, 0]  # Plain shafts run along local X

            # Cache world anchors & normals for this shaft's ports
            ax_port_world = [(ap, mating_world(ap, ax_inst), port_world(ap, ax_inst)[1]) for ap in ax_ports if ap.kind == "axle"]

            for h_inst, h_pid, h_anc, h_norm in socket_entries:
                if h_inst.id == ax_inst.id:
                    continue
                if abs(float(np.dot(h_norm, ax_dir))) < 0.985:
                    continue
                # Quick line-segment proximity check
                rel = h_anc - ax_center
                along = float(np.dot(rel, ax_dir))
                if abs(along) > half_len + 4.5:
                    continue
                perp_dist = float(np.linalg.norm(rel - ax_dir * along))
                if perp_dist > dist_tol_mm:
                    continue
                hp = catalog.ports_lookup[h_inst.part_id][h_pid]
                for ap, a_anc, a_norm in ax_port_world:
                    if float(np.dot(a_norm, h_norm)) > -0.985 or not compatible(ap, hp):
                        continue
                    slide = round(float(np.dot(h_anc - a_anc, a_norm)), 5)
                    mate_seq += 1
                    cand = Mate(
                        id=f"inf-{mate_seq:04d}",
                        a=Endpoint(ax_inst.id, ap.id),
                        b=Endpoint(h_inst.id, h_pid),
                        slide=slide,
                    )
                    if _try_commit_mate(cand, dist_tol_mm):
                        break

    groups, _ = assembly_connectivity(instances, connections)
    largest_ratio = len(groups[0]) / max(len(instances), 1) if groups else 0.0
    max_step = max((p.step_index for p in parts), default=0) + 1
    return ReconstructedGraph(
        name="",
        parts=list(parts),
        connections=connections,
        port_coverage=coverage,
        largest_component_ratio=largest_ratio,
        step_count=max_step,
    )
