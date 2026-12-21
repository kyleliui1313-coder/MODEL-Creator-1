"""L1 fast OBB/SAT collision checker precomputed from real tcx-std GLB meshes.

Runs in tens of microseconds per candidate placement during search/RL inner loops,
while deferring exact 0.05 mm triangle-mesh inspection to L2 (bridge/verify_with_tcs.mjs).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .catalog import PartCatalog
from .geometry import Mate, PartInstance, euler_xyz_to_quat, quat_to_mat3


@dataclass(frozen=True)
class LocalBox:
    center: np.ndarray  # (3,) float64
    half_extents: np.ndarray  # (3,) float64

    def to_list(self) -> List[float]:
        return [*self.center.tolist(), *self.half_extents.tolist()]

    @classmethod
    def from_list(cls, vals: Sequence[float]) -> "LocalBox":
        return cls(
            center=np.array(vals[:3], dtype=np.float64),
            half_extents=np.array(vals[3:6], dtype=np.float64),
        )


@dataclass(frozen=True)
class WorldOBB:
    instance_id: str
    part_id: str
    center: np.ndarray  # (3,)
    axes: np.ndarray  # (3, 3), columns are local X, Y, Z axes in world space
    half_extents: np.ndarray  # (3,)
    aabb_min: np.ndarray  # (3,)
    aabb_max: np.ndarray  # (3,)


def _normalize_glb_units(lo: np.ndarray, hi: np.ndarray) -> LocalBox:
    """glTF/GLB assets in ToyCreatorStudio are authored in meters; convert to mm if extent < 1.0."""
    scale = 1000.0 if float(np.max(hi - lo)) < 1.0 else 1.0
    lo_mm = lo * scale
    hi_mm = hi * scale
    return LocalBox(center=(lo_mm + hi_mm) * 0.5, half_extents=(hi_mm - lo_mm) * 0.5)


def _extract_glb_bounds(glb_path: Path) -> Optional[LocalBox]:
    """Extract exact local AABB in millimeters from a GLB mesh."""
    # Fast pure-binary GLB accessor min/max parser (zero heavy dependency, < 0.2 ms per file!)
    try:
        raw = glb_path.read_bytes()
        if len(raw) >= 20 and raw[:4] == b"glTF":
            chunk_len = int.from_bytes(raw[12:16], "little")
            chunk_type = raw[16:20]
            if chunk_type == b"JSON":
                header = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))
                accessors = header.get("accessors", [])
                meshes = header.get("meshes", [])
                mins = []
                maxs = []
                for mesh in meshes:
                    for prim in mesh.get("primitives", []):
                        pos_idx = prim.get("attributes", {}).get("POSITION")
                        if pos_idx is not None and pos_idx < len(accessors):
                            acc = accessors[pos_idx]
                            if "min" in acc and "max" in acc:
                                mins.append(acc["min"])
                                maxs.append(acc["max"])
                if mins and maxs:
                    # Respect simple node translations/scales/rotations if any, else direct accessor bounds
                    nodes = header.get("nodes", [])
                    has_transform = any(
                        any(k in n for k in ("matrix", "translation", "rotation", "scale")) for n in nodes
                    )
                    if not has_transform:
                        lo = np.min(np.array(mins, dtype=np.float64), axis=0)
                        hi = np.max(np.array(maxs, dtype=np.float64), axis=0)
                        return _normalize_glb_units(lo, hi)
    except Exception:
        pass

    # Fallback: trimesh full scene bounds (handles hierarchical node transforms cleanly)
    try:
        import trimesh  # type: ignore

        scene = trimesh.load(str(glb_path), force="scene")
        bounds = scene.bounds
        if bounds is not None and bounds.shape == (2, 3):
            lo, hi = bounds[0].astype(np.float64), bounds[1].astype(np.float64)
            return _normalize_glb_units(lo, hi)
    except Exception:
        pass
    return None


def _estimate_bounds_from_ports(catalog: PartCatalog, part_id: str) -> LocalBox:
    ports = catalog.ports_for(part_id)
    if not ports:
        return LocalBox(np.zeros(3), np.array([4.0, 4.0, 4.0]))
    pts = np.array([p.position for p in ports], dtype=np.float64)
    lo = pts.min(axis=0) - 3.8
    hi = pts.max(axis=0) + 3.8
    return LocalBox(center=(lo + hi) * 0.5, half_extents=(hi - lo) * 0.5)


def obb_overlap(a: WorldOBB, b: WorldOBB, clearance_shrink: float = 0.35) -> bool:
    """Fast 3D SAT OBB-OBB overlap test with nominal flush-face shrink tolerance (mm)."""
    # Broad-phase AABB rejection
    if (
        a.aabb_max[0] - clearance_shrink <= b.aabb_min[0]
        or b.aabb_max[0] - clearance_shrink <= a.aabb_min[0]
        or a.aabb_max[1] - clearance_shrink <= b.aabb_min[1]
        or b.aabb_max[1] - clearance_shrink <= a.aabb_min[1]
        or a.aabb_max[2] - clearance_shrink <= b.aabb_min[2]
        or b.aabb_max[2] - clearance_shrink <= a.aabb_min[2]
    ):
        return False

    ea = np.maximum(a.half_extents - clearance_shrink, 0.2)
    eb = np.maximum(b.half_extents - clearance_shrink, 0.2)

    R = a.axes.T @ b.axes
    abs_R = np.abs(R) + 1e-6
    t_world = b.center - a.center
    t = a.axes.T @ t_world

    # 3 axes of A
    for i in range(3):
        ra = ea[i]
        rb = eb[0] * abs_R[i, 0] + eb[1] * abs_R[i, 1] + eb[2] * abs_R[i, 2]
        if abs(t[i]) > ra + rb:
            return False

    # 3 axes of B
    for j in range(3):
        ra = ea[0] * abs_R[0, j] + ea[1] * abs_R[1, j] + ea[2] * abs_R[2, j]
        rb = eb[j]
        proj = abs(t[0] * R[0, j] + t[1] * R[1, j] + t[2] * R[2, j])
        if proj > ra + rb:
            return False

    # 9 cross-product axes A_i x B_j
    for i in range(3):
        i1, i2 = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            ra = ea[i1] * abs_R[i2, j] + ea[i2] * abs_R[i1, j]
            rb = eb[j1] * abs_R[i, j2] + eb[j2] * abs_R[i, j1]
            proj = abs(t[i2] * R[i1, j] - t[i1] * R[i2, j])
            if proj > ra + rb:
                return False

    return True


class FastCollisionChecker:
    """L1 collision checker caching real GLB bounding boxes for tcx-std parts."""

    def __init__(self, catalog: PartCatalog, cache_path: Optional[Path] = None) -> None:
        self.catalog = catalog
        self.cache_path = cache_path or (
            Path(__file__).resolve().parents[2] / "data" / "preprocessed" / "part_bounds_cache.json"
        )
        self._local_boxes: Dict[str, LocalBox] = {}
        self._load_or_build_cache()

    def _load_or_build_cache(self) -> None:
        raw_cache: Dict[str, List[float]] = {}
        if self.cache_path.exists():
            try:
                raw_cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                raw_cache = {}
        dirty = False
        for pid, spec in self.catalog.parts.items():
            if pid in raw_cache:
                self._local_boxes[pid] = LocalBox.from_list(raw_cache[pid])
                continue
            box: Optional[LocalBox] = None
            if spec.model_path:
                p = Path(spec.model_path)
                if p.exists() and p.suffix.lower() == ".glb":
                    box = _extract_glb_bounds(p)
            if box is None:
                box = _estimate_bounds_from_ports(self.catalog, pid)
            self._local_boxes[pid] = box
            raw_cache[pid] = box.to_list()
            dirty = True
        if dirty:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(raw_cache, indent=2), encoding="utf-8")

    def local_box(self, part_id: str) -> LocalBox:
        box = self._local_boxes.get(part_id)
        if box is None:
            box = _estimate_bounds_from_ports(self.catalog, part_id)
            self._local_boxes[part_id] = box
        return box

    def world_obb(self, inst: PartInstance) -> WorldOBB:
        lb = self.local_box(inst.part_id)
        R = quat_to_mat3(euler_xyz_to_quat(inst.rotation))
        scale = np.asarray(inst.body_scale, dtype=np.float64) if inst.body_scale else np.ones(3)
        center = R @ (lb.center * scale) + np.asarray(inst.position, dtype=np.float64)
        half = lb.half_extents * scale
        world_half = np.abs(R) @ half
        return WorldOBB(
            instance_id=inst.id,
            part_id=inst.part_id,
            center=center,
            axes=R,
            half_extents=half,
            aabb_min=center - world_half,
            aabb_max=center + world_half,
        )

    def _pair_is_mated_interface(
        self,
        id_a: str,
        id_b: str,
        part_a: str,
        part_b: str,
        mated_pairs: set[Tuple[str, str]],
    ) -> bool:
        key = (id_a, id_b) if id_a < id_b else (id_b, id_a)
        if key not in mated_pairs:
            return False
        # Connected pin/axle/bush/rim-tire pairs intentionally engage inside sockets/beads;
        # L2 TCS validation-core checks their exact 0.05 mm contactAllowance zones.
        cat_a = self.catalog.parts[part_a].canonical_category if part_a in self.catalog.parts else "other"
        cat_b = self.catalog.parts[part_b].canonical_category if part_b in self.catalog.parts else "other"
        engaging = {"pin", "axle", "bush", "wheel", "tire", "gear"}
        return (cat_a in engaging) or (cat_b in engaging)

    def find_collisions(
        self,
        instances: Sequence[PartInstance],
        connections: Sequence[Mate],
        new_instance_ids: Optional[set[str]] = None,
        clearance_shrink: float = 0.4,
    ) -> List[Tuple[str, str]]:
        """Return list of colliding (instance_id_a, instance_id_b) pairs."""
        mated_pairs: set[Tuple[str, str]] = set()
        neighbors: Dict[str, set[str]] = {i.id: set() for i in instances}
        part_by_inst = {i.id: i.part_id for i in instances}
        for m in connections:
            a, b = m.a.instance_id, m.b.instance_id
            mated_pairs.add((a, b) if a < b else (b, a))
            if a in neighbors and b in neighbors:
                neighbors[a].add(b)
                neighbors[b].add(a)

        # Exempt coaxial 2-hop hollow/concave chains and meshing spur gear pairs:
        #   1) tire -- wheel -- axle/bush (axle passes through hollow tire center)
        #   2) concave body/frame/suspension mount -- pin -- beam (e.g. wing clevis / rollbar / canopy)
        #   3) meshing gear pairs (tooth tips interleave inside OBBs at 2L pitch; L2 checks exact mesh)
        hollow_exempt: set[Tuple[str, str]] = set()
        gear_ids: List[str] = []
        for inst in instances:
            spec = self.catalog.parts.get(inst.part_id)
            if spec is None:
                continue
            if spec.canonical_category == "gear":
                gear_ids.append(inst.id)
            nbs = list(neighbors.get(inst.id, ()))
            if spec.canonical_category == "wheel":
                tires = [
                    u for u in nbs
                    if (s := self.catalog.parts.get(part_by_inst.get(u, ""))) is not None
                    and s.canonical_category == "tire"
                ]
                axles = [
                    u for u in nbs
                    if (s := self.catalog.parts.get(part_by_inst.get(u, ""))) is not None
                    and s.canonical_category in ("axle", "bush")
                ]
                for t_id in tires:
                    for ax_id in axles:
                        hollow_exempt.add((t_id, ax_id) if t_id < ax_id else (ax_id, t_id))
            elif spec.canonical_category == "pin" and len(nbs) >= 2:
                for idx_a in range(len(nbs)):
                    for idx_b in range(idx_a + 1, len(nbs)):
                        u, v = nbs[idx_a], nbs[idx_b]
                        su = self.catalog.parts.get(part_by_inst.get(u, ""))
                        sv = self.catalog.parts.get(part_by_inst.get(v, ""))
                        exempt_cats = ("body", "frame", "suspension", "pin")
                        if su and sv and (su.canonical_category in exempt_cats or sv.canonical_category in exempt_cats):
                            hollow_exempt.add((u, v) if u < v else (v, u))
        for i in range(len(gear_ids)):
            for j in range(i + 1, len(gear_ids)):
                u, v = gear_ids[i], gear_ids[j]
                hollow_exempt.add((u, v) if u < v else (v, u))

        obbs = [self.world_obb(inst) for inst in instances]
        n = len(obbs)
        hits: List[Tuple[str, str]] = []
        for i in range(n):
            oa = obbs[i]
            for j in range(i + 1, n):
                ob = obbs[j]
                if new_instance_ids is not None:
                    if oa.instance_id not in new_instance_ids and ob.instance_id not in new_instance_ids:
                        continue
                key = (oa.instance_id, ob.instance_id) if oa.instance_id < ob.instance_id else (ob.instance_id, oa.instance_id)
                if key in hollow_exempt:
                    continue
                # Concave wheel arches curve downward at front/rear edges; wheels sit cleanly inside
                # ONLY when the arch is centered over the tire in X (|dx| <= 2.0 mm) and above it in Y!
                if (
                    (oa.part_id.startswith("tcx-std-bd-arch-") and (
                        (self.catalog.parts[ob.part_id].canonical_category in ("wheel", "tire") and oa.center[1] > ob.center[1] and abs(oa.center[0] - ob.center[0]) <= 2.5)
                        or (ob.part_id.startswith("tcx-std-bd-wng-") and ob.center[1] > oa.center[1] + 2.0)
                    ))
                    or (ob.part_id.startswith("tcx-std-bd-arch-") and (
                        (self.catalog.parts[oa.part_id].canonical_category in ("wheel", "tire") and ob.center[1] > oa.center[1] and abs(ob.center[0] - oa.center[0]) <= 2.5)
                        or (oa.part_id.startswith("tcx-std-bd-wng-") and oa.center[1] > ob.center[1] + 2.0)
                    ))
                ):
                    continue
                if self._pair_is_mated_interface(oa.instance_id, ob.instance_id, oa.part_id, ob.part_id, mated_pairs):
                    continue
                if obb_overlap(oa, ob, clearance_shrink=clearance_shrink):
                    hits.append((oa.instance_id, ob.instance_id))
        return hits
