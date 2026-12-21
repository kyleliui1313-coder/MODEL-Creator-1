"""Extract exact millimeter local bounding boxes for LDraw parts from .mpd / .dat files.

Matches ToyCreatorStudio's LDraw LDU -> mm conversion: (0.4x, -0.4y, -0.4z).
Caches all computed bounds to data/preprocessed/ldraw_bounds_cache.json for <5 ms startup.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .catalog import PartCatalog
from .collision_fast import LocalBox

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]
STUDIO_ROOT = MODEL_CREATOR_ROOT.parent
WEB_PUBLIC = STUDIO_ROOT / "web" / "public"


def _parse_ldraw_multiboxes_mm(
    file_path: Path,
    search_dirs: List[Path],
    cell_mm: float = 8.0,
    max_boxes: int = 6,
) -> Optional[Tuple[LocalBox, List[LocalBox]]]:
    """Recursively collect vertices from an LDraw .mpd/.dat file and decompose concave parts into tight sub-boxes."""
    try:
        lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return None

    subfiles: Dict[str, List[str]] = {}
    order: List[str] = []
    cur: Optional[str] = None
    for raw in lines:
        s = raw.strip()
        if s.upper().startswith("0 FILE "):
            cur = s[7:].strip().lower()
            if cur not in subfiles:
                subfiles[cur] = []
                order.append(cur)
        else:
            if cur is None:
                cur = file_path.name.lower()
                subfiles[cur] = []
                order.append(cur)
            subfiles[cur].append(s)

    if not order:
        return None

    file_cache: Dict[str, List[str]] = {}

    def _load_external(ref: str) -> Optional[List[str]]:
        key = ref.replace("\\", "/").lower()
        if key in file_cache:
            return file_cache[key]
        for base in search_dirs:
            cand = base / key
            if cand.exists() and cand.is_file():
                try:
                    content = cand.read_text(encoding="utf-8", errors="ignore").splitlines()
                    file_cache[key] = content
                    return content
                except Exception:
                    return None
        file_cache[key] = []
        return None

    pts_chunks: List[np.ndarray] = []

    def _walk(cur_lines: List[str], R: np.ndarray, t: np.ndarray, depth: int) -> None:
        if depth > 6:
            return
        for s in cur_lines:
            if not s or s[0] not in ("1", "3", "4"):
                continue
            toks = s.split()
            code = toks[0]
            if code in ("3", "4"):
                nv = 3 if code == "3" else 4
                if len(toks) < 2 + 3 * nv:
                    continue
                try:
                    pts = np.array(
                        [
                            [float(toks[2 + 3 * i]), float(toks[3 + 3 * i]), float(toks[4 + 3 * i])]
                            for i in range(nv)
                        ],
                        dtype=np.float64,
                    )
                except ValueError:
                    continue
                w = (pts @ R.T) + t
                pts_chunks.append(w)
                pts_chunks.append(w.mean(axis=0, keepdims=True))
            elif code == "1" and len(toks) >= 15:
                try:
                    t_loc = np.array([float(toks[2]), float(toks[3]), float(toks[4])], dtype=np.float64)
                    R_loc = np.array(
                        [
                            [float(toks[5]), float(toks[6]), float(toks[7])],
                            [float(toks[8]), float(toks[9]), float(toks[10])],
                            [float(toks[11]), float(toks[12]), float(toks[13])],
                        ],
                        dtype=np.float64,
                    )
                except ValueError:
                    continue
                ref = " ".join(toks[14:]).strip().lower()
                new_t = R @ t_loc + t
                new_R = R @ R_loc
                if ref in subfiles:
                    _walk(subfiles[ref], new_R, new_t, depth + 1)
                else:
                    ext = _load_external(ref)
                    if ext:
                        _walk(ext, new_R, new_t, depth + 1)

    _walk(subfiles[order[0]], np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 0)
    if not pts_chunks:
        return None

    V = np.vstack(pts_chunks)
    # Convert LDU -> TCS mm: (0.4x, -0.4y, -0.4z)
    Vmm = np.column_stack([V[:, 0] * 0.4, -V[:, 1] * 0.4, -V[:, 2] * 0.4])
    lo = Vmm.min(axis=0)
    hi = Vmm.max(axis=0)
    ext = hi - lo
    outer = LocalBox(center=(lo + hi) * 0.5, half_extents=np.maximum(ext * 0.5, 0.5))

    # Decompose concave LDraw shapes (L-liftarms, corner plates, panels, frames) into tight sub-boxes
    idx = np.floor((Vmm - lo) / cell_mm).astype(int)
    cells = set(map(tuple, idx.tolist()))
    nx, ny, nz = (np.floor(ext / cell_mm).astype(int) + 1).tolist()
    grid_vol = max(nx * ny * nz, 1)
    if len(cells) / grid_vol >= 0.80 or grid_vol <= 2:
        return outer, [outer]

    occ = set(cells)
    sub_boxes: List[LocalBox] = []
    while occ and len(sub_boxes) < max_boxes:
        x0, y0, z0 = min(occ)
        x1, y1, z1 = x0, y0, z0
        while (x1 + 1, y0, z0) in occ:
            x1 += 1
        while all((x, y1 + 1, z0) in occ for x in range(x0, x1 + 1)):
            y1 += 1
        while all((x, y, z1 + 1) in occ for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)):
            z1 += 1
        covered = {
            (x, y, z)
            for x in range(x0, x1 + 1)
            for y in range(y0, y1 + 1)
            for z in range(z0, z1 + 1)
        }
        occ -= covered
        mask = (
            (idx[:, 0] >= x0)
            & (idx[:, 0] <= x1)
            & (idx[:, 1] >= y0)
            & (idx[:, 1] <= y1)
            & (idx[:, 2] >= z0)
            & (idx[:, 2] <= z1)
        )
        sub = Vmm[mask]
        if len(sub) > 0:
            slo, shi = sub.min(axis=0), sub.max(axis=0)
            sub_boxes.append(LocalBox(center=(slo + shi) * 0.5, half_extents=np.maximum((shi - slo) * 0.5, 0.5)))

    if occ:
        m2 = np.array([tuple(r) in occ for r in idx], dtype=bool)
        sub = Vmm[m2]
        if len(sub) > 0:
            slo, shi = sub.min(axis=0), sub.max(axis=0)
            sub_boxes.append(LocalBox(center=(slo + shi) * 0.5, half_extents=np.maximum((shi - slo) * 0.5, 0.5)))

    return outer, (sub_boxes if sub_boxes else [outer])


def load_or_build_ldraw_multiboxes(
    catalog: PartCatalog,
    part_ids: Optional[List[str]] = None,
    cache_path: Optional[Path] = None,
) -> Tuple[Dict[str, LocalBox], Dict[str, List[LocalBox]]]:
    """Load or build outer LocalBox + concave sub-box decomposition for renderable LDraw parts."""
    cache_path = cache_path or (MODEL_CREATOR_ROOT / "data" / "preprocessed" / "ldraw_multibox_cache.json")
    raw_cache: Dict[str, List[List[float]]] = {}
    if cache_path.exists():
        try:
            raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            raw_cache = {}

    asset_map: Dict[str, Path] = {}
    for rel in ("catalog.json", "ldraw-vehicles/catalog.json"):
        cp = WEB_PUBLIC / rel
        if not cp.exists():
            continue
        for item in json.loads(cp.read_text(encoding="utf-8")):
            pid = str(item["id"]).lower()
            model_rel = item.get("model")
            if isinstance(model_rel, str) and pid not in asset_map:
                fp = WEB_PUBLIC / model_rel.lstrip("/")
                if fp.exists():
                    asset_map[pid] = fp

    search_dirs = [
        WEB_PUBLIC / "ldraw" / "parts",
        WEB_PUBLIC / "ldraw" / "p",
        WEB_PUBLIC / "ldraw",
        WEB_PUBLIC / "models" / "parts",
        WEB_PUBLIC / "ldraw-vehicles" / "parts",
    ]

    target_ids = part_ids if part_ids is not None else [pid for pid in asset_map if pid in catalog.parts]
    outer_map: Dict[str, LocalBox] = {}
    multi_map: Dict[str, List[LocalBox]] = {}
    dirty = False

    for pid in target_ids:
        if pid in raw_cache and raw_cache[pid]:
            subs = [LocalBox.from_list(b) for b in raw_cache[pid]]
            multi_map[pid] = subs
            if len(subs) == 1:
                outer_map[pid] = subs[0]
            else:
                lo = np.min([b.center - b.half_extents for b in subs], axis=0)
                hi = np.max([b.center + b.half_extents for b in subs], axis=0)
                outer_map[pid] = LocalBox((lo + hi) * 0.5, (hi - lo) * 0.5)
            continue

        fp = asset_map.get(pid)
        parsed = None
        if fp is not None and fp.suffix.lower() in (".mpd", ".dat", ".ldr"):
            parsed = _parse_ldraw_multiboxes_mm(fp, search_dirs)
        if parsed is None:
            ports = catalog.ports_for(pid)
            if ports:
                pts = np.array([p.position for p in ports], dtype=np.float64)
                lo = pts.min(axis=0) - 3.8
                hi = pts.max(axis=0) + 3.8
                box = LocalBox(center=(lo + hi) * 0.5, half_extents=(hi - lo) * 0.5)
            else:
                box = LocalBox(np.zeros(3), np.array([4.0, 4.0, 4.0]))
            outer, subs = box, [box]
        else:
            outer, subs = parsed

        outer_map[pid] = outer
        multi_map[pid] = subs
        raw_cache[pid] = [b.to_list() for b in subs]
        dirty = True

    if dirty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(raw_cache, indent=2), encoding="utf-8")
    return outer_map, multi_map


def _parse_ldraw_vertices_mm(file_path: Path, search_dirs: List[Path]) -> Optional[LocalBox]:
    """Recursively collect triangle/quad vertices from an LDraw .mpd or .dat file."""
    try:
        lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return None

    # Split MPD subfiles if present
    subfiles: Dict[str, List[str]] = {}
    order: List[str] = []
    cur: Optional[str] = None
    for raw in lines:
        s = raw.strip()
        if s.upper().startswith("0 FILE "):
            cur = s[7:].strip().lower()
            if cur not in subfiles:
                subfiles[cur] = []
                order.append(cur)
        else:
            if cur is None:
                cur = file_path.name.lower()
                subfiles[cur] = []
                order.append(cur)
            subfiles[cur].append(s)

    if not order:
        return None

    file_cache: Dict[str, List[str]] = {}

    def _load_external(ref: str) -> Optional[List[str]]:
        key = ref.replace("\\", "/").lower()
        if key in file_cache:
            return file_cache[key]
        for base in search_dirs:
            cand = base / key
            if cand.exists() and cand.is_file():
                try:
                    content = cand.read_text(encoding="utf-8", errors="ignore").splitlines()
                    file_cache[key] = content
                    return content
                except Exception:
                    return None
        file_cache[key] = []
        return None

    lo = np.array([1e9, 1e9, 1e9], dtype=np.float64)
    hi = np.array([-1e9, -1e9, -1e9], dtype=np.float64)
    found_any = False

    def _walk(cur_lines: List[str], R: np.ndarray, t: np.ndarray, depth: int) -> None:
        nonlocal lo, hi, found_any
        if depth > 6:
            return
        for s in cur_lines:
            if not s or s[0] not in ("1", "3", "4"):
                continue
            toks = s.split()
            code = toks[0]
            if code == "3" and len(toks) >= 11:
                try:
                    pts = np.array(
                        [
                            [float(toks[2]), float(toks[3]), float(toks[4])],
                            [float(toks[5]), float(toks[6]), float(toks[7])],
                            [float(toks[8]), float(toks[9]), float(toks[10])],
                        ],
                        dtype=np.float64,
                    )
                except ValueError:
                    continue
                w = (pts @ R.T) + t
                lo = np.minimum(lo, w.min(axis=0))
                hi = np.maximum(hi, w.max(axis=0))
                found_any = True
            elif code == "4" and len(toks) >= 14:
                try:
                    pts = np.array(
                        [
                            [float(toks[2]), float(toks[3]), float(toks[4])],
                            [float(toks[5]), float(toks[6]), float(toks[7])],
                            [float(toks[8]), float(toks[9]), float(toks[10])],
                            [float(toks[11]), float(toks[12]), float(toks[13])],
                        ],
                        dtype=np.float64,
                    )
                except ValueError:
                    continue
                w = (pts @ R.T) + t
                lo = np.minimum(lo, w.min(axis=0))
                hi = np.maximum(hi, w.max(axis=0))
                found_any = True
            elif code == "1" and len(toks) >= 15:
                try:
                    t_loc = np.array([float(toks[2]), float(toks[3]), float(toks[4])], dtype=np.float64)
                    R_loc = np.array(
                        [
                            [float(toks[5]), float(toks[6]), float(toks[7])],
                            [float(toks[8]), float(toks[9]), float(toks[10])],
                            [float(toks[11]), float(toks[12]), float(toks[13])],
                        ],
                        dtype=np.float64,
                    )
                except ValueError:
                    continue
                ref = " ".join(toks[14:]).strip().lower()
                new_t = R @ t_loc + t
                new_R = R @ R_loc
                if ref in subfiles:
                    _walk(subfiles[ref], new_R, new_t, depth + 1)
                else:
                    ext = _load_external(ref)
                    if ext:
                        _walk(ext, new_R, new_t, depth + 1)

    _walk(subfiles[order[0]], np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 0)
    if not found_any:
        return None

    # Convert LDU -> TCS mm: (0.4x, -0.4y, -0.4z)
    lo_mm = np.array([lo[0] * 0.4, -hi[1] * 0.4, -hi[2] * 0.4], dtype=np.float64)
    hi_mm = np.array([hi[0] * 0.4, -lo[1] * 0.4, -lo[2] * 0.4], dtype=np.float64)
    return LocalBox(center=(lo_mm + hi_mm) * 0.5, half_extents=np.maximum((hi_mm - lo_mm) * 0.5, 0.5))


def load_or_build_ldraw_bounds(
    catalog: PartCatalog,
    part_ids: Optional[List[str]] = None,
    cache_path: Optional[Path] = None,
) -> Dict[str, LocalBox]:
    """Load or build real millimeter AABBs for renderable LDraw parts."""
    cache_path = cache_path or (MODEL_CREATOR_ROOT / "data" / "preprocessed" / "ldraw_bounds_cache.json")
    raw_cache: Dict[str, List[float]] = {}
    if cache_path.exists():
        try:
            raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            raw_cache = {}

    # Build lookup map of LDraw part asset paths in web/public
    asset_map: Dict[str, Path] = {}
    for rel in ("catalog.json", "ldraw-vehicles/catalog.json"):
        cp = WEB_PUBLIC / rel
        if not cp.exists():
            continue
        for item in json.loads(cp.read_text(encoding="utf-8")):
            pid = str(item["id"]).lower()
            model_rel = item.get("model")
            if isinstance(model_rel, str) and pid not in asset_map:
                fp = WEB_PUBLIC / model_rel.lstrip("/")
                if fp.exists():
                    asset_map[pid] = fp

    search_dirs = [
        WEB_PUBLIC / "ldraw" / "parts",
        WEB_PUBLIC / "ldraw" / "p",
        WEB_PUBLIC / "ldraw",
        WEB_PUBLIC / "models" / "parts",
        WEB_PUBLIC / "ldraw-vehicles" / "parts",
    ]

    target_ids = part_ids if part_ids is not None else [pid for pid in asset_map if pid in catalog.parts]
    boxes: Dict[str, LocalBox] = {}
    dirty = False

    for pid in target_ids:
        if pid in raw_cache:
            boxes[pid] = LocalBox.from_list(raw_cache[pid])
            continue
        box: Optional[LocalBox] = None
        fp = asset_map.get(pid)
        if fp is not None and fp.suffix.lower() in (".mpd", ".dat", ".ldr"):
            box = _parse_ldraw_vertices_mm(fp, search_dirs)
        if box is None:
            ports = catalog.ports_for(pid)
            if ports:
                pts = np.array([p.position for p in ports], dtype=np.float64)
                lo = pts.min(axis=0) - 3.8
                hi = pts.max(axis=0) + 3.8
                box = LocalBox(center=(lo + hi) * 0.5, half_extents=(hi - lo) * 0.5)
            else:
                box = LocalBox(np.zeros(3), np.array([4.0, 4.0, 4.0]))
        boxes[pid] = box
        raw_cache[pid] = box.to_list()
        dirty = True

    if dirty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(raw_cache, indent=2), encoding="utf-8")
    return boxes
