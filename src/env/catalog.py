"""Unified part catalog and Geometry-Aware Part Feature encoder for tcx-std and LDraw."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .geometry import ConnectionPort

# Canonical functional categories (shared across tcx-std and LDraw)
PART_CATEGORIES = [
    "beam",
    "frame",
    "pin",
    "axle",
    "bush",
    "connector",
    "gear",
    "wheel",
    "tire",
    "suspension",
    "body",
    "other",
]
CATEGORY_TO_IDX = {c: i for i, c in enumerate(PART_CATEGORIES)}

PORT_KIND_BUCKETS = [
    "pin-hole",
    "axle-hole",
    "pin",
    "axle",
    "rim",
    "tire",
    "stud",
    "stud-hole",
    "other",
]
PORT_KIND_TO_IDX = {k: i for i, k in enumerate(PORT_KIND_BUCKETS)}

# Fixed-size Geometry-Aware Part Feature dimension:
# 12 category one-hot + 9 normalized port-kind counts + 3 port bbox extent (in L)
# + 3 port centroid (in L) + 3 port principal axis flags + 2 flags (foldable, symmetric) = 32
PART_GEOM_FEAT_DIM = 32


@dataclass(frozen=True)
class PartSpec:
    id: str
    name: str
    category: str
    canonical_category: str
    source_type: str
    model_path: Optional[str]
    ports: Tuple[ConnectionPort, ...]
    ports_by_id: Mapping[str, ConnectionPort]
    geom_features: np.ndarray  # shape (PART_GEOM_FEAT_DIM,), float32
    is_foldable_fastener: bool


def infer_canonical_category(part_id: str, raw_category: str, ports: Sequence[ConnectionPort]) -> str:
    pid = part_id.lower()
    cat = raw_category.lower()
    if pid.startswith("tcx-std-fr-") or "框架" in raw_category or "frame" in cat:
        return "frame"
    if pid.startswith("tcx-std-bm") or "梁" in raw_category or "beam" in cat or "liftarm" in cat:
        return "beam"
    if pid.startswith("tcx-std-pn-") or ("销" in raw_category and "轴" not in raw_category) or "pin" in cat:
        return "pin"
    if pid.startswith("tcx-std-ax-") or "axle" in cat:
        return "axle"
    if pid.startswith("tcx-std-bs-") or "cap" in pid or "bush" in cat:
        return "bush"
    if pid.startswith("tcx-std-gr-") or "齿轮" in raw_category or "gear" in cat:
        return "gear"
    if pid.startswith("tcx-std-wh-") or any(p.kind == "rim" for p in ports):
        return "wheel"
    if pid.startswith("tcx-std-tr-") or any(p.kind == "tire" for p in ports):
        return "tire"
    if pid.startswith("tcx-std-su-") or "悬挂" in raw_category:
        return "suspension"
    if pid.startswith("tcx-std-bd-") or "外观" in raw_category or "panel" in cat or "wing" in cat:
        return "body"
    if pid.startswith("tcx-std-cn-") or "连接" in raw_category or "connector" in cat:
        return "connector"
    kinds = {p.kind for p in ports}
    if kinds == {"pin"} or kinds == {"pin", "axle"}:
        return "pin"
    if kinds == {"axle"}:
        return "axle"
    if "pin-hole" in kinds and len(ports) >= 4:
        return "beam"
    return "other"


def compute_part_geom_features(
    canonical_category: str,
    ports: Sequence[ConnectionPort],
    is_foldable: bool,
) -> np.ndarray:
    """Compute ID-agnostic geometric & port-distribution feature vector (dim=32)."""
    feat = np.zeros(PART_GEOM_FEAT_DIM, dtype=np.float32)
    # 0..11: category one-hot
    feat[CATEGORY_TO_IDX.get(canonical_category, CATEGORY_TO_IDX["other"])] = 1.0

    # Deduplicate through-holes by occupancy group for counts & spatial stats
    seen_groups = set()
    unique_ports: List[ConnectionPort] = []
    for p in ports:
        if p.group not in seen_groups:
            seen_groups.add(p.group)
            unique_ports.append(p)

    # 12..20: log1p port counts by kind
    for p in unique_ports:
        idx = PORT_KIND_TO_IDX.get(p.kind, PORT_KIND_TO_IDX["other"])
        feat[12 + idx] += 1.0
    feat[12:21] = np.log1p(feat[12:21]) / 3.0

    # 21..26: port cloud extent and centroid in L units (8 mm), scaled by /16
    if unique_ports:
        pts = np.array([p.position for p in unique_ports], dtype=np.float32) / 8.0
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        extent = hi - lo
        center = (hi + lo) * 0.5
        feat[21:24] = np.clip(extent / 16.0, 0.0, 2.0)
        feat[24:27] = np.clip(center / 16.0, -2.0, 2.0)

        # 27..29: fraction of port normals aligned with X, Y, Z axes
        norms = np.abs(np.array([p.normal for p in unique_ports], dtype=np.float32))
        feat[27:30] = norms.mean(axis=0)

    # 30..31: flags
    feat[30] = 1.0 if is_foldable else 0.0
    # Approximate mirror symmetry about local XY or YZ plane
    if unique_ports:
        pts = np.array([p.position for p in unique_ports], dtype=np.float32)
        feat[31] = 1.0 if float(np.max(np.abs(pts.mean(axis=0)))) < 0.5 else 0.0
    return feat


class PartCatalog:
    """Unified read-only catalog loading tcx-std (and optionally LDraw) from ToyCreatorStudio."""

    def __init__(
        self,
        studio_root: Optional[Path] = None,
        include_ldraw: bool = False,
        whitelist_path: Optional[Path] = None,
    ) -> None:
        if studio_root is None:
            # model-creator/src/env/catalog.py -> ToyCreatorStudio
            studio_root = Path(__file__).resolve().parents[3]
        self.studio_root = Path(studio_root)
        self.web_root = self.studio_root / "web"
        self.parts: Dict[str, PartSpec] = {}
        self.ports_lookup: Dict[str, Dict[str, ConnectionPort]] = {}
        self.whitelist_stages: Dict[str, List[str]] = {}
        self.foldable_fasteners: set[str] = set()

        wl_file = whitelist_path or (Path(__file__).resolve().parents[2] / "configs" / "v1_parts_whitelist.json")
        if wl_file.exists():
            wl = json.loads(wl_file.read_text(encoding="utf-8"))
            self.whitelist_stages = {k: list(v) for k, v in wl.get("stages", {}).items()}
            self.foldable_fasteners = set(wl.get("foldableFasteners", []))

        self._load_tcx_std()
        self._load_appearance_packs()
        if include_ldraw:
            self._load_tcs_dumped_ports()
            self._load_ldraw_vehicles()

    def _register_part(
        self,
        part_id: str,
        name: str,
        raw_category: str,
        source_type: str,
        model_path: Optional[str],
        raw_ports: Sequence[Mapping[str, object]],
    ) -> None:
        ports = tuple(ConnectionPort.from_dict(p) for p in raw_ports)
        ports_by_id = {p.id: p for p in ports}
        canon = infer_canonical_category(part_id, raw_category, ports)
        foldable = part_id in self.foldable_fasteners or canon in ("pin", "bush")
        geom = compute_part_geom_features(canon, ports, foldable)
        spec = PartSpec(
            id=part_id,
            name=name,
            category=raw_category,
            canonical_category=canon,
            source_type=source_type,
            model_path=model_path,
            ports=ports,
            ports_by_id=ports_by_id,
            geom_features=geom,
            is_foldable_fastener=foldable,
        )
        self.parts[part_id] = spec
        self.ports_lookup[part_id] = ports_by_id

    def _load_tcx_std(self) -> None:
        cat_path = self.web_root / "public" / "tcx-std" / "catalog.json"
        conn_path = self.web_root / "src" / "tcx-std-connections.json"
        catalog = json.loads(cat_path.read_text(encoding="utf-8"))
        connections = json.loads(conn_path.read_text(encoding="utf-8"))
        for item in catalog:
            pid = str(item["id"])
            raw_ports = connections.get(pid, [])
            if not raw_ports:
                continue
            model_rel = item.get("model")
            abs_model: Optional[str] = None
            if isinstance(model_rel, str):
                abs_model = str(self.web_root / "public" / model_rel.lstrip("/"))
            self._register_part(
                part_id=pid,
                name=str(item.get("name", pid)),
                raw_category=str(item.get("category", "")),
                source_type="self",
                model_path=abs_model,
                raw_ports=raw_ports,
            )

    def _load_appearance_packs(self) -> None:
        for pack in ("appearance-1", "appearance-2"):
            conn_path = self.web_root / "src" / f"{pack}-connections.json"
            cat_path = self.web_root / "public" / pack / "catalog.json"
            if not conn_path.exists():
                continue
            connections = json.loads(conn_path.read_text(encoding="utf-8"))
            meta: Dict[str, Mapping[str, object]] = {}
            if cat_path.exists():
                for item in json.loads(cat_path.read_text(encoding="utf-8")):
                    meta[str(item["id"])] = item
            for pid, raw_ports in connections.items():
                if pid in self.parts or not raw_ports:
                    continue
                item = meta.get(pid, {})
                model_rel = item.get("model")
                abs_model = (
                    str(self.web_root / "public" / model_rel.lstrip("/"))
                    if isinstance(model_rel, str)
                    else None
                )
                self._register_part(
                    part_id=pid,
                    name=str(item.get("name", pid)),
                    raw_category="外观",
                    source_type="appearance",
                    model_path=abs_model,
                    raw_ports=raw_ports,
                )

    def _load_tcs_dumped_ports(self) -> None:
        dumped_path = Path(__file__).resolve().parents[2] / "data" / "preprocessed" / "tcs_all_ports.json"
        if not dumped_path.exists():
            return
        dumped = json.loads(dumped_path.read_text(encoding="utf-8"))
        for pid, raw_ports in dumped.items():
            if pid in self.parts or not raw_ports:
                continue
            self._register_part(
                part_id=pid,
                name=pid,
                raw_category="",
                source_type="ldraw",
                model_path=None,
                raw_ports=raw_ports,
            )

    def _load_ldraw_vehicles(self) -> None:
        cat_path = self.web_root / "public" / "ldraw-vehicles" / "catalog.json"
        ports_path = self.web_root / "src" / "ldraw-vehicle-ports.json"
        shadow_path = self.web_root / "public" / "licenses" / "vehicle-shadow" / "adapted-connectors.json"
        meta_by_id: Dict[str, Mapping[str, object]] = {}
        if cat_path.exists():
            for item in json.loads(cat_path.read_text(encoding="utf-8")):
                meta_by_id[str(item["id"])] = item
        port_maps: List[Dict[str, List[Mapping[str, object]]]] = []
        if ports_path.exists():
            port_maps.append(json.loads(ports_path.read_text(encoding="utf-8")))
        if shadow_path.exists():
            port_maps.append(json.loads(shadow_path.read_text(encoding="utf-8")))
        for pmap in port_maps:
            for pid, raw_ports in pmap.items():
                if pid in self.parts or not raw_ports:
                    continue
                item = meta_by_id.get(pid, {})
                expanded: List[Mapping[str, object]] = []
                for idx, entry in enumerate(raw_ports):
                    if isinstance(entry, dict):
                        expanded.append(entry)
                    elif isinstance(entry, list) and len(entry) >= 5:
                        # Compact VehicleSocket format from web/src/connection-catalog.ts:
                        # [kind, position, normal, up, depth]
                        kind, pos, normal, up, depth = entry[0], entry[1], entry[2], entry[3], entry[4]
                        group = f"ldv-{idx}"
                        signs = (1, -1) if depth else (1,)
                        for sign in signs:
                            expanded.append(
                                {
                                    "id": f"{group}-{'a' if sign == 1 else 'b'}",
                                    "group": group,
                                    "kind": kind,
                                    "position": pos,
                                    "normal": [float(v) * sign for v in normal],
                                    "up": up,
                                    "depth": float(depth),
                                }
                            )
                if not expanded:
                    continue
                self._register_part(
                    part_id=pid,
                    name=str(item.get("name", pid)),
                    raw_category=str(item.get("category", "")),
                    source_type="ldraw",
                    model_path=None,
                    raw_ports=expanded,
                )

    def get(self, part_id: str) -> PartSpec:
        return self.parts[part_id]

    def ports_for(self, part_id: str) -> Tuple[ConnectionPort, ...]:
        spec = self.parts.get(part_id)
        return spec.ports if spec is not None else ()

    def stage_parts(self, stage: str) -> List[str]:
        return [pid for pid in self.whitelist_stages.get(stage, []) if pid in self.parts]
