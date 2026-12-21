"""Batch LDraw OMR + TCS assembly dataset builder and Tier-1/Tier-2 quality filter.

Scans local community .mpd models in research/tcs-vehicle-survey/parts-audit/models/
and verified toycreator-assembly JSONs, reconstructs full Mate graphs (including axial slide),
filters into Tier-1 (high-quality connected models) and Tier-2, and saves compact JSON graphs.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from env.catalog import PartCatalog
from env.geometry import Mate, PartInstance, assembly_connectivity
from .ldraw_parser import LDrawStepPart, parse_mpd_file, reconstruct_mates

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]
STUDIO_ROOT = MODEL_CREATOR_ROOT.parent


@dataclass
class ModelSummary:
    model_id: str
    source_path: str
    source_kind: str  # "ldraw_mpd" | "tcs_json"
    tier: str  # "tier1" | "tier2" | "rejected"
    part_count: int
    mate_count: int
    step_count: int
    port_coverage: float
    largest_comp_ratio: float
    technic_ratio: float
    bbox_mm: Tuple[float, float, float]
    graph_file: Optional[str] = None


def _compute_technic_ratio(instances: List[PartInstance], catalog: PartCatalog) -> float:
    if not instances:
        return 0.0
    tech_cats = {"beam", "frame", "pin", "axle", "bush", "connector", "gear", "wheel", "tire", "suspension"}
    hits = 0
    for inst in instances:
        spec = catalog.parts.get(inst.part_id)
        if spec is not None and spec.canonical_category in tech_cats:
            hits += 1
    return hits / len(instances)


def _compute_bbox_mm(instances: List[PartInstance]) -> Tuple[float, float, float]:
    if not instances:
        return (0.0, 0.0, 0.0)
    pts = np.array([i.position for i in instances], dtype=np.float64)
    ext = pts.max(axis=0) - pts.min(axis=0)
    return (round(float(ext[0]), 1), round(float(ext[1]), 1), round(float(ext[2]), 1))


def _save_graph_file(
    out_path: Path,
    model_id: str,
    source_kind: str,
    parts: List[LDrawStepPart],
    connections: List[Mate],
    bbox_mm: Tuple[float, float, float],
    technic_ratio: float,
) -> None:
    payload = {
        "modelId": model_id,
        "sourceKind": source_kind,
        "bboxMm": list(bbox_mm),
        "technicRatio": round(technic_ratio, 4),
        "instances": [
            {
                **p.instance.to_tcs_dict(),
                "stepIndex": p.step_index,
            }
            for p in parts
        ],
        "connections": [m.to_tcs_dict() for m in connections],
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")


def build_dataset(
    out_dir: Optional[Path] = None,
    max_parts_tier1: int = 350,
    min_parts_tier1: int = 20,
) -> Dict[str, Any]:
    out_dir = out_dir or (MODEL_CREATOR_ROOT / "data" / "ldraw_graphs")
    tier1_dir = out_dir / "tier1"
    tier2_dir = out_dir / "tier2"
    tier1_dir.mkdir(parents=True, exist_ok=True)
    tier2_dir.mkdir(parents=True, exist_ok=True)

    catalog = PartCatalog(include_ldraw=True)
    print(f"[Dataset] Loaded unified catalog: {len(catalog.parts)} parts")

    # 1. Gather unique LDraw OMR .mpd files
    mpd_sources: List[Tuple[str, Path]] = []
    seen_ids: set[str] = set()
    search_dirs = [
        STUDIO_ROOT / "research" / "tcs-vehicle-survey" / "parts-audit" / "models",
        STUDIO_ROOT / "artifacts" / "ldraw-motorcycles" / "models",
    ]
    for sdir in search_dirs:
        if not sdir.exists():
            continue
        for p in sorted(sdir.glob("*.mpd")):
            mid = p.stem.lower()
            if mid in seen_ids:
                continue
            seen_ids.add(mid)
            mpd_sources.append((mid, p))

    # Also include car-42046 reference if not already present
    ref_42046 = STUDIO_ROOT / "web" / "public" / "car-42046" / "reference.mpd"
    if ref_42046.exists() and "42046-1_0" not in seen_ids:
        mpd_sources.append(("42046-ref", ref_42046))

    # 2. Gather curated local TCS v2 assembly JSONs
    tcs_candidates = [
        STUDIO_ROOT / "web" / "public" / "tcx-f1r" / "f1r-self.json",
        STUDIO_ROOT / "web" / "public" / "tcx-gt-lm" / "gt-lm-self.json",
        STUDIO_ROOT / "web" / "public" / "tcx-erover" / "erover.json",
        STUDIO_ROOT / "web" / "public" / "f1r-power" / "F1-R-A.json",
        STUDIO_ROOT / "web" / "public" / "f1r-power" / "F1-R-B.json",
        STUDIO_ROOT / "web" / "public" / "tcx-r01-kit" / "TCX-R01-kit.toycreator.json",
        STUDIO_ROOT / "web" / "public" / "replica-8208" / "motorcycle.json",
        STUDIO_ROOT / "artifacts" / "tcx-std-v2-showcase" / "gt-racer" / "assembly.json",
        STUDIO_ROOT / "artifacts" / "tcx-std-v2-showcase" / "offroad-pickup" / "assembly.json",
        STUDIO_ROOT / "artifacts" / "community-cars-showcase" / "community-baja" / "assembly.json",
        STUDIO_ROOT / "artifacts" / "community-cars-showcase" / "community-gt" / "assembly.json",
        STUDIO_ROOT / "artifacts" / "replica-8826" / "motorcycle.json",
    ]

    summaries: List[ModelSummary] = []
    t0 = time.perf_counter()

    # Process LDraw OMR .mpd models
    for idx, (mid, mpd_path) in enumerate(mpd_sources, start=1):
        try:
            _, parts = parse_mpd_file(mpd_path)
            if len(parts) < 10 or len(parts) > 1200:
                summaries.append(
                    ModelSummary(
                        mid, str(mpd_path.relative_to(STUDIO_ROOT)), "ldraw_mpd", "rejected",
                        len(parts), 0, 0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)
                    )
                )
                continue
            g = reconstruct_mates(parts, catalog, dist_tol_mm=0.25)
            insts = [p.instance for p in g.parts]
            tech_r = _compute_technic_ratio(insts, catalog)
            bbox = _compute_bbox_mm(insts)

            if (
                min_parts_tier1 <= len(insts) <= max_parts_tier1
                and g.port_coverage >= 0.85
                and g.largest_component_ratio >= 0.80
                and len(g.connections) >= max(15, int(len(insts) * 0.65))
            ):
                tier = "tier1"
                gfile = tier1_dir / f"ldraw_{mid}.json"
                _save_graph_file(gfile, f"ldraw_{mid}", "ldraw_mpd", g.parts, g.connections, bbox, tech_r)
                rel_g = str(gfile.relative_to(out_dir))
            elif len(insts) >= 15 and g.port_coverage >= 0.60 and g.largest_component_ratio >= 0.55:
                tier = "tier2"
                gfile = tier2_dir / f"ldraw_{mid}.json"
                _save_graph_file(gfile, f"ldraw_{mid}", "ldraw_mpd", g.parts, g.connections, bbox, tech_r)
                rel_g = str(gfile.relative_to(out_dir))
            else:
                tier = "rejected"
                rel_g = None

            summaries.append(
                ModelSummary(
                    f"ldraw_{mid}",
                    str(mpd_path.relative_to(STUDIO_ROOT)),
                    "ldraw_mpd",
                    tier,
                    len(insts),
                    len(g.connections),
                    g.step_count,
                    round(g.port_coverage, 4),
                    round(g.largest_component_ratio, 4),
                    round(tech_r, 4),
                    bbox,
                    rel_g,
                )
            )
        except Exception:
            continue

    # Process curated TCS v2 JSON models (already have ground-truth Mate graphs!)
    for jp in tcs_candidates:
        if not jp.exists():
            continue
        try:
            doc = json.loads(jp.read_text(encoding="utf-8"))
            if doc.get("format") != "toycreator-assembly":
                continue
            insts = [PartInstance.from_tcs_dict(i) for i in doc["instances"]]
            conns = [Mate.from_tcs_dict(m) for m in doc["connections"]]
            covered = sum(1 for i in insts if i.part_id in catalog.ports_lookup) / max(len(insts), 1)
            groups, _ = assembly_connectivity(insts, conns)
            lcr = len(groups[0]) / max(len(insts), 1) if groups else 0.0
            tech_r = _compute_technic_ratio(insts, catalog)
            bbox = _compute_bbox_mm(insts)
            mid = f"tcs_{jp.parent.name}_{jp.stem}".lower().replace(" ", "_")
            parts = [LDrawStepPart(instance=inst, step_index=i, submodel="root") for i, inst in enumerate(insts)]
            tier = "tier1" if (covered >= 0.85 and lcr >= 0.85 and len(conns) >= 15) else "tier2"
            gfile = (tier1_dir if tier == "tier1" else tier2_dir) / f"{mid}.json"
            _save_graph_file(gfile, mid, "tcs_json", parts, conns, bbox, tech_r)
            summaries.append(
                ModelSummary(
                    mid,
                    str(jp.relative_to(STUDIO_ROOT)),
                    "tcs_json",
                    tier,
                    len(insts),
                    len(conns),
                    len(insts),
                    round(covered, 4),
                    round(lcr, 4),
                    round(tech_r, 4),
                    bbox,
                    str(gfile.relative_to(out_dir)),
                )
            )
        except Exception:
            continue

    tier1 = [s for s in summaries if s.tier == "tier1"]
    tier2 = [s for s in summaries if s.tier == "tier2"]
    rej = [s for s in summaries if s.tier == "rejected"]
    tier1_technic = [s for s in tier1 if s.technic_ratio >= 0.45]

    index = {
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsedSec": round(time.perf_counter() - t0, 2),
        "counts": {
            "totalScanned": len(summaries),
            "tier1": len(tier1),
            "tier1Technic": len(tier1_technic),
            "tier2": len(tier2),
            "rejected": len(rej),
            "tier1TotalParts": sum(s.part_count for s in tier1),
            "tier1TotalMates": sum(s.mate_count for s in tier1),
        },
        "models": [asdict(s) for s in summaries],
    }
    (out_dir / "dataset_index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Dataset Built] scanned={len(summaries)} in {index['elapsedSec']}s | "
        f"Tier-1={len(tier1)} (Technic-rich={len(tier1_technic)}, parts={index['counts']['tier1TotalParts']}, "
        f"mates={index['counts']['tier1TotalMates']}) | Tier-2={len(tier2)} | Rejected={len(rej)}"
    )
    return index


if __name__ == "__main__":
    build_dataset()
