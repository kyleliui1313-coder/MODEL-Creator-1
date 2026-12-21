"""Construct step-by-step contrastive pretraining samples & hard negatives from LDraw/TCS graphs.

Turns reconstructed Tier-1 community AssemblyGraphs into (TokenizedState, pos_action_idx,
target_port_idx, target_value) training tuples for the <10M AssemblyTransformer using
100% ID-agnostic 32-dim Geometry-Aware Part Features (enabling LDraw -> tcx-std transfer!).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from env.assembly_env import GoalSpec
from env.catalog import PART_GEOM_FEAT_DIM, PartCatalog
from env.geometry import Mate, PartInstance, free_ports, port_world
from env.macro_actions import ACTION_FEAT_DIM, MACRO_KIND_TO_IDX, MACRO_KINDS
from model.tokenizer import TokenizedState, tokenize_assembly


@dataclass
class PretrainSample:
    tok: TokenizedState
    pos_action_idx: int
    target_port_idx: int  # -1 if none matched in active frontier
    target_value: float
    model_id: str


def _infer_goal_from_graph(
    instances: Sequence[PartInstance],
    bbox_mm: Sequence[float],
    catalog: PartCatalog,
) -> Tuple[GoalSpec, float, float]:
    """Infer approximate GoalSpec (wheelbase, track, vehicle type) from raw 3D part cloud."""
    wheels = [
        i
        for i in instances
        if (s := catalog.parts.get(i.part_id)) is not None and s.canonical_category in ("wheel", "tire")
    ]
    pts = np.array([i.position for i in instances], dtype=np.float64)
    center = pts.mean(axis=0)

    # Identify longitudinal axis (largest horizontal span) -> align to X for canonical GoalSpec
    ext = pts.max(axis=0) - pts.min(axis=0)
    wb_mm = max(64.0, min(144.0, float(max(ext[0], ext[2])) * 0.65))
    track_mm = max(40.0, min(80.0, float(min(ext[0], ext[2])) * 0.75))
    if len(wheels) >= 2:
        wpts = np.array([w.position for w in wheels], dtype=np.float64)
        wext = wpts.max(axis=0) - wpts.min(axis=0)
        wb_mm = max(48.0, min(144.0, float(max(wext[0], wext[2]))))
        track_mm = max(32.0, min(88.0, float(min(wext[0], wext[2]))))

    wb_l = max(6, min(14, int(round(wb_mm / 8.0))))
    tw_l = max(5, min(9, int(round(track_mm / 8.0)) | 1))
    vtype = "offroad" if ext[1] > 65.0 else ("kart" if wb_l <= 8 else "gt")
    goal = GoalSpec(
        vehicle_type=vtype,
        wheelbase_l=wb_l,
        track_width_l=tw_l,
        chassis_height_l=3,
        drive_mode="gear_rear" if any(
            (s := catalog.parts.get(i.part_id)) is not None and s.canonical_category == "gear" for i in instances
        ) else "freewheel",
    )
    return goal, wb_mm, track_mm


def _canonicalize_instances(instances: Sequence[PartInstance], mirror_z: bool = False) -> List[PartInstance]:
    """Center model horizontally at X=0, Z=0 and shift bottom to Y >= 8 mm (optional Z mirror)."""
    pts = np.array([i.position for i in instances], dtype=np.float64)
    cx = float((pts[:, 0].min() + pts[:, 0].max()) * 0.5)
    cz = float((pts[:, 2].min() + pts[:, 2].max()) * 0.5)
    min_y = float(pts[:, 1].min())
    out: List[PartInstance] = []
    for inst in instances:
        x = inst.position[0] - cx
        y = inst.position[1] - min_y + 8.0
        z = inst.position[2] - cz
        if mirror_z:
            z = -z
        out.append(
            PartInstance(
                id=inst.id,
                part_id=inst.part_id,
                position=(round(x, 4), round(y, 4), round(z, 4)),
                rotation=inst.rotation,
                color=inst.color,
                visible=inst.visible,
            )
        )
    return out


def _category_to_macro_kind(canon_cat: str) -> str:
    if canon_cat in ("beam", "frame"):
        return "ADD_SYMMETRIC_SIDE_BEAM"
    if canon_cat == "axle":
        return "BRIDGE_CROSS_AXLE"
    if canon_cat == "gear":
        return "INSTALL_GEAR_INPUT"
    if canon_cat in ("wheel", "tire"):
        return "MOUNT_AXLE_WHEEL_SET"
    if canon_cat == "body":
        return "MOUNT_SYMMETRIC_SIDE_PANELS"
    if canon_cat == "suspension":
        return "MOUNT_ROLLBAR"
    return "BRIDGE_CROSS_AXLE"


def _encode_atomic_action_vec(
    part_id: str,
    target_xyz: Tuple[float, float, float],
    closes_loop: bool,
    catalog: PartCatalog,
    wb_mm: float,
    track_mm: float,
) -> np.ndarray:
    """Encode an atomic LDraw/TCS part placement into the EXACT same 58-dim ACTION_FEAT_DIM space."""
    vec = np.zeros(ACTION_FEAT_DIM, dtype=np.float32)
    spec = catalog.parts.get(part_id)
    canon = spec.canonical_category if spec is not None else "other"
    mkind = _category_to_macro_kind(canon)
    vec[MACRO_KIND_TO_IDX[mkind]] = 1.0
    offset = len(MACRO_KINDS)
    if spec is not None:
        vec[offset : offset + PART_GEOM_FEAT_DIM] = spec.geom_features

    tail = offset + PART_GEOM_FEAT_DIM
    fx = wb_mm * 0.5
    rx = -wb_mm * 0.5
    gx = rx + 16.0
    tx, ty, tz = target_xyz
    near_wheel = min(abs(tx - fx), abs(tx - rx)) <= 12.0
    vec[tail + 0] = tx / 100.0
    vec[tail + 1] = ty / 100.0
    vec[tail + 2] = tz / 100.0
    vec[tail + 3] = 1.0 / 16.0
    vec[tail + 4] = 1.0 if closes_loop else 0.0
    vec[tail + 5] = 1.0 if near_wheel else 0.0
    vec[tail + 6] = (tx - fx) / 40.0
    vec[tail + 7] = (tx - rx) / 40.0
    vec[tail + 8] = (tx - gx) / 40.0
    vec[tail + 9] = 1.0 if abs(tx - fx) < 4.0 else 0.0
    vec[tail + 10] = 1.0 if abs(tx - rx) < 4.0 else 0.0
    vec[tail + 11] = 1.0 if abs(tx - gx) < 4.0 else 0.0
    vec[tail + 12] = abs(tz) / max(track_mm * 0.5, 16.0)
    vec[tail + 13] = 1.0
    return vec


def _connected_build_order(
    instances: Sequence[PartInstance],
    connections: Sequence[Mate],
    step_indices: Dict[str, int],
    catalog: PartCatalog,
) -> List[str]:
    """Compute a connected build sequence honoring original LDraw 0 STEP ordering."""
    adj: Dict[str, set[str]] = {i.id: set() for i in instances}
    for m in connections:
        if m.a.instance_id in adj and m.b.instance_id in adj:
            adj[m.a.instance_id].add(m.b.instance_id)
            adj[m.b.instance_id].add(m.a.instance_id)

    # Start from the earliest-step high-degree structural part
    def _seed_key(inst: PartInstance) -> Tuple[int, int, int]:
        spec = catalog.parts.get(inst.part_id)
        is_fastener = 1 if (spec is not None and spec.is_foldable_fastener) else 0
        return (is_fastener, step_indices.get(inst.id, 0), -len(adj[inst.id]))

    seed = min(instances, key=_seed_key).id
    placed: List[str] = [seed]
    placed_set: set[str] = {seed}
    frontier: set[str] = set(adj[seed])

    while frontier:
        # Pick earliest-step connected neighbor (tie-break by fastener first so pins attach cleanly)
        nxt = min(
            frontier,
            key=lambda iid: (step_indices.get(iid, 0), -len(adj[iid] & placed_set), iid),
        )
        frontier.remove(nxt)
        placed.append(nxt)
        placed_set.add(nxt)
        for nb in adj[nxt]:
            if nb not in placed_set:
                frontier.add(nb)
    return placed


def extract_samples_from_graph_file(
    graph_path: Path,
    catalog: PartCatalog,
    rng: np.random.Generator,
    max_samples_per_model: int = 16,
    n_negatives: int = 11,
    mirror_aug: bool = False,
) -> List[PretrainSample]:
    """Extract contrastive next-part + pointer pretraining samples from one AssemblyGraph JSON."""
    raw = json.loads(graph_path.read_text(encoding="utf-8"))
    raw_insts = [PartInstance.from_tcs_dict(i) for i in raw["instances"]]
    step_indices = {str(i["id"]): int(i.get("stepIndex", idx)) for idx, i in enumerate(raw["instances"])}
    conns = [Mate.from_tcs_dict(m) for m in raw["connections"]]
    if len(raw_insts) < 12 or len(conns) < 10:
        return []

    insts = _canonicalize_instances(raw_insts, mirror_z=mirror_aug)
    by_id = {i.id: i for i in insts}
    goal, wb_mm, track_mm = _infer_goal_from_graph(insts, raw.get("bboxMm", [100, 40, 60]), catalog)
    order = _connected_build_order(insts, conns, step_indices, catalog)
    if len(order) < 12:
        return []

    # Adjacency for neighbor/closure queries
    adj: Dict[str, set[str]] = {i.id: set() for i in insts}
    for m in conns:
        if m.a.instance_id in adj and m.b.instance_id in adj:
            adj[m.a.instance_id].add(m.b.instance_id)
            adj[m.b.instance_id].add(m.a.instance_id)

    # Identify structural (non-fastener) steps after initial core (k >= 5)
    structural_steps = [
        k
        for k in range(5, len(order))
        if (s := catalog.parts.get(by_id[order[k]].part_id)) is not None and not s.is_foldable_fastener
    ]
    if not structural_steps:
        return []
    if len(structural_steps) > max_samples_per_model:
        chosen_idx = np.linspace(0, len(structural_steps) - 1, max_samples_per_model, dtype=int)
        structural_steps = [structural_steps[int(i)] for i in chosen_idx]

    # Pool of catalog parts for hard-negative part swaps (both LDraw + tcx-std same/other categories!)
    pool_by_cat: Dict[str, List[str]] = {}
    all_struct_pids: List[str] = []
    for pid, spec in catalog.parts.items():
        if not spec.is_foldable_fastener:
            pool_by_cat.setdefault(spec.canonical_category, []).append(pid)
            all_struct_pids.append(pid)

    samples: List[PretrainSample] = []
    model_id = str(raw.get("modelId", graph_path.stem))

    for k in structural_steps:
        prefix_ids = set(order[:k])
        prefix_insts = [by_id[iid] for iid in order[:k]]
        prefix_conns = [m for m in conns if m.a.instance_id in prefix_ids and m.b.instance_id in prefix_ids]
        next_inst = by_id[order[k]]
        next_spec = catalog.parts.get(next_inst.part_id)
        if next_spec is None:
            continue

        # Check if next_inst closes a loop (connects to >=2 existing parts directly or via pins)
        direct_nbs = adj[next_inst.id] & prefix_ids
        closes_loop = len(direct_nbs) >= 2

        # Tokenize partial state S_t (without actions first)
        stage_idx = min(3, int(4 * k / len(order)))
        tok = tokenize_assembly(
            instances=prefix_insts,
            connections=prefix_conns,
            goal=goal,
            stage_idx=stage_idx,
            step_idx=k,
            legal_actions=[],
            catalog=catalog,
            fold_fasteners=True,
            max_port_tokens=96,
        )
        if tok.part_token_count == 0 or tok.port_token_count == 0:
            continue

        # Find closest active frontier port token to next_inst's true attachment position
        port_coords_mm = tok.token_coords[1 + tok.part_token_count :] * 100.0
        next_pos = np.array(next_inst.position, dtype=np.float32)
        dists = np.linalg.norm(port_coords_mm - next_pos[None, :], axis=-1)
        target_port_idx = int(np.argmin(dists)) if len(dists) > 0 else -1

        # Build Positive action vector
        pos_vec = _encode_atomic_action_vec(
            next_inst.part_id, next_inst.position, closes_loop, catalog, wb_mm, track_mm
        )

        # Build Hard Negative action vectors:
        #   - ~40% wrong-location (same part placed at a different distant active frontier port)
        #   - ~40% wrong-part same-category (e.g. shorter/longer beam at same XYZ)
        #   - ~20% wrong-category part at same or random frontier port
        neg_vecs: List[np.ndarray] = []
        same_cat_pool = [p for p in pool_by_cat.get(next_spec.canonical_category, []) if p != next_inst.part_id]
        far_ports = [int(i) for i in np.argsort(-dists)[: min(12, len(dists))] if dists[i] > 12.0]

        for n_i in range(n_negatives):
            if n_i < 4 and far_ports:
                # Hard negative 1: right part, wrong frontier port location
                fp_i = far_ports[int(rng.integers(0, len(far_ports)))]
                bad_xyz = tuple(float(v) for v in port_coords_mm[fp_i])
                neg_vecs.append(
                    _encode_atomic_action_vec(next_inst.part_id, bad_xyz, False, catalog, wb_mm, track_mm)
                )
            elif n_i < 8 and same_cat_pool:
                # Hard negative 2: wrong part of same functional category (e.g. wrong beam length!)
                bad_pid = same_cat_pool[int(rng.integers(0, len(same_cat_pool)))]
                neg_vecs.append(
                    _encode_atomic_action_vec(bad_pid, next_inst.position, closes_loop, catalog, wb_mm, track_mm)
                )
            else:
                # Hard negative 3: wrong part category + shifted coordinates
                bad_pid = all_struct_pids[int(rng.integers(0, len(all_struct_pids)))]
                jitter = rng.uniform(-32.0, 32.0, size=3)
                bad_xyz = (
                    float(next_inst.position[0] + jitter[0]),
                    float(next_inst.position[1] + jitter[1] * 0.3),
                    float(next_inst.position[2] + jitter[2]),
                )
                neg_vecs.append(
                    _encode_atomic_action_vec(bad_pid, bad_xyz, False, catalog, wb_mm, track_mm)
                )

        # Shuffle positive among negatives so position never leaks
        all_vecs = [pos_vec] + neg_vecs
        perm = rng.permutation(len(all_vecs))
        pos_idx = int(np.where(perm == 0)[0][0])
        tok.action_feats = np.stack([all_vecs[int(i)] for i in perm], axis=0)

        # Structural quality / completion value target in [0.5, 0.95]
        val_target = float(0.55 + 0.40 * (k / len(order)))
        samples.append(
            PretrainSample(
                tok=tok,
                pos_action_idx=pos_idx,
                target_port_idx=target_port_idx,
                target_value=val_target,
                model_id=model_id,
            )
        )
    return samples
