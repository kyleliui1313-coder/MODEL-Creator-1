"""State & Action Tokenizer (Translator-1) with 100-part Token Compression.

Applies three compression techniques so a 100-part Technic vehicle fits comfortably
within <= 180 Transformer tokens:
  1. Pin Folding: collapses pure fasteners/bushes into structural Mate edges.
  2. Group Merging: merges top/bottom faces of a through-hole into 1 Port Token.
  3. Active Frontier Cap: keeps the top-M most relevant free ports for the stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from env.assembly_env import (
    STAGE_TO_IDX,
    STAGES,
    VEHICLE_TYPE_TO_IDX,
    VEHICLE_TYPES,
    EnvState,
    GoalSpec,
)
from env.catalog import (
    PART_GEOM_FEAT_DIM,
    PORT_KIND_BUCKETS,
    PORT_KIND_TO_IDX,
    PartCatalog,
)
from env.geometry import (
    ConnectionPort,
    Mate,
    PartInstance,
    euler_xyz_to_quat,
    free_ports,
    port_world,
    quat_to_mat3,
)
from env.macro_actions import ACTION_FEAT_DIM, MacroAction

GOAL_FEAT_DIM = len(VEHICLE_TYPES) + len(STAGES) + 8  # 4 + 4 + 8 = 16
PART_TOKEN_DIM = PART_GEOM_FEAT_DIM + 13  # 32 + 3(pos) + 6(rot6d) + 3(rel_goal) + 1(deg) = 45
PORT_TOKEN_DIM = len(PORT_KIND_BUCKETS) + 15  # 9 + 3(pos) + 3(norm) + 3(rel_front) + 3(rel_rear) + 3(host_off) = 24


@dataclass
class TokenizedState:
    goal_feat: np.ndarray  # (GOAL_FEAT_DIM,) float32
    part_feats: np.ndarray  # (N_p, PART_TOKEN_DIM) float32
    port_feats: np.ndarray  # (N_f, PORT_TOKEN_DIM) float32
    token_coords: np.ndarray  # (1 + N_p + N_f, 3) float32, scaled in 100 mm units
    token_types: np.ndarray  # (1 + N_p + N_f,) int64: 0=goal, 1=part, 2=port
    mate_adj: np.ndarray  # (1 + N_p + N_f, 1 + N_p + N_f) int64: 0=none, 1=mate/folded, 2=port-of-part
    action_feats: np.ndarray  # (K, ACTION_FEAT_DIM) float32
    # Diagnostics
    raw_part_count: int
    folded_fastener_count: int
    part_token_count: int
    port_token_count: int
    # Exact (PartInstance, ConnectionPort) correspondence for port_feats[0..N_f-1]
    frontier_ports: List[Tuple[PartInstance, ConnectionPort]] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return int(self.token_types.shape[0])


def _build_folded_structural_graph(
    instances: Sequence[PartInstance],
    connections: Sequence[Mate],
    catalog: PartCatalog,
    fold_fasteners: bool = True,
) -> Tuple[List[PartInstance], set[Tuple[int, int]], Dict[str, int]]:
    """Filter foldable fasteners and contract `A --pin-- B` chains into direct structural edges."""
    by_id = {i.id: i for i in instances}
    adj: Dict[str, set[str]] = {i.id: set() for i in instances}
    for m in connections:
        if m.a.instance_id in adj and m.b.instance_id in adj:
            adj[m.a.instance_id].add(m.b.instance_id)
            adj[m.b.instance_id].add(m.a.instance_id)

    structural: List[PartInstance] = []
    fastener_ids: set[str] = set()
    for inst in instances:
        spec = catalog.parts.get(inst.part_id)
        if fold_fasteners and spec is not None and spec.is_foldable_fastener:
            fastener_ids.add(inst.id)
        else:
            structural.append(inst)

    struct_idx = {inst.id: idx for idx, inst in enumerate(structural)}
    edges: set[Tuple[int, int]] = set()

    # Direct structural-to-structural mates
    for inst in structural:
        u = struct_idx[inst.id]
        for nb in adj[inst.id]:
            if nb in struct_idx:
                v = struct_idx[nb]
                if u != v:
                    edges.add((u, v))
                    edges.add((v, u))

    # Contract each fastener node into clique edges between its structural neighbors
    for fid in fastener_ids:
        struct_neighbors = [struct_idx[nb] for nb in adj[fid] if nb in struct_idx]
        for i in range(len(struct_neighbors)):
            for j in range(i + 1, len(struct_neighbors)):
                u, v = struct_neighbors[i], struct_neighbors[j]
                if u != v:
                    edges.add((u, v))
                    edges.add((v, u))

    return structural, edges, struct_idx


def tokenize_assembly(
    instances: Sequence[PartInstance],
    connections: Sequence[Mate],
    goal: GoalSpec,
    stage_idx: int,
    step_idx: int,
    legal_actions: Sequence[MacroAction],
    catalog: PartCatalog,
    fold_fasteners: bool = True,
    max_port_tokens: int = 96,
) -> TokenizedState:
    """Convert raw Headless Assembly state + legal actions into compact Transformer tensors."""
    by_id = {i.id: i for i in instances}
    wb_mm = goal.wheelbase_l * 8.0
    track_mm = goal.track_width_l * 8.0
    chassis_y = goal.chassis_y_mm
    target_front = np.array([wb_mm * 0.5, chassis_y, 0.0], dtype=np.float32)
    target_rear = np.array([-wb_mm * 0.5, chassis_y, 0.0], dtype=np.float32)

    # 1. Goal token features
    goal_feat = np.zeros(GOAL_FEAT_DIM, dtype=np.float32)
    goal_feat[VEHICLE_TYPE_TO_IDX.get(goal.vehicle_type, 0)] = 1.0
    goal_feat[len(VEHICLE_TYPES) + min(stage_idx, len(STAGES) - 1)] = 1.0
    g_off = len(VEHICLE_TYPES) + len(STAGES)
    goal_feat[g_off + 0] = goal.wheelbase_l / 16.0
    goal_feat[g_off + 1] = goal.track_width_l / 12.0
    goal_feat[g_off + 2] = goal.chassis_height_l / 8.0
    goal_feat[g_off + 3] = min(step_idx, 40) / 40.0
    goal_feat[g_off + 4] = min(len(instances), 150) / 100.0
    goal_feat[g_off + 5] = 1.0 if goal.drive_mode == "gear_rear" else 0.0
    goal_feat[g_off + 6] = 1.0 if any(i.id == "input-gear" for i in instances) else 0.0
    goal_feat[g_off + 7] = 1.0 if any(i.id.startswith("front-rim") for i in instances) else 0.0

    # 2. Structural Part Tokens (with Pin Folding)
    structural, folded_edges, struct_idx = _build_folded_structural_graph(
        instances, connections, catalog, fold_fasteners=fold_fasteners
    )
    degree = np.zeros(len(structural), dtype=np.float32)
    for u, _ in folded_edges:
        degree[u] += 1.0

    part_feats_list: List[np.ndarray] = []
    part_coords_list: List[np.ndarray] = []
    for idx, inst in enumerate(structural):
        vec = np.zeros(PART_TOKEN_DIM, dtype=np.float32)
        spec = catalog.parts.get(inst.part_id)
        if spec is not None:
            vec[:PART_GEOM_FEAT_DIM] = spec.geom_features
        pos = np.array(inst.position, dtype=np.float32)
        R = quat_to_mat3(euler_xyz_to_quat(inst.rotation)).astype(np.float32)
        rot6d = np.concatenate([R[:, 0], R[:, 1]])
        rel_goal = np.array(
            [
                pos[0] / max(wb_mm * 0.5, 16.0),
                (pos[1] - chassis_y) / 40.0,
                pos[2] / max(track_mm * 0.5, 16.0),
            ],
            dtype=np.float32,
        )
        o = PART_GEOM_FEAT_DIM
        vec[o : o + 3] = pos / 100.0
        vec[o + 3 : o + 9] = rot6d
        vec[o + 9 : o + 12] = np.clip(rel_goal, -3.0, 3.0)
        vec[o + 12] = np.log1p(degree[idx]) / 3.0
        part_feats_list.append(vec)
        part_coords_list.append(pos / 100.0)

    # 3. Active Frontier Port Tokens (Group-Merged & Capped)
    port_candidates: List[Tuple[float, int, np.ndarray, np.ndarray, PartInstance, ConnectionPort]] = []
    for p_idx, inst in enumerate(structural):
        fports = free_ports(inst, by_id, connections, catalog.ports_lookup)
        seen_groups: set[str] = set()
        host_pos = np.array(inst.position, dtype=np.float32)
        for fp in fports:
            if fp.group in seen_groups:
                continue
            seen_groups.add(fp.group)
            wpos, wnorm, _ = port_world(fp, inst)
            wpos32 = wpos.astype(np.float32)
            wnorm32 = wnorm.astype(np.float32)
            rel_f = (wpos32 - target_front) / 100.0
            rel_r = (wpos32 - target_rear) / 100.0
            # Priority score: favor ports near target axles or symmetric rails
            dist_score = min(float(np.linalg.norm(rel_f)), float(np.linalg.norm(rel_r)))

            pvec = np.zeros(PORT_TOKEN_DIM, dtype=np.float32)
            pvec[PORT_KIND_TO_IDX.get(fp.kind, PORT_KIND_TO_IDX["other"])] = 1.0
            po = len(PORT_KIND_BUCKETS)
            pvec[po : po + 3] = wpos32 / 100.0
            pvec[po + 3 : po + 6] = wnorm32
            pvec[po + 6 : po + 9] = rel_f
            pvec[po + 9 : po + 12] = rel_r
            pvec[po + 12 : po + 15] = (wpos32 - host_pos) / 100.0
            port_candidates.append((dist_score, p_idx, pvec, wpos32 / 100.0, inst, fp))

    port_candidates.sort(key=lambda item: item[0])
    port_candidates = port_candidates[:max_port_tokens]

    n_p = len(part_feats_list)
    n_f = len(port_candidates)
    total_t = 1 + n_p + n_f

    part_feats = (
        np.stack(part_feats_list, axis=0)
        if n_p > 0
        else np.zeros((0, PART_TOKEN_DIM), dtype=np.float32)
    )
    port_feats = (
        np.stack([c[2] for c in port_candidates], axis=0)
        if n_f > 0
        else np.zeros((0, PORT_TOKEN_DIM), dtype=np.float32)
    )

    token_coords = np.zeros((total_t, 3), dtype=np.float32)
    token_coords[0] = np.array([0.0, chassis_y / 100.0, 0.0], dtype=np.float32)
    if n_p > 0:
        token_coords[1 : 1 + n_p] = np.stack(part_coords_list, axis=0)
    if n_f > 0:
        token_coords[1 + n_p :] = np.stack([c[3] for c in port_candidates], axis=0)

    token_types = np.zeros((total_t,), dtype=np.int64)
    token_types[1 : 1 + n_p] = 1
    token_types[1 + n_p :] = 2

    mate_adj = np.zeros((total_t, total_t), dtype=np.int64)
    for u, v in folded_edges:
        mate_adj[1 + u, 1 + v] = 1
    for f_i, (_, host_p_idx, _, _, _, _) in enumerate(port_candidates):
        pt_tok = 1 + n_p + f_i
        host_tok = 1 + host_p_idx
        mate_adj[pt_tok, host_tok] = 2
        mate_adj[host_tok, pt_tok] = 2

    if legal_actions:
        action_feats = np.stack(
            [a.to_feature_vector(catalog, wb_mm, track_mm) for a in legal_actions],
            axis=0,
        )
    else:
        action_feats = np.zeros((0, ACTION_FEAT_DIM), dtype=np.float32)

    return TokenizedState(
        goal_feat=goal_feat,
        part_feats=part_feats,
        port_feats=port_feats,
        token_coords=token_coords,
        token_types=token_types,
        mate_adj=mate_adj,
        action_feats=action_feats,
        raw_part_count=len(instances),
        folded_fastener_count=len(instances) - len(structural),
        part_token_count=n_p,
        port_token_count=n_f,
        frontier_ports=[(c[4], c[5]) for c in port_candidates],
    )


def tokenize_env_state(
    state: EnvState,
    legal_actions: Sequence[MacroAction],
    catalog: PartCatalog,
    fold_fasteners: bool = True,
    max_port_tokens: int = 96,
) -> TokenizedState:
    return tokenize_assembly(
        instances=state.instances,
        connections=state.connections,
        goal=state.goal,
        stage_idx=state.stage_idx,
        step_idx=state.step_idx,
        legal_actions=legal_actions,
        catalog=catalog,
        fold_fasteners=fold_fasteners,
        max_port_tokens=max_port_tokens,
    )
