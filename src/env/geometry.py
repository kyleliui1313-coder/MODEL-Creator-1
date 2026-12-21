"""Exact 1:1 Python port of ToyCreatorStudio's assembly.ts and shaft.ts geometry layer.

Matches Three.js Euler('XYZ'), Quaternion, compatible(), solveMate(), mateError(),
mateOccupancy(), freePorts(), and assemblyConnectivity() to < 1e-6 mm precision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

Vec3 = Tuple[float, float, float]

# Plain shafts only: matches web/src/shaft.ts
SHAFT_LENGTHS_L: Dict[str, int] = {
    "50451": 16,
    "3704": 2,
    "32062": 2,
    "4519": 3,
    "3705": 4,
    "32073": 5,
    "3706": 6,
    "44294": 7,
    "3707": 8,
    "60485": 9,
    "3737": 10,
    "23948": 11,
    "3708": 12,
    "tcx-std-ax-2l": 2,
    "tcx-std-ax-3l": 3,
    "tcx-std-ax-4l": 4,
    "tcx-std-ax-5l": 5,
    "tcx-std-ax-6l": 6,
    "tcx-std-ax-7l": 7,
    "tcx-std-ax-8l": 8,
    "tcx-std-ax-9l": 9,
    "tcx-std-ax-10l": 10,
    "tcx-std-ax-12l": 12,
    "tcx-std-ax-14l": 14,
    "tcx-std-ax-16l": 16,
}

PLAIN_PIN_IDS = frozenset(
    {
        "2780",
        "6558",
        "42924",
        "4459",
        "61332",
        "tcx-std-pn-2l",
        "tcx-std-pn-3l",
        "tcx-std-pn-2l-sm",
        "tcx-std-pn-3l-sm",
    }
)


@dataclass(frozen=True)
class ConnectionPort:
    id: str
    group: str
    kind: str
    position: Vec3
    normal: Vec3
    up: Vec3
    depth: Optional[float] = None
    max_socket_depth: Optional[float] = None
    family: Optional[str] = None
    blind: bool = False
    display_offset: Optional[float] = None
    label: str = ""

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "ConnectionPort":
        pos = tuple(float(v) for v in d["position"])  # type: ignore[index]
        normal = tuple(float(v) for v in d["normal"])  # type: ignore[index]
        raw_up = d.get("up")
        if raw_up is not None:
            up = tuple(float(v) for v in raw_up)  # type: ignore[arg-type]
        else:
            up = (0.0, 0.0, 1.0) if abs(normal[1]) > 0.9 else (0.0, 1.0, 0.0)
        return cls(
            id=str(d["id"]),
            group=str(d.get("group", d["id"])),
            kind=str(d["kind"]),
            position=pos,  # type: ignore[arg-type]
            normal=normal,  # type: ignore[arg-type]
            up=up,  # type: ignore[arg-type]
            depth=float(d["depth"]) if d.get("depth") is not None else None,
            max_socket_depth=float(d["maxSocketDepth"]) if d.get("maxSocketDepth") is not None else None,
            family=str(d["family"]) if d.get("family") is not None else None,
            blind=bool(d.get("blind", False)),
            display_offset=float(d["displayOffset"]) if d.get("displayOffset") is not None else None,
            label=str(d.get("label", "")),
        )


@dataclass
class PartInstance:
    id: str
    part_id: str
    position: Vec3
    rotation: Vec3  # degrees, Three.js Euler XYZ
    color: str = "#353b45"
    visible: bool = True
    body_scale: Optional[Vec3] = None

    def to_tcs_dict(self) -> Dict[str, object]:
        d: Dict[str, object] = {
            "id": self.id,
            "partId": self.part_id,
            "position": [float(v) for v in self.position],
            "rotation": [float(v) for v in self.rotation],
            "color": self.color,
            "visible": bool(self.visible),
        }
        if self.body_scale is not None:
            d["bodyScale"] = [float(v) for v in self.body_scale]
        return d

    @classmethod
    def from_tcs_dict(cls, d: Mapping[str, object]) -> "PartInstance":
        bs = d.get("bodyScale")
        return cls(
            id=str(d["id"]),
            part_id=str(d["partId"]),
            position=tuple(float(v) for v in d["position"]),  # type: ignore[index,arg-type]
            rotation=tuple(float(v) for v in d["rotation"]),  # type: ignore[index,arg-type]
            color=str(d.get("color", "#353b45")),
            visible=bool(d.get("visible", True)),
            body_scale=tuple(float(v) for v in bs) if bs is not None else None,  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class Endpoint:
    instance_id: str
    port_id: str

    def to_tcs_dict(self) -> Dict[str, str]:
        return {"instanceId": self.instance_id, "portId": self.port_id}


@dataclass(frozen=True)
class Mate:
    id: str
    a: Endpoint
    b: Endpoint
    name: Optional[str] = None
    slide: Optional[float] = None

    def to_tcs_dict(self) -> Dict[str, object]:
        d: Dict[str, object] = {
            "id": self.id,
            "a": self.a.to_tcs_dict(),
            "b": self.b.to_tcs_dict(),
        }
        if self.name is not None:
            d["name"] = self.name
        if self.slide is not None:
            d["slide"] = float(self.slide)
        return d

    @classmethod
    def from_tcs_dict(cls, d: Mapping[str, object]) -> "Mate":
        a = d["a"]  # type: ignore[index]
        b = d["b"]  # type: ignore[index]
        return cls(
            id=str(d["id"]),
            a=Endpoint(str(a["instanceId"]), str(a["portId"])),  # type: ignore[index]
            b=Endpoint(str(b["instanceId"]), str(b["portId"])),  # type: ignore[index]
            name=str(d["name"]) if d.get("name") is not None else None,
            slide=float(d["slide"]) if d.get("slide") is not None else None,
        )


@dataclass(frozen=True)
class Occupancy:
    instance_id: str
    group: str
    range: Optional[Tuple[float, float]] = None
    bar: Optional[ConnectionPort] = None


# ---------------------------------------------------------------------------
# Three.js-compatible Quaternion / Rotation Matrix / Euler('XYZ') math
# Quaternion representation here is (x, y, z, w) matching Three.js!
# ---------------------------------------------------------------------------


def _clean(v: float) -> float:
    return 0.0 if abs(v) < 1e-10 else round(v * 1e9) / 1e9


def euler_xyz_to_quat(rotation_deg: Sequence[float]) -> np.ndarray:
    """Exact match to Three.js Quaternion.setFromEuler(Euler(rx, ry, rz, 'XYZ'))."""
    rx = math.radians(float(rotation_deg[0])) * 0.5
    ry = math.radians(float(rotation_deg[1])) * 0.5
    rz = math.radians(float(rotation_deg[2])) * 0.5
    c1, s1 = math.cos(rx), math.sin(rx)
    c2, s2 = math.cos(ry), math.sin(ry)
    c3, s3 = math.cos(rz), math.sin(rz)
    qx = s1 * c2 * c3 + c1 * s2 * s3
    qy = c1 * s2 * c3 - s1 * c2 * s3
    qz = c1 * c2 * s3 + s1 * s2 * c3
    qw = c1 * c2 * c3 - s1 * s2 * s3
    return np.array([qx, qy, qz, qw], dtype=np.float64)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            x1 * w2 + w1 * x2 + y1 * z2 - z1 * y2,
            y1 * w2 + w1 * y2 + z1 * x2 - x1 * z2,
            z1 * w2 + w1 * z2 + x1 * y2 - y1 * x2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    u = axis / norm
    half = angle_rad * 0.5
    s = math.sin(half)
    return np.array([u[0] * s, u[1] * s, u[2] * s, math.cos(half)], dtype=np.float64)


def quat_to_mat3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    x2, y2, z2 = x + x, y + y, z + z
    xx, xy, xz = x * x2, x * y2, x * z2
    yy, yz, zz = y * y2, y * z2, z * z2
    wx, wy, wz = w * x2, w * y2, w * z2
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def mat3_to_quat(m: np.ndarray) -> np.ndarray:
    """Exact match to Three.js Quaternion.setFromRotationMatrix."""
    m11, m12, m13 = m[0, 0], m[0, 1], m[0, 2]
    m21, m22, m23 = m[1, 0], m[1, 1], m[1, 2]
    m31, m32, m33 = m[2, 0], m[2, 1], m[2, 2]
    trace = m11 + m22 + m33
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (m32 - m23) * s
        y = (m13 - m31) * s
        z = (m21 - m12) * s
    elif m11 > m22 and m11 > m33:
        s = 2.0 * math.sqrt(1.0 + m11 - m22 - m33)
        w = (m32 - m23) / s
        x = 0.25 * s
        y = (m12 + m21) / s
        z = (m13 + m31) / s
    elif m22 > m33:
        s = 2.0 * math.sqrt(1.0 + m22 - m11 - m33)
        w = (m13 - m31) / s
        x = (m12 + m21) / s
        y = 0.25 * s
        z = (m23 + m32) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m33 - m11 - m22)
        w = (m21 - m12) / s
        x = (m13 + m31) / s
        y = (m23 + m32) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / n if n > 0 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def mat3_to_euler_xyz_deg(m: np.ndarray) -> Vec3:
    """Exact match to Three.js Euler.setFromRotationMatrix(m, 'XYZ')."""
    m11, m12, m13 = m[0, 0], m[0, 1], m[0, 2]
    m22, m23 = m[1, 1], m[1, 2]
    m32, m33 = m[2, 1], m[2, 2]
    ry = math.asin(max(-1.0, min(1.0, float(m13))))
    if abs(m13) < 0.9999999:
        rx = math.atan2(-float(m23), float(m33))
        rz = math.atan2(-float(m12), float(m11))
    else:
        rx = math.atan2(float(m32), float(m22))
        rz = 0.0
    return (
        _clean(math.degrees(rx)),
        _clean(math.degrees(ry)),
        _clean(math.degrees(rz)),
    )


def apply_quat(v: Sequence[float] | np.ndarray, q: np.ndarray) -> np.ndarray:
    return quat_to_mat3(q) @ np.asarray(v, dtype=np.float64)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Cannot normalize zero-length vector")
    return v / n


def _frame_quat(normal: np.ndarray, up: np.ndarray) -> np.ndarray:
    z = _normalize(normal)
    y_raw = up - z * float(np.dot(up, z))
    y = _normalize(y_raw)
    x = _normalize(np.cross(y, z))
    basis = np.column_stack([x, y, z])
    return mat3_to_quat(basis)


# ---------------------------------------------------------------------------
# Shaft, port world frames, compatibility, mating, and occupancy
# ---------------------------------------------------------------------------


def shaft_length(part_id: str) -> Optional[float]:
    base = part_id[len("mirror-x:") :] if part_id.startswith("mirror-x:") else part_id
    length = SHAFT_LENGTHS_L.get(base)
    return float(length * 8) if length is not None else None


def shaft_engagement(
    part_id: str,
    port: ConnectionPort,
    depth: Optional[float] = None,
    slide: float = 0.0,
) -> Optional[Tuple[float, float]]:
    d = depth if depth is not None else (port.depth if port.depth is not None else 8.0)
    if port.kind == "pin":
        base = part_id[len("mirror-x:") :] if part_id.startswith("mirror-x:") else part_id
        if base not in PLAIN_PIN_IDS:
            return None
    elif port.kind != "axle" or shaft_length(part_id) is None:
        return None
    port_depth = port.depth if port.depth is not None else 8.0
    center = port.position[0] + port.normal[0] * (slide + d / 2.0 - port_depth / 2.0)
    return (center - d / 2.0, center + d / 2.0)


def port_world(port: ConnectionPort, instance: PartInstance) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (position, normal, up) of `port` in world coordinates (mm)."""
    R = quat_to_mat3(euler_xyz_to_quat(instance.rotation))
    pos = R @ np.asarray(port.position, dtype=np.float64) + np.asarray(instance.position, dtype=np.float64)
    normal = R @ np.asarray(port.normal, dtype=np.float64)
    up = R @ np.asarray(port.up, dtype=np.float64)
    return pos, normal, up


def mating_anchor(port: ConnectionPort) -> np.ndarray:
    sign = 1.0 if port.kind in ("pin-hole", "axle-hole") else (-1.0 if port.kind in ("pin", "axle") else 0.0)
    depth = port.depth if port.depth is not None else 8.0
    return np.asarray(port.position, dtype=np.float64) + np.asarray(port.normal, dtype=np.float64) * (sign * depth / 2.0)


def mating_world(port: ConnectionPort, instance: PartInstance) -> np.ndarray:
    R = quat_to_mat3(euler_xyz_to_quat(instance.rotation))
    return R @ mating_anchor(port) + np.asarray(instance.position, dtype=np.float64)


def compatible(a: ConnectionPort, b: ConnectionPort) -> bool:
    da = a.depth if a.depth is not None else 8.0
    db = b.depth if b.depth is not None else 8.0
    if a.max_socket_depth is not None and db > a.max_socket_depth + 0.02:
        return False
    if b.max_socket_depth is not None and da > b.max_socket_depth + 0.02:
        return False
    if a.family or b.family:
        if a.family != b.family:
            return False
        pair = {a.kind, b.kind}
        if "bar" in pair and ("clip" in pair or "bar-hole" in pair):
            return True
        return pair in (
            {"ball", "ball-socket"},
            {"hinge-plug", "hinge-socket"},
            {"profile-plug", "profile-socket"},
            {"rim", "tire"},
            {"engine-piston", "engine-cylinder"},
            {"engine-ball", "engine-socket"},
            {"chain-pin", "chain-clip"},
        )
    pair = {a.kind, b.kind}
    return (
        pair == {"pin", "pin-hole"}
        or ("axle" in pair and ("axle-hole" in pair or "pin-hole" in pair))
        or pair == {"stud", "stud-hole"}
    )


def is_keyed_pair(a: ConnectionPort, b: ConnectionPort) -> bool:
    pair = {a.kind, b.kind}
    return pair == {"axle", "axle-hole"} or pair == {"profile-plug", "profile-socket"}


def solve_mate(
    source: ConnectionPort,
    target: ConnectionPort,
    target_instance: PartInstance,
    twist_degrees: float = 0.0,
    slide: float = 0.0,
    source_part_id: Optional[str] = None,
) -> Tuple[Vec3, Vec3]:
    """Exact match to assembly.ts solveMate(), with optional axial slide support."""
    if not compatible(source, target):
        raise ValueError(f"Incompatible port kinds: {source.kind} vs {target.kind}")
    if is_keyed_pair(source, target):
        if abs(twist_degrees / 90.0 - round(twist_degrees / 90.0)) > 1e-8:
            raise ValueError("Keyed axle/profile connections require 90-degree twist multiples")

    _, w_normal, w_up = port_world(target, target_instance)
    target_q = _frame_quat(-w_normal, w_up)
    source_q = _frame_quat(np.asarray(source.normal, dtype=np.float64), np.asarray(source.up, dtype=np.float64))
    result_q = quat_mul(target_q, quat_conjugate(source_q))
    if twist_degrees:
        twist_q = quat_from_axis_angle(w_normal, math.radians(twist_degrees))
        result_q = quat_mul(twist_q, result_q)

    R_res = quat_to_mat3(result_q)
    pos = mating_world(target, target_instance) - (R_res @ mating_anchor(source))

    if slide:
        # Match assembly.ts mateError slide convention: male.anchor += slide * male.world_normal
        if source.kind == "axle":
            male_world_normal = R_res @ np.asarray(source.normal, dtype=np.float64)
            pos = pos - male_world_normal * slide
        elif target.kind == "axle":
            pos = pos + w_normal * slide
        else:
            raise ValueError("Axial slide is only supported on plain cross axles")

    clean_pos: Vec3 = (_clean(float(pos[0])), _clean(float(pos[1])), _clean(float(pos[2])))
    clean_rot = mat3_to_euler_xyz_deg(R_res)
    return clean_pos, clean_rot


def mate_error(
    mate: Mate,
    instances_by_id: Mapping[str, PartInstance],
    ports_lookup: Mapping[str, Mapping[str, ConnectionPort]],
) -> Tuple[float, float, float]:
    """Return (distance_mm, axis_dot, phase_error). Exact match to assembly.ts mateError()."""
    ia = instances_by_id.get(mate.a.instance_id)
    ib = instances_by_id.get(mate.b.instance_id)
    if ia is None or ib is None:
        raise ValueError("Mate references missing instance")
    pa = ports_lookup.get(ia.part_id, {}).get(mate.a.port_id)
    pb = ports_lookup.get(ib.part_id, {}).get(mate.b.port_id)
    if pa is None or pb is None or not compatible(pa, pb):
        raise ValueError("Mate references missing or incompatible ports")

    _, na, ua = port_world(pa, ia)
    _, nb, ub = port_world(pb, ib)
    keyed = is_keyed_pair(pa, pb)
    phase = abs(float(np.dot(ua, ub)))
    ap = mating_world(pa, ia).copy()
    bp = mating_world(pb, ib).copy()

    if mate.slide is not None:
        if not math.isfinite(mate.slide):
            raise ValueError("Invalid axial slide")
        if pa.kind == "axle" and shaft_length(ia.part_id) is not None:
            male_part, male_port, male_normal, male_anchor, opp_depth = (
                ia.part_id,
                pa,
                na,
                ap,
                pb.depth if pb.depth is not None else 8.0,
            )
        elif pb.kind == "axle" and shaft_length(ib.part_id) is not None:
            male_part, male_port, male_normal, male_anchor, opp_depth = (
                ib.part_id,
                pb,
                nb,
                bp,
                pa.depth if pa.depth is not None else 8.0,
            )
        else:
            raise ValueError("Slide only allowed on plain cross axles")
        eng = shaft_engagement(male_part, male_port, opp_depth, mate.slide)
        half = shaft_length(male_part) / 2.0  # type: ignore[operator]
        if eng is None or eng[0] < -half - 0.02 or eng[1] > half + 0.02:
            raise ValueError("Slide exceeds shaft valid length")
        male_anchor += male_normal * mate.slide

    dist = float(np.linalg.norm(ap - bp))
    axis_dot = float(np.dot(na, nb))
    phase_err = min(phase, abs(1.0 - phase)) if keyed else 0.0
    return dist, axis_dot, phase_err


def _bar_segment(p: Optional[ConnectionPort]) -> Optional[ConnectionPort]:
    return p if (p is not None and p.kind == "bar" and p.family == "bar-3.2") else None


def occupancy_overlaps(a: Occupancy, b: Occupancy) -> bool:
    if a.instance_id != b.instance_id:
        return False
    if a.range is not None and b.range is not None:
        return min(a.range[1], b.range[1]) - max(a.range[0], b.range[0]) > 0.02
    if a.group == b.group:
        return True
    if a.bar is None or b.bar is None:
        return False
    axis = np.asarray(a.bar.normal, dtype=np.float64)
    if abs(float(np.dot(axis, np.asarray(b.bar.normal, dtype=np.float64)))) < 0.999:
        return False
    d = np.asarray(b.bar.position, dtype=np.float64) - np.asarray(a.bar.position, dtype=np.float64)
    along = float(np.dot(d, axis))
    perp_sq = float(np.sum((d - axis * along) ** 2))
    da = a.bar.depth if a.bar.depth is not None else 3.2
    db = b.bar.depth if b.bar.depth is not None else 3.2
    return perp_sq < (0.02**2) and abs(along) < (da + db) / 2.0 - 0.02


def add_occupancy(used: Dict[str, List[Occupancy]], occ: Occupancy) -> bool:
    entries = used.get(occ.instance_id)
    if entries is None:
        used[occ.instance_id] = [occ]
        return False
    dup = any(occupancy_overlaps(prev, occ) for prev in entries)
    entries.append(occ)
    return dup


def _make_slot(
    ep: Endpoint,
    part_id: str,
    p: Optional[ConnectionPort],
    depth: Optional[float],
    slide: Optional[float],
) -> Occupancy:
    rng = shaft_engagement(part_id, p, depth if depth is not None else 8.0, slide or 0.0) if p is not None else None
    return Occupancy(
        instance_id=ep.instance_id,
        group=p.group if p is not None else ep.port_id,
        range=rng,
        bar=_bar_segment(p),
    )


def mate_occupancy(
    mate: Mate,
    instances_by_id: Mapping[str, PartInstance],
    ports_lookup: Mapping[str, Mapping[str, ConnectionPort]],
) -> Tuple[Occupancy, Occupancy]:
    ia = instances_by_id.get(mate.a.instance_id)
    ib = instances_by_id.get(mate.b.instance_id)
    pa_id = ia.part_id if ia is not None else ""
    pb_id = ib.part_id if ib is not None else ""
    pa = ports_lookup.get(pa_id, {}).get(mate.a.port_id)
    pb = ports_lookup.get(pb_id, {}).get(mate.b.port_id)
    return (
        _make_slot(mate.a, pa_id, pa, pb.depth if pb is not None else None, mate.slide),
        _make_slot(mate.b, pb_id, pb, pa.depth if pa is not None else None, mate.slide),
    )


def instance_slots(
    instance_id: str,
    part_id: str,
    instances_by_id: Mapping[str, PartInstance],
    connections: Sequence[Mate],
    ports_lookup: Mapping[str, Mapping[str, ConnectionPort]],
) -> List[Occupancy]:
    used: List[Occupancy] = []
    part_ports = ports_lookup.get(part_id, {})

    def _add(ep: Endpoint, other: Endpoint, slide: Optional[float]) -> None:
        p = part_ports.get(ep.port_id)
        depth: Optional[float] = None
        if p is not None and p.kind in ("pin", "axle"):
            oi = instances_by_id.get(other.instance_id)
            op = ports_lookup.get(oi.part_id if oi else "", {}).get(other.port_id)
            depth = op.depth if op is not None else None
        used.append(_make_slot(ep, part_id, p, depth, slide))

    for m in connections:
        if m.a.instance_id == instance_id:
            _add(m.a, m.b, m.slide)
        if m.b.instance_id == instance_id:
            _add(m.b, m.a, m.slide)
    return used


def free_ports(
    instance: PartInstance,
    instances_by_id: Mapping[str, PartInstance],
    connections: Sequence[Mate],
    ports_lookup: Mapping[str, Mapping[str, ConnectionPort]],
) -> List[ConnectionPort]:
    all_ports = list(ports_lookup.get(instance.part_id, {}).values())
    if not all_ports:
        return []
    used = instance_slots(instance.id, instance.part_id, instances_by_id, connections, ports_lookup)
    if not used:
        return all_ports
    out: List[ConnectionPort] = []
    for p in all_ports:
        cand = Occupancy(
            instance_id=instance.id,
            group=p.group,
            range=shaft_engagement(instance.part_id, p),
            bar=_bar_segment(p),
        )
        if not any(occupancy_overlaps(o, cand) for o in used):
            out.append(p)
    return out


def assembly_connectivity(
    instances: Sequence[PartInstance],
    connections: Sequence[Mate],
) -> Tuple[List[List[str]], List[str]]:
    neighbors: Dict[str, set[str]] = {i.id: set() for i in instances}
    for m in connections:
        if m.a.instance_id in neighbors and m.b.instance_id in neighbors:
            neighbors[m.a.instance_id].add(m.b.instance_id)
            neighbors[m.b.instance_id].add(m.a.instance_id)
    seen: set[str] = set()
    groups: List[List[str]] = []
    for i in instances:
        if i.id in seen:
            continue
        grp = [i.id]
        seen.add(i.id)
        idx = 0
        while idx < len(grp):
            for nxt in neighbors[grp[idx]]:
                if nxt not in seen:
                    seen.add(nxt)
                    grp.append(nxt)
            idx += 1
        groups.append(grp)
    groups.sort(key=len, reverse=True)
    isolated = [i.id for i in instances if not neighbors[i.id]]
    return groups, isolated


def validate_interfaces(
    instances: Sequence[PartInstance],
    connections: Sequence[Mate],
    ports_lookup: Mapping[str, Mapping[str, ConnectionPort]],
) -> List[str]:
    """Return list of interface/occupancy/connectivity error messages (empty == valid)."""
    errors: List[str] = []
    by_id = {i.id: i for i in instances}
    used: Dict[str, List[Occupancy]] = {}
    for m in connections:
        if m.a.instance_id == m.b.instance_id:
            errors.append(f"{m.id}: self-connection")
            continue
        try:
            dist, axis_dot, phase_err = mate_error(m, by_id, ports_lookup)
            if dist > 0.02 or axis_dot > -0.999 or phase_err > 0.001:
                errors.append(
                    f"{m.id}: misaligned (dist={dist:.4f}, dot={axis_dot:.5f}, phase={phase_err:.4f})"
                )
            for occ in mate_occupancy(m, by_id, ports_lookup):
                if add_occupancy(used, occ):
                    errors.append(f"{m.id}: duplicate occupancy on {occ.instance_id}:{occ.group}")
        except Exception as exc:
            errors.append(f"{m.id}: {exc}")
    groups, isolated = assembly_connectivity(instances, connections)
    if len(groups) > 1:
        errors.append(f"disconnected: {len(groups)} groups, {len(isolated)} isolated")
    return errors
