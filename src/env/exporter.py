"""Exporter to standard ToyCreatorStudio toycreator-assembly v2 JSON + L2 bridge helper."""

from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .geometry import Mate, PartInstance


def build_tcs_document(
    name: str,
    instances: Sequence[PartInstance],
    connections: Sequence[Mate],
    doc_id: Optional[str] = None,
    groups: Optional[List[Dict[str, Any]]] = None,
    grid_size: int = 8,
) -> Dict[str, Any]:
    doc: Dict[str, Any] = {
        "format": "toycreator-assembly",
        "version": 2,
        "id": doc_id or str(uuid.uuid4()),
        "name": name[:60],
        "instances": [inst.to_tcs_dict() for inst in instances],
        "connections": [mate.to_tcs_dict() for mate in connections],
        "customParts": [],
        "grid": True,
        "gridSize": grid_size if grid_size in (4, 5, 8, 10, 20) else 8,
    }
    if groups:
        doc["groups"] = groups
    return doc


def save_tcs_document(doc: Dict[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def verify_with_tcs_l2(
    json_path: Path,
    interfaces_only: bool = False,
    timeout_sec: int = 120,
) -> Dict[str, Any]:
    """Run ToyCreatorStudio's real TypeScript validation-core via Node bridge."""
    bridge_script = Path(__file__).resolve().parents[2] / "bridge" / "verify_with_tcs.mjs"
    cmd = ["node", str(bridge_script), str(Path(json_path).resolve())]
    if interfaces_only:
        cmd.append("--interfaces-only")
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout_sec,
    )
    stdout = proc.stdout.strip()
    if not stdout:
        raise RuntimeError(f"TCS bridge produced no output (rc={proc.returncode}): {proc.stderr}")
    return json.loads(stdout)
