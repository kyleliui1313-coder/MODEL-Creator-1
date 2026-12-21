"""Persistent Node bridge client for fast incremental real TCS L2 (0.05 mm) verification.

Keeps ToyCreatorStudio's catalog, compiled CollisionShapes, and pair-collision cache warm
in a single Node process so per-step incremental mesh+interface verification runs in ~5-15 ms
instead of spawning Node per step or pruning colliding parts post-hoc.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from env.geometry import Mate, PartInstance
from env.exporter import build_tcs_document

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]


class PersistentTCSWorker:
    """Long-lived Node subprocess wrapping `inspectInterfaces` + incremental `inspectLocally`."""

    def __init__(self, root: Path = MODEL_CREATOR_ROOT) -> None:
        self.root = root
        self._proc: Optional[subprocess.Popen[str]] = None
        self.calls_incremental = 0
        self.calls_full = 0

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            ["node", "bridge/verify_with_tcs.mjs", "--daemon"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(self.root),
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"PersistentTCSWorker failed to start: {err}")
        payload = json.loads(ready_line)
        if not payload.get("ready"):
            raise RuntimeError(f"PersistentTCSWorker unexpected handshake: {payload}")

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=3.0)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        finally:
            self._proc = None

    def __enter__(self) -> "PersistentTCSWorker":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _send(self, req: Dict[str, Any]) -> Dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        resp_line = self._proc.stdout.readline()
        if not resp_line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"PersistentTCSWorker exited unexpectedly: {err}")
        return json.loads(resp_line)

    def check_incremental(
        self,
        name: str,
        instances: Sequence[PartInstance],
        connections: Sequence[Mate],
        changed_ids: Sequence[str],
    ) -> Tuple[bool, List[Dict[str, Any]]]:
        """Verify interfaces + real 0.05 mm mesh collisions for newly added `changed_ids`."""
        self.calls_incremental += 1
        doc = build_tcs_document(name, list(instances), list(connections))
        resp = self._send({"op": "check", "doc": doc, "changed": list(changed_ids)})
        return bool(resp.get("ok", False)), list(resp.get("issues", []))

    def check_full(
        self,
        name: str,
        instances: Sequence[PartInstance],
        connections: Sequence[Mate],
    ) -> Tuple[bool, List[Dict[str, Any]]]:
        """Run full-assembly TCS L2 verification (interfaces + connectivity + all 0.05 mm mesh pairs)."""
        self.calls_full += 1
        doc = build_tcs_document(name, list(instances), list(connections))
        resp = self._send({"op": "full", "doc": doc})
        return bool(resp.get("ok", False)), list(resp.get("issues", []))
