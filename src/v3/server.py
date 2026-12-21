"""Creator 1 Local Inference Server & CLI (`http://127.0.0.1:8765`).

Serves both ToyCreator (TC) and ToyCreatorStudio (TCS) external Creator 1 plugins:
  - GET  /api/health?model_path=...   -> verifies local weights & returns model info
  - POST /api/generate                -> runs 9.23M V3 multi-view + candidate-ranking solver
                                         with live 0.05 mm incremental TCS L2 verification
  - CLI: python -m v3.server --generate "橙白8格超跑" --out car.json --ldr car.ldr
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

from env.catalog import PartCatalog
from env.geometry import euler_xyz_to_quat, quat_to_mat3
from env.ldraw_env import LDrawCollisionChecker
from env.tcs_worker import PersistentTCSWorker

from .decoder import generate_v3_car
from .model import V3AssemblySolverModel, V3Config
from .train import CKPT_OUT

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RELEASE_CKPT = MODEL_CREATOR_ROOT / "release" / "MODEL-Creator-1" / "creator1-v1-9m.pt"

COLOR_WORDS: Sequence[Tuple[str, str]] = (
    ("珊瑚", "#e87a5a"),
    ("coral", "#e87a5a"),
    ("橙", "#e85d19"),
    ("橘", "#e85d19"),
    ("orange", "#e85d19"),
    ("红", "#c82428"),
    ("red", "#c82428"),
    ("黄", "#e8a317"),
    ("金", "#d4a017"),
    ("yellow", "#e8a317"),
    ("蓝", "#2563a8"),
    ("blue", "#2563a8"),
    ("白", "#f2f4f7"),
    ("white", "#f2f4f7"),
    ("黑", "#22262e"),
    ("black", "#22262e"),
    ("绿", "#2d8a5b"),
    ("green", "#2d8a5b"),
    ("紫", "#7a49a5"),
    ("purple", "#7a49a5"),
    ("粉", "#e66ca0"),
    ("pink", "#e66ca0"),
    ("银", "#9ba3ae"),
    ("灰", "#707885"),
    ("silver", "#9ba3ae"),
)

HEX_TO_LDRAW_COLOR: Dict[str, int] = {
    "#c82428": 4,
    "#c91a09": 4,
    "#b81d24": 4,
    "#e85d19": 25,
    "#e87e17": 25,
    "#e87a5a": 353,
    "#e8a317": 14,
    "#f4c542": 14,
    "#2563a8": 1,
    "#274c6e": 43,
    "#cceaff": 42,
    "#f2f4f7": 15,
    "#1b1f24": 0,
    "#1c2026": 0,
    "#22262e": 0,
    "#262b33": 72,
    "#353a42": 72,
    "#9ba3ae": 71,
    "#2d8a5b": 2,
    "#5c1b29": 320,
}


def parse_prompt_to_options(
    prompt: str,
    preset: str = "gt",
    width: Optional[int] = None,
    image_color: Optional[str] = None,
) -> Dict[str, Any]:
    """Translate natural-language CN/EN description + preset + image color into V3 generation options."""
    text = (prompt or "").strip()
    low = text.lower()

    # Width / chassis mode
    if width == 6 or re.search(r"6\s*格|6w|6-?stud|紧凑|保时捷|911", low):
        chassis_mode = "low6_sc"
    elif width == 8 or re.search(r"8\s*格|8w|8-?stud|宽体", low):
        chassis_mode = "low8_sc"
    else:
        chassis_mode = "low6_sc" if preset == "coupe6" else "low8_sc"

    # Open top / canopy style
    open_top = bool(re.search(r"敞篷|无顶|spyder|roadster|cabrio|barchetta", low)) or preset == "spyder"
    is_rally = bool(re.search(r"拉力|rally|越野|达喀尔", low)) or preset == "rally"
    has_wing = not bool(re.search(r"无尾翼|不要尾翼|no wing", low)) and (
        bool(re.search(r"尾翼|gt|赛车|超跑|wing|spoiler|lm", low)) or preset in ("gt", "rally")
    )

    if open_top:
        canopies: Tuple[str, ...] = ("3823",)
    elif is_rally:
        canopies = ("92583", "4176", "3823")
    elif chassis_mode == "low6_sc":
        canopies = ("3823", "4176", "62360")
    else:
        canopies = ("41751", "62360", "4176", "3823")

    # Colors from prompt (first match = primary, second distinct match = accent)
    found_colors: list[str] = []
    for kw, hx in COLOR_WORDS:
        if kw in low and hx not in found_colors:
            found_colors.append(hx)
    if found_colors:
        primary_hex = found_colors[0]
        accent_hex = found_colors[1] if len(found_colors) >= 2 else ("#22262e" if primary_hex == "#f2f4f7" else "#f2f4f7")
    elif image_color and re.match(r"^#[0-9a-fA-F]{6}$", image_color):
        primary_hex = image_color.lower()
        accent_hex = "#f2f4f7"
    else:
        defaults = {
            "gt": ("#e85d19", "#f2f4f7"),
            "rally": ("#f2f4f7", "#e87e17"),
            "spyder": ("#e87a5a", "#5c1b29"),
            "coupe6": ("#2563a8", "#f2f4f7"),
        }
        primary_hex, accent_hex = defaults.get(preset, ("#e85d19", "#f2f4f7"))

    is_8w = chassis_mode == "low8_sc"
    spec_vec = np.array(
        [
            0.85 if is_8w else 0.78,
            0.76 if is_8w else 0.58,
            0.52 if open_top else (0.72 if is_rally else 0.66),
            0.75 if is_8w else 0.625,
            0.95 if is_8w else 0.70,
            0.0 if open_top else 1.0,
            1.0 if open_top else 0.0,
            1.0 if has_wing else 0.0,
            0.36,
            0.74,
            0.0,
            0.52,
        ],
        dtype=np.float32,
    )

    return {
        "chassis_mode": chassis_mode,
        "primary_hex": primary_hex,
        "accent_hex": accent_hex,
        "preferred_canopies": canopies,
        "open_top": open_top,
        "spec_vec": spec_vec,
    }


def export_doc_to_ldr(doc: Dict[str, Any]) -> str:
    """Convert a TCS AssemblyDocument JSON into a standard LDraw .ldr file (1 LDU = 0.4 mm, Y-down)."""
    name = doc.get("name", "Creator1-Car")
    lines = [
        f"0 {name}",
        f"0 Name: {name}.ldr",
        "0 Author: MODEL-Creator-1 (9.23M)",
        "0 !LDRAW_ORG Model",
    ]
    for inst in doc.get("instances", []):
        pid = inst["partId"]
        x, y, z = inst["position"]
        R = quat_to_mat3(euler_xyz_to_quat(tuple(inst["rotation"])))
        # TCS Y-up mm -> LDraw Y-down LDU (multiply by 2.5, flip Y)
        lx, ly, lz = x * 2.5, -y * 2.5, z * 2.5
        col = HEX_TO_LDRAW_COLOR.get(str(inst.get("color", "")).lower(), 16)
        # Apply Y-flip conjugation diag(1,-1,1) * R * diag(1,-1,1)
        S = np.diag([1.0, -1.0, 1.0])
        Rl = S @ R @ S
        lines.append(
            f"1 {col} {lx:.3f} {ly:.3f} {lz:.3f} "
            f"{Rl[0,0]:.5f} {Rl[0,1]:.5f} {Rl[0,2]:.5f} "
            f"{Rl[1,0]:.5f} {Rl[1,1]:.5f} {Rl[1,2]:.5f} "
            f"{Rl[2,0]:.5f} {Rl[2,1]:.5f} {Rl[2,2]:.5f} {pid}.dat"
        )
    lines.append("0")
    return "\n".join(lines) + "\n"


class Creator1Engine:
    """Thread-safe Creator 1 inference engine caching weights, catalog & warm TCS L2 worker."""

    def __init__(self, default_ckpt: Optional[Path] = None) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.default_ckpt = self._resolve_default(default_ckpt)
        self._lock = threading.Lock()
        self._loaded_path: Optional[Path] = None
        self._model: Optional[V3AssemblySolverModel] = None
        self._vocab: list[str] = []
        self._geom_table: Optional[np.ndarray] = None
        self._param_count: int = 0
        self._catalog: Optional[PartCatalog] = None
        self._collision: Optional[LDrawCollisionChecker] = None
        self._tcs_worker: Optional[PersistentTCSWorker] = None

    @staticmethod
    def _resolve_default(explicit: Optional[Path]) -> Path:
        if explicit and explicit.exists():
            return explicit
        if DEFAULT_RELEASE_CKPT.exists():
            return DEFAULT_RELEASE_CKPT
        return CKPT_OUT

    def ensure_loaded(self, model_path: Optional[str] = None) -> Tuple[V3AssemblySolverModel, list[str], np.ndarray]:
        target = Path(model_path).expanduser() if model_path else self.default_ckpt
        if not target.exists():
            raise FileNotFoundError(f"找不到模型权重文件：{target}")
        resolved = target.resolve()
        if self._model is not None and self._loaded_path == resolved:
            assert self._geom_table is not None
            return self._model, self._vocab, self._geom_table

        payload = torch.load(resolved, map_location=self.device, weights_only=False)
        cfg = V3Config(**payload["config"])
        model = V3AssemblySolverModel(cfg).to(self.device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        n_tot, _, _ = model.count_parameters()

        if self._catalog is None:
            self._catalog = PartCatalog(include_ldraw=True)
            self._collision = LDrawCollisionChecker(self._catalog)
        if self._tcs_worker is None and (MODEL_CREATOR_ROOT / "bridge" / "verify_with_tcs.mjs").exists() and (MODEL_CREATOR_ROOT.parent / "web" / "package.json").exists():
            try:
                self._tcs_worker = PersistentTCSWorker()
                self._tcs_worker.start()
            except Exception:
                self._tcs_worker = None

        self._model = model
        self._vocab = list(payload["vocab"])
        self._geom_table = payload["geom_table"]
        self._param_count = n_tot
        self._loaded_path = resolved
        return self._model, self._vocab, self._geom_table

    def health(self, model_path: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            try:
                self.ensure_loaded(model_path)
                return {
                    "ok": True,
                    "model_loaded": True,
                    "model_name": "MODEL-Creator-1 (V3)",
                    "model_path": str(self._loaded_path),
                    "params": f"{self._param_count/1e6:.2f}M",
                    "device": str(self.device),
                }
            except Exception as exc:
                return {
                    "ok": True,
                    "model_loaded": False,
                    "device": str(self.device),
                    "error": str(exc),
                }

    def generate(self, req: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            model, vocab, geom_table = self.ensure_loaded(req.get("modelPath"))
            assert self._catalog is not None and self._collision is not None

            prompt = str(req.get("prompt") or "")
            preset = str(req.get("preset") or "gt")
            width = int(req["width"]) if req.get("width") in (6, 8) else None
            seed = int(req.get("seed") or 42)
            sample_temp = float(req.get("temperature") or (0.15 if seed != 42 else 0.0))
            opts = parse_prompt_to_options(prompt, preset=preset, width=width, image_color=req.get("imageColor"))

            car_name = f"Creator1-{preset}-{seed}"
            with tempfile.TemporaryDirectory() as tmpdir:
                res = generate_v3_car(
                    name=car_name,
                    model=model,
                    vocab=vocab,
                    geom_table=geom_table,
                    catalog=self._catalog,
                    collision=self._collision,
                    device=self.device,
                    out_dir=Path(tmpdir),
                    chassis_mode=opts["chassis_mode"],
                    spec_vec=opts["spec_vec"],
                    primary_hex=opts["primary_hex"],
                    accent_hex=opts["accent_hex"],
                    preferred_canopies=opts["preferred_canopies"],
                    open_top=opts["open_top"],
                    sample_temp=sample_temp,
                    seed=seed,
                    tcs_worker=self._tcs_worker,
                    use_tcs_l2=(self._tcs_worker is not None),
                )
                doc = json.loads(res.json_path.read_text(encoding="utf-8"))

            return {
                "ok": True,
                "doc": doc,
                "ldr": export_doc_to_ldr(doc),
                "primaryColor": opts["primary_hex"],
                "stats": {
                    "parts": res.part_count,
                    "uniqueParts": res.unique_parts,
                    "mates": res.mate_count,
                    "snotParts": res.snot_cladded,
                    "topMaeMm": round(res.top_mae_mm, 2),
                    "sideMaeMm": round(res.side_mae_mm, 2),
                    "l2Ok": res.l2_ok,
                    "l2Issues": res.l2_issues,
                    "healed": res.healed_removed,
                    "seconds": round(res.gen_seconds, 2),
                },
            }

    def close(self) -> None:
        if self._tcs_worker is not None:
            self._tcs_worker.close()
            self._tcs_worker = None


def serve(host: str = "127.0.0.1", port: int = 8765, ckpt: Optional[Path] = None) -> None:
    engine = Creator1Engine(default_ckpt=ckpt)
    print(f"[Creator 1 Server] Starting on http://{host}:{port} (device={engine.device})", flush=True)
    h = engine.health()
    print(f"[Creator 1 Server] Initial health: {h}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def _write_json(self, status: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/api/health":
                qs = parse_qs(parsed.query)
                mp = qs.get("model_path", [None])[0]
                self._write_json(200, engine.health(mp))
                return
            self._write_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/api/generate":
                self._write_json(404, {"ok": False, "error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
                out = engine.generate(req)
                self._write_json(200, out)
            except Exception as exc:
                self._write_json(500, {"ok": False, "error": str(exc)})

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[Creator 1 HTTP] {self.address_string()} - {fmt % args}", flush=True)

    httpd = ThreadingHTTPServer((host, port), Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        engine.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MODEL-Creator-1 Local Server & CLI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", type=str, default=None, help="Path to creator1-v1-9m.pt checkpoint")
    ap.add_argument("--generate", type=str, default=None, help="One-shot CLI generation prompt")
    ap.add_argument("--preset", type=str, default="gt")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="creator1_car.json")
    ap.add_argument("--ldr", type=str, default=None)
    args = ap.parse_args()

    ckpt_p = Path(args.model) if args.model else None
    if args.generate:
        eng = Creator1Engine(default_ckpt=ckpt_p)
        try:
            res = eng.generate({"prompt": args.generate, "preset": args.preset, "width": args.width, "seed": args.seed, "modelPath": args.model})
            Path(args.out).write_text(json.dumps(res["doc"], indent=2, ensure_ascii=False), encoding="utf-8")
            if args.ldr:
                Path(args.ldr).write_text(res["ldr"], encoding="utf-8")
            print(json.dumps(res["stats"], indent=2))
        finally:
            eng.close()
    else:
        serve(host=args.host, port=args.port, ckpt=ckpt_p)
