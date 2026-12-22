#!/usr/bin/env python3
"""Top-level launcher for MODEL-Creator-1 local inference server & CLI."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if not SRC.exists():
    # Fallback when launched from model-creator/release/MODEL-Creator-1
    SRC = ROOT.parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v3.server import Creator1Engine, serve  # noqa: E402

if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="MODEL-Creator-1 Local Inference Server & CLI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    default_model = ROOT / "creator1-v1.1-9m.pt"
    if not default_model.exists():
        default_model = ROOT / "creator1-v1-9m.pt"
    ap.add_argument("--model", type=str, default=str(default_model))
    ap.add_argument("--generate", type=str, default=None, help="One-shot CLI generation prompt")
    ap.add_argument("--preset", type=str, default="gt")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="creator1_car.json")
    ap.add_argument("--ldr", type=str, default=None)
    args = ap.parse_args()

    ckpt = Path(args.model) if args.model else None
    if args.generate:
        eng = Creator1Engine(default_ckpt=ckpt)
        try:
            res = eng.generate(
                {
                    "prompt": args.generate,
                    "preset": args.preset,
                    "width": args.width,
                    "seed": args.seed,
                    "modelPath": args.model,
                }
            )
            Path(args.out).write_text(json.dumps(res["doc"], indent=2, ensure_ascii=False), encoding="utf-8")
            if args.ldr:
                Path(args.ldr).write_text(res["ldr"], encoding="utf-8")
            print(json.dumps(res["stats"], indent=2, ensure_ascii=False))
        finally:
            eng.close()
    else:
        serve(host=args.host, port=args.port, ckpt=ckpt)
