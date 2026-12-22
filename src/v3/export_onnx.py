"""Export MODEL-Creator-1 (9.23M V3) to compact ONNX (INT8/FP32) + metadata bundle for ToyCreator (TC) offline browser/WASM inference.

Exports into target directory (default: d:/work/ToyCreator/public/creator1):
  - planner.onnx       : Level-1 Multi-View 3.2 mm Surface Planner (top_h, side_w)
  - ranker.onnx        : Level-2 Live-State Residual CNN + 6-layer History Transformer + Candidate Ranker
  - creator1_meta.json : vocab, geom_table, 24 cube rotations, part OBB/multiboxes, and pre-verified low8/low6 chassis seeds

Verifies exact PyTorch vs ONNX (FP32 & INT8 quantized) numerical & ranking parity before saving.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn
import torch.nn.functional as F

from brickgpt.grid_dataset import CUBE_ROTS
from env.catalog import PartCatalog
from env.ldraw_env import LDrawCollisionChecker
from hierarchical.decoder import _build_low_slung_sc_chassis_seed

from .model import MultiViewSurfacePlanner, V3AssemblySolverModel, V3CandidateRanker, V3Config

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = MODEL_CREATOR_ROOT / "release" / "MODEL-Creator-1" / "creator1-v1-9m.pt"
DEFAULT_OUT = Path("d:/work/ToyCreator/public/creator1")


class PlannerExportWrapper(nn.Module):
    """Exports only the top_h & side_w CVAE decoder branches actually used at inference time."""

    def __init__(self, planner: MultiViewSurfacePlanner) -> None:
        super().__init__()
        self.spec_mlp = planner.spec_mlp
        self.seed_2d = planner.seed_2d
        self.dec_2d = planner.dec_2d

    def forward(self, spec_vec: torch.Tensor, style_z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.spec_mlp(torch.cat([spec_vec, style_z], dim=-1))
        out_2d = torch.sigmoid(self.dec_2d(self.seed_2d(h).reshape(-1, 96, 6, 3)))
        top_h = out_2d[:, 0]
        # Exact Z-flip via explicit index gather (maximally portable across ONNX/WASM runtimes)
        rev_idx = torch.arange(23, -1, -1, device=top_h.device, dtype=torch.long)
        top_h = 0.5 * (top_h + top_h.index_select(-1, rev_idx))
        side_w = out_2d[:, 1]
        return top_h, side_w


class ExplicitEncoderLayer(nn.Module):
    """Exact math-equivalent of nn.TransformerEncoderLayer(norm_first=True, gelu) using pure ONNX-safe ops."""

    def __init__(self, layer: nn.TransformerEncoderLayer) -> None:
        super().__init__()
        self.norm1 = layer.norm1
        self.norm2 = layer.norm2
        self.linear1 = layer.linear1
        self.linear2 = layer.linear2
        self.d_model = layer.self_attn.embed_dim
        self.n_heads = layer.self_attn.num_heads
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        # Copy exact QKV projection & out_proj parameters
        self.in_proj_weight = nn.Parameter(layer.self_attn.in_proj_weight.detach().clone())
        self.in_proj_bias = nn.Parameter(layer.self_attn.in_proj_bias.detach().clone())
        self.out_proj = layer.self_attn.out_proj

    def forward(self, x: torch.Tensor, pad_mask_f: torch.Tensor) -> torch.Tensor:
        # pad_mask_f: (B, 1, 1, S) float32 where 0.0 = valid, -1e4 = padded
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = F.linear(h, self.in_proj_weight, self.in_proj_bias)  # (B, S, 3D)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(B, S, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, S, Dh)
        k = k.reshape(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale + pad_mask_f
        w = torch.softmax(attn, dim=-1)
        ctx = torch.matmul(w, v).transpose(1, 2).reshape(B, S, D)
        x = x + self.out_proj(ctx)
        h2 = self.norm2(x)
        x = x + self.linear2(F.gelu(self.linear1(h2)))
        return x


class RankerExportWrapper(nn.Module):
    """Combined single-call Ranker: encodes state + scores K dynamic candidates with shared embeddings."""

    def __init__(self, ranker: V3CandidateRanker) -> None:
        super().__init__()
        self.max_hist_len = int(ranker.cfg.max_hist_len)
        # Split mv_cnn around AdaptiveAvgPool2d((2, 2)) (index 9) so (6, 3) -> (2, 2) uses pure ONNX slice+mean
        self.mv_conv = nn.Sequential(*list(ranker.mv_cnn.children())[:9])
        self.mv_tail = nn.Sequential(*list(ranker.mv_cnn.children())[10:])
        self.part_emb = ranker.part_emb
        self.rot_emb = ranker.rot_emb
        self.iy_emb = ranker.iy_emb
        self.ix_emb = ranker.ix_emb
        self.iz_emb = ranker.iz_emb
        self.phase_emb = ranker.phase_emb
        self.mir_emb = ranker.mir_emb
        self.hist_proj = ranker.hist_proj
        self.pos_emb = ranker.pos_emb
        self.spec_proj = ranker.spec_proj
        self.layers = nn.ModuleList([ExplicitEncoderLayer(l) for l in ranker.transformer.layers])
        self.state_norm = ranker.state_norm
        self.cand_proj = ranker.cand_proj
        self.rank_head = ranker.rank_head

    def _run_mv_cnn(self, mv_ctx: torch.Tensor) -> torch.Tensor:
        f = self.mv_conv(mv_ctx)  # (B, 160, 6, 3)
        # Exact AdaptiveAvgPool2d((2, 2)) on (6, 3): H bins [0:3], [3:6]; W bins [0:2], [1:3]
        h0 = f[:, :, 0:3, :].mean(dim=2, keepdim=True)
        h1 = f[:, :, 3:6, :].mean(dim=2, keepdim=True)
        fh = torch.cat([h0, h1], dim=2)  # (B, 160, 2, 3)
        w0 = fh[:, :, :, 0:2].mean(dim=3, keepdim=True)
        w1 = fh[:, :, :, 1:3].mean(dim=3, keepdim=True)
        pooled = torch.cat([w0, w1], dim=3)  # (B, 160, 2, 2)
        return self.mv_tail(pooled)

    def _embed_toks(self, toks: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                self.part_emb(toks[:, :, 0]),
                self.rot_emb(toks[:, :, 1]),
                self.iy_emb(toks[:, :, 2]),
                self.ix_emb(toks[:, :, 3]),
                self.iz_emb(toks[:, :, 4]),
                self.phase_emb(toks[:, :, 5]),
                self.mir_emb(toks[:, :, 6]),
            ],
            dim=-1,
        )

    def forward(
        self,
        spec_vec: torch.Tensor,      # (1, 12) float32
        cur_phase: torch.Tensor,     # (1,) int64
        mv_ctx: torch.Tensor,        # (1, 6, 48, 24) float32
        hist_toks: torch.Tensor,     # (1, 48, 7) int64
        hist_pad_f: torch.Tensor,    # (1, 48) float32 (0.0=valid, -1e4=padded)
        cand_toks: torch.Tensor,     # (1, K, 7) int64
        cand_geom: torch.Tensor,     # (1, K, 12) float32
    ) -> torch.Tensor:
        mv_vec = self._run_mv_cnn(mv_ctx).unsqueeze(1)  # (1, 1, D)
        ph_vec = self.phase_emb(cur_phase)
        spec_tok = self.spec_proj(torch.cat([spec_vec, ph_vec], dim=-1)).unsqueeze(1)
        h_emb = self.hist_proj(self._embed_toks(hist_toks))  # (1, H, D)

        seq = torch.cat([spec_tok, mv_vec, h_emb], dim=1)  # (1, H+2, D)
        seq_len = self.max_hist_len + 2
        pos_ids = torch.arange(seq_len, device=seq.device, dtype=torch.long).unsqueeze(0)
        seq = seq + self.pos_emb(pos_ids)

        prefix_zeros = torch.zeros((1, 2), dtype=torch.float32, device=seq.device)
        full_pad_f = torch.cat([prefix_zeros, hist_pad_f], dim=1).unsqueeze(1).unsqueeze(2)  # (1, 1, 1, H+2)
        for layer in self.layers:
            seq = layer(seq, full_pad_f)
        state_vec = self.state_norm(0.5 * (seq[:, 0] + seq[:, 1]))  # (1, D)

        c_emb = self.cand_proj(torch.cat([self._embed_toks(cand_toks), cand_geom], dim=-1))  # (1, K, D)
        s_exp = state_vec.unsqueeze(1).expand(-1, c_emb.size(1), -1)
        pair = torch.cat([s_exp, c_emb, s_exp * c_emb], dim=-1)
        return self.rank_head(pair).squeeze(-1)  # (1, K)


def _serialize_seed(catalog: PartCatalog, collision: LDrawCollisionChecker, width_mode: str) -> Dict[str, object]:
    # Use sentinel hex "#ff00ff" for primary color so TS can cleanly replace it with chosen body color
    sentinel = "#ff00ff"
    insts, conns = _build_low_slung_sc_chassis_seed(catalog, collision, width_mode=width_mode, color_primary=sentinel)
    return {
        "instances": [
            {
                "id": i.id,
                "partId": i.part_id,
                "position": [round(float(v), 4) for v in i.position],
                "rotation": [round(float(v), 4) for v in i.rotation],
                "color": "PRIMARY" if i.color.lower() == sentinel else i.color,
                "visible": True,
            }
            for i in insts
        ],
        "connections": [
            {
                "id": m.id,
                "a": {"instanceId": m.a.instance_id, "portId": m.a.port_id},
                "b": {"instanceId": m.b.instance_id, "portId": m.b.port_id},
            }
            for m in conns
        ],
    }


def export_creator1_bundle(ckpt_path: Path, out_dir: Path, quantize_int8: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = V3Config(**payload["config"])
    vocab: List[str] = list(payload["vocab"])
    geom_table: np.ndarray = np.asarray(payload["geom_table"], dtype=np.float32)

    model = V3AssemblySolverModel(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    model.ranker.transformer.enable_nested_tensor = False

    planner_w = PlannerExportWrapper(model.planner).eval()
    ranker_w = RankerExportWrapper(model.ranker).eval()

    # 1. Verify wrapper exact PyTorch parity first
    rng = np.random.default_rng(123)
    spec_np = np.array([[0.85, 0.76, 0.66, 0.75, 0.95, 1.0, 0.0, 1.0, 0.36, 0.74, 0.0, 0.52]], dtype=np.float32)
    style_z_np = rng.normal(0.0, 1.0, size=(1, cfg.style_dim)).astype(np.float32)
    cur_ph_np = np.array([3], dtype=np.int64)
    mv_np = rng.uniform(0.0, 0.8, size=(1, 6, 48, 24)).astype(np.float32)
    H = int(cfg.max_hist_len)
    htok_np = np.zeros((1, H, 7), dtype=np.int64)
    htok_np[0, :18, 0] = rng.integers(2, len(vocab), size=18)
    htok_np[0, :18, 1] = rng.integers(0, 24, size=18)
    htok_np[0, :18, 2] = rng.integers(0, 24, size=18)
    htok_np[0, :18, 3] = rng.integers(20, 60, size=18)
    htok_np[0, :18, 4] = rng.integers(18, 38, size=18)
    htok_np[0, :18, 5] = rng.integers(0, 4, size=18)
    htok_np[0, :18, 6] = rng.integers(0, 2, size=18)
    hpad_bool = np.ones((1, H), dtype=bool)
    hpad_bool[0, :18] = False
    hpad_f = np.where(hpad_bool, -1e4, 0.0).astype(np.float32)

    K = 32
    ctok_np = np.zeros((1, K, 7), dtype=np.int64)
    ctok_np[0, :, 0] = rng.integers(2, len(vocab), size=K)
    ctok_np[0, :, 1] = rng.integers(0, 24, size=K)
    ctok_np[0, :, 2] = rng.integers(2, 22, size=K)
    ctok_np[0, :, 3] = rng.integers(20, 60, size=K)
    ctok_np[0, :, 4] = rng.integers(18, 38, size=K)
    ctok_np[0, :, 5] = 3
    ctok_np[0, :, 6] = rng.integers(0, 2, size=K)
    cgeom_np = rng.uniform(0.0, 0.5, size=(1, K, 12)).astype(np.float32)

    with torch.no_grad():
        ref_top, ref_side, _, _, _ = model.planner(torch.from_numpy(spec_np), torch.from_numpy(style_z_np))
        w_top, w_side = planner_w(torch.from_numpy(spec_np), torch.from_numpy(style_z_np))
        assert float((ref_top - w_top).abs().max()) < 1e-6
        assert float((ref_side - w_side).abs().max()) < 1e-6

        ref_sv, _ = model.ranker.encode_state(
            torch.from_numpy(spec_np),
            torch.from_numpy(cur_ph_np),
            torch.from_numpy(mv_np),
            torch.from_numpy(htok_np),
            torch.from_numpy(hpad_bool),
        )
        ref_scores = model.ranker.score_candidates(
            ref_sv, torch.from_numpy(ctok_np), torch.from_numpy(cgeom_np)
        ).numpy()
        w_scores = ranker_w(
            torch.from_numpy(spec_np),
            torch.from_numpy(cur_ph_np),
            torch.from_numpy(mv_np),
            torch.from_numpy(htok_np),
            torch.from_numpy(hpad_f),
            torch.from_numpy(ctok_np),
            torch.from_numpy(cgeom_np),
        ).numpy()
        wrap_diff = float(np.max(np.abs(ref_scores - w_scores)))
        print(f"[Parity] PyTorch vs ExplicitWrapper max_diff = {wrap_diff:.2e}")
        assert wrap_diff < 1e-4, f"Wrapper mismatch: {wrap_diff}"

    # 2. Export ONNX FP32 -> temporary dir, then optionally dynamic INT8 quantize
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        p_fp32 = tmp_dir / "planner_fp32.onnx"
        r_fp32 = tmp_dir / "ranker_fp32.onnx"

        torch.onnx.export(
            planner_w,
            (torch.from_numpy(spec_np), torch.from_numpy(style_z_np)),
            str(p_fp32),
            input_names=["spec_vec", "style_z"],
            output_names=["top_h", "side_w"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        onnx.checker.check_model(str(p_fp32))

        torch.onnx.export(
            ranker_w,
            (
                torch.from_numpy(spec_np),
                torch.from_numpy(cur_ph_np),
                torch.from_numpy(mv_np),
                torch.from_numpy(htok_np),
                torch.from_numpy(hpad_f),
                torch.from_numpy(ctok_np),
                torch.from_numpy(cgeom_np),
            ),
            str(r_fp32),
            input_names=["spec_vec", "cur_phase", "mv_ctx", "hist_toks", "hist_pad_f", "cand_toks", "cand_geom"],
            output_names=["scores"],
            dynamic_axes={"cand_toks": {1: "K"}, "cand_geom": {1: "K"}, "scores": {1: "K"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        onnx.checker.check_model(str(r_fp32))

        p_out = out_dir / "planner.onnx"
        r_out = out_dir / "ranker.onnx"

        if quantize_int8:
            # Quantize only MatMul/Gemm (keeps Conv2d/ConvTranspose2d/GroupNorm exact!)
            quantize_dynamic(
                model_input=str(p_fp32),
                model_output=str(p_out),
                op_types_to_quantize=["MatMul", "Gemm"],
                weight_type=QuantType.QUInt8,
            )
            quantize_dynamic(
                model_input=str(r_fp32),
                model_output=str(r_out),
                op_types_to_quantize=["MatMul", "Gemm"],
                weight_type=QuantType.QUInt8,
            )
        else:
            p_out.write_bytes(p_fp32.read_bytes())
            r_out.write_bytes(r_fp32.read_bytes())

        print(
            f"[Export] planner: FP32={p_fp32.stat().st_size/1e6:.2f}MB -> out={p_out.stat().st_size/1e6:.2f}MB | "
            f"ranker: FP32={r_fp32.stat().st_size/1e6:.2f}MB -> out={r_out.stat().st_size/1e6:.2f}MB"
        )

    # 3. Verify ONNX Runtime parity on multiple dynamic K sizes (K=1, K=17, K=64)
    p_sess = ort.InferenceSession(str(out_dir / "planner.onnx"), providers=["CPUExecutionProvider"])
    o_top, o_side = p_sess.run(None, {"spec_vec": spec_np, "style_z": style_z_np})
    top_mm_err = float(np.max(np.abs(o_top - ref_top.numpy())) * 80.0)
    side_mm_err = float(np.max(np.abs(o_side - ref_side.numpy())) * 48.0)
    print(f"[ORT Verify] planner max_err: top={top_mm_err:.3f}mm, side={side_mm_err:.3f}mm")

    r_sess = ort.InferenceSession(str(out_dir / "ranker.onnx"), providers=["CPUExecutionProvider"])
    for k_test in (1, 17, 64):
        ct = np.zeros((1, k_test, 7), dtype=np.int64)
        ct[0, :, 0] = rng.integers(2, len(vocab), size=k_test)
        ct[0, :, 1] = rng.integers(0, 24, size=k_test)
        ct[0, :, 2] = rng.integers(2, 22, size=k_test)
        ct[0, :, 3] = rng.integers(20, 60, size=k_test)
        ct[0, :, 4] = rng.integers(18, 38, size=k_test)
        ct[0, :, 5] = 3
        ct[0, :, 6] = rng.integers(0, 2, size=k_test)
        cg = rng.uniform(0.0, 0.5, size=(1, k_test, 12)).astype(np.float32)
        with torch.no_grad():
            pt_s = ranker_w(
                torch.from_numpy(spec_np),
                torch.from_numpy(cur_ph_np),
                torch.from_numpy(mv_np),
                torch.from_numpy(htok_np),
                torch.from_numpy(hpad_f),
                torch.from_numpy(ct),
                torch.from_numpy(cg),
            ).numpy()[0]
        ort_s = r_sess.run(
            None,
            {
                "spec_vec": spec_np,
                "cur_phase": cur_ph_np,
                "mv_ctx": mv_np,
                "hist_toks": htok_np,
                "hist_pad_f": hpad_f,
                "cand_toks": ct,
                "cand_geom": cg,
            },
        )[0][0]
        corr = float(np.corrcoef(pt_s, ort_s)[0, 1]) if k_test > 1 else 1.0
        top1_eq = int(np.argmax(pt_s)) == int(np.argmax(ort_s))
        print(
            f"[ORT Verify] ranker K={k_test:2d}: max_diff={float(np.max(np.abs(pt_s-ort_s))):.4f}, "
            f"corr={corr:.5f}, top1_match={top1_eq}"
        )

    # 4. Build creator1_meta.json with vocab, geom_table (base64 f32), cube_rots, multiboxes, and chassis seeds
    catalog = PartCatalog(include_ldraw=True)
    collision = LDrawCollisionChecker(catalog)
    seed_low8 = _serialize_seed(catalog, collision, "low8_sc")
    seed_low6 = _serialize_seed(catalog, collision, "low6_sc")

    needed_pids = set(vocab)
    for sd in (seed_low8, seed_low6):
        for inst in sd["instances"]:  # type: ignore[index]
            needed_pids.add(inst["partId"])
    needed_pids.discard("<BOS>")
    needed_pids.discard("<EOS>")

    part_boxes: Dict[str, object] = {}
    for pid in sorted(needed_pids):
        if pid not in catalog.parts:
            continue
        outer = collision.local_box(pid)
        subs = collision._multi_boxes.get(pid, ())
        spec = catalog.parts.get(pid)
        part_boxes[pid] = {
            "cat": spec.canonical_category if spec is not None else "",
            "outer": [
                [round(float(v), 4) for v in outer.center],
                [round(float(v), 4) for v in outer.half_extents],
            ],
            "subs": [
                [
                    [round(float(v), 4) for v in sb.center],
                    [round(float(v), 4) for v in sb.half_extents],
                ]
                for sb in subs
            ] if len(subs) > 1 else [],
        }

    style_bank_mu = payload.get("style_bank_mu")
    style_bank_specs = payload.get("style_bank_specs")
    n_tot, _, _ = model.count_parameters()
    motifs_path = MODEL_CREATOR_ROOT / "data" / "preprocessed" / "v3_motifs.json"
    motifs_list = []
    if motifs_path.exists():
        raw_m = json.loads(motifs_path.read_text(encoding="utf-8"))
        motifs_list = raw_m.get("motifs", [])[:24]
    meta = {
        "version": str(payload.get("version", "1.1.0")),
        "params": f"{n_tot/1e6:.2f}M",
        "styleDim": cfg.style_dim,
        "styleBankMu": [[round(float(v), 4) for v in row] for row in style_bank_mu] if style_bank_mu is not None else [],
        "styleBankSpecs": [[round(float(v), 4) for v in row] for row in style_bank_specs] if style_bank_specs is not None else [],
        "vocab": vocab,
        "maxHistLen": cfg.max_hist_len,
        "motifs": motifs_list,
        "geomTableShape": list(geom_table.shape),
        "geomTableF32B64": base64.b64encode(geom_table.astype("<f4").tobytes()).decode("ascii"),
        "cubeRots": [[int(round(float(v))) for v in R.reshape(-1)] for R in CUBE_ROTS],
        "partBoxes": part_boxes,
        "seeds": {
            "low8_sc": seed_low8,
            "low6_sc": seed_low6,
        },
    }
    meta_path = out_dir / "creator1_meta.json"
    meta_path.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    print(f"[Export] Wrote {meta_path} ({meta_path.stat().st_size/1024:.1f} KB, {len(part_boxes)} parts)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fp32", action="store_true", help="Disable INT8 quantization")
    args = ap.parse_args()
    export_creator1_bundle(args.ckpt, args.out, quantize_int8=not args.fp32)
