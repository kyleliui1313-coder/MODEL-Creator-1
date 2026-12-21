"""Stream & filter pure 4-wheel System cars from Hugging Face `DylanRiden/sets_lego_omr_full`.

Streams `sets_lego_omr_full.jsonl` directly over HTTPS (zero extra parquet deps,
~5 MB RAM), checks each set with real `parse_mpd_file` + TCS LDraw alias resolution,
and saves ONLY genuine 4-wheel System cars (excluding Technic, trains, buildings,
motorcycles, spaceships, 6/8-wheel trucks) into `data/omr_hf_4wheel/`.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODEL_CREATOR_ROOT / "src"))

from data_pipeline.ldraw_parser import (
    build_ldraw_alias_map,
    parse_mpd_file,
    resolve_ldraw_part_id,
)
from env.catalog import PartCatalog
from env.ldraw_bounds import load_or_build_ldraw_multiboxes

HF_JSONL_URL = "https://huggingface.co/datasets/DylanRiden/sets_lego_omr_full/resolve/main/sets_lego_omr_full.jsonl"
OUT_DIR = MODEL_CREATOR_ROOT / "data" / "omr_hf_4wheel"

# Themes that are definitely NOT 4-wheel System road cars
EXCLUDED_THEMES = {
    "1",    # Technic
    "158",  # Star Wars
    "171",  # Star Wars sub
    "236",  # Train / 9V
    "105",  # Train / 12V / RC
    "241",  # Train
    "246",  # Harry Potter
    "155",  # Modular Buildings
    "435",  # Ninjago
    "504",  # Duplo
    "577",  # Minecraft
    "695",  # Super Heroes
    "721",  # Icons ships/landmarks (handled by wheel check too)
}

BAD_NAME_KEYWORDS = (
    "train", "wagon", "locomotive", "railway", "railroad", "station",
    "plane", "aircraft", "helicopter", "jet", "spaceship", "shuttle", "rocket",
    "boat", "ship", "yacht", "submarine", "titanic",
    "motorcycle", "motorbike", "chopper", "scooter", "quad bike", "atv",
    "house", "building", "castle", "tower", "lighthouse", "shop", "store",
    "bridge", "crane", "excavator", "bulldozer", "forklift", "tractor",
    "trailer", "transporter", "hauler", "tow truck", "semi", "articulated",
    "bonsai", "tree", "hut", "home", "base", "moonbase", "corner", "center",
    "stable", "sphinx", "depot", "pitstop", "garage", "command", "starter pack",
    "stardefender", "renegade", "space cruiser", "dog show",
)

# Known tire & wheel part IDs in TCS LDraw catalog (expanded to include Speed Champions 18976/18977/65789 etc.)
EXTRA_TIRE_HINTS = {
    "30648", "50861", "50945", "50951", "18977", "65789", "65790", "30391",
    "3641", "61254", "87697", "92402", "55976", "44309", "56890", "58090",
    "4624", "3483", "30285", "6015", "6582", "55982", "42611", "3139",
}
EXTRA_WHEEL_HINTS = {
    "55981", "30155", "50944", "50943", "18976", "65786", "4624", "6014",
    "6014b", "3482", "30027a", "30027b", "55982", "44292", "56902", "56904",
    "56908", "93595", "11208", "72206",
}


def is_tire_part(pid: str, name: str) -> bool:
    if pid in EXTRA_TIRE_HINTS:
        return True
    nl = name.lower()
    return ("tyre" in nl or "tire" in nl) and "wheel" not in nl


def is_wheel_part(pid: str, name: str) -> bool:
    if pid in EXTRA_WHEEL_HINTS:
        return True
    nl = name.lower()
    return ("wheel" in nl or "rim" in nl) and "tyre" not in nl and "tire" not in nl and "holder" not in nl and "arch" not in nl


def fetch_and_filter_hf_omr(max_sets: int = 2000) -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Clean previous unfiltered files so OUT_DIR stays 100% spotless
    for old_f in OUT_DIR.glob("*.mpd"):
        old_f.unlink()

    cat = PartCatalog(include_ldraw=True)
    cat_ids: Set[str] = set(cat.parts.keys())
    alias_map = build_ldraw_alias_map(cat_ids)
    outer_boxes, _ = load_or_build_ldraw_multiboxes(cat)
    renderable_ids = set(outer_boxes.keys())
    stud_ids = {
        pid
        for pid, pdict in cat.ports_lookup.items()
        if any(p.kind in ("stud", "stud-hole") for p in pdict.values())
    }
    print(f"[HF-OMR] TCS catalog={len(cat_ids)}, renderable={len(renderable_ids)}, aliases={len(alias_map)}")

    # Collect existing local set numbers so we report genuinely NEW sets too
    existing_stems: Set[str] = set()
    for d in [
        MODEL_CREATOR_ROOT.parent / "research" / "tcs-vehicle-survey" / "parts-audit" / "models",
        MODEL_CREATOR_ROOT / "data" / "omr_4wheel_extra",
    ]:
        if d.exists():
            for fp in d.glob("*.mpd"):
                m = re.match(r"^(\d+)", fp.stem)
                if m:
                    existing_stems.add(m.group(1))
    print(f"[HF-OMR] Existing local set numbers: {len(existing_stems)}")

    req = urllib.request.Request(HF_JSONL_URL, headers={"User-Agent": "Mozilla/5.0"})
    scanned = 0
    saved = 0
    saved_new = 0
    saved_big = 0  # >= 120 parts
    manifest: List[Dict[str, object]] = []
    reason_counts: Counter = Counter()

    with urllib.request.urlopen(req, timeout=60) as resp, tempfile.TemporaryDirectory() as td:
        for raw_line in resp:
            if scanned >= max_sets:
                break
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            scanned += 1
            if scanned % 200 == 0:
                print(
                    f"  [progress] scanned={scanned}, saved={saved} (new={saved_new}, >=120p={saved_big}) "
                    f"elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
            try:
                row = json.loads(line)
            except Exception:
                reason_counts["json_err"] += 1
                continue

            snum = str(row.get("set_num") or "").strip()
            mpd_file = str(row.get("mpd_file") or f"{snum}.mpd").strip()
            mpd = row.get("mpd_content") or ""
            meta = row.get("rebrickable_metadata") or {}
            th = str(meta.get("theme_id") or "")
            name = str(meta.get("name") or mpd_file)
            year = str(meta.get("year") or "")

            if not mpd or len(mpd) < 200:
                reason_counts["empty_mpd"] += 1
                continue
            if th in EXCLUDED_THEMES:
                reason_counts["excluded_theme"] += 1
                continue
            nl = name.lower()
            if any(kw in nl for kw in BAD_NAME_KEYWORDS):
                reason_counts["bad_name"] += 1
                continue

            safe_id = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(mpd_file).stem or snum)
            tmp_fp = Path(td) / f"{safe_id}.mpd"
            tmp_fp.write_text(mpd, encoding="utf-8", errors="replace")
            try:
                _, step_parts = parse_mpd_file(tmp_fp)
            except Exception:
                reason_counts["parse_err"] += 1
                continue

            if len(step_parts) < 25 or len(step_parts) > 900:
                reason_counts["part_count_range"] += 1
                continue

            # Resolve aliases and classify
            resolved_insts = []
            tire_pts: List[np.ndarray] = []
            wheel_pts: List[np.ndarray] = []
            n_rend = 0
            n_stud = 0
            n_tech_only = 0
            for sp in step_parts:
                orig_pid = sp.instance.part_id.lower()
                # Skip raw LDraw subparts/stickers
                if orig_pid.startswith(("s\\", "s/", "48\\", "8\\")) or "stkr" in orig_pid:
                    continue
                rpid = resolve_ldraw_part_id(orig_pid, cat_ids, alias_map)
                pos_arr = np.array(sp.instance.position, dtype=np.float64)
                resolved_insts.append((rpid, pos_arr))
                if rpid in renderable_ids:
                    n_rend += 1
                if rpid in stud_ids:
                    n_stud += 1
                spec = cat.parts.get(rpid)
                pname = spec.name if spec else rpid
                cat_kind = spec.canonical_category if spec else ""
                if cat_kind == "tire" or is_tire_part(rpid, pname):
                    tire_pts.append(pos_arr)
                if cat_kind == "wheel" or is_wheel_part(rpid, pname):
                    wheel_pts.append(pos_arr)
                if spec and "technic" in pname.lower() and rpid not in stud_ids:
                    n_tech_only += 1

            n_tot = len(resolved_insts)
            if n_tot < 25 or n_tot > 750:
                reason_counts["resolved_count_range"] += 1
                continue

            # Strict 4-wheel standalone car geometry check!
            w_pts = None
            if len(tire_pts) == 4 and (max(p[1] for p in tire_pts) - min(p[1] for p in tire_pts) <= 8.0):
                w_pts = np.stack(tire_pts, axis=0)
            elif len(wheel_pts) == 4 and (max(p[1] for p in wheel_pts) - min(p[1] for p in wheel_pts) <= 8.0):
                w_pts = np.stack(wheel_pts, axis=0)
            if w_pts is None:
                reason_counts["not_4_wheels"] += 1
                continue

            all_pts = np.stack([p for _, p in resolved_insts], axis=0)
            all_lo = all_pts.min(axis=0)
            all_hi = all_pts.max(axis=0)
            all_ext = np.maximum(all_hi - all_lo, 1.0)
            w_ext = w_pts.max(axis=0) - w_pts.min(axis=0)
            # 1) Wheels must be near the bottom (lower 45% of height), not perched on a tower/tree!
            w_y_rel = (float(w_pts[:, 1].mean()) - float(all_lo[1])) / float(all_ext[1])
            # 2) Wheelbase & track must span a genuine standalone car footprint (eliminates houses/scenes with 1 tiny car!)
            horiz_ext = sorted([float(all_ext[0]), float(all_ext[2])])
            w_horiz = sorted([float(w_ext[0]), float(w_ext[2])])
            # Wheel track >= 16mm, wheelbase >= 24mm, and car spans >= 32% of scene in both horizontal axes
            if (
                w_y_rel > 0.50
                or w_horiz[0] < 16.0
                or w_horiz[1] < 24.0
                or w_horiz[0] / max(horiz_ext[0], 1.0) < 0.35
                or w_horiz[1] / max(horiz_ext[1], 1.0) < 0.32
                or float(all_ext[1]) > horiz_ext[1] * 1.05
            ):
                reason_counts["not_standalone_car_geom"] += 1
                continue

            # Must be predominantly System (studded) + renderable in TCS
            rend_r = n_rend / n_tot
            stud_r = n_stud / n_tot
            if rend_r < 0.55 or stud_r < 0.45:
                reason_counts["low_system_or_rend"] += 1
                continue

            # Reject pure-Technic vehicles that slipped theme filter
            if n_tech_only / n_tot > 0.35:
                reason_counts["too_technic"] += 1
                continue

            # Save .mpd cleanly!
            out_fp = OUT_DIR / f"{safe_id}.mpd"
            out_fp.write_text(mpd, encoding="utf-8", errors="replace")
            saved += 1
            base_num_m = re.match(r"^(\d+)", snum or safe_id)
            base_num = base_num_m.group(1) if base_num_m else safe_id
            is_new = base_num not in existing_stems
            if is_new:
                saved_new += 1
            if n_tot >= 120:
                saved_big += 1

            manifest.append(
                {
                    "file": out_fp.name,
                    "set_num": snum,
                    "name": name,
                    "year": year,
                    "theme_id": th,
                    "parts": n_tot,
                    "rend_ratio": round(rend_r, 3),
                    "stud_ratio": round(stud_r, 3),
                    "tires": len(tire_pts),
                    "wheels": len(wheel_pts),
                    "is_new_vs_local": is_new,
                }
            )

    manifest.sort(key=lambda x: -int(x["parts"]))
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[HF-OMR] Done in {time.perf_counter()-t0:.1f}s! scanned={scanned}, saved={saved} (new={saved_new}, >=120p={saved_big})")
    print(f"[HF-OMR] Skip reasons: {dict(reason_counts.most_common(12))}")
    print("\nTop 25 largest 4-wheel System cars saved:")
    for item in manifest[:25]:
        tag = "NEW" if item["is_new_vs_local"] else "dup"
        print(
            f"  [{tag}] {item['set_num']:10s} ({item['year']}, th={item['theme_id']:3s}) "
            f"{str(item['name'])[:34]:34s} | p={item['parts']:3d} | rend={item['rend_ratio']*100:4.1f}% | stud={item['stud_ratio']*100:4.1f}%"
        )


if __name__ == "__main__":
    fetch_and_filter_hf_omr()
