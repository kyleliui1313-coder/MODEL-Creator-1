"""Fetch additional official 4-wheel LEGO LDraw OMR car models into data/omr_4wheel_extra/.

Sources:
  1. Undownloaded 4-wheel car categories from ToyCreatorStudio's verified ldraw-vehicles.csv
     ('轿车与客车', '警消与服务车', and compact/4-wheel sets from '卡车与运输车').
  2. Newer Speed Champions / Creator / City 4-wheel cars from Hugging Face
     `DylanRiden/sets_lego_omr_full` (if reachable) or LDraw OMR search pages.
"""

from __future__ import annotations

import csv
import html
import json
import re
import time
import urllib.request as u
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MODEL_CREATOR_ROOT = Path(__file__).resolve().parents[2]
STUDIO_ROOT = MODEL_CREATOR_ROOT.parent
SURVEY_CSV = STUDIO_ROOT / "research" / "tcs-vehicle-survey" / "ldraw-vehicles.csv"
EXISTING_MODELS_DIR = STUDIO_ROOT / "research" / "tcs-vehicle-survey" / "parts-audit" / "models"
OUT_DIR = MODEL_CREATOR_ROOT / "data" / "omr_4wheel_extra"

HEADERS = {"User-Agent": "ToyCreatorStudio 4-wheel vehicle research/1.0"}


def _get_bytes(url: str, timeout: int = 18) -> bytes:
    req = u.Request(url, headers=HEADERS)
    with u.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _fetch_from_ldraw_csv(max_sets: int = 160) -> Tuple[int, int]:
    """Download undownloaded 4-wheel car sets listed in ldraw-vehicles.csv."""
    if not SURVEY_CSV.exists():
        print(f"[CSV] Missing {SURVEY_CSV}")
        return 0, 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing_sets = {p.stem.split("_")[0] for p in EXISTING_MODELS_DIR.glob("*.mpd")} if EXISTING_MODELS_DIR.exists() else set()
    existing_sets |= {p.stem.split("_")[0] for p in OUT_DIR.glob("*.mpd")}

    rows = list(csv.reader(open(SURVEY_CSV, encoding="utf-8-sig")))[1:]
    # Prioritize passenger cars & service/police cars first, then pickup/camper/compact trucks (<= 450 parts)
    target_rows = []
    for r in rows:
        if len(r) < 7:
            continue
        set_id, name, cat, n_parts_str, theme, omr_url, n_models_str = r[:7]
        if set_id in existing_sets or not omr_url.startswith("http"):
            continue
        try:
            n_parts = int(n_parts_str)
        except ValueError:
            n_parts = 200
        if cat == "轿车与客车":
            prio = 0
        elif cat == "警消与服务车" and n_parts <= 420:
            prio = 1
        elif cat == "卡车与运输车" and n_parts <= 360:
            prio = 2
        elif cat in ("赛车与跑车", "竞速主题车辆", "越野与沙滩车"):
            prio = 0
        else:
            continue
        target_rows.append((prio, n_parts, set_id, name, cat, omr_url))

    target_rows.sort()
    target_rows = target_rows[:max_sets]
    print(f"[OMR CSV] Targeting {len(target_rows)} undownloaded 4-wheel candidate sets...", flush=True)

    downloaded_files = 0
    failed_sets = 0

    def _download_one(item: Tuple[int, int, str, str, str, str]) -> int:
        _, _, set_id, name, cat, omr_url = item
        time.sleep(0.22)
        try:
            page_html = html.unescape(_get_bytes(omr_url, timeout=16).decode("utf-8", errors="ignore"))
            links = list(
                dict.fromkeys(
                    re.findall(
                        r'<img[^>]+src="(https://library\.ldraw\.org/media/omr_models/\d+/[^"]+?)\.png(?:\?[^"]*)?"',
                        page_html,
                        re.I,
                    )
                )
            )
            if not links:
                return 0
            count = 0
            for idx, base_link in enumerate(links[:3]):
                out_mpd = OUT_DIR / f"{set_id}_{idx}.mpd"
                if out_mpd.exists():
                    continue
                time.sleep(0.15)
                raw = _get_bytes(base_link + ".mpd", timeout=20)
                if not raw.lstrip(b"\xef\xbb\xbf \n\r\t").startswith(b"0 "):
                    continue
                out_mpd.write_bytes(raw)
                count += 1
            return count
        except Exception:
            return -1

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, res in enumerate(pool.map(_download_one, target_rows), start=1):
            if res > 0:
                downloaded_files += res
            elif res < 0:
                failed_sets += 1
            if i % 20 == 0 or i == len(target_rows):
                print(
                    f"  [OMR CSV] checked {i}/{len(target_rows)} sets -> +{downloaded_files} .mpd files (errors={failed_sets})",
                    flush=True,
                )
    return downloaded_files, failed_sets


def _fetch_extra_speed_champions_from_omr() -> int:
    """Query LDraw OMR directly for newer Speed Champions (75xxx / 76xxx) & Creator 4-wheel sets."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing_sets = {p.stem.split("_")[0] for p in EXISTING_MODELS_DIR.glob("*.mpd")} if EXISTING_MODELS_DIR.exists() else set()
    existing_sets |= {p.stem.split("_")[0] for p in OUT_DIR.glob("*.mpd")}

    # Query OMR search pages for Speed Champions (758xx / 768xx / 769xx) & Creator cars (31xxx)
    found_set_urls: Dict[str, str] = {}
    for query in ("769", "768", "758", "603", "604", "311"):
        try:
            url = f"https://library.ldraw.org/omr/sets?search={query}"
            page = html.unescape(_get_bytes(url, timeout=16).decode("utf-8", errors="ignore"))
            # Extract links like /omr/sets/12345 alongside set numbers
            for href, text in re.findall(r'<a[^>]+href="(https://library\.ldraw\.org/omr/sets/\d+|/omr/sets/\d+)"[^>]*>([^<]+)</a>', page, re.I):
                m = re.search(r"\b((?:758|768|769|603|604|311)\d{2}-\d)\b", text)
                if m:
                    sid = m.group(1)
                    full_u = href if href.startswith("http") else ("https://library.ldraw.org" + href)
                    if sid not in existing_sets:
                        found_set_urls[sid] = full_u
            time.sleep(0.3)
        except Exception as e:
            print(f"  [OMR Search '{query}'] skipped: {str(e)[:80]}", flush=True)

    print(f"[OMR Search] Found {len(found_set_urls)} newer Speed Champions / City / Creator sets on OMR!", flush=True)
    added = 0

    def _grab(pair: Tuple[str, str]) -> int:
        sid, set_url = pair
        time.sleep(0.22)
        try:
            page = html.unescape(_get_bytes(set_url, timeout=16).decode("utf-8", errors="ignore"))
            links = list(
                dict.fromkeys(
                    re.findall(
                        r'<img[^>]+src="(https://library\.ldraw\.org/media/omr_models/\d+/[^"]+?)\.png(?:\?[^"]*)?"',
                        page,
                        re.I,
                    )
                )
            )
            cnt = 0
            for idx, base_link in enumerate(links[:2]):
                out_mpd = OUT_DIR / f"{sid}_{idx}.mpd"
                if out_mpd.exists():
                    continue
                raw = _get_bytes(base_link + ".mpd", timeout=20)
                if raw.lstrip(b"\xef\xbb\xbf \n\r\t").startswith(b"0 "):
                    out_mpd.write_bytes(raw)
                    cnt += 1
            return cnt
        except Exception:
            return 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        for c in pool.map(_grab, list(found_set_urls.items())[:80]):
            added += c
    print(f"[OMR Search] Downloaded +{added} newer .mpd models!", flush=True)
    return added


if __name__ == "__main__":
    t0 = time.perf_counter()
    n1, err1 = _fetch_from_ldraw_csv(max_sets=140)
    n2 = _fetch_extra_speed_champions_from_omr()
    tot = len(list(OUT_DIR.glob("*.mpd")))
    print(f"[Fetch Done in {time.perf_counter()-t0:.1f}s] +{n1} from CSV, +{n2} from OMR search -> total extra .mpd={tot}", flush=True)
