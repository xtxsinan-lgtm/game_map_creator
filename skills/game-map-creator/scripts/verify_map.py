#!/usr/bin/env python3
"""Step 7: Read-only CI gate verifying map pyramid, city patches, cross-level FFT alignment,
hex road adjacency & zero visual crossings, dynamic layer manifests, and pixel color probes.

Combines:
  - `check_prod_assets.py` (D-112 pyramid dense + sparse_levels + cities + imp_patches + forest + sites)
  - `phase_h_align.py` (cross-level FFT phase correlation for water & relief drift across z0/z1/z2)
  - `check_map_crossings.py` (no two road edges cross except at shared endpoint nodes)
  - `test_guanzhong_green.py` (optional pixel regression probes)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from _img import HexProjection, TileStore, gblur, hex_neighbors_oddq, water_mask_relative


def _phase_corr(a: np.ndarray, b: np.ndarray, win: np.ndarray) -> Tuple[int, int, float]:
    fa, fb = np.fft.rfft2(a * win), np.fft.rfft2(b * win)
    cp = fa * np.conj(fb)
    cp /= np.abs(cp) + 1e-6
    r = np.fft.fftshift(np.fft.irfft2(cp, s=a.shape))
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    conf = float(r[iy, ix] / (r.std() + 1e-9))
    return ix - a.shape[1] // 2, iy - a.shape[0] // 2, conf


def check_cross_level_align(store: TileStore, max_p90_px: float = 10.0) -> Tuple[bool, List[str]]:
    """Estimate cross-level drift at z0 resolution using FFT phase correlation on relief/water."""
    lv_ids = {int(l["z"]) for l in store.meta.get("levels", [])}
    if not {0, 1, 2}.issubset(lv_ids):
        return True, ["[SKIP] align: need dense levels 0, 1, 2"]
    lv0, _ = store.level_info(0)
    tw, th = min(1200, int(lv0["width"])), max(16, int(round(int(lv0["height"]) * min(1.0, 1200.0 / max(1, int(lv0["width"]))))))
    bs = min(128, max(32, min(tw, th) // 2))
    step = max(16, bs // 2)
    hann = np.outer(np.hanning(bs), np.hanning(bs)).astype(np.float32)

    feats = {}
    for z in (0, 1, 2):
        arr = np.asarray(store.stitch_level(z).resize((tw, th), Image.Resampling.BOX), dtype=np.float32)
        lp = gblur(arr.mean(axis=-1), 3.0)
        rf = lp - gblur(lp, 18.0)
        feats[z] = (rf / (rf.std() + 1e-6), gblur(water_mask_relative(arr), 1.5))

    ok = True
    msgs = []
    for za, zb in ((0, 2), (1, 2)):
        mags = []
        for y0 in range(0, th - bs + 1, step):
            for x0 in range(0, tw - bs + 1, step):
                a, b = feats[za][0][y0:y0 + bs, x0:x0 + bs], feats[zb][0][y0:y0 + bs, x0:x0 + bs]
                if a.std() < 0.25 or b.std() < 0.25:
                    continue
                dx, dy, conf = _phase_corr(a - a.mean(), b - b.mean(), hann)
                if conf >= 6.0:
                    mags.append(math.hypot(dx, dy))
        p90 = float(np.percentile(mags, 90)) if mags else 0.0
        passed = p90 <= max_p90_px
        ok &= passed
        msgs.append(f"[{'PASS' if passed else 'FAIL'}] align z{za}<-z{zb}: blocks={len(mags)} p90={p90:.1f}px (<= {max_p90_px:.1f}px)")
    return ok, msgs


def _segs_cross(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float], d: Tuple[float, float]) -> bool:
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])
    d1, d2 = ccw(a, c, d), ccw(b, c, d)
    d3, d4 = ccw(a, b, c), ccw(a, b, d)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def check_hex_roads(hex_map_path: Path) -> Tuple[bool, List[str]]:
    hm = json.loads(hex_map_path.read_text(encoding="utf-8"))
    cols, rows = int(hm["cols"]), int(hm["rows"])
    proj = HexProjection(hm["projection"])
    valid_ids = {h["id"] for h in hm["hexes"]}
    roads = hm.get("roads", [])
    errs: List[str] = []
    segs: List[Tuple[str, str, Tuple[float, float], Tuple[float, float]]] = []
    for i, rd in enumerate(roads):
        hs = rd.get("hexes", [])
        if len(hs) < 2:
            errs.append(f"road[{i}] has <2 hexes")
            continue
        for hid in hs:
            if hid not in valid_ids:
                errs.append(f"road[{i}] references unknown hex {hid!r}")
        for ha, hb in zip(hs, hs[1:]):
            if ha not in valid_ids or hb not in valid_ids:
                continue
            ca, ra = map(int, ha.split(","))
            cb, rb = map(int, hb.split(","))
            if (cb, rb) not in hex_neighbors_oddq(ca, ra, cols, rows):
                errs.append(f"road[{i}] non-adjacent step {ha} -> {hb}")
            segs.append((ha, hb, proj.hex_center(ha), proj.hex_center(hb)))
    # Check visual crossings between disjoint straight segments
    for i in range(len(segs)):
        a1, a2, pa1, pa2 = segs[i]
        for j in range(i + 1, len(segs)):
            b1, b2, pb1, pb2 = segs[j]
            if {a1, a2} & {b1, b2}:
                continue
            if _segs_cross(pa1, pa2, pb1, pb2):
                errs.append(f"road segments cross: ({a1}-{a2}) x ({b1}-{b2})")
    if errs:
        return False, [f"[FAIL] hex/roads: {len(errs)} error(s): " + "; ".join(errs[:5])]
    return True, [f"[PASS] hex/roads: {len(valid_ids)} hexes, {len(roads)} road(s), 0 adjacency/crossing defects"]


def cmd_verify(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    all_ok = True
    report: List[str] = []

    # 1. Pyramid tiles (dense + sparse_levels)
    missing_tiles = []
    total_tiles = 0
    for L in store.all_levels():
        z = int(L["z"])
        for c, r in store.tile_coords(z):
            total_tiles += 1
            p = store.tile_path(z, c, r)
            if not p.exists() or p.stat().st_size == 0:
                missing_tiles.append(f"{z}/{c}_{r}.webp")
    if missing_tiles:
        all_ok = False
        report.append(f"[FAIL] pyramid: {len(missing_tiles)}/{total_tiles} missing: {missing_tiles[:8]}")
    else:
        report.append(f"[PASS] pyramid: {total_tiles} tiles across z{[int(l['z']) for l in store.all_levels()]} intact")

    # 2. Cross-level FFT alignment
    if not a.skip_align:
        ok, msgs = check_cross_level_align(store, max_p90_px=float(a.max_align_p90))
        all_ok &= ok
        report.extend(msgs)

    # 3. City & imp patches
    if a.cities:
        cdir = Path(a.cities)
        cjp = cdir / "cities.json"
        if not cjp.exists():
            all_ok = False
            report.append(f"[FAIL] cities: missing {cjp}")
        else:
            cj = json.loads(cjp.read_text(encoding="utf-8"))
            bad_c, border_c, total_c = [], [], 0
            for grp in (cj.get("levels", {}), cj.get("imp_patches", {})):
                for z, lv in sorted(grp.items()):
                    sites = lv["sites"] if isinstance(lv, dict) and "sites" in lv else lv
                    for sid, m in sorted(sites.items()):
                        total_c += 1
                        fp = cdir / m["file"]
                        if not fp.exists() or fp.stat().st_size == 0:
                            bad_c.append(m["file"])
                            continue
                        if a.check_border:
                            al = np.asarray(Image.open(fp).convert("RGBA"))[..., 3]
                            if max(int(al[0].max()), int(al[-1].max()), int(al[:, 0].max()), int(al[:, -1].max())) > 8:
                                border_c.append(m["file"])
            if bad_c or border_c:
                all_ok = False
                report.append(f"[FAIL] cities: missing={bad_c[:5]} non_zero_border={border_c[:5]}")
            else:
                report.append(f"[PASS] cities: {total_c} patch file(s) intact")

    # 4. Removable forest overlays
    if a.forest:
        fdir = Path(a.forest)
        fj = json.loads((fdir / "forest.json").read_text(encoding="utf-8"))
        miss_f = [m["file"] for m in fj.get("hexes", {}).values() if not (fdir / m["file"]).exists()]
        if miss_f:
            all_ok = False
            report.append(f"[FAIL] forest: missing {miss_f[:5]}")
        else:
            report.append(f"[PASS] forest: {len(fj.get('hexes', {}))} overlay(s) intact")

    # 5. Hex grid & roads
    if a.hex_map:
        ok, msgs = check_hex_roads(Path(a.hex_map))
        all_ok &= ok
        report.extend(msgs)

    # 6. Site probe manifests
    for label, pstr in (("imp_sites", a.imp_sites), ("pasture_sites", a.pasture_sites)):
        if pstr:
            p = Path(pstr)
            d = json.loads(p.read_text(encoding="utf-8"))
            if "hexes" not in d:
                all_ok = False
                report.append(f"[FAIL] {label}: missing 'hexes' key")
            else:
                report.append(f"[PASS] {label}: {len(d['hexes'])} hex entries")

    # 7. Pixel color regression probes
    if a.probes:
        from dynamic_layers import cmd_check_probes
        try:
            cmd_check_probes(argparse.Namespace(pyramid=a.pyramid, probes=a.probes))
            report.append(f"[PASS] probes: {Path(a.probes).name}")
        except SystemExit:
            all_ok = False
            report.append(f"[FAIL] probes: {Path(a.probes).name}")

    for line in report:
        print(line)
    if not all_ok:
        raise SystemExit(1)


def build_parser(sub: Optional[argparse._SubParsersAction] = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__) if sub is None else sub.add_parser("verify", help="Read-only map asset/alignment/road CI gate")
    ap.add_argument("--pyramid", required=True)
    ap.add_argument("--hex-map", default="")
    ap.add_argument("--cities", default="")
    ap.add_argument("--forest", default="")
    ap.add_argument("--imp-sites", default="")
    ap.add_argument("--pasture-sites", default="")
    ap.add_argument("--probes", default="")
    ap.add_argument("--max-align-p90", type=float, default=10.0)
    ap.add_argument("--check-border", action="store_true", help="Fail if city patch 1px outer alpha > 8")
    ap.add_argument("--skip-align", action="store_true")
    ap.set_defaults(fn=cmd_verify)
    return ap


def main(argv: Optional[list] = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
