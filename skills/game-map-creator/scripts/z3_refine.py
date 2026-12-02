#!/usr/bin/env python3
"""Step 3: Sparse z3 (2x micro-detail) 4-wave checkerboard super-resolution pipeline.

Highlights (distilled from Phase P `phase_p_z3_core.py` + `phase_p_z3_refine.py`):
  - Never materializes a huge 19K full bitmap: keeps per-window RGBA `{wid}_final.png` and
    composites any requested box on demand via `z3_region(box3, upto=wid)`.
  - 4-color checkerboard waves `(col & 1, row & 1)` guarantee zero overlap within a wave
    (safe parallel AI generation); subsequent waves inherit already-finalized neighbor overlaps!
  - Canvas-first 3x3 `describe_layout`: oblique painted mountains sit offset from true DEM feet,
    so flat vs mountain/snow ALWAYS follows painted `z2` pixels; DEM injects ridge trend angle
    ONLY where painted map AND DEM agree.
  - Triple anti-drift gate:
      1) sigma=48 low-frequency color lock: `out = ai - G_48(ai) + G_48(ref)` -> lowfreq_dE <= 1.0
      2) `invented_mask` rejects hallucinated snow/dark masses/blue water + `tamper_mask` reverts erased lines
      3) Hard gates: NCC >= 0.80, FFT Nyquist [0.25, 0.5] `hf_gain >= 2.5x`, `lowfreq_dE <= 1.0`, reject <= 6%
  - Registers completed tiles inside `pyramid.json -> sparse_levels` (never pollutes `levels`).

Subcommands:
  plan    --pyramid pyramid/ --work z3_work/ [--all | --box X0 Y0 X1 Y1] [--win-z2 600 448 --overlap-z3 120]
  inputs  --pyramid pyramid/ --work z3_work/ [--hex-map hex_map.json --dem dem.npz] [--wave 0] [--style "..."]
  batches --work z3_work/ [--wave 0] [-n 4]
  ingest  --work z3_work/ --src incoming_dir/
  apply   --pyramid pyramid/ --work z3_work/ [--hex-map hex_map.json --dem dem.npz] [--wave 0] [--redo]
  status  --work z3_work/ [--wave 0]
  check   --pyramid pyramid/ --work z3_work/ [--wave 0]
  tiles   --pyramid pyramid/ --work z3_work/ [--quality 78]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from _img import (
    HexProjection,
    TileStore,
    apply_substrate,
    atomic_save_image,
    atomic_write_json,
    band_energy,
    compute_hillshade,
    fine_shift_bandpass,
    gblur,
    lowfreq_de,
    lum,
    ncc_register_scale_shift,
    resize_float,
    rgb_to_lab,
    save_rgb,
    save_rgba,
    smoothstep,
    substrate_texture,
    water_mask_relative,
)
from dem_tools import sample_dem_npz

DEFAULT_STYLE_DESC = (
    "a hand-painted matte historical/fantasy map (tapered dark-ink brush linework, "
    "muted mineral-pigment washes on fine antique paper/silk grain)"
)

RETRY_TEXT = {
    "moved": "it moved, resized, or reframed features. Keep every feature pixel-for-pixel in place and re-ink ALONG existing lines.",
    "invented": "it ADDED features not in the base (white snow on bare rock, enlarged edge peaks, new dark masses, or darkened water). Paint NO white outside existing white; add nothing.",
    "erased": "it ERASED or replaced existing lines (contours, dune lines, banks, trees). Keep and re-ink every existing line.",
    "timid": "it was too timid — outside outlines it copied the soft blur. Add clearly MORE fine brushwork texture across the whole image while moving nothing.",
    "colour": "it shifted overall colors/brightness. Keep every area's hue and value identical to the base image.",
}


def _load_plan(work: Path) -> Dict[str, Any]:
    p = work / "z3_plan.json"
    if not p.exists():
        raise SystemExit(f"No plan found at {p} — run `plan` first.")
    return json.loads(p.read_text(encoding="utf-8"))


def _filter_wins(plan: Dict[str, Any], ids: Optional[Sequence[str]], wave: Optional[int]) -> List[Dict[str, Any]]:
    id_set = set(ids) if ids else None
    return [
        w for w in plan["windows"]
        if (id_set is None or w["id"] in id_set) and (wave is None or w.get("wave") == wave)
    ]


def _win_box3(plan: Dict[str, Any], w: Dict[str, Any]) -> Tuple[int, int, int, int]:
    sc = int(plan["scale"])
    zw, zh = int(plan["window_z2"][0]), int(plan["window_z2"][1])
    return (int(w["x"]) * sc, int(w["y"]) * sc, (int(w["x"]) + zw) * sc, (int(w["y"]) + zh) * sc)


def _upsample_z2(store: TileStore, plan: Dict[str, Any], box3: Tuple[int, int, int, int]) -> np.ndarray:
    sc = int(plan["scale"])
    x0, y0, x1, y1 = box3
    pad = 4
    sx0, sy0 = x0 // sc - pad, y0 // sc - pad
    sx1, sy1 = -(-x1 // sc) + pad, -(-y1 // sc) + pad
    crop = store.crop(2, sx0, sy0, sx1, sy1)
    big = crop.resize((crop.width * sc, crop.height * sc), Image.Resampling.LANCZOS)
    ox, oy = x0 - sx0 * sc, y0 - sy0 * sc
    return np.asarray(big.crop((ox, oy, ox + (x1 - x0), oy + (y1 - y0))), dtype=np.float32)


def z3_region(store: TileStore, plan: Dict[str, Any], work: Path, box3: Tuple[int, int, int, int],
              upto: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Composite finalized window RGBA sheets over 2x Lanczos z2 inside box3."""
    x0, y0, x1, y1 = box3
    out = _upsample_z2(store, plan, box3)
    cover = np.zeros(out.shape[:2], dtype=np.float32)
    for w in plan["windows"]:
        if upto and w["id"] == upto:
            break
        fp = work / f"{w['id']}_final.png"
        if not fp.exists():
            continue
        wx0, wy0, wx1, wy1 = _win_box3(plan, w)
        ix0, iy0, ix1, iy1 = max(x0, wx0), max(y0, wy0), min(x1, wx1), min(y1, wy1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        rgba = np.asarray(
            Image.open(fp).convert("RGBA").crop((ix0 - wx0, iy0 - wy0, ix1 - wx0, iy1 - wy0)),
            dtype=np.float32,
        )
        al = rgba[..., 3:4] / 255.0
        sl = (slice(iy0 - y0, iy1 - y0), slice(ix0 - x0, ix1 - x0))
        out[sl] = rgba[..., :3] * al + out[sl] * (1.0 - al)
        cover[sl] = np.maximum(cover[sl], al[..., 0])
    return out, cover


def _feather(plan: Dict[str, Any], box3: Tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box3
    W0, H0 = int(plan["canvas"][0]), int(plan["canvas"][1])
    sc = int(plan["scale"])
    f_px = float(plan["feather_z3"])
    w, h = x1 - x0, y1 - y0
    lx, ly = np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5
    fx, fy = np.ones(w, dtype=np.float32), np.ones(h, dtype=np.float32)
    if x0 > 0:
        fx *= smoothstep(lx, 0.0, f_px)
    if x1 < W0 * sc:
        fx *= 1.0 - smoothstep(lx, w - f_px, float(w))
    if y0 > 0:
        fy *= smoothstep(ly, 0.0, f_px)
    if y1 < H0 * sc:
        fy *= 1.0 - smoothstep(ly, h - f_px, float(h))
    return (fy[:, None] * fx[None, :]).astype(np.float32)


def _versions(work: Path, wid: str) -> List[Tuple[int, Path]]:
    out = []
    for ext in ("png", "jpg", "jpeg", "webp"):
        for p in work.glob(f"{wid}_v*.{ext}"):
            m = re.search(r"_v(\d+)\.(png|jpg|jpeg|webp)$", p.name)
            if m:
                out.append((int(m.group(1)), p))
    return sorted(out)


def _painted_masks_z2(z2rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    L = lum(z2rgb)
    bp = np.abs(L - gblur(L, 3.0))
    mtn = smoothstep(gblur(bp, 8.0), 4.0, 11.0)
    lab = rgb_to_lab(z2rgb)
    snow = ((lab[..., 0] > 80.0) & (np.hypot(lab[..., 1], lab[..., 2]) < 16.0)).astype(np.float32)
    return mtn.astype(np.float32), snow


def _dem_window(plan: Dict[str, Any], w: Dict[str, Any], hex_map: Optional[str], dem_path: Optional[str]) -> Tuple[Optional[np.ndarray], np.ndarray]:
    sc = int(plan["scale"])
    ww, wh = int(plan["window_z2"][0]) * sc, int(plan["window_z2"][1]) * sc
    if not (hex_map and dem_path and os.path.exists(hex_map) and os.path.exists(dem_path)):
        return None, np.zeros((wh, ww), dtype=np.float32)
    proj = HexProjection.from_hex_map(hex_map)
    zw, zh = int(plan["window_z2"][0]), int(plan["window_z2"][1])
    xs = w["x"] + (np.arange(ww, dtype=np.float64) + 0.5) * zw / ww
    ys = w["y"] + (np.arange(wh, dtype=np.float64) + 0.5) * zh / wh
    lo_1d, _ = proj.px_to_lonlat(xs, 0.0)
    _, la_1d = proj.px_to_lonlat(0.0, ys)
    LO, LA = np.meshgrid(lo_1d, la_1d)
    elev = sample_dem_npz(dem_path, LO, LA)
    px_m = proj.km_per_px * 1000.0 / sc
    gy, gx = np.gradient(gblur(elev, 1.5), max(1.0, px_m))
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    mtn = smoothstep(gblur(slope, 8.0), 2.5, 7.0)
    mtn = np.clip(gblur(ndi.maximum_filter(mtn, size=min(41, max(3, ww // 20))), 16.0) * 1.4, 0.0, 1.0)
    return elev, mtn.astype(np.float32)


def _describe_layout(z2rgb: np.ndarray, elev: Optional[np.ndarray], dem_mtn: np.ndarray, px_m: float = 200.0) -> Tuple[str, float, bool]:
    """Canvas-first 3x3 layout description (DEM supplies ridge trend ONLY when painted agrees)."""
    names = [["top-left", "top-centre", "top-right"],
             ["middle-left", "centre", "middle-right"],
             ["bottom-left", "bottom-centre", "bottom-right"]]
    trends = ["left-to-right", "upper-left to lower-right", "top-to-bottom", "lower-left to upper-right"]
    pm, ps = _painted_masks_z2(z2rgb)
    h, w = dem_mtn.shape
    pm = resize_float(pm, (w, h))
    ps = resize_float(ps, (w, h))
    gx = gy = None
    if elev is not None:
        gy, gx = np.gradient(gblur(elev, 5.0), max(1.0, px_m))
    lines, agree = [], []
    for r in range(3):
        for c in range(3):
            sl = (slice(r * h // 3, (r + 1) * h // 3), slice(c * w // 3, (c + 1) * w // 3))
            frac, dfrac, snow = float(pm[sl].mean()), float((dem_mtn[sl] > 0.5).mean()), float(ps[sl].mean())
            if frac < 0.25:
                txt = f"- {names[r][c]}: flat open ground — keep it flat and quiet"
            elif frac < 0.5:
                txt = f"- {names[r][c]}: mostly flat ground with minor drawn features (any peak cut by an edge stays that small) — add none"
            else:
                txt = f"- {names[r][c]}: mountains" + (", with snow caps (keep exact size)" if snow > 0.01 else ", bare rock")
                if elev is not None and gx is not None and gy is not None and dfrac > 0.5:
                    jxx, jyy = float((gx[sl] ** 2).mean()), float((gy[sl] ** 2).mean())
                    jxy = float((gx[sl] * gy[sl]).mean())
                    th = 0.5 * math.atan2(2 * jxy, jxx - jyy) + math.pi / 2.0
                    k = int(round((th % math.pi) / (math.pi / 4.0))) % 4
                    hi_m = int(round(float(np.percentile(elev[sl], 90)), -2))
                    txt += f"; real ridge runs {trends[k]}, ~{hi_m} m elevation"
            agree.append((frac >= 0.5) == (dfrac > 0.5))
            lines.append(txt)
    return "\n".join(lines), float(np.mean(agree)), float(ps.mean()) > 0.003


def _half(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    return a[:(h // 2) * 2, :(w // 2) * 2].reshape((h // 2, 2, w // 2, 2) + a.shape[2:]).mean(axis=(1, 3))


def tamper_mask(ai: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Reject pixels where ref had clear mid-freq ink/structure that AI erased or replaced."""
    a = gblur(lum(ai), 2.0) - gblur(lum(ai), 12.0)
    b = gblur(lum(ref), 2.0) - gblur(lum(ref), 12.0)
    s = 14.0
    corr = gblur(a * b, s) / np.sqrt(gblur(a * a, s) * gblur(b * b, s) + 1e-3)
    energy = np.sqrt(gblur(b * b, s))
    bad = (1.0 - smoothstep(corr, 0.20, 0.50)) * smoothstep(energy, 2.0, 4.5)
    dil = ndi.maximum_filter((bad > 0.5).astype(np.float32), size=17)
    return np.clip(gblur(dil, 8.0) * 1.5, 0.0, 1.0).astype(np.float32)


def invented_mask(ai: np.ndarray, ref: np.ndarray, dem_mtn: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    """Reject hallucinated white snow, dark mountain blobs, or new blue water."""
    h, w = ai.shape[:2]
    A, R = _half(ai), _half(ref)
    la, lc = rgb_to_lab(A), rgb_to_lab(R)
    is_white = lambda lb: (lb[..., 0] > 80.0) & (np.hypot(lb[..., 1], lb[..., 2]) < 16.0)
    snow = is_white(la).astype(np.float32) * (1.0 - ndi.maximum_filter(is_white(lc).astype(np.float32), size=11))
    snow *= (gblur(la[..., 0], 3.0) - gblur(lc[..., 0], 3.0) > 5.0)
    snow = (gblur(snow, 5.0) > 0.08).astype(np.float32)

    pm_r = _painted_masks_z2(R)[0]
    thr = 8.0 + 6.0 * np.maximum(_half(dem_mtn), pm_r)
    dark = (gblur(la[..., 0], 10.0) < gblur(lc[..., 0], 10.0) - thr).astype(np.float32)

    wat = water_mask_relative(A) * (1.0 - ndi.maximum_filter(water_mask_relative(R), size=11))
    bluer = gblur(A[..., 2] - A[..., 0], 6.0) - gblur(R[..., 2] - R[..., 0], 6.0)
    wat = ((gblur(wat, 3.0) > 0.15) & (bluer > 8.0)).astype(np.float32)

    m = np.maximum(np.maximum(snow, dark), wat)
    m = np.clip(gblur(ndi.maximum_filter(m, size=21), 10.0) * 1.6, 0.0, 1.0)
    parts = {"snow": int(snow.sum()) * 4, "dark": int(dark.sum()) * 4, "water": int(wat.sum()) * 4}
    return resize_float(m, (w, h)), parts


def _retry_reasons(st: Dict[str, Any], plan: Dict[str, Any]) -> List[str]:
    r = []
    if st["ncc"] < plan["min_ncc"]:
        r.append("moved")
    max_rej = plan["max_reject"]
    if st["reject_invented"] > max_rej * 0.5:
        r.append("invented")
    if st["reject_tamper"] > max_rej * 0.5 or (st["reject_invented"] + st["reject_tamper"] > max_rej and not r):
        r.append("erased")
    if st.get("hf_gain", 99.0) < plan["min_hf_gain"]:
        r.append("timid")
    if st.get("lowfreq_dE", 0.0) > plan["max_de"]:
        r.append("colour")
    return r


def cmd_plan(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    lv2, _ = store.level_info(2)
    W0, H0 = int(lv2["width"]), int(lv2["height"])
    sc = int(a.scale)
    zw, zh = min(W0, int(a.win_z2[0])), min(H0, int(a.win_z2[1]))
    ov3 = min(min(zw, zh) * sc // 2, int(a.overlap_z3))
    fth3 = min(ov3 // 2, int(a.feather_z3))
    step_x = max(1, zw - ov3 // sc)
    step_y = max(1, zh - ov3 // sc)

    nc = 1 if W0 <= zw else -(-(W0 - zw) // step_x) + 1
    nr = 1 if H0 <= zh else -(-(H0 - zh) // step_y) + 1
    xs = [0] if nc == 1 else [int(round(i * (W0 - zw) / (nc - 1))) for i in range(nc)]
    ys = [0] if nr == 1 else [int(round(j * (H0 - zh) / (nr - 1))) for j in range(nr)]

    bx = tuple(a.box) if a.box else (0, 0, W0, H0)
    ws = []
    for wave, (pc, pr) in enumerate(((0, 0), (1, 1), (1, 0), (0, 1))):
        for r in range(pr, nr, 2):
            for c in range(pc, nc, 2):
                x, y = xs[c], ys[r]
                if x < bx[2] and x + zw > bx[0] and y < bx[3] and y + zh > bx[1]:
                    ws.append({"id": f"G{c:02d}_{r:02d}", "x": x, "y": y, "wave": wave})

    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    plan = {
        "version": 1,
        "canvas": [W0, H0],
        "scale": sc,
        "window_z2": [zw, zh],
        "overlap_z3": ov3,
        "feather_z3": fth3,
        "lock_sigma": float(a.lock_sigma),
        "silk_amp": float(a.silk_amp),
        "min_ncc": float(a.min_ncc),
        "min_hf_gain": float(a.min_hf_gain),
        "max_de": float(a.max_de),
        "max_reject": float(a.max_reject),
        "max_tries": int(a.max_tries),
        "windows": ws,
    }
    atomic_write_json(work / "z3_plan.json", plan)
    print(f"planned {len(ws)} windows across 4 checkerboard waves ({nc}x{nr} grid, z2={zw}x{zh}, ov3={ov3}, feather={fth3})")


def cmd_inputs(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    work = Path(a.work)
    plan = _load_plan(work)
    sc = int(plan["scale"])
    ww, wh = int(plan["window_z2"][0]) * sc, int(plan["window_z2"][1]) * sc
    style = a.style or DEFAULT_STYLE_DESC
    for w in _filter_wins(plan, a.ids, a.wave):
        wid = w["id"]
        box3 = _win_box3(plan, w)
        base, _ = z3_region(store, plan, work, box3, upto=wid)
        inp = work / f"{wid}_input.png"
        save_rgb(base, inp)
        elev, mtn = _dem_window(plan, w, a.hex_map, a.dem)
        z2rgb = np.asarray(store.crop(2, w["x"], w["y"], w["x"] + plan["window_z2"][0], w["y"] + plan["window_z2"][1]), dtype=np.float32)
        wat = float(water_mask_relative(z2rgb).mean())
        layout, agree, has_snow = _describe_layout(z2rgb, elev, mtn)
        vs = _versions(work, wid)
        ver = (vs[-1][0] if vs else 0) + 1
        fb = ""
        if vs:
            sp = work / f"{wid}_v{vs[-1][0]}_stats.json"
            if sp.exists():
                reasons = _retry_reasons(json.loads(sp.read_text(encoding="utf-8")), plan)
                if reasons:
                    fb = "\nPREVIOUS ATTEMPT REJECTED — fix:\n" + "\n".join(f"- {RETRY_TEXT[k]}" for k in reasons) + "\n"
        snow_txt = "; keep existing snow caps exact size — no new snow" if has_snow else "; mountains are BARE — paint NO white snow or ice"
        wat_txt = "\nWATER: keep every shoreline exact and pale; add only delicate flowing ripple lines inside water.\n" if wat > 0.004 else ""
        prompt = (
            f"EDIT base image `{inp}` ({ww}x{wh}) and save as `{wid.lower()}_v{ver}`.\n\n"
            f"This is a {sc}x enlargement of a crop from {style}. Because it was upscaled, edges look soft and washes lack fine texture. "
            "Edge bands that already show crisp brushwork come from adjacent finalized tiles — preserve and match them seamlessly.\n\n"
            f"TASK: Re-ink and repaint at full sharpness in place (same composition pixel-for-pixel, finer brushwork across the WHOLE frame):\n"
            f"- crisp, tapered ink outlines with subtle dry-brush breaks along EVERY existing line (remove none);\n"
            f"- fine directional slope texture strokes following existing mountain flanks{snow_txt};\n"
            f"- quiet micro-grain/stippling/short ground strokes across open plains, dunes, and grass;\n"
            f"- individual tiny crown dabs on forests/oases; subtle paper/silk grain throughout.\n\n"
            f"TERRAIN LAYOUT (guidance only — never move or invent landforms):\n{layout}\n"
            f"{wat_txt}{fb}\n"
            f"STRICT RULES:\n"
            f"1. Exact framing {ww}x{wh} — do NOT crop, zoom, shift, or rotate.\n"
            f"2. Every landform stays in exact position/shape/size; anything cut by the frame edge stays cut.\n"
            f"3. Match base colors and brightness exactly.\n"
            f"4. Zero text, labels, grids, borders, buildings, people, animals, or 3D photorealism.\n"
        )
        (work / f"{wid}_prompt.txt").write_text(prompt, encoding="utf-8")
        if elev is not None and a.save_dem:
            hs = compute_hillshade(elev, 200.0)
            save_rgb(np.repeat(hs[..., None] * 255.0, 3, axis=-1), work / f"{wid}_dem.jpg", quality=85)
        print(f"  {wid}: wave={w['wave']} water={wat:.3f} agree={agree:.0%} -> {inp.name}")


def _win_state(work: Path, plan: Dict[str, Any], w: Dict[str, Any]) -> Tuple[str, List[str]]:
    wid = w["id"]
    vs = _versions(work, wid)
    if not vs:
        return "todo", []
    ap = work / f"{wid}_apply.json"
    if not ap.exists() or any(not (work / f"{wid}_v{n}_stats.json").exists() for n, _ in vs):
        return "unapplied", []
    cur = json.loads(ap.read_text(encoding="utf-8"))
    if cur.get("pass") and (cur["reject_invented"] + cur["reject_tamper"]) <= plan["max_reject"]:
        return "ok", []
    last = json.loads((work / f"{wid}_v{vs[-1][0]}_stats.json").read_text(encoding="utf-8"))
    return ("retry" if len(vs) < plan["max_tries"] else "kept"), _retry_reasons(last, plan)


def cmd_batches(a: argparse.Namespace) -> None:
    work = Path(a.work)
    plan = _load_plan(work)
    want = ("todo", "retry", "kept") if a.include_kept else ("todo", "retry")
    todo = [w for w in _filter_wins(plan, a.ids, a.wave) if _win_state(work, plan, w)[0] in want]
    if not todo:
        print("  nothing to batch")
        return
    for old in work.glob(f"{a.prefix}_*.txt"):
        old.unlink()
    n = max(1, min(int(a.n), len(todo)))
    ww, wh = int(plan["window_z2"][0]) * plan["scale"], int(plan["window_z2"][1]) * plan["scale"]
    for i in range(n):
        part = todo[i::n]
        lines = []
        for k, w in enumerate(part, 1):
            vs = _versions(work, w["id"])
            nm = f"{w['id'].lower()}_v{(vs[-1][0] if vs else 0) + 1}"
            lines.append(f"{k}. name `{nm}`\n   brief: {work / (w['id'] + '_prompt.txt')}\n   base:  {work / (w['id'] + '_input.png')}")
        body = (
            f"Execute {len(part)} independent image-EDIT jobs sequentially (output {ww}x{wh}, exact job name).\n"
            "Automatic QC rejects drift, added snow/hills, erased lines, color shift, or blurry output.\n\nJOBS\n"
            + "\n".join(lines) + "\n"
        )
        bp = work / f"{a.prefix}_{i:02d}.txt"
        bp.write_text(body, encoding="utf-8")
        print(f"  {bp.name}: {len(part)} jobs {[w['id'] for w in part]}")


def cmd_ingest(a: argparse.Namespace) -> None:
    work = Path(a.work)
    plan = _load_plan(work)
    ww, wh = int(plan["window_z2"][0]) * plan["scale"], int(plan["window_z2"][1]) * plan["scale"]
    led_p = work / "ingested.json"
    led: Dict[str, Optional[str]] = json.loads(led_p.read_text(encoding="utf-8")) if led_p.exists() else {}
    id_map = {w["id"].lower(): w["id"] for w in plan["windows"]}
    found = []
    for p in sorted(Path(a.src).iterdir()):
        if not p.is_file() or p.name in led:
            continue
        m = re.match(r"^([a-z0-9_]+?)_v\d+(?:[_-](\d+))?\.(png|jpg|jpeg|webp)$", p.name.lower())
        if m and m.group(1) in id_map:
            found.append((int(m.group(2) or 0), p.name, id_map[m.group(1)], p))
    cnt = 0
    for _, fname, wid, p in sorted(found):
        with Image.open(p) as im:
            sw, sh = im.size
        if abs((sw / max(1, sh)) - (ww / max(1, wh))) > 0.03:
            print(f"  WARN {fname}: aspect {sw}x{sh} mismatches {ww}x{wh} -> ignored")
            led[fname] = None
            continue
        vs = _versions(work, wid)
        nv = (vs[-1][0] if vs else 0) + 1
        dst = work / f"{wid}_v{nv}{p.suffix.lower()}"
        shutil.copy2(p, dst)
        led[fname] = dst.name
        cnt += 1
        print(f"  {fname} -> {dst.name}")
    atomic_write_json(led_p, led)
    print(f"ingested {cnt} file(s)")


def cmd_apply(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    work = Path(a.work)
    plan = _load_plan(work)
    ov = int(plan["overlap_z3"])
    lock_sig = float(plan["lock_sigma"])
    silk_amp = float(plan["silk_amp"])
    rank = lambda s: (bool(s["pass"]), (s["reject_invented"] + s["reject_tamper"]) <= plan["max_reject"],
                      -round(s["reject_invented"] + s["reject_tamper"], 2), s["hf_gain"])

    for w in _filter_wins(plan, a.ids, a.wave):
        wid = w["id"]
        vs = _versions(work, wid)
        if not vs:
            print(f"  {wid}: no AI output -> skip")
            continue
        box3 = _win_box3(plan, w)
        ref, _ = z3_region(store, plan, work, box3, upto=wid)
        z2x = _upsample_z2(store, plan, box3)
        _, mtn = _dem_window(plan, w, a.hex_map, a.dem)
        h, ww = ref.shape[:2]
        cur_p = work / f"{wid}_apply.json"
        cur = json.loads(cur_p.read_text(encoding="utf-8")) if (cur_p.exists() and (work / f"{wid}_final.png").exists() and not a.redo) else None
        for n, path in vs:
            sp = work / f"{wid}_v{n}_stats.json"
            if sp.exists() and not a.redo:
                continue
            ai = np.asarray(Image.open(path).convert("RGB").resize((ww, h), Image.Resampling.LANCZOS), dtype=np.float32)
            ai_r, fill, ncc, sc, off = ncc_register_scale_shift(ai, ref, search=0.04, scale_steps=5,
                                                                step=max(2, min(ww, h) // 160), min_ncc=0.5)
            ai_r, foff, _ = fine_shift_bandpass(ai_r, ref, span=4)
            if foff != (0, 0):
                fill = np.roll(fill, (foff[1], foff[0]), (0, 1))
            fill = np.clip(gblur(1.0 - ndi.maximum_filter(1.0 - fill, size=5), 2.0) * 2.0 - 1.0, 0.0, 1.0)
            ai_r = ai_r * fill[..., None] + ref * (1.0 - fill[..., None])
            # Core sigma=48 low-frequency color lock
            sig = min(lock_sig, min(ww, h) * 0.25)
            out = np.clip(ai_r - gblur(ai_r, sig) + gblur(ref, sig), 0.0, 255.0)
            rej, parts = invented_mask(out, ref, mtn)
            tam = tamper_mask(out, ref)
            if silk_amp > 0:
                seed = zlib.crc32(wid.encode()) & 0xFFFF
                out = np.clip(apply_substrate(out, substrate_texture(ww, h, seed=seed, pitch=3.0), silk_amp), 0.0, 255.0)
            keep = fill * (1.0 - rej) * (1.0 - tam)
            alpha = keep * _feather(plan, box3)
            comp = out * alpha[..., None] + ref * (1.0 - alpha[..., None])
            m = min(ov, min(ww, h) // 6)
            sl_in = (slice(m, h - m), slice(m, ww - m)) if m > 0 else (slice(None), slice(None))
            hf_g = band_energy(comp[sl_in]) / max(1e-6, band_energy(z2x[sl_in]))
            de_m, de_p95 = lowfreq_de(comp, z2x, sigma=sig)
            st = {
                "version": n, "src": path.name, "ncc": round(float(ncc), 4), "scale": round(float(sc), 4),
                "offset": [int(off[0] + foff[0]), int(off[1] + foff[1])],
                "hf_gain": round(float(hf_g), 2), "lowfreq_dE": round(float(de_m), 3), "lowfreq_dE_p95": round(float(de_p95), 3),
                "reject_invented": round(float((rej > 0.5).mean()), 4), "reject_tamper": round(float((tam > 0.5).mean()), 4),
                "invented_px": parts,
            }
            st["pass"] = bool(st["ncc"] >= plan["min_ncc"] and st["hf_gain"] >= plan["min_hf_gain"] and st["lowfreq_dE"] <= plan["max_de"])
            atomic_write_json(sp, st)
            better = cur is None or rank(st) > rank(cur)
            print(f"  {wid} v{n}: ncc={st['ncc']:.3f} gain={st['hf_gain']:.2f}x dE={st['lowfreq_dE']:.2f} "
                  f"rej={st['reject_invented']:.1%}/{st['reject_tamper']:.1%} {'PASS' if st['pass'] else 'FAIL'}"
                  f"{' <- final' if better else ''}")
            if better:
                save_rgba(np.dstack([out, alpha * 255.0]), work / f"{wid}_final.png")
                atomic_write_json(cur_p, st)
                cur = st


def cmd_status(a: argparse.Namespace) -> None:
    work = Path(a.work)
    plan = _load_plan(work)
    ws_all = _filter_wins(plan, a.ids, a.wave)
    tot: Counter = Counter()
    for wave in sorted({w.get("wave", 0) for w in ws_all}):
        ws = [w for w in ws_all if w.get("wave", 0) == wave]
        sts = [(w["id"],) + _win_state(work, plan, w) for w in ws]
        c = Counter(s for _, s, _ in sts)
        tot += c
        print(f"  wave {wave}: {len(ws)} windows  " + " ".join(f"{k}={v}" for k, v in sorted(c.items())))
    print("  total: " + " ".join(f"{k}={v}" for k, v in sorted(tot.items())))


def cmd_check(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    work = Path(a.work)
    plan = _load_plan(work)
    ov = int(plan["overlap_z3"])
    ok_all = True
    for w in _filter_wins(plan, a.ids, a.wave):
        wid = w["id"]
        ap = work / f"{wid}_apply.json"
        if not ap.exists() or not (work / f"{wid}_final.png").exists():
            print(f"  {wid}: MISSING")
            ok_all = False
            continue
        st = json.loads(ap.read_text(encoding="utf-8"))
        box3 = _win_box3(plan, w)
        z2x = _upsample_z2(store, plan, box3)
        z3, cover = z3_region(store, plan, work, box3)
        h, ww = z3.shape[:2]
        m = min(ov, min(ww, h) // 6)
        sl = (slice(m, h - m), slice(m, ww - m)) if m > 0 else (slice(None), slice(None))
        gain = band_energy(z3[sl]) / max(1e-6, band_energy(z2x[sl]))
        de, de95 = lowfreq_de(z3, z2x, sigma=min(float(plan["lock_sigma"]), min(ww, h) * 0.25))
        ok = st["ncc"] >= plan["min_ncc"] and gain >= plan["min_hf_gain"] and de <= plan["max_de"]
        ok_all &= ok
        print(f"  {wid}: {'PASS' if ok else 'FAIL'} ncc={st['ncc']:.3f} hf_gain={gain:.2f}x dE={de:.2f} (p95={de95:.2f}) cover={float(cover.mean()):.2f}")
    if not ok_all and a.strict:
        raise SystemExit(1)


def cmd_tiles(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    work = Path(a.work)
    plan = _load_plan(work)
    sc = int(plan["scale"])
    W3, H3 = int(plan["canvas"][0]) * sc, int(plan["canvas"][1]) * sc
    T = store.tile
    cols, rows = (W3 + T - 1) // T, (H3 + T - 1) // T
    zdir = store.root / "3"
    zdir.mkdir(parents=True, exist_ok=True)
    touched = set()
    for w in plan["windows"]:
        if not (work / f"{w['id']}_final.png").exists():
            continue
        x0, y0, x1, y1 = _win_box3(plan, w)
        for r in range(y0 // T, (y1 - 1) // T + 1):
            for c in range(x0 // T, (x1 - 1) // T + 1):
                touched.add((c, r))
    tile_ids = []
    for c, r in sorted(touched, key=lambda x: (x[1], x[0])):
        box3 = (c * T, r * T, min(W3, (c + 1) * T), min(H3, (r + 1) * T))
        rgb, cov = z3_region(store, plan, work, box3)
        if cov.max() < 0.01:
            continue
        save_rgb(rgb, zdir / f"{c}_{r}.webp", quality=int(a.quality), method=int(a.method))
        tile_ids.append(f"{c}_{r}")
    sp_list = [l for l in store.meta.get("sparse_levels", []) if int(l["z"]) != 3]
    sp_list.append({"z": 3, "width": W3, "height": H3, "cols": cols, "rows": rows, "tiles": tile_ids})
    store.meta["sparse_levels"] = sorted(sp_list, key=lambda l: l["z"])
    store.save_meta()
    print(f"wrote {len(tile_ids)} sparse z3 tiles ({W3}x{H3}, q={a.quality}) -> pyramid.json")


def build_parser(sub: Optional[argparse._SubParsersAction] = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__) if sub is None else sub.add_parser("z3", help="Sparse z3 4-wave checkerboard 2x refinement")
    sp = ap.add_subparsers(dest="z3_cmd", required=True)

    pl = sp.add_parser("plan", help="Create 4-wave checkerboard window plan")
    pl.add_argument("--pyramid", required=True)
    pl.add_argument("--work", required=True)
    pl.add_argument("--box", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    pl.add_argument("--scale", type=int, default=2)
    pl.add_argument("--win-z2", type=int, nargs=2, default=[600, 448])
    pl.add_argument("--overlap-z3", type=int, default=120)
    pl.add_argument("--feather-z3", type=int, default=52)
    pl.add_argument("--lock-sigma", type=float, default=48.0)
    pl.add_argument("--silk-amp", type=float, default=1.4)
    pl.add_argument("--min-ncc", type=float, default=0.80)
    pl.add_argument("--min-hf-gain", type=float, default=2.5)
    pl.add_argument("--max-de", type=float, default=1.0)
    pl.add_argument("--max-reject", type=float, default=0.06)
    pl.add_argument("--max-tries", type=int, default=3)
    pl.set_defaults(fn=cmd_plan)

    inp = sp.add_parser("inputs", help="Export window inputs & canvas-first DEM prompts")
    inp.add_argument("--pyramid", required=True)
    inp.add_argument("--work", required=True)
    inp.add_argument("--hex-map", default="")
    inp.add_argument("--dem", default="")
    inp.add_argument("--style", default="")
    inp.add_argument("--wave", type=int)
    inp.add_argument("--ids", nargs="*")
    inp.add_argument("--save-dem", action="store_true")
    inp.set_defaults(fn=cmd_inputs)

    bt = sp.add_parser("batches", help="Split pending/retry wave jobs into N worker briefs")
    bt.add_argument("--work", required=True)
    bt.add_argument("--wave", type=int)
    bt.add_argument("--ids", nargs="*")
    bt.add_argument("-n", type=int, default=4)
    bt.add_argument("--prefix", default="batch")
    bt.add_argument("--include-kept", action="store_true")
    bt.set_defaults(fn=cmd_batches)

    ig = sp.add_parser("ingest", help="Ingest AI result images via idempotent ledger")
    ig.add_argument("--work", required=True)
    ig.add_argument("--src", required=True)
    ig.set_defaults(fn=cmd_ingest)

    ap_ = sp.add_parser("apply", help="Register, lock color, mask hallucinations, rank best version")
    ap_.add_argument("--pyramid", required=True)
    ap_.add_argument("--work", required=True)
    ap_.add_argument("--hex-map", default="")
    ap_.add_argument("--dem", default="")
    ap_.add_argument("--wave", type=int)
    ap_.add_argument("--ids", nargs="*")
    ap_.add_argument("--redo", action="store_true")
    ap_.set_defaults(fn=cmd_apply)

    st = sp.add_parser("status", help="Show per-wave completion status")
    st.add_argument("--work", required=True)
    st.add_argument("--wave", type=int)
    st.add_argument("--ids", nargs="*")
    st.set_defaults(fn=cmd_status)

    ck = sp.add_parser("check", help="Run hard NCC / hf_gain / lowfreq_dE gates")
    ck.add_argument("--pyramid", required=True)
    ck.add_argument("--work", required=True)
    ck.add_argument("--wave", type=int)
    ck.add_argument("--ids", nargs="*")
    ck.add_argument("--strict", action="store_true")
    ck.set_defaults(fn=cmd_check)

    tl = sp.add_parser("tiles", help="Cut sparse z3 WebP tiles & update pyramid.json")
    tl.add_argument("--pyramid", required=True)
    tl.add_argument("--work", required=True)
    tl.add_argument("--quality", type=int, default=78)
    tl.add_argument("--method", type=int, default=4)
    tl.set_defaults(fn=cmd_tiles)
    return ap


def main(argv: Optional[list] = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
