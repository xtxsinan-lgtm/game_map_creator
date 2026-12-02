#!/usr/bin/env python3
"""Step 2: Base map (z2) assembly, NCC registration, seam repair, destriping, low-freq grading,
WebP pyramid slicing, and aligned odd-q hex grid generation + verification overlay.

Distills Phases A, B, D, F, G, J, M, N from xiyu_strategy into clean generic commands.

Subcommands:
  context   --work out/ --id T11 [--size 1536] [--full]
  compose   --work out/ --out out/_full.png [--ids T11,T12] [--mode level|feather]
  seam      --work out/ --a T10 --b T11 [--half 768 --core 0.5 --size 1536]
  destripe  --src in.png --out out.png --axis x|y --box x0 y0 x1 y1 [--sigmas 160 50 25]
  grade     --src in.png --fixes grade_fixes.json --out near.png
  pyramid   --near near.png [--mid mid.png] [--far far.png] --out pyramid/ [--tile 1024] [--proj projection.json]
  hex-grid  --config project.json --dem dem.npz --out hex_map.json [--promote-small-hills 6]
  overlay   --hex-map hex_map.json --base near.png --out hex_on_art.jpg [--scale 2]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from _img import (
    DEFAULT_QUALITY,
    HexProjection,
    apply_substrate,
    atomic_save_image,
    atomic_write_json,
    gblur,
    hex_neighbors_oddq,
    load_font,
    load_rgb,
    ncc_register_scale_shift,
    nconv,
    resize_float,
    rgb_to_hsv,
    save_rgb,
    smoothstep,
    substrate_texture,
)
from dem_tools import sample_dem_npz


def _latest_ver(directory: Path, stem: str) -> Optional[Path]:
    hits = []
    for ext in ("png", "jpg", "jpeg", "webp"):
        for p in directory.glob(f"{stem}_v*.{ext}"):
            m = re.search(r"_v(\d+)\.", p.name)
            if m:
                hits.append((int(m.group(1)), p))
    return max(hits)[1] if hits else None


def _gen_on_box(gen_dir: Path, tile: Dict[str, Any], trim: float = 0.0) -> Optional[Image.Image]:
    f = _latest_ver(gen_dir, tile["id"])
    if f is None:
        return None
    b = tile["box_px"]
    im = Image.open(f).convert("RGB")
    if trim > 0:
        dx, dy = round(im.width * trim), round(im.height * trim)
        im = im.crop((dx, dy, max(dx + 1, im.width - dx), max(dy + 1, im.height - dy)))
    return im.resize((b[2] - b[0], b[3] - b[1]), Image.Resampling.LANCZOS)


def _blur1d(v: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(round(3.0 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / max(sigma, 1e-3)) ** 2).astype(np.float32)
    num = np.stack([np.convolve(v[:, c] * m, k, "same") for c in range(v.shape[1])], axis=1)
    den = np.convolve(m, k, "same")[:, None]
    return num / np.maximum(den, 1e-6)


def fill_canvas_edges(arr: np.ndarray, valid: np.ndarray, box: Sequence[int], W: int, H: int, K: int = 480) -> Tuple[np.ndarray, np.ndarray]:
    """Linearly stretch outer K px to canvas borders after registration shift (avoids mirror symmetry on rivers)."""
    v = valid > 0.5
    if not v.any():
        return arr, valid
    arr = arr.copy()
    rows = np.nonzero(v.mean(axis=1) > 0.5)[0]
    cols = np.nonzero(v.mean(axis=0) > 0.5)[0]
    if not len(rows) or not len(cols):
        return arr, valid
    c0, c1, r0, r1 = int(cols.min()), int(cols.max()) + 1, int(rows.min()), int(rows.max()) + 1
    h, w = arr.shape[:2]
    if box[0] == 0 and c0 > 0:
        k = min(K, c1 - c0)
        idx = np.round(np.linspace(0, k - 1, c0 + k)).astype(int)
        arr[:, :c0 + k] = arr[:, c0:c0 + k][:, idx]
    if box[2] == W and c1 < w:
        k = min(K, c1 - c0)
        idx = np.round(np.linspace(0, k - 1, w - c1 + k)).astype(int)
        arr[:, c1 - k:] = arr[:, c1 - k:c1][:, idx]
    if box[1] == 0 and r0 > 0:
        k = min(K, r1 - r0)
        idx = np.round(np.linspace(0, k - 1, r0 + k)).astype(int)
        arr[:r0 + k, :] = arr[r0:r0 + k, :][idx, :]
    if box[3] == H and r1 < h:
        k = min(K, r1 - r0)
        idx = np.round(np.linspace(0, k - 1, h - r1 + k)).astype(int)
        arr[r1 - k:, :] = arr[r1 - k:r1, :][idx, :]
    vo = valid.copy()
    vo[0 if box[1] == 0 else r0: h if box[3] == H else r1,
       0 if box[0] == 0 else c0: w if box[2] == W else c1] = 1.0
    return arr, vo


def _soften_valid(valid: np.ndarray, n: int) -> np.ndarray:
    ys, xs = np.nonzero(valid > 0.5)
    if not len(ys) or n <= 0:
        return valid
    h, w = valid.shape
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    fy = np.clip(np.minimum(np.arange(h) - y0, y1 - 1 - np.arange(h)) / n, 0.0, 1.0)
    fx = np.clip(np.minimum(np.arange(w) - x0, x1 - 1 - np.arange(w)) / n, 0.0, 1.0)
    if y0 == 0:
        fy[:n] = 1.0
    if y1 == h:
        fy[max(0, h - n):] = 1.0
    if x0 == 0:
        fx[:n] = 1.0
    if x1 == w:
        fx[max(0, w - n):] = 1.0
    cos_r = lambda t: 0.5 - 0.5 * np.cos(math.pi * t)
    return (valid * np.outer(cos_r(fy), cos_r(fx))).astype(np.float32)


def _seam_weight(w: int, h: int, axis: str, core: float = 0.5, feather: float = 0.15) -> np.ndarray:
    n = w if axis == "x" else h
    x = (np.arange(n, dtype=np.float32) + 0.5) / max(1, n)
    lo, hi = 0.5 - core * 0.5, 0.5 + core * 0.5
    r = np.ones(n, dtype=np.float32)
    f = max(feather, 1e-4)
    r[x < lo] = 0.5 - 0.5 * np.cos(math.pi * np.clip((x[x < lo] - (lo - f)) / f, 0.0, 1.0))
    r[x > hi] = 0.5 - 0.5 * np.cos(math.pi * np.clip(((hi + f) - x[x > hi]) / f, 0.0, 1.0))
    return np.outer(np.ones(h, np.float32), r) if axis == "x" else np.outer(r, np.ones(w, np.float32))


def apply_seams(out: np.ndarray, filled: np.ndarray, seam_dir: Path, min_ncc: float = 0.75) -> np.ndarray:
    """Apply seam-repair windows strictly ordered by JSON `created` timestamp."""
    if not seam_dir.is_dir():
        return out
    jfs = list(seam_dir.glob("*.json"))
    jfs.sort(key=lambda p: (json.loads(p.read_text(encoding="utf-8")).get("created", p.stat().st_mtime), p.name))
    Hc, Wc = filled.shape
    for jf in jfs:
        s = json.loads(jf.read_text(encoding="utf-8"))
        name = jf.stem
        img_p = _latest_ver(seam_dir, name)
        if img_p is None:
            continue
        x0, y0, x1, y1 = [int(v) for v in s["box"]]
        if filled[y0:y1, x0:x1].mean() < 0.9:
            continue
        w, h = x1 - x0, y1 - y0
        im = Image.open(img_p).convert("RGB")
        trim = float(s.get("trim", 0.0))
        if trim > 0:
            dx, dy = round(im.width * trim), round(im.height * trim)
            im = im.crop((dx, dy, im.width - dx, im.height - dy))
        arr = np.asarray(im.resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)
        ref = out[y0:y1, x0:x1]
        wfull = _seam_weight(w, h, s["axis"], float(s.get("core", 0.5)), float(s.get("feather", 0.15)))
        n = min(96, max(8, min(w, h) // 6))
        fy = np.clip(np.minimum((np.arange(h) + 0.5) / n if y0 > 0 else np.inf,
                                (h - np.arange(h) - 0.5) / n if y1 < Hc else np.inf), 0.0, 1.0)
        fx = np.clip(np.minimum((np.arange(w) + 0.5) / n if x0 > 0 else np.inf,
                                (w - np.arange(w) - 0.5) / n if x1 < Wc else np.inf), 0.0, 1.0)
        wfull *= np.outer(0.5 - 0.5 * np.cos(math.pi * fy), 0.5 - 0.5 * np.cos(math.pi * fx)).astype(np.float32)
        outer = (wfull < 1e-3).astype(np.float32)
        arr, valid, ncc, _, _ = ncc_register_scale_shift(arr, ref, outer, search=0.06, step=max(2, min(w, h) // 160), min_ncc=min_ncc)
        if ncc < min_ncc:
            print(f"  seam skipped (ncc={ncc:.3f} < {min_ncc}): {name}")
            continue
        wgt = (wfull * _soften_valid(valid, n) * filled[y0:y1, x0:x1])[..., None]
        out[y0:y1, x0:x1] = ref * (1.0 - wgt) + arr * wgt
        print(f"  seam patched {name} ({img_p.name}, ncc={ncc:.3f})")
    return out


def cmd_context(a: argparse.Namespace) -> None:
    work = Path(a.work)
    tdir, gdir = work / "tiles", work / "gen"
    meta = json.loads((tdir / "tiles.json").read_text(encoding="utf-8"))
    tiles = {t["id"]: t for t in meta["tiles"]}
    t = tiles[a.id]
    b = t["box_px"]
    base = load_rgb(tdir / f"{a.id}_sketch.png")
    keep = np.zeros(base.shape[:2], dtype=np.float32)
    full_p = work / "_full.png"
    full = load_rgb(full_p) if (a.full and full_p.exists()) else None
    sketch_p = work / "semantic_sketch.png"
    guide_fade = np.clip(load_rgb(sketch_p) * 0.6 + 102.0, 0, 255) if (full is not None and sketch_p.exists()) else None
    for dr, dc in ((0, -1), (-1, 0), (0, 1), (1, 0)):
        nid = f"T{t['row'] + dr}{t['col'] + dc}"
        if nid not in tiles:
            continue
        g = _gen_on_box(gdir, tiles[nid])
        if g is None:
            continue
        nb = tiles[nid]["box_px"]
        x0, y0, x1, y1 = max(b[0], nb[0]), max(b[1], nb[1]), min(b[2], nb[2]), min(b[3], nb[3])
        if x1 <= x0 or y1 <= y0:
            continue
        patch = np.asarray(g, dtype=np.float32)[y0 - nb[1]:y1 - nb[1], x0 - nb[0]:x1 - nb[0]]
        m = np.ones(patch.shape[:2], dtype=bool)
        if full is not None:
            patch = full[y0:y1, x0:x1]
            if guide_fade is not None:
                m = np.abs(patch - guide_fade[y0:y1, x0:x1]).max(axis=-1) > 4.0
        sub = base[y0 - b[1]:y1 - b[1], x0 - b[0]:x1 - b[0]]
        sub[m] = patch[m]
        keep[y0 - b[1]:y1 - b[1], x0 - b[0]:x1 - b[0]][m] = 1.0
        print(f"  context from {nid}")
    im = Image.fromarray(np.clip(base + 0.5, 0, 255).astype(np.uint8), "RGB")
    mask = Image.fromarray(((1.0 - keep) * 255.0).astype(np.uint8), "L")
    if a.size and a.size > 0 and im.width != a.size:
        sc = a.size / im.width
        im = im.resize((a.size, max(1, round(im.height * sc))), Image.Resampling.LANCZOS)
        mask = mask.resize(im.size, Image.Resampling.NEAREST)
    atomic_save_image(im, tdir / f"{a.id}_context.png")
    atomic_save_image(mask, tdir / f"{a.id}_context_mask.png")
    print(f"wrote {tdir / f'{a.id}_context.png'} {im.size}")


def cmd_compose(a: argparse.Namespace) -> None:
    work = Path(a.work)
    tdir, gdir, sdir = work / "tiles", work / "gen", work / "seams"
    meta = json.loads((tdir / "tiles.json").read_text(encoding="utf-8"))
    tiles = {t["id"]: t for t in meta["tiles"]}
    W, H = int(meta["canvas_px"][0]), int(meta["canvas_px"][1])
    sketch_p = work / "semantic_sketch.png"
    guide = load_rgb(sketch_p) if sketch_p.exists() else np.full((H, W, 3), 220.0, dtype=np.float32)
    ids = [x.strip() for x in a.ids.split(",") if x.strip()] if a.ids else [t["id"] for t in meta["tiles"]]

    if a.mode == "level":
        F, L = max(1, int(a.feather)), max(1.0, float(a.level_len))
        cur = np.zeros((H, W, 3), dtype=np.float32)
        filled = np.zeros((H, W), dtype=bool)
        placed_ids: List[str] = []
        for tid in ids:
            t = tiles[tid]
            g = _gen_on_box(gdir, t, a.trim)
            if g is None:
                continue
            b = t["box_px"]
            arr = np.asarray(g, dtype=np.float32)
            h, w = arr.shape[:2]
            ref = cur[b[1]:b[3], b[0]:b[2]]
            pl = filled[b[1]:b[3], b[0]:b[2]]
            valid = np.ones((h, w), dtype=np.float32)
            do_level = 1.0
            if a.register and pl.sum() > 200:
                step = max(2, min(w, h) // 160)
                arr, valid, ncc, sc, off = ncc_register_scale_shift(arr, ref, pl.astype(np.float32), step=step, min_ncc=a.min_ncc)
                print(f"  {tid}: ncc={ncc:.3f} scale={sc:.3f} offset={off}")
                if ncc > a.level_skip_ncc:
                    do_level = 0.0
                arr, valid = fill_canvas_edges(arr, valid, b, W, H, K=min(480, max(16, min(w, h) // 4)))
            wgt = valid.copy()
            corr = np.zeros_like(arr)
            yy, xx = np.arange(h, dtype=np.float32)[:, None], np.arange(w, dtype=np.float32)[None, :]
            band = min(96, max(8, min(w, h) // 8))
            for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nid = f"T{t['row'] + dr}{t['col'] + dc}"
                if nid not in placed_ids:
                    continue
                nb = tiles[nid]["box_px"]
                pc = np.nonzero(pl.mean(axis=0) > 0.5)[0]
                pr = np.nonzero(pl.mean(axis=1) > 0.5)[0]
                if dc == -1:
                    s = min(nb[2] - b[0], int(pc.max()) + 1 if len(pc) else 0)
                    d = (xx - s) * np.ones((h, 1), np.float32)
                elif dc == 1:
                    s = max(nb[0] - b[0], int(pc.min()) if len(pc) else w)
                    d = (s - xx) * np.ones((h, 1), np.float32)
                elif dr == -1:
                    s = min(nb[3] - b[1], int(pr.max()) + 1 if len(pr) else 0)
                    d = (yy - s) * np.ones((1, w), np.float32)
                else:
                    s = max(nb[1] - b[1], int(pr.min()) if len(pr) else h)
                    d = (s - yy) * np.ones((1, w), np.float32)
                wb = np.where(d >= 0, 1.0, 0.5 + 0.5 * np.cos(math.pi * np.clip(-d / F, 0.0, 1.0)))
                wgt *= wb
                outside = (d < -2) & (d > -2 - band)
                inside = (d > 8) & (d < 8 + band)
                mo = (outside & pl & (valid > 0)).astype(np.float32)
                mi = (inside & (valid > 0)).astype(np.float32)
                if dc:
                    ro = (ref * mo[..., None]).sum(1) / np.maximum(mo.sum(1), 1.0)[:, None]
                    ri = (arr * mi[..., None]).sum(1) / np.maximum(mi.sum(1), 1.0)[:, None]
                    m = ((mo.sum(1) > 2) & (mi.sum(1) > 2)).astype(np.float32)
                    D = _blur1d(ro - ri, m, a.level_sigma)[:, None, :]
                else:
                    ro = (ref * mo[..., None]).sum(0) / np.maximum(mo.sum(0), 1.0)[:, None]
                    ri = (arr * mi[..., None]).sum(0) / np.maximum(mi.sum(0), 1.0)[:, None]
                    m = ((mo.sum(0) > 2) & (mi.sum(0) > 2)).astype(np.float32)
                    D = _blur1d(ro - ri, m, a.level_sigma)[None, :, :]
                corr += np.clip(D, -a.level_clip, a.level_clip) * np.exp(-np.clip(d, 0.0, None) / L)[..., None] * do_level
            arr = arr + corr
            wgt = np.where(pl, wgt, valid)
            sub = cur[b[1]:b[3], b[0]:b[2]]
            cur[b[1]:b[3], b[0]:b[2]] = sub * (1.0 - wgt[..., None]) + arr * wgt[..., None]
            filled[b[1]:b[3], b[0]:b[2]] |= valid > 0
            placed_ids.append(tid)
            print(f"  placed {tid}")
        out = np.where(filled[..., None], cur, guide * 0.6 + 102.0)
    else:
        acc = np.zeros((H, W, 3), dtype=np.float32)
        wsum = np.zeros((H, W, 1), dtype=np.float32)
        active = {tid for tid in ids if _latest_ver(gdir, tid) is not None}
        for tid in ids:
            t = tiles[tid]
            g = _gen_on_box(gdir, t, a.trim)
            if g is None:
                continue
            b, c = t["box_px"], t["core_px"]
            arr = np.asarray(g, dtype=np.float32)
            h, w = arr.shape[:2]
            pl = wsum[b[1]:b[3], b[0]:b[2], 0] > 1e-3
            vo = np.ones((h, w), dtype=np.float32)
            if a.register and pl.sum() > 200:
                ref = acc[b[1]:b[3], b[0]:b[2]] / np.maximum(wsum[b[1]:b[3], b[0]:b[2]], 1e-6)
                arr, vo, ncc, sc, off = ncc_register_scale_shift(arr, ref, pl.astype(np.float32), step=max(2, min(w, h) // 160), min_ncc=a.min_ncc)
                print(f"  {tid}: ncc={ncc:.3f} scale={sc:.3f} offset={off}")
            ramp = lambda n, up=True: (lambda r: r if up else r[::-1])(0.5 - 0.5 * np.cos(math.pi * (np.arange(n) + 0.5) / max(1, n)))
            wx, wy = np.ones(w, np.float32), np.ones(h, np.float32)
            has = lambda dr, dc: f"T{t['row'] + dr}{t['col'] + dc}" in active
            if c[0] > b[0] and has(0, -1):
                lo = min(w, 2 * (c[0] - b[0])); wx[:lo] = np.minimum(wx[:lo], ramp(lo, True))
            if b[2] > c[2] and has(0, 1):
                hi = min(w, 2 * (b[2] - c[2])); wx[w - hi:] = np.minimum(wx[w - hi:], ramp(hi, False))
            if c[1] > b[1] and has(-1, 0):
                lo = min(h, 2 * (c[1] - b[1])); wy[:lo] = np.minimum(wy[:lo], ramp(lo, True))
            if b[3] > c[3] and has(1, 0):
                hi = min(h, 2 * (b[3] - c[3])); wy[h - hi:] = np.minimum(wy[h - hi:], ramp(hi, False))
            wt = (np.clip(np.outer(wy, wx), 1e-4, 1.0) * vo)[..., None]
            acc[b[1]:b[3], b[0]:b[2]] += arr * wt
            wsum[b[1]:b[3], b[0]:b[2]] += wt
        filled = wsum[..., 0] > 1e-3
        out = np.where(filled[..., None], acc / np.maximum(wsum, 1e-6), guide * 0.6 + 102.0)

    if not a.no_seams:
        out = apply_seams(out, filled, sdir)
    save_rgb(out, a.out)
    print(f"composed -> {a.out} ({W}x{H}, coverage={filled.mean() * 100:.1f}%)")


def cmd_seam(a: argparse.Namespace) -> None:
    work = Path(a.work)
    meta = json.loads((work / "tiles" / "tiles.json").read_text(encoding="utf-8"))
    tiles = {t["id"]: t for t in meta["tiles"]}
    ta, tb = tiles[a.a], tiles[a.b]
    axis = "x" if ta["row"] == tb["row"] else "y"
    A, B = ta["box_px"], tb["box_px"]
    W, H = int(meta["canvas_px"][0]), int(meta["canvas_px"][1])
    if axis == "x":
        left, right = (A, B) if A[0] < B[0] else (B, A)
        cx = (left[2] + right[0]) // 2
        box = [max(0, cx - a.half), max(A[1], B[1]), min(W, cx + a.half), min(A[3], B[3])]
    else:
        top, bot = (A, B) if A[1] < B[1] else (B, A)
        cy = (top[3] + bot[1]) // 2
        box = [max(A[0], B[0]), max(0, cy - a.half), min(A[2], B[2]), min(H, cy + a.half)]
    name = f"S_{min(a.a, a.b)}_{max(a.a, a.b)}"
    full = Image.open(a.full or (work / "_full.png")).convert("RGB")
    crop = full.crop(box)
    sdir = work / "seams"
    sdir.mkdir(parents=True, exist_ok=True)
    if a.size and max(crop.size) > a.size:
        sc = a.size / max(crop.size)
        crop = crop.resize((max(1, round(crop.width * sc)), max(1, round(crop.height * sc))), Image.Resampling.LANCZOS)
    atomic_save_image(crop, sdir / f"{name}_input.png")
    atomic_write_json(sdir / f"{name}.json", {
        "box": box, "axis": axis, "core": float(a.core), "feather": 0.15, "trim": 0.0, "created": time.time(),
    })
    print(f"wrote {sdir / f'{name}_input.png'} box={box} axis={axis}")


def cmd_destripe(a: argparse.Namespace) -> None:
    """Phase G multi-pass vertical/horizontal seam-band leveling (background pixels only)."""
    img = load_rgb(a.src)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [max(0, int(v)) for v in a.box]
    x1, y1 = min(W, x1), min(H, y1)
    sub = img[y0:y1, x0:x1].copy()
    sh, sw = sub.shape[:2]
    f_px = max(8.0, float(a.feather))
    wy = smoothstep(np.arange(sh), 0, f_px) * (1.0 - smoothstep(np.arange(sh), sh - f_px, sh))
    wx = smoothstep(np.arange(sw), 0, f_px) * (1.0 - smoothstep(np.arange(sw), sw - f_px, sw))
    win = np.outer(wy, wx).astype(np.float32)
    for sig in a.sigmas:
        L = sub.mean(axis=-1)
        bg = ((L >= a.lum_lo) & (L <= a.lum_hi)).astype(np.float32)
        if a.axis == "x":
            lf = nconv(sub, bg, (min(220.0, sh * 0.25), max(4.0, sig * 0.25)))
            tgt = nconv(sub, bg, (min(220.0, sh * 0.25), float(sig)))
        else:
            lf = nconv(sub, bg, (max(4.0, sig * 0.25), min(220.0, sw * 0.25)))
            tgt = nconv(sub, bg, (float(sig), min(220.0, sw * 0.25)))
        delta = np.clip(tgt - lf, -a.clip, a.clip)
        sub = np.clip(sub + delta * (win * bg)[..., None], 0.0, 255.0)
    out = img.copy()
    out[y0:y1, x0:x1] = sub
    save_rgb(out, a.out)
    print(f"destriped {a.axis} box={[x0, y0, x1, y1]} sigmas={a.sigmas} -> {a.out}")


def cmd_grade(a: argparse.Namespace) -> None:
    """Phase B/M/J low-frequency regional hue/lake grading (preserves 100% of brushwork HF)."""
    src = load_rgb(a.src)
    fixes = json.loads(Path(a.fixes).read_text(encoding="utf-8"))
    if isinstance(fixes, dict):
        fixes = fixes["fixes"]
    H, W = src.shape[:2]
    ds = max(1, min(8, min(W, H) // 128))
    lw, lh = max(8, W // ds), max(8, H // ds)
    small = np.asarray(Image.fromarray(src.astype(np.uint8)).resize((lw, lh), Image.Resampling.BOX), dtype=np.float32)
    lf = gblur(small, max(1.5, 40.0 / ds))
    hue, sat, _ = rgb_to_hsv(lf)
    L_sm = small.mean(axis=-1)
    m1 = gblur(L_sm, max(1.0, 4.0 / max(1, ds / 2)))
    sd = np.sqrt(np.maximum(gblur(L_sm * L_sm, max(1.0, 4.0 / max(1, ds / 2))) - m1 * m1, 0.0))
    flat = 1.0 - smoothstep(sd, 7.0, 20.0)

    delta = np.zeros_like(small)
    wsum = np.zeros((lh, lw), dtype=np.float32)
    xs, ys = np.arange(lw, dtype=np.float32) + 0.5, np.arange(lh, dtype=np.float32) + 0.5
    for fx in fixes:
        bx = [v / ds for v in fx["box"]]
        f = max(1.0, float(fx.get("feather", 120.0)) / ds)
        mx = smoothstep(xs, bx[0], bx[0] + f) * (1.0 - smoothstep(xs, bx[2] - f, bx[2]))
        my = smoothstep(ys, bx[1], bx[1] + f) * (1.0 - smoothstep(ys, bx[3] - f, bx[3]))
        if fx["box"][0] <= 0:
            mx = np.where(xs < bx[2] - f, 1.0, mx)
        if fx["box"][1] <= 0:
            my = np.where(ys < bx[3] - f, 1.0, my)
        reg = np.outer(my, mx).astype(np.float32)
        strength = float(fx.get("strength", 1.0))
        kind = fx.get("kind", "hue")
        if kind == "hue":
            h0, h1 = fx["hue"]
            s0, s1 = fx["sat"]
            hm = smoothstep(hue, h0 - 4, h0 + 2) * (1.0 - smoothstep(hue, h1 - 2, h1 + 4))
            score = hm * smoothstep(sat, s0, s1)
            if fx.get("flat_only"):
                score *= flat
            if "target_rgb" in fx:
                target = np.broadcast_to(np.array(fx["target_rgb"], np.float32), lf.shape).copy()
                keep = float(fx.get("lum_keep", 0.35))
            else:
                ok = (1.0 - smoothstep(sat, s0 - 0.08, s0)) * (1.0 - hm * 0.7)
                target = nconv(lf, ok, max(4.0, 260.0 / ds))
                keep = 1.0
            ls, lt = lf.mean(axis=-1, keepdims=True), target.mean(axis=-1, keepdims=True)
            target = target * ((keep * ls + (1.0 - keep) * lt) / (lt + 1e-3))
            w = reg * score * strength
            d = target - lf
        elif kind == "lake":
            bluish = smoothstep(lf[..., 2] - lf[..., 0], 2.0, 14.0)
            target = np.array(fx["target_rgb"], np.float32)[None, None, :]
            w = reg * bluish * strength
            d = target - lf
        else:
            raise ValueError(f"Unknown grade fix kind: {kind!r}")
        delta += d * w[..., None]
        wsum += w
        print(f"  fix {fx.get('name', kind)}: max_w={float(w.max()):.2f}")
    delta /= np.maximum(wsum, 1.0)[..., None]
    out = src + resize_float(delta, (W, H))
    save_rgb(out, a.out)
    print(f"graded -> {a.out}")


def cmd_pyramid(a: argparse.Namespace) -> None:
    """Slice z0 (1/4), z1 (1/2), z2 (full) into WebP tiles + pyramid.json."""
    near = Image.open(a.near).convert("RGB")
    W, H = near.size
    if a.mid:
        mid = Image.open(a.mid).convert("RGB")
    else:
        mw, mh = max(1, W // 2), max(1, int(round(H / 2)))
        m_im = near.resize((mw, mh), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(0.4))
        m_im = m_im.filter(ImageFilter.UnsharpMask(radius=1.8, percent=35, threshold=3))
        m_arr = np.asarray(m_im, dtype=np.float32)
        if a.silk_amp > 0:
            m_arr = apply_substrate(m_arr, substrate_texture(mw, mh, seed=11, pitch=3.2), a.silk_amp)
        mid = Image.fromarray(np.clip(m_arr + 0.5, 0, 255).astype(np.uint8), "RGB")
    if a.far:
        far = Image.open(a.far).convert("RGB")
    else:
        fw, fh = max(1, W // 4), max(1, int(round(H / 4)))
        f_im = near.resize((fw, fh), Image.Resampling.LANCZOS)
        f_arr = np.asarray(f_im, dtype=np.float32)
        if a.silk_amp > 0:
            f_arr = apply_substrate(f_arr, substrate_texture(fw, fh, seed=23, pitch=2.6), a.silk_amp * 1.4)
        far = Image.fromarray(np.clip(f_arr + 0.5, 0, 255).astype(np.uint8), "RGB")
        far = far.filter(ImageFilter.UnsharpMask(radius=1.3, percent=40, threshold=3))

    out_dir = Path(a.out)
    T = int(a.tile)
    levels_meta = []
    for z, name, im in ((0, "far.png", far), (1, "mid.png", mid), (2, "near.png", near)):
        zdir = out_dir / str(z)
        zdir.mkdir(parents=True, exist_ok=True)
        cols = (im.width + T - 1) // T
        rows = (im.height + T - 1) // T
        q = int(a.quality) if a.quality else DEFAULT_QUALITY[z]
        for r in range(rows):
            for c in range(cols):
                box = (c * T, r * T, min(im.width, (c + 1) * T), min(im.height, (r + 1) * T))
                atomic_save_image(im.crop(box), zdir / f"{c}_{r}.webp", quality=q, method=a.method)
        levels_meta.append({"z": z, "src": name, "width": im.width, "height": im.height, "cols": cols, "rows": rows})
        print(f"  z{z}: {im.size[0]}x{im.size[1]} -> {cols}x{rows} tiles")
    meta: Dict[str, Any] = {"tile": T, "levels": levels_meta}
    if a.proj:
        pr = json.loads(Path(a.proj).read_text(encoding="utf-8"))
        meta["bounds_lonlat"] = {"west": pr["lon"][0], "east": pr["lon"][1], "south": pr["lat"][0], "north": pr["lat"][1]}
    atomic_write_json(out_dir / "pyramid.json", meta)
    print(f"wrote {out_dir / 'pyramid.json'}")


def promote_small_mountain_clusters(hexes: List[Dict[str, Any]], cols: int, rows: int, max_size: int = 6) -> int:
    """D-269: Promote isolated impassable non-snow_peak clusters (size <= max_size) to passable mountain."""
    if max_size <= 0:
        return 0
    by_id = {h["id"]: h for h in hexes}
    visited = set()
    promoted = 0
    for h in hexes:
        hid = h["id"]
        if hid in visited or h.get("terrain") != "impassable" or h.get("art") == "water":
            continue
        comp = []
        q = deque([hid])
        visited.add(hid)
        while q:
            cur = q.popleft()
            comp.append(cur)
            c, r = map(int, cur.split(","))
            for nc, nr in hex_neighbors_oddq(c, r, cols, rows):
                nid = f"{nc},{nr}"
                nh = by_id.get(nid)
                if nh and nid not in visited and nh.get("terrain") == "impassable" and nh.get("art") != "water":
                    visited.add(nid)
                    q.append(nid)
        if len(comp) <= max_size and all(by_id[x].get("art") != "snow_peak" for x in comp):
            for x in comp:
                by_id[x]["terrain"] = "mountain"
                promoted += 1
    return promoted


def cmd_hex_grid(a: argparse.Namespace) -> None:
    """Generate aligned flat-top odd-q hex_map.json directly from project config + DEM."""
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    ext, grid = cfg["extent"], cfg["hex_grid"]
    cols, rows = int(grid["cols"]), int(grid["rows"])
    proj = HexProjection.from_bounds(tuple(ext["lon"]), tuple(ext["lat"]), int(cfg["canvas_width"]), cols, rows, ext.get("lat0"))
    mtn_m = float(grid.get("mountain_elev_m", 2400.0))
    imp_m = float(grid.get("impassable_elev_m", 3100.0))
    snow_m = float(grid.get("snow_elev_m", 4100.0))
    zones = cfg.get("ecoregions", [])

    def nearest_region(lo: float, la: float) -> Tuple[str, str]:
        if not zones:
            return "default", "steppe"
        best = (1e18, zones[0]["id"], zones[0].get("default_terrain", "steppe"))
        for z in zones:
            for s in z.get("seeds", []):
                d = ((lo - s[0]) * proj.kx) ** 2 + (la - s[1]) ** 2
                if d < best[0]:
                    best = (d, z["id"], z.get("default_terrain", "steppe"))
        return best[1], best[2]

    hexes = []
    for r in range(rows):
        for c in range(cols):
            hid = f"{c},{r}"
            cx, cy = proj.hex_center(hid)
            lo, la = proj.px_to_lonlat(cx, cy)
            e = float(sample_dem_npz(a.dem, np.array([lo]), np.array([la]))[0])
            reg, def_terr = nearest_region(lo, la)
            if e <= 0.0 and grid.get("sea_below_zero", False):
                terr, art = "impassable", "water"
            elif e >= snow_m:
                terr, art = "impassable", "snow_peak"
            elif e >= imp_m:
                terr, art = "impassable", "mountain"
            elif e >= mtn_m:
                terr, art = "mountain", "mountain"
            else:
                terr, art = def_terr, def_terr
            hexes.append({"id": hid, "region": reg, "terrain": terr, "art": art, "elev_m": round(e, 1)})

    promoted = promote_small_mountain_clusters(hexes, cols, rows, int(a.promote_small_hills))
    # Snap configured sites to nearest hex center
    by_id = {h["id"]: h for h in hexes}
    city_hex: Dict[str, str] = {}
    for sid, s in sorted(cfg.get("sites", {}).items()):
        sx, sy = proj.lonlat_to_px(float(s["lon"]), float(s["lat"]))
        hid = min(by_id, key=lambda k: (proj.hex_center(k)[0] - sx) ** 2 + (proj.hex_center(k)[1] - sy) ** 2)
        city_hex[sid] = hid
        by_id[hid]["city"] = sid
        by_id[hid]["name"] = s.get("name", sid)
        if by_id[hid]["terrain"] == "impassable":
            by_id[hid]["terrain"] = "oasis"
            by_id[hid]["art"] = "oasis"

    hm = {
        "version": 1,
        "layout": "odd-q-flat",
        "cols": cols,
        "rows": rows,
        "projection": proj.raw,
        "city_hex": city_hex,
        "hexes": hexes,
        "roads": cfg.get("roads", []),
    }
    atomic_write_json(a.out, hm)
    print(f"wrote {a.out}: {cols}x{rows}={len(hexes)} hexes, {len(city_hex)} sites, promoted_hills={promoted}")


def cmd_overlay(a: argparse.Namespace) -> None:
    """Draw hex terrain tints, roads, and site names over basemap for visual alignment check."""
    hm = json.loads(Path(a.hex_map).read_text(encoding="utf-8"))
    proj = HexProjection(hm["projection"])
    q = max(1, int(a.scale))
    base = Image.open(a.base).convert("RGB").resize((proj.canvas_w // q, proj.canvas_h // q), Image.Resampling.BOX)
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    palette = {
        "impassable": (58, 58, 68), "mountain": (220, 120, 40), "gobi": (225, 190, 100),
        "desert": (235, 180, 90), "steppe": (92, 168, 76), "forest": (45, 118, 62),
        "farmland": (188, 122, 192), "oasis": (40, 190, 185), "town": (210, 45, 40),
    }
    for h in hm["hexes"]:
        pts = [(x / q, y / q) for x, y in proj.hex_polygon(h["id"])]
        col = (40, 95, 195) if h.get("art") == "water" else palette.get(h.get("terrain", ""), (130, 130, 130))
        dr.polygon(pts, fill=col + (68,), outline=(40, 30, 20, 90))
    city_hex = hm.get("city_hex", {})
    for rd in hm.get("roads", []):
        hids = rd.get("hexes", []) if isinstance(rd, dict) else [city_hex.get(x, x) for x in rd]
        pts = [(proj.hex_center(hid)[0] / q, proj.hex_center(hid)[1] / q) for hid in hids if "," in str(hid)]
        if len(pts) >= 2:
            dr.line(pts, fill=(155, 25, 22, 225), width=max(2, int(proj.hex_size / (q * 6))))
    fnt = load_font(max(10, int(proj.hex_size / q * 0.48)))
    for h in hm["hexes"]:
        if h.get("city"):
            cx, cy = proj.hex_center(h["id"])
            dr.text((cx / q, cy / q), h.get("name", h["city"]), fill=(255, 255, 255, 255), font=fnt,
                    anchor="mm", stroke_width=2, stroke_fill=(110, 15, 15, 255))
    comp = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    atomic_save_image(comp, a.out, quality=88)
    print(f"overlay -> {a.out} {comp.size}")


def build_parser(sub: Optional[argparse._SubParsersAction] = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__) if sub is None else sub.add_parser("stitch", help="Tile stitch, seam, destripe, grade, pyramid, hex-grid")
    sp = ap.add_subparsers(dest="stitch_cmd", required=True)

    c = sp.add_parser("context", help="Paste painted neighbor strips into tile overlap")
    c.add_argument("--work", required=True)
    c.add_argument("--id", required=True)
    c.add_argument("--size", type=int, default=1536)
    c.add_argument("--full", action="store_true")
    c.set_defaults(fn=cmd_context)

    p = sp.add_parser("compose", help="NCC-register & stitch tiles (+ apply created-ordered seams)")
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ids", default="")
    p.add_argument("--mode", choices=["level", "feather"], default="level")
    p.add_argument("--trim", type=float, default=0.0)
    p.add_argument("--no-register", dest="register", action="store_false")
    p.add_argument("--no-seams", action="store_true")
    p.add_argument("--min-ncc", type=float, default=0.70)
    p.add_argument("--feather", type=int, default=96)
    p.add_argument("--level-len", type=float, default=400.0)
    p.add_argument("--level-sigma", type=float, default=96.0)
    p.add_argument("--level-clip", type=float, default=40.0)
    p.add_argument("--level-skip-ncc", type=float, default=0.93)
    p.set_defaults(fn=cmd_compose)

    s = sp.add_parser("seam", help="Extract seam-repair window between two adjacent tiles")
    s.add_argument("--work", required=True)
    s.add_argument("--a", required=True)
    s.add_argument("--b", required=True)
    s.add_argument("--full", default="")
    s.add_argument("--half", type=int, default=768)
    s.add_argument("--core", type=float, default=0.5)
    s.add_argument("--size", type=int, default=1536)
    s.set_defaults(fn=cmd_seam)

    ds = sp.add_parser("destripe", help="Multi-pass 1D band destriping (Phase G)")
    ds.add_argument("--src", required=True)
    ds.add_argument("--out", required=True)
    ds.add_argument("--axis", choices=["x", "y"], default="x")
    ds.add_argument("--box", type=int, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    ds.add_argument("--sigmas", type=float, nargs="+", default=[160.0, 50.0, 25.0])
    ds.add_argument("--feather", type=float, default=64.0)
    ds.add_argument("--clip", type=float, default=30.0)
    ds.add_argument("--lum-lo", type=float, default=65.0)
    ds.add_argument("--lum-hi", type=float, default=225.0)
    ds.set_defaults(fn=cmd_destripe)

    g = sp.add_parser("grade", help="Low-freq regional hue/lake grading from JSON spec")
    g.add_argument("--src", required=True)
    g.add_argument("--fixes", required=True)
    g.add_argument("--out", required=True)
    g.set_defaults(fn=cmd_grade)

    py = sp.add_parser("pyramid", help="Slice WebP z0/z1/z2 tile pyramid + pyramid.json")
    py.add_argument("--near", required=True)
    py.add_argument("--mid", default="")
    py.add_argument("--far", default="")
    py.add_argument("--out", required=True)
    py.add_argument("--tile", type=int, default=1024)
    py.add_argument("--quality", type=int, default=0)
    py.add_argument("--method", type=int, default=4)
    py.add_argument("--silk-amp", type=float, default=3.5)
    py.add_argument("--proj", default="")
    py.set_defaults(fn=cmd_pyramid)

    hg = sp.add_parser("hex-grid", help="Generate aligned flat-top odd-q hex_map.json")
    hg.add_argument("--config", required=True)
    hg.add_argument("--dem", required=True)
    hg.add_argument("--out", required=True)
    hg.add_argument("--promote-small-hills", type=int, default=6)
    hg.set_defaults(fn=cmd_hex_grid)

    ov = sp.add_parser("overlay", help="Render hex/road/site alignment overlay")
    ov.add_argument("--hex-map", required=True)
    ov.add_argument("--base", required=True)
    ov.add_argument("--out", required=True)
    ov.add_argument("--scale", type=int, default=2)
    ov.set_defaults(fn=cmd_overlay)
    return ap


def main(argv: Optional[list] = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
