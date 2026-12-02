#!/usr/bin/env python3
"""Step 4: Constant-screen-brush-width Mid (z1) & Far (z0) hybrid LOD pipeline (Phase U + Phase R).

Golden principle: "Same brush across 3 scales — fewer strokes, NOT thinner lines."
Division of labor:
  - Position -> locked to published tiles (`stitch` reads SSOT pyramid, never stale master PNGs)
  - Color    -> procedural Telea de-ink + 5-pass bilateral filter (`wash_base.png`, ZERO k-means
                camouflage!); `far` reuses downscaled `mid` wash (`--wash-src mid`) for zero color shift.
  - Ink      -> AI draws PURE MONOCHROME INK on blank paper (`4-6 px` for mid, `7-10 px` bold for far).
  - Compose  -> global affine + local block flow (auto-reject window if `residual_p90 > max_resid`),
                continuous ink density `D = clip(1 - L / max(paper_p90, 120), 0, 1)`,
                8th-power window distance weights (no double lines),
                optional bullseye dot repair (`--restamp-dots`), omitted hill backfill from `mid`,
                non-snow river white-speck Telea removal, per-region ink gain caps.

Subcommands:
  stitch         --pyramid pyramid/ --work lod_work/ --level mid|far
  wash           --pyramid pyramid/ --work lod_work/ --level mid|far
  context        --work lod_work/ --level mid|far [--style ink|bold] [--grid 4 3] [--ink-ref ref.jpg]
  compose        --work lod_work/ --level mid|far [--wash-src self|mid] [--reg-ref current|mid] [--max-resid 8]
  qc             --work lod_work/ --level mid|far [--hex-map hex_map.json]
  publish        --pyramid pyramid/ --work lod_work/ --level mid|far [--backup back/]
  adapt-cities   --pyramid pyramid/ --work lod_work/ --cities cities/ --hex-map hex_map.json --level mid|far [--backup back/]
  detail-restore --pyramid pyramid/ --level 0 [--out preview/] [--publish]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ndi

from _img import (
    DEFAULT_QUALITY,
    HexProjection,
    TileStore,
    apply_substrate,
    atomic_save_image,
    atomic_write_json,
    backup_dir_once,
    gblur,
    lab_to_rgb,
    load_rgb,
    lum,
    rgb_to_lab,
    save_rgb,
    smoothstep,
    substrate_texture,
    water_mask_relative,
)

LV_Z = {"far": 0, "mid": 1}
DEFAULT_INK_RGB = np.array([62.0, 46.0, 34.0], dtype=np.float32)


def _ink_mask(img: np.ndarray, lv: str) -> np.ndarray:
    L = img.mean(axis=-1)
    mx, mn = img.max(axis=-1), img.min(axis=-1)
    sat = (mx - mn) / (mx + 1.0)
    k = 15 if lv == "far" else 21
    k = min(k, max(3, (min(img.shape[:2]) // 4) | 1))
    med = cv2.medianBlur(np.clip(L, 0, 255).astype(np.uint8), k).astype(np.float32)
    drop = med - L
    m = smoothstep(drop, 14.0, 30.0) * (1.0 - smoothstep(sat, 0.45, 0.70))
    m = np.maximum(m, smoothstep(110.0 - L, 0.0, 30.0) * (1.0 - smoothstep(sat, 0.35, 0.60)) * smoothstep(drop, 4.0, 14.0))
    return np.clip(m, 0.0, 1.0).astype(np.float32)


def _inpaint_mask(img: np.ndarray, mask_bool: np.ndarray, radius: int = 5, dil: int = 3) -> np.ndarray:
    m = mask_bool.astype(np.uint8) * 255
    if dil > 1:
        m = cv2.dilate(m, np.ones((dil, dil), np.uint8))
    u8 = np.clip(img + 0.5, 0, 255).astype(np.uint8)
    return cv2.inpaint(u8, m, radius, cv2.INPAINT_TELEA).astype(np.float32)


def _windows_of(lv: str, W: int, H: int, grid: Optional[Tuple[int, int]] = None) -> Dict[str, List[int]]:
    if grid is not None:
        nc, nr = grid
    else:
        nc, nr = (2, 1) if lv == "far" else (4, 3)
    bw = min(W, int(round(W * (0.60 if nc == 2 else 1.22 / max(1, nc)))))
    bh = min(H, int(round(H * (1.0 if nr == 1 else 1.32 / max(1, nr)))))
    xs = [0] if nc == 1 else np.linspace(0, max(0, W - bw), nc).round().astype(int).tolist()
    ys = [0] if nr == 1 else np.linspace(0, max(0, H - bh), nr).round().astype(int).tolist()
    px = "F" if lv == "far" else "M"
    if nr == 1:
        return {f"{px}{c}": [x, 0, x + bw, H] for c, x in enumerate(xs)}
    return {f"{px}{r}{c}": [x, y, x + bw, y + bh] for r, y in enumerate(ys) for c, x in enumerate(xs)}


def window_weights_p8(boxes: Sequence[Sequence[int]], W: int, H: int, power: float = 8.0) -> List[np.ndarray]:
    """8th-power distance-to-inner-edge blend weights (narrow mid-overlap seam prevents double lines)."""
    x = np.arange(W, dtype=np.float32)
    y = np.arange(H, dtype=np.float32)
    ws = []
    for b in boxes:
        dxl = x - b[0] if b[0] > 0 else np.full(W, 1e4, np.float32)
        dxr = b[2] - x if b[2] < W else np.full(W, 1e4, np.float32)
        dyt = y - b[1] if b[1] > 0 else np.full(H, 1e4, np.float32)
        dyb = b[3] - y if b[3] < H else np.full(H, 1e4, np.float32)
        d = np.minimum(np.clip(np.minimum(dxl, dxr), 0, None)[None, :], np.clip(np.minimum(dyt, dyb), 0, None)[:, None])
        inside = np.zeros((H, W), dtype=bool)
        inside[b[1]:b[3], b[0]:b[2]] = True
        norm = max(32.0, min(W, H) * 0.25)
        ws.append(np.where(inside, (np.minimum(d, 1e4) / norm) ** power + 1e-30, 0.0).astype(np.float64))
    tot = np.maximum(np.sum(ws, axis=0), 1e-300)
    return [(w / tot).astype(np.float32) for w in ws]


def global_register(ai: np.ndarray, ref: np.ndarray, search: float = 0.04) -> Tuple[np.ndarray, float]:
    H, W = ref.shape[:2]
    f = max(1, min(4, min(W, H) // 64))
    R = cv2.resize(gblur(ref.mean(axis=-1), 2.5), (max(16, W // f), max(16, H // f)), interpolation=cv2.INTER_AREA)
    A = gblur(ai.mean(axis=-1), 2.5)
    best = (-2.0, 1.0, 0.0, 0.0)
    for sc in np.linspace(1.0 - search, 1.0 + search, 9):
        sw, sh = max(8, int(round(W * sc / f))), max(8, int(round(H * sc / f)))
        As = cv2.resize(A, (sw, sh), interpolation=cv2.INTER_AREA)
        th, tw = max(4, int(sh * 0.84)), max(4, int(sw * 0.84))
        y0, x0 = (sh - th) // 2, (sw - tw) // 2
        tmpl = As[y0:y0 + th, x0:x0 + tw]
        if tmpl.std() < 1e-3:
            continue
        pad = max(4, min(12, min(R.shape) // 4))
        Rp = cv2.copyMakeBorder(R, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        if tmpl.shape[0] > Rp.shape[0] or tmpl.shape[1] > Rp.shape[1]:
            continue
        res = cv2.matchTemplate(Rp, tmpl, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv > best[0]:
            best = (float(mv), float(sc), (ml[0] - pad - x0) * f, (ml[1] - pad - y0) * f)
    mv, sc, tx, ty = best
    if mv < -1.0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32), 0.0
    return np.array([[sc, 0.0, tx], [0.0, sc, ty]], dtype=np.float32), mv


def block_flow(ai_w: np.ndarray, ref: np.ndarray, block: int, search: int, sig: float = 2.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    H, W = ref.shape[:2]
    B = max(16, min(block, min(H, W) // 2))
    S = max(2, min(search, B // 3))
    A, R = gblur(ai_w.mean(axis=-1), sig), gblur(ref.mean(axis=-1), sig)
    step = max(8, B // 2)
    ys = list(range(0, max(1, H - B) + 1, step))
    xs = list(range(0, max(1, W - B) + 1, step))
    if ys[-1] + B < H:
        ys.append(H - B)
    if xs[-1] + B < W:
        xs.append(W - B)
    dx = np.full((len(ys), len(xs)), np.nan, dtype=np.float32)
    dy = dx.copy()
    Rp = cv2.copyMakeBorder(R, S, S, S, S, cv2.BORDER_REPLICATE)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            t = A[y:y + B, x:x + B]
            if t.std() < 4.0:
                continue
            res = cv2.matchTemplate(Rp[y:y + B + 2 * S, x:x + B + 2 * S], t, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv >= 0.35:
                dx[i, j], dy[i, j] = ml[0] - S, ml[1] - S
    return dx, dy, np.array(xs, np.float32) + B * 0.5, np.array(ys, np.float32) + B * 0.5


def _fill_nan_field(f: np.ndarray) -> np.ndarray:
    out = f.copy()
    if np.isnan(out).all():
        return np.zeros_like(out)
    for _ in range(40):
        nan = np.isnan(out)
        if not nan.any():
            break
        p = np.pad(out, 1, constant_values=np.nan)
        nb = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]], axis=0)
        valid = ~np.isnan(nb)
        cnt = valid.sum(axis=0)
        mean = np.where(cnt > 0, np.where(valid, nb, 0.0).sum(axis=0) / np.maximum(cnt, 1), np.nan)
        out[nan] = mean[nan]
    out[np.isnan(out)] = 0.0
    return cv2.medianBlur(out.astype(np.float32), 3) if min(out.shape) >= 3 else out


def _warp_block_field(img: np.ndarray, dx: np.ndarray, dy: np.ndarray, cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
    H, W = img.shape[:2]
    gx = np.interp(np.arange(W, dtype=np.float32), cx, np.arange(len(cx), dtype=np.float32))
    gy = np.interp(np.arange(H, dtype=np.float32), cy, np.arange(len(cy), dtype=np.float32))
    mx, my = np.meshgrid(gx.astype(np.float32), gy.astype(np.float32))
    DX = cv2.remap(dx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    DY = cv2.remap(dy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(img.astype(np.float32), xx - DX, yy - DY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def restamp_mi_dots(D: np.ndarray, seed: int = 11) -> Tuple[np.ndarray, int]:
    """Fix hollow 'bullseye' ink dots AI sometimes paints for far-view forest clumps."""
    rng = np.random.default_rng(seed)
    n, cc, st, cen = cv2.connectedComponentsWithStats((D > 0.3).astype(np.uint8), 8)
    out = D.copy()
    H, W = D.shape
    cnt = 0
    for i in range(1, n):
        x, y, w_, h_, area = [int(v) for v in st[i]]
        if max(w_, h_) > 40 or area < 36 or not (0.4 <= w_ / max(h_, 1) <= 2.5):
            continue
        sub = (cc[y:y + h_, x:x + w_] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull_a = cv2.contourArea(cv2.convexHull(np.vstack(cnts)))
        sol = area / hull_a if hull_a > 0 else 0.0
        if sol < 0.6 and not (sol >= 0.4 and 0.65 <= w_ / max(h_, 1) <= 1.55 and max(w_, h_) >= 14):
            continue
        cnt += 1
        pad = 4
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w_ + pad), min(H, y + h_ + pad)
        blk = out[y0:y1, x0:x1]
        comp = np.zeros_like(blk, dtype=bool)
        comp[y - y0:y - y0 + h_, x - x0:x - x0 + w_] = sub > 0
        blk[cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0.0
        cx_, cy_ = float(cen[i][0]) - x0, float(cen[i][1]) - y0
        ax_ = max(w_, h_) * 0.42
        ay_ = ax_ * rng.uniform(0.55, 0.75)
        yy, xx = np.mgrid[0:y1 - y0, 0:x1 - x0].astype(np.float32)
        ang = np.arctan2(yy - cy_, xx - cx_)
        ph = rng.uniform(0, 2 * math.pi, 3)
        rough = 1.0 + 0.12 * np.sin(3 * ang + ph[0]) + 0.08 * np.sin(5 * ang + ph[1]) + 0.05 * np.sin(9 * ang + ph[2])
        r = np.sqrt(((xx - cx_) / max(ax_, 1e-3)) ** 2 + ((yy - cy_) / max(ay_, 1e-3)) ** 2) / rough
        stamp = rng.uniform(0.62, 0.85) * (1.0 - smoothstep(r, 0.85, 1.05)) * (0.9 + 0.1 * np.clip(1.0 - r, 0, 1))
        out[y0:y1, x0:x1] = np.maximum(blk, stamp)
    return out, cnt


def extract_ink_draft(ai: np.ndarray, lv: str, *, fill_dots: bool = True) -> np.ndarray:
    """Continuous ink-density extraction `D = clip(1 - L / paper_p90, 0, 1)` (preserves ink gradations)."""
    L = ai.mean(axis=-1)
    chroma = ai.max(axis=-1) - ai.min(axis=-1)
    H, W = L.shape
    sw, sh = max(8, W // 8), max(8, H // 8)
    sm = cv2.resize(L, (sw, sh), interpolation=cv2.INTER_AREA)
    paper = cv2.dilate(sm, np.ones((9, 9), np.uint8))
    paper = cv2.resize(gblur(paper, 3.0), (W, H), interpolation=cv2.INTER_LINEAR)
    D = np.clip(1.0 - L / np.maximum(paper, 120.0), 0.0, 1.0)
    D = np.where(chroma > 70.0, D * 0.3, D)
    D = np.clip((D - 0.05) / 0.95, 0.0, 1.0)
    D = np.clip(D + 0.6 * (D - gblur(D, 1.2)), 0.0, 1.0)
    n, cc, st, _ = cv2.connectedComponentsWithStats((D > 0.25).astype(np.uint8), 8)
    small = np.isin(cc, np.nonzero(st[:, 4] < (12 if lv == "far" else 20))[0]) & (cc > 0)
    D[small] *= 0.3
    # Fill tiny hollow loops inside forest dots
    m = D > 0.3
    holes = ndi.binary_fill_holes(m) & ~m
    nh, cch, sth, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), 8)
    tiny = np.isin(cch, np.nonzero(sth[:, 4] <= (60 if lv == "far" else 90))[0]) & (cch > 0)
    if tiny.any():
        D = np.where(tiny, cv2.dilate(D, np.ones((5, 5), np.uint8)) * 0.9, D)
    if lv == "far" and fill_dots:
        D, _ = restamp_mi_dots(D)
    return D.astype(np.float32)


def cmd_stitch(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    d = Path(a.work) / a.level
    d.mkdir(parents=True, exist_ok=True)
    im = store.stitch_level(LV_Z[a.level])
    atomic_save_image(im, d / "current.png")
    print(f"[stitch {a.level}] {im.size} -> {d / 'current.png'}")


def cmd_wash(a: argparse.Namespace) -> None:
    """Build unquantized smooth wash_base.png (Telea de-ink + 5x bilateral filter) + water/snow/mtn masks."""
    store = TileStore(a.pyramid)
    d = Path(a.work) / a.level
    d.mkdir(parents=True, exist_ok=True)
    cur_p = d / "current.png"
    if not cur_p.exists():
        atomic_save_image(store.stitch_level(LV_Z[a.level]), cur_p)
    img = load_rgb(cur_p)
    H, W = img.shape[:2]

    # Extract lake/river masks from z2 (avoids azurite vs snow-shadow confusion at z0/z1)
    near_im = store.stitch_level(2)
    hi = np.asarray(near_im.resize((min(near_im.width, W * 2), min(near_im.height, H * 2)), Image.Resampling.BOX), dtype=np.float32)
    nw = cv2.resize(water_mask_relative(hi), (W, H), interpolation=cv2.INTER_AREA)
    water = np.maximum(nw, water_mask_relative(img) * 0.5)
    ink = _ink_mask(img, a.level) * (1.0 - smoothstep(water, 0.2, 0.5))
    clean = _inpaint_mask(img, ink > 0.35, radius=5, dil=3)

    fs = 2 if a.level == "far" else 3
    small = cv2.resize(np.clip(clean + 0.5, 0, 255).astype(np.uint8), (max(16, W // fs), max(16, H // fs)), interpolation=cv2.INTER_AREA)
    for _ in range(int(a.bilateral_passes)):
        small = cv2.bilateralFilter(small, 9, 20, 7)
    small = cv2.medianBlur(small, 5)
    wash = gblur(cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32), 1.0)

    # Split lakes (thick blobs) vs rivers (thin components)
    wm = (nw > 0.4).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(wm, 8)
    lake = np.zeros((H, W), dtype=bool)
    river = np.zeros((H, W), dtype=bool)
    for i in range(1, n):
        x, y, w_, h_, area = [int(v) for v in st[i]]
        comp = cc == i
        thick = float(cv2.distanceTransform((comp[y:y + h_, x:x + w_]).astype(np.uint8), cv2.DIST_L2, 3).max())
        if area >= (30 if a.level == "far" else 100) and thick >= (2.5 if a.level == "far" else 3.5):
            lake |= comp
            wash[comp] = np.median(img[comp], axis=0)
        elif max(w_, h_) >= (12 if a.level == "far" else 20):
            river |= comp

    # Snow mask + snow-free wash_base (so snow follows AI ink draft's peak highlights)
    L, sat = wash.mean(axis=-1), (wash.max(axis=-1) - wash.min(axis=-1)) / (wash.max(axis=-1) + 1.0)
    snow = (smoothstep(L, 208.0, 226.0) * (1.0 - smoothstep(sat, 0.10, 0.20)) > 0.5) & ~lake
    snow = cv2.morphologyEx(snow.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    wash_nosnow = _inpaint_mask(wash, snow, radius=7, dil=5) if snow.any() else wash.copy()

    # Mountain mask from ink density
    dens = gblur(ink, 6.0 if a.level == "far" else 10.0)
    mtn = cv2.morphologyEx((dens > 0.16).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0

    save_rgb(wash_nosnow, d / "wash_base.png")
    save_rgb(wash, d / "wash.png")
    atomic_save_image(Image.fromarray((ink * 255).astype(np.uint8), "L"), d / "lines_current.png")
    atomic_save_image(Image.fromarray((lake * 255).astype(np.uint8), "L"), d / "mask_lake.png")
    atomic_save_image(Image.fromarray((river * 255).astype(np.uint8), "L"), d / "mask_river.png")
    atomic_save_image(Image.fromarray((snow * 255).astype(np.uint8), "L"), d / "mask_snow.png")
    atomic_save_image(Image.fromarray((mtn * 255).astype(np.uint8), "L"), d / "mask_mountain.png")
    print(f"[wash {a.level}] {W}x{H} lake={lake.mean()*100:.2f}% river={river.mean()*100:.2f}% snow={snow.mean()*100:.2f}% mtn={mtn.mean()*100:.1f}%")


def cmd_context(a: argparse.Namespace) -> None:
    work = Path(a.work)
    d = work / a.level
    cur = Image.open(d / "current.png").convert("RGB")
    W, H = cur.size
    if a.style == "bold" and a.level == "far" and (work / "mid" / "candidate.png").exists():
        src_im = Image.open(work / "mid" / "candidate.png").convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    else:
        src_im = cur
    wins = _windows_of(a.level, W, H, tuple(a.grid) if a.grid else None)
    idir, gdir = d / "inputs", d / "gen"
    idir.mkdir(parents=True, exist_ok=True)
    gdir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(d / "windows.json", {"level": a.level, "width": W, "height": H, "windows": wins})
    px_range = "7–10 px (0.6%–0.9% of width)" if a.style == "bold" else "4–6 px (0.35%–0.5% of width)"
    ref_line = f"\n- Brush reference: `{a.ink_ref}` (line weight/taper only — do NOT copy its geography)" if a.ink_ref else ""
    for tid, box in sorted(wins.items()):
        bw, bh = box[2] - box[0], box[3] - box[1]
        inp = idir / f"{tid}_input.png"
        atomic_save_image(src_im.crop(box), inp)
        prompt = (
            f"Redraw image `{inp}` ({bw}x{bh}) as a PURE MONOCHROME INK DRAFT on clean off-white paper/silk.\n"
            f"ZERO color pigments (ink washes only, from deep charred black-brown to pale clear wash).{ref_line}\n\n"
            f"Purpose: {a.level.upper()} zoom LOD line layer — code will multiply this ink draft onto a locked procedural color wash.\n"
            f"Rule: Same brush as close-up, FEWER strokes (primary stroke width {px_range}, organic taper & dry-brush breaks, never uniform vector outlines).\n"
            f"- Keep ALL mountain ranges, snow peaks (leave white blank), lakes (leave white blank with broken ink shoreline), and trunk rivers aligned within 1% of image width.\n"
            f"- Open plains/deserts/steppes: mostly blank white ground with very sparse symbolic strokes.\n"
            f"- Forests: solid irregular ink dab clusters (NO hollow circles or bullseye rings).\n"
            f"- FORBIDDEN: any color, text, labels, seals, hex grid, frame borders, cities, buildings, people, roads, 3D shading.\n"
            f"Save result as `{gdir / f'{tid}_v{a.ver}.png'}`.\n"
        )
        (idir / f"{tid}_prompt.txt").write_text(prompt, encoding="utf-8")
        print(f"  [{tid}] box={box} -> {inp.name}")


def _latest_gen(gdir: Path, tid: str) -> Optional[Path]:
    hits = []
    for ext in ("png", "jpg", "jpeg", "webp"):
        for p in gdir.glob(f"{tid}_v*.{ext}"):
            m = re.search(r"_v(\d+)\.", p.name)
            if m:
                hits.append((int(m.group(1)), p))
    return max(hits)[1] if hits else None


def cmd_compose(a: argparse.Namespace) -> None:
    work = Path(a.work)
    d = work / a.level
    cur = load_rgb(d / "current.png")
    wash = load_rgb(d / "wash_base.png")
    H, W = cur.shape[:2]
    lake = np.asarray(Image.open(d / "mask_lake.png").convert("L")) > 127
    rivm = np.asarray(Image.open(d / "mask_river.png").convert("L")) > 127
    snow = np.asarray(Image.open(d / "mask_snow.png").convert("L")) > 127
    mtn = np.asarray(Image.open(d / "mask_mountain.png").convert("L")) > 127

    if a.level == "far" and a.wash_src == "mid" and (work / "mid" / "wash_base.png").exists():
        wash = np.asarray(Image.open(work / "mid" / "wash_base.png").convert("RGB").resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32)
        if lake.any():
            wash[lake] = load_rgb(d / "wash.png")[lake]

    # Remove non-snow bright specks (riverbank white halos)
    far_snow = cv2.dilate(snow.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    specks = (wash.mean(axis=-1) > 218.0) & ~far_snow & ~lake
    if specks.any():
        wash = _inpaint_mask(wash, specks, radius=7, dil=5)

    # Smooth flat wash & slightly brighten/boost mountain wash chroma so ink shade stays crisp
    ks = 1.0 if a.level == "far" else 1.6
    wash_flat = gblur(wash, 4.0 * ks)
    ws_l = rgb_to_lab(gblur(wash, 7.0 * ks))
    ws_l[..., 0] = 100.0 - (100.0 - ws_l[..., 0]) * 0.8
    ws_l[..., 1:] *= 1.3
    wash_mtn = lab_to_rgb(ws_l)
    mzone = gblur(cv2.dilate(mtn.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), 5.0)
    snow_near = cv2.dilate(snow.astype(np.uint8), np.ones((7, 7) if a.level == "far" else (11, 11), np.uint8)) > 0
    water_near = cv2.dilate((lake | rivm).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    snow_rgb = np.median(cur[snow], axis=0) if snow.any() else np.array([238.0, 236.0, 230.0], np.float32)
    river_rgb = np.median(cur[rivm], axis=0) if rivm.sum() > 20 else np.array([108.0, 148.0, 152.0], np.float32)
    ink_rgb = np.array(a.ink_rgb, dtype=np.float32)

    mid_ink = None
    if a.level == "far" and (work / "mid" / "ink_layer.png").exists():
        mid_ink = cv2.resize(np.asarray(Image.open(work / "mid" / "ink_layer.png").convert("L"), np.float32) / 255.0,
                             (W, H), interpolation=cv2.INTER_AREA)
        mid_ink = cv2.dilate(mid_ink, np.ones((2, 2), np.uint8))

    reg_ref, reg_sig = cur, 2.5
    if a.level == "far" and a.reg_ref == "mid" and (work / "mid" / "candidate.png").exists():
        reg_ref = np.asarray(Image.open(work / "mid" / "candidate.png").convert("RGB").resize((W, H), Image.Resampling.LANCZOS), np.float32)
        reg_sig = 4.5

    wj = d / "windows.json"
    wins = json.loads(wj.read_text(encoding="utf-8"))["windows"] if wj.exists() else _windows_of(a.level, W, H)
    gdir = d / "gen"
    outs, inks, boxes = [], [], []
    rep: Dict[str, Any] = {"level": a.level, "windows": {}, "mid_ink_fill": 0}
    max_resid = max(float(a.max_resid), 24.0) if reg_sig > 3.0 else float(a.max_resid)

    for tid, box in sorted(wins.items()):
        f = _latest_gen(gdir, tid)
        if f is None:
            continue
        bw, bh = box[2] - box[0], box[3] - box[1]
        ai = np.asarray(Image.open(f).convert("RGB").resize((bw, bh), Image.Resampling.LANCZOS), dtype=np.float32)
        ref = reg_ref[box[1]:box[3], box[0]:box[2]]
        if a.no_register:
            ai_w, p90, g_ncc = ai, 0.0, 1.0
        else:
            M, g_ncc = global_register(ai, ref)
            ai_g = cv2.warpAffine(ai, M, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            dx, dy, cx, cy = block_flow(ai_g, ref, 160 if a.level == "far" else 176, 18 if a.level == "far" else 20, sig=reg_sig)
            ai_w = _warp_block_field(ai_g, _fill_nan_field(dx), _fill_nan_field(dy), cx, cy)
            rdx, rdy, _, _ = block_flow(ai_w, ref, 160 if a.level == "far" else 176, 18 if a.level == "far" else 20, sig=reg_sig)
            rmag = np.hypot(rdx, rdy)
            p90 = float(np.nanpercentile(rmag, 90)) if np.isfinite(rmag).any() else 0.0
        rep["windows"][tid] = {"file": f.name, "global_ncc": round(g_ncc, 3), "residual_p90": round(p90, 2)}
        if p90 > max_resid:
            rep["windows"][tid]["rejected"] = True
            print(f"  [{tid}] REJECTED residual_p90={p90:.1f} > {max_resid}")
            continue
        D = extract_ink_draft(ai_w, a.level, fill_dots=not a.no_restamp_dots)
        sl = (slice(box[1], box[3]), slice(box[0], box[2]))
        z_m = mzone[sl][..., None]
        base = wash_flat[sl] * (1.0 - z_m) + wash_mtn[sl] * z_m
        # Snow strictly where plate snow & ink blank & mountain & non-water
        snow_here = (gblur(D, 1.5) < 0.10) & snow_near[sl] & ~water_near[sl] & (mzone[sl] > 0.5)
        snow_here = cv2.morphologyEx(snow_here.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        sw = gblur(snow_here.astype(np.float32), 0.6)[..., None]
        base = base * (1.0 - sw) + snow_rgb * sw
        # Backfill completely omitted small hills in far view from mid ink layer
        if mid_ink is not None:
            nm, ccm, stm, _ = cv2.connectedComponentsWithStats(mtn[sl].astype(np.uint8), 8)
            for i in range(1, nm):
                if stm[i, 4] < 150:
                    continue
                comp = cv2.dilate((ccm == i).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                if (D[comp] > 0.15).mean() < 0.004:
                    D = np.where(comp, np.maximum(D, mid_ink[sl] * 0.9), D)
                    rep["mid_ink_fill"] += 1
        lk = lake[sl]
        base[lk] = cur[sl][lk]
        base[rivm[sl]] = river_rgb
        D[lk] = 0.0
        rim = (cv2.dilate(lk.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0) & ~lk
        brk = gblur(np.random.default_rng(5 + len(outs)).standard_normal(lk.shape).astype(np.float32), 4.0)
        D = np.maximum(D, (rim * smoothstep(brk, -0.25, -0.05) * 0.7).astype(np.float32))
        s = np.clip(D * float(a.ink_gain), 0.0, 0.95)[..., None]
        out = base * (1.0 - s) + (base * ink_rgb / 255.0) * s
        outs.append(out); inks.append(D); boxes.append(box)
        print(f"  [{tid}] ok p90={p90:.2f} ink_cov={float((D > 0.25).mean())*100:.1f}%")

    if not outs:
        raise SystemExit(f"No accepted AI ink drafts in {gdir}")
    ws = window_weights_p8(boxes, W, H, power=float(a.blend_power))
    fin = np.zeros((H, W, 3), dtype=np.float32)
    ink_all = np.zeros((H, W), dtype=np.float32)
    cover = np.zeros((H, W), dtype=np.float32)
    for out, ink_w, box, wt in zip(outs, inks, boxes, ws):
        sub = wt[box[1]:box[3], box[0]:box[2]]
        fin[box[1]:box[3], box[0]:box[2]] += out * sub[..., None]
        ink_all[box[1]:box[3], box[0]:box[2]] += ink_w * sub
        cover[box[1]:box[3], box[0]:box[2]] += sub
    fin[cover < 0.5] = cur[cover < 0.5]
    if a.silk_amp > 0:
        fin = apply_substrate(fin, substrate_texture(W, H, seed=23 if a.level == "far" else 11, pitch=3.2), a.silk_amp)
    save_rgb(fin, d / "candidate.png")
    atomic_save_image(Image.fromarray((np.clip(ink_all, 0, 1) * 255).astype(np.uint8), "L"), d / "ink_layer.png")
    atomic_write_json(d / "compose_report.json", rep)
    print(f"[compose {a.level}] -> {d / 'candidate.png'}")


def cmd_qc(a: argparse.Namespace) -> None:
    d = Path(a.work) / a.level
    cur = load_rgb(d / "current.png")
    cand = load_rgb(d / (a.file or "candidate.png"))
    ink = np.asarray(Image.open(d / "ink_layer.png").convert("L"), np.float32) / 255.0 if (d / "ink_layer.png").exists() else _ink_mask(cand, a.level)
    mtn = np.asarray(Image.open(d / "mask_mountain.png").convert("L")) > 127
    lake = np.asarray(Image.open(d / "mask_lake.png").convert("L")) > 127
    de_map = np.linalg.norm(rgb_to_lab(gblur(cand, 12.0)) - rgb_to_lab(gblur(cur, 12.0)), axis=-1)
    flat = ~mtn & ~lake
    lap_cur = float(np.abs(cv2.Laplacian(lum(cur), cv2.CV_32F))[flat].mean()) if flat.any() else 0.0
    lap_new = float(np.abs(cv2.Laplacian(lum(cand), cv2.CV_32F))[flat].mean()) if flat.any() else 0.0
    # Stroke width estimate via distance transform on ink > 0.35
    b_ink = (ink > 0.35).astype(np.uint8)
    dt = cv2.distanceTransform(b_ink, cv2.DIST_L2, 3) * 2.0
    sw = dt[b_ink > 0]
    rep = {
        "level": a.level,
        "lowfreq_dE_mean": round(float(de_map.mean()), 2),
        "lowfreq_dE_p95": round(float(np.percentile(de_map, 95)), 2),
        "ink_coverage_pct": round(float((ink > 0.30).mean() * 100.0), 2),
        "stroke_width_p50_px": round(float(np.median(sw)), 2) if sw.size else 0.0,
        "stroke_width_p75_px": round(float(np.percentile(sw, 75)), 2) if sw.size else 0.0,
        "flat_hf_before": round(lap_cur, 3),
        "flat_hf_after": round(lap_new, 3),
    }
    atomic_write_json(d / "qc_report.json", rep)
    print(json.dumps(rep, indent=2))


def cmd_publish(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    d = Path(a.work) / a.level
    z = LV_Z[a.level]
    im = Image.open(d / "candidate.png").convert("RGB")
    back = Path(a.backup) if a.backup else (Path(a.work) / "_backup_pyramid")
    cnt = store.write_level_image(z, im, quality=DEFAULT_QUALITY[z], backup_root=back, method=a.method)
    print(f"[publish {a.level}] z{z} wrote {cnt} tiles (backup -> {back})")


def cmd_adapt_cities(a: argparse.Namespace) -> None:
    """Re-seat city/pass patch aprons onto new z0/z1 basemap (preserves city cores, zero halo)."""
    proj = HexProjection.from_hex_map(a.hex_map)
    cdir = Path(a.cities)
    cj = json.loads((cdir / "cities.json").read_text(encoding="utf-8"))
    z = str(LV_Z[a.level])
    d = Path(a.work) / a.level
    bk = (Path(a.backup) if a.backup else (Path(a.work) / "_backup_cities")) / z
    backup_dir_once(cdir / z, bk)
    old_b, new_b = load_rgb(d / "current.png"), load_rgb(d / "candidate.png")
    BH, BW = new_b.shape[:2]
    scale = float(cj["levels"][z].get("scale", BW / proj.canvas_w))
    entries = [(sid, m, m.get("hex")) for sid, m in sorted(cj["levels"][z]["sites"].items())]
    entries += [(m.get("id", hid), m, hid) for hid, m in sorted(cj.get("imp_patches", {}).get(z, {}).items())]
    cnt = 0
    for sid, m, hid in entries:
        if not hid:
            continue
        src = bk / Path(m["file"]).name
        if not src.exists():
            src = cdir / m["file"]
        if not src.exists():
            continue
        ax, ay = proj.hex_center(hid)
        rgba = np.asarray(Image.open(src).convert("RGBA"), dtype=np.float32)
        ph, pw = rgba.shape[:2]
        rgb, alpha = rgba[..., :3], rgba[..., 3] / 255.0
        x0, y0 = int(round((ax + m["dx"]) * scale)), int(round((ay + m["dy"]) * scale))
        yy, xx = np.clip(np.arange(y0, y0 + ph), 0, BH - 1), np.clip(np.arange(x0, x0 + pw), 0, BW - 1)
        ob, nb = old_b[np.ix_(yy, xx)], new_b[np.ix_(yy, xx)]
        diff = 0.55 * np.abs(rgb - ob).max(axis=-1) + 0.45 * np.abs(rgb - ob).mean(axis=-1)
        rad_k = 0.31 if z == "0" else 0.39
        lo_t, hi_t = (15.0, 32.0) if z == "0" else (9.0, 23.0)
        yl, xl = np.mgrid[0:ph, 0:pw].astype(np.float32)
        rr = np.hypot((xl - pw / 2.0) / max(1.0, pw * rad_k), (yl - ph / 2.0) / max(1.0, ph * rad_k))
        core = smoothstep(diff, lo_t, hi_t) * (1.0 - smoothstep(rr, 0.78, 1.06))
        fth = max(1.3 if z == "0" else 1.8, min(pw, ph) * 0.04)
        apron = np.clip(gblur(core, fth) * 1.65, 0.0, 1.0) * (1.0 - smoothstep(rr, 0.84, 1.12))
        shift = (gblur(nb, max(3.0, min(pw, ph) * 0.12)) - gblur(ob, max(3.0, min(pw, ph) * 0.12))) * 0.48
        cw = smoothstep(core, 0.12, 0.65)[..., None]
        out_rgb = nb * (1.0 - cw) + np.clip(rgb + shift, 0.0, 255.0) * cw
        out_a = alpha * smoothstep(apron, 0.06, 0.55)
        out = np.dstack([out_rgb, out_a * 255.0]).clip(0, 255).astype(np.uint8)
        out[0, :, 3] = out[-1, :, 3] = out[:, 0, 3] = out[:, -1, 3] = 0
        atomic_save_image(Image.fromarray(out, "RGBA"), cdir / m["file"], quality=90, method=a.method)
        cnt += 1
    print(f"[adapt-cities {a.level}] adapted {cnt} patch(es)")


def cmd_detail_restore(a: argparse.Namespace) -> None:
    """Phase R: Pure-code backfill of smudged z0/z1 linework from downscaled z2 (keeps z0/z1 low-freq color)."""
    store = TileStore(a.pyramid)
    z = int(a.level)
    im = store.stitch_level(z)
    near = store.stitch_level(2).resize(im.size, Image.Resampling.LANCZOS)
    arr, ref = np.asarray(im, np.float32), np.asarray(near, np.float32)
    s1, s2, sig, tone_s, fth = (0.6, 2.0, 5.0, 20.0, 5) if z == 0 else (0.9, 3.0, 10.0, 40.0, 10)
    en = lambda x: np.sqrt(gblur((gblur(lum(x), s1) - gblur(lum(x), s2)) ** 2, sig))
    ea, eb = en(arr), en(ref)
    w = smoothstep(eb, a.e_lo, a.e_hi) * (1.0 - smoothstep(ea / (eb + 1e-3), a.r_lo, a.r_hi))
    core = ndi.binary_closing(w > 0.5, iterations=max(1, fth // 2))
    w = np.clip(gblur(ndi.binary_dilation(core, iterations=max(1, fth // 2)).astype(np.float32), float(fth)) * 1.15, 0.0, 1.0)
    out = np.clip(arr + w[..., None] * (ref + gblur(arr - ref, tone_s) - arr) + 0.5, 0, 255).astype(np.uint8)
    print(f"[detail-restore z{z}] restored_area={float((w > 0.5).mean()):.2%}")
    if a.out:
        od = Path(a.out); od.mkdir(parents=True, exist_ok=True)
        atomic_save_image(Image.fromarray(out, "RGB"), od / f"z{z}_restored.jpg", quality=90)
    if a.publish:
        store.patch_box(z, (0, 0, im.width, im.height), out, mask=w, method=a.method)


def build_parser(sub: Optional[argparse._SubParsersAction] = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__) if sub is None else sub.add_parser("lod", help="Bold-brush Mid/Far LOD ink x wash pipeline")
    sp = ap.add_subparsers(dest="lod_cmd", required=True)

    st = sp.add_parser("stitch"); st.add_argument("--pyramid", required=True); st.add_argument("--work", required=True)
    st.add_argument("--level", choices=["far", "mid"], required=True); st.set_defaults(fn=cmd_stitch)

    ws = sp.add_parser("wash"); ws.add_argument("--pyramid", required=True); ws.add_argument("--work", required=True)
    ws.add_argument("--level", choices=["far", "mid"], required=True); ws.add_argument("--bilateral-passes", type=int, default=5)
    ws.set_defaults(fn=cmd_wash)

    cx = sp.add_parser("context"); cx.add_argument("--work", required=True); cx.add_argument("--level", choices=["far", "mid"], required=True)
    cx.add_argument("--style", choices=["ink", "bold"], default="ink"); cx.add_argument("--grid", type=int, nargs=2)
    cx.add_argument("--ink-ref", default=""); cx.add_argument("--ver", type=int, default=1); cx.set_defaults(fn=cmd_context)

    cp = sp.add_parser("compose"); cp.add_argument("--work", required=True); cp.add_argument("--level", choices=["far", "mid"], required=True)
    cp.add_argument("--wash-src", choices=["self", "mid"], default="self"); cp.add_argument("--reg-ref", choices=["current", "mid"], default="current")
    cp.add_argument("--max-resid", type=float, default=8.0); cp.add_argument("--ink-gain", type=float, default=1.0)
    cp.add_argument("--ink-rgb", type=float, nargs=3, default=[62.0, 46.0, 34.0]); cp.add_argument("--blend-power", type=float, default=8.0)
    cp.add_argument("--silk-amp", type=float, default=2.2); cp.add_argument("--no-restamp-dots", action="store_true")
    cp.add_argument("--no-register", action="store_true"); cp.set_defaults(fn=cmd_compose)

    qc = sp.add_parser("qc"); qc.add_argument("--work", required=True); qc.add_argument("--level", choices=["far", "mid"], required=True)
    qc.add_argument("--file", default=""); qc.set_defaults(fn=cmd_qc)

    pb = sp.add_parser("publish"); pb.add_argument("--pyramid", required=True); pb.add_argument("--work", required=True)
    pb.add_argument("--level", choices=["far", "mid"], required=True); pb.add_argument("--backup", default="")
    pb.add_argument("--method", type=int, default=4); pb.set_defaults(fn=cmd_publish)

    ac = sp.add_parser("adapt-cities"); ac.add_argument("--work", required=True); ac.add_argument("--cities", required=True)
    ac.add_argument("--hex-map", required=True); ac.add_argument("--level", choices=["far", "mid"], required=True)
    ac.add_argument("--backup", default=""); ac.add_argument("--method", type=int, default=4); ac.set_defaults(fn=cmd_adapt_cities)

    dr = sp.add_parser("detail-restore"); dr.add_argument("--pyramid", required=True); dr.add_argument("--level", type=int, choices=[0, 1], required=True)
    dr.add_argument("--e-lo", type=float, default=2.0); dr.add_argument("--e-hi", type=float, default=3.4)
    dr.add_argument("--r-lo", type=float, default=0.75); dr.add_argument("--r-hi", type=float, default=0.95)
    dr.add_argument("--out", default=""); dr.add_argument("--publish", action="store_true"); dr.add_argument("--method", type=int, default=4)
    dr.set_defaults(fn=cmd_detail_restore)
    return ap


def main(argv: Optional[list] = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
