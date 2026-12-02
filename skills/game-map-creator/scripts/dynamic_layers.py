#!/usr/bin/env python3
"""Step 6: Dynamic hex layers — offline probes, magenta prop kits, removable forests & DEM basin wash.

Distills:
  - `imp_sites.py` (D-087): 61-point triangular hex lattice probing z2 for `FREE|WATER|RRGGBB|ANG`
  - `pasture_grass.py` (D-089): dual-channel hue+saturation gated rejection sampling for ordered prefix tufts
  - `phase_p_map_props.py` + `caravan_frames.py`: vectorized magenta `#FF00FF` linear-unmix chroma key for
    baseless 3x3 micro-prop kits & standalone relocatable camp standees
  - `phase_o_forest.py`: whole-canopy removable per-hex forest extraction with SHA-1 foreign-edit guard
  - `phase_s_guanzhong_plain.py` + `phase_w_guanzhong_green.py` + `test_guanzhong_green.py` (D-267 / PFT-066):
    DEM-contour regional flattening + low-freq biome recolor across z0-z3 + farthest-point pixel regression probes

Subcommands:
  imp-sites       --pyramid pyramid/ --hex-map hex_map.json [--cities cities/] --out imp_sites.json
  pasture-sites   --pyramid pyramid/ --hex-map hex_map.json [--cities cities/] [--atlas-raw sheet.jpg --atlas-out tufts.webp] --out pasture_sites.json
  prop-kit        --src sheet.png --mode grid|standee --names a,b,c --widths 30,24,28 --out kit.webp [--meta out.json]
  forest-extract  --pyramid pyramid/ --hex-map hex_map.json --hexes 10,4 11,4 --out forest/ [--backup back/] [--force]
  basin-wash      --pyramid pyramid/ --hex-map hex_map.json --dem dem.npz --spec basin.json [--publish] [--restore]
  check-probes    --pyramid pyramid/ --probes probes.json [--hex-map hex_map.json]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ndi

from _img import (
    DEFAULT_QUALITY,
    SQRT3,
    HexProjection,
    TileStore,
    atomic_save_image,
    atomic_write_json,
    backup_once,
    gblur,
    guard_foreign_edits,
    lum,
    nconv,
    record_manifest_hash,
    smoothstep,
)
from dem_tools import sample_dem_npz


def _city_blocks_z2(proj: HexProjection, cities_dir: Optional[str]) -> List[Tuple[int, int, np.ndarray]]:
    if not cities_dir:
        return []
    cdir = Path(cities_dir)
    cjp = cdir / "cities.json"
    if not cjp.exists():
        return []
    cj = json.loads(cjp.read_text(encoding="utf-8"))
    out = []
    for _, m in sorted(cj.get("levels", {}).get("2", {}).get("sites", {}).items()):
        p = cdir / m["file"]
        if not p.exists():
            continue
        cx, cy = proj.hex_center(m["hex"])
        tw, th = max(1, round(m["w"])), max(1, round(m["h"]))
        al = np.asarray(Image.open(p).convert("RGBA").resize((tw, th)), dtype=np.uint8)[..., 3] > 110
        out.append((round(cx + m["dx"]), round(cy + m["dy"]), al))
    return out


def _apply_blocks(mask: np.ndarray, blocks: Sequence[Tuple[int, int, np.ndarray]], x0: int, y0: int, val: Any = True) -> None:
    H, W = mask.shape[:2]
    for bx, by, a in blocks:
        ix0, iy0 = max(bx, x0), max(by, y0)
        ix1, iy1 = min(bx + a.shape[1], x0 + W), min(by + a.shape[0], y0 + H)
        if ix1 > ix0 and iy1 > iy0:
            sub = a[iy0 - by:iy1 - by, ix0 - bx:ix1 - bx]
            if isinstance(val, bool) and val:
                mask[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] |= sub
            else:
                mask[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0][sub] = val


def build_hex_lattice(hex_size: float, step_frac: float = 0.20, inset_frac: float = 0.84) -> List[Tuple[float, float]]:
    """Row-major triangular lattice inside an inset flat-top hex (~61 points at step=0.20, inset=0.84)."""
    d = hex_size * step_frac
    dy = d * SQRT3 * 0.5
    R = hex_size * inset_frac
    pts = []
    n = int(R / max(dy, 1e-3)) + 1
    m = int(R / max(d, 1e-3)) + 2
    for j in range(-n, n + 1):
        y = j * dy
        off = (d * 0.5) if (j & 1) else 0.0
        for i in range(-m, m + 1):
            x = i * d + off
            if bool(HexProjection.in_flat_hex(x, y, R)):
                pts.append((round(float(x), 1), round(float(y), 1)))
    return pts


def cmd_imp_sites(a: argparse.Namespace) -> None:
    """Offline 61-point hex lattice scan encoding FREE|WATER|RRGGBB|ANG per hex."""
    store = TileStore(a.pyramid)
    hm = json.loads(Path(a.hex_map).read_text(encoding="utf-8"))
    proj = HexProjection(hm["projection"])
    S = proj.hex_size
    lattice = build_hex_lattice(S, a.step, a.inset)
    blocks = _city_blocks_z2(proj, a.cities)
    skip = set(a.skip_terrains)
    pr = max(2, int(round(a.probe_r)))
    yy, xx = np.mgrid[-pr:pr + 1, -pr:pr + 1]
    disc = (xx * xx + yy * yy) <= pr * pr
    hex_w = (len(lattice) + 3) // 4

    hexes: Dict[str, str] = {}
    free_counts = []
    for h in hm["hexes"]:
        hid = h["id"]
        if h.get("city") or h.get("terrain") in skip:
            continue
        cx, cy = proj.hex_center(hid)
        half = int(S) + pr + 2
        x0, y0 = int(cx) - half, int(cy) - half
        rgb = np.asarray(store.crop(2, x0, y0, x0 + half * 2, y0 + half * 2), dtype=np.int16)
        r_, g_, b_ = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        L = (r_ * 3 + g_ * 6 + b_) / 10.0
        br, gr = b_ - r_, g_ - r_
        water = (((br - np.median(br) > 22) & (gr - np.median(gr) > 10)) | (br > -10)) & (L > 70)
        rough = (L < 82) | ((L > 226) & (rgb.max(-1) - rgb.min(-1) < 22))
        city_m = np.zeros(water.shape, dtype=bool)
        _apply_blocks(city_m, blocks, x0, y0, True)

        fb = wb = 0
        ground = []
        for i, (dx, dy) in enumerate(lattice):
            px, py = int(round(cx + dx)) - x0, int(round(cy + dy)) - y0
            sl = (slice(py - pr, py + pr + 1), slice(px - pr, px + pr + 1))
            if water[sl].shape != disc.shape:
                continue
            wf, rf, cf = float(water[sl][disc].mean()), float(rough[sl][disc].mean()), float(city_m[sl][disc].mean())
            sd = float(L[sl][disc].std())
            if wf > 0.35:
                wb |= 1 << i
            elif wf < 0.12 and rf < 0.18 and cf < 0.05 and sd < 30.0:
                fb |= 1 << i
                clean_d = disc & ~rough[sl] & ~water[sl]
                ground.append(np.median(rgb[sl][clean_d].reshape(-1, 3), axis=0) if clean_d.any() else rgb[py, px])
        if ground:
            gm = np.median(np.array(ground), axis=0)
        else:
            ir = max(4, int(S * 0.6))
            gm = np.median(rgb[half - ir:half + ir, half - ir:half + ir].reshape(-1, 3), axis=0)
        gt = tuple(int(np.clip(round(float(v)), 0, 255)) for v in gm[:3])
        # PCA water flow orientation (0..179 deg)
        wr = max(4, int(S * 0.85))
        wys, wxs = np.nonzero(water[half - wr:half + wr, half - wr:half + wr])
        ang = None
        if len(wxs) > S * S * 0.03:
            cov = np.cov(np.vstack([wxs - wxs.mean(), wys - wys.mean()]))
            ev, evec = np.linalg.eigh(cov)
            ax = evec[:, int(np.argmax(ev))]
            ang = int(round(math.degrees(math.atan2(ax[1], ax[0])))) % 180
        hexes[hid] = "|".join([
            format(fb, f"0{hex_w}x"), format(wb, f"0{hex_w}x"),
            "%02x%02x%02x" % gt, ("%02x" % ang) if ang is not None else "--",
        ])
        free_counts.append(bin(fb).count("1"))

    meta = {
        "_doc": "Offline hex lattice site probes: FREE|WATER|RRGGBB|ANG (hex)",
        "lattice": [list(p) for p in lattice],
        "hexes": dict(sorted(hexes.items())),
    }
    atomic_write_json(a.out, meta, compact=True)
    avg = float(np.mean(free_counts)) if free_counts else 0.0
    print(f"imp-sites: lattice={len(lattice)} hexes={len(hexes)} avg_free={avg:.1f} -> {a.out}")


def _slice_white_atlas(raw_path: Path, out_webp: Path, cols: int = 4, rows: int = 3, cell_w: int = 120) -> Dict[str, Any]:
    arr = np.asarray(Image.open(raw_path).convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    cells = []
    for r in range(rows):
        for c in range(cols):
            sub = arr[int(r * h / rows):int((r + 1) * h / rows), int(c * w / cols):int((c + 1) * w / cols)]
            ys, xs = np.where((255.0 - sub.min(axis=2)) > 18.0)
            if not len(ys):
                im = Image.new("RGB", (cell_w, max(4, cell_w // 2)), (255, 255, 255))
            else:
                crop = sub[max(0, ys.min() - 2):ys.max() + 3, max(0, xs.min() - 2):xs.max() + 3]
                im = Image.fromarray((np.clip(crop / 255.0 / 0.97, 0, 1) * 255).astype(np.uint8), "RGB")
                im = im.resize((cell_w, max(4, round(cell_w * im.height / im.width))), Image.Resampling.LANCZOS)
            cells.append(im)
    pad = 2
    row_h = [max(cells[r * cols + c].height for c in range(cols)) for r in range(rows)]
    sheet = Image.new("RGB", (cols * (cell_w + pad) + pad, sum(row_h) + pad * (rows + 1)), (255, 255, 255))
    frames, y = [], pad
    for r in range(rows):
        for c in range(cols):
            im = cells[r * cols + c]
            x = pad + c * (cell_w + pad)
            sheet.paste(im, (x, y))
            frames.append([x, y, im.width, im.height])
        y += row_h[r] + pad
    atomic_save_image(sheet, out_webp, lossless=True, method=6)
    return {"file": out_webp.name, "frames": frames}


def cmd_pasture_sites(a: argparse.Namespace) -> None:
    """Dual-channel hue+saturation gated rejection sampling for ordered prefix tufts (D-089)."""
    store = TileStore(a.pyramid)
    hm = json.loads(Path(a.hex_map).read_text(encoding="utf-8"))
    proj = HexProjection(hm["projection"])
    S = proj.hex_size
    blocks = _city_blocks_z2(proj, a.cities)
    terrains = set(a.terrains)
    atlas: Dict[str, Any] = {"file": "grass_tufts.webp", "frames": []}
    if a.atlas_raw and a.atlas_out:
        atlas = _slice_white_atlas(Path(a.atlas_raw), Path(a.atlas_out))
    elif Path(a.out).exists():
        prev = json.loads(Path(a.out).read_text(encoding="utf-8"))
        atlas = prev.get("atlas", atlas)

    hexes: Dict[str, str] = {}
    for h in hm["hexes"]:
        if h.get("terrain") not in terrains:
            continue
        hid = h["id"]
        cx, cy = proj.hex_center(hid)
        half = int(S) + 28
        x0, y0 = int(cx) - half, int(cy) - half
        im = store.crop(2, x0, y0, x0 + half * 2, y0 + half * 2)
        b4 = np.asarray(im.filter(ImageFilter.GaussianBlur(4)), dtype=np.float32)
        b12 = np.asarray(im.filter(ImageFilter.GaussianBlur(12)), dtype=np.float32)
        rock = np.clip((np.maximum(b4[..., 0], b4[..., 1]) - b4[..., 2] - 13.0) / 20.0, 0.0, 1.0)
        r_, g_, b_ = b12[..., 0], b12[..., 1], b12[..., 2]
        mx, mn = b12.max(-1), b12.min(-1)
        d = np.maximum(mx - mn, 1e-3)
        hue = np.where(mx == r_, ((g_ - b_) / d) % 6.0, np.where(mx == g_, (b_ - r_) / d + 2.0, (r_ - g_) / d + 4.0)) * 60.0
        sat = d / np.maximum(mx, 1e-3)
        huew = np.clip((hue - a.hue_min) / 6.0, 0.0, 1.0)
        pale = np.clip((hue - a.pale_hue_min) / 6.0, 0.0, 1.0) * np.clip((sat - a.pale_sat_min) / 0.10, 0.0, 1.0)
        huew = np.maximum(huew, pale) * (hue < a.hue_max)
        gw = (rock * huew).astype(np.float32)
        _apply_blocks(gw, blocks, x0, y0, 0.0)
        c_i, r_i = map(int, hid.split(","))
        rng = random.Random(c_i * 92821 + r_i * 68917 + 0xF2)
        pts: List[Tuple[int, int]] = []
        min_d2 = (S * a.min_dist) ** 2
        for _ in range(int(a.trials)):
            if len(pts) >= int(a.max_tufts):
                break
            dx, dy = rng.uniform(-S, S), rng.uniform(-S, S)
            u, v = rng.random(), rng.random()
            if not bool(HexProjection.in_flat_hex(dx, dy, S * a.inset)):
                continue
            px, py = int(round(cx + dx)) - x0, int(round(cy + dy)) - y0
            if not (0 <= py < gw.shape[0] and 0 <= px < gw.shape[1]):
                continue
            if gw[py, px] < u:
                continue
            if huew[py, px] < 0.5 and v > 0.25:
                continue
            if all((dx - ox) ** 2 + (dy - oy) ** 2 > min_d2 for ox, oy in pts):
                pts.append((max(-128, min(127, int(round(dx)))), max(-128, min(127, int(round(dy))))))
        if pts:
            hexes[hid] = "".join("%02x%02x" % (dx + 128, dy + 128) for dx, dy in pts)
    meta = {
        "_doc": "Ordered prefix grass/foliage tuft sites (4 hex chars/pt: dx+128, dy+128)",
        "atlas": atlas,
        "hexes": dict(sorted(hexes.items())),
    }
    atomic_write_json(a.out, meta, compact=True)
    print(f"pasture-sites: {len(hexes)} hexes, {sum(len(v)//4 for v in hexes.values())} tufts -> {a.out}")


def key_magenta(rgb_f32: np.ndarray, *, edge_ink: Tuple[float, float, float] = (38.0, 30.0, 22.0)) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized linear-unmixing magenta (#FF00FF) chroma key + despill (zero Python CC loops)."""
    b = min(6, max(1, min(rgb_f32.shape[:2]) // 8))
    border = np.concatenate([
        rgb_f32[:b].reshape(-1, 3), rgb_f32[-b:].reshape(-1, 3),
        rgb_f32[:, :b].reshape(-1, 3), rgb_f32[:, -b:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(border, axis=0)
    d = np.sqrt(((rgb_f32 - bg) ** 2).sum(axis=-1))
    mag = np.minimum(rgb_f32[..., 0], rgb_f32[..., 2]) - rgb_f32[..., 1]
    bg_mag = float(min(bg[0], bg[2]) - bg[1])
    alpha = smoothstep(d, 48.0, 122.0)
    if bg_mag > 110.0:
        alpha = np.minimum(alpha, np.clip(1.0 - (mag - 6.0) / (bg_mag - 6.0) * 1.16, 0.0, 1.0))
    al_raw = alpha.copy()
    al_u8 = Image.fromarray((alpha * 255.0).astype(np.uint8), "L").filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(0.6))
    alpha = np.asarray(al_u8, dtype=np.float32) / 255.0
    am = np.maximum(al_raw, 0.18)[..., None]
    rgb = np.clip((rgb_f32 - (1.0 - am) * bg[None, None, :]) / am, 0.0, 255.0)
    spill = np.clip(np.minimum(rgb[..., 0], rgb[..., 2]) - rgb[..., 1] - 4.0, 0.0, None)
    rgb[..., 0] -= spill * 0.85
    rgb[..., 2] -= spill * 0.96
    edge = np.clip((0.85 - alpha) / 0.85, 0.0, 1.0)[..., None]
    ink = np.array(edge_ink, dtype=np.float32)
    rgb = np.clip(rgb * (1.0 - 0.35 * edge) + ink * (0.35 * edge), 0.0, 255.0)
    return rgb.astype(np.float32), alpha.astype(np.float32)


def cmd_prop_kit(a: argparse.Namespace) -> None:
    """Slice magenta `#FF00FF` 3x3 micro-prop kit or standalone relocatable camp standee."""
    raw = np.asarray(Image.open(a.src).convert("RGB"), dtype=np.float32)
    pad_e = 10
    rgb, alpha = key_magenta(np.pad(raw, ((pad_e, pad_e), (pad_e, pad_e), (0, 0)), mode="edge"))
    if a.sat != 1.0 or a.contrast != 1.0 or a.lift != 0.0:
        L = rgb.mean(axis=-1, keepdims=True)
        rgb = np.clip((L + (rgb - L) * a.sat - 128.0) * a.contrast + 128.0 + a.lift, 0, 255)
    warm = np.array(a.warm, dtype=np.float32)[None, None, :]
    rgb = np.clip(rgb * warm, 0.0, 255.0)

    def _crop(c: np.ndarray, al: np.ndarray, pad: int = 2) -> Image.Image:
        ys, xs = np.nonzero(al > 0.05)
        if not len(ys):
            raise SystemExit("Magenta keying returned empty alpha mask")
        y0, y1 = max(0, int(ys.min()) - pad), min(al.shape[0], int(ys.max()) + 1 + pad)
        x0, x1 = max(0, int(xs.min()) - pad), min(al.shape[1], int(xs.max()) + 1 + pad)
        return Image.fromarray(np.dstack([c[y0:y1, x0:x1], al[y0:y1, x0:x1] * 255.0]).clip(0, 255).astype(np.uint8), "RGBA")

    out_p = Path(a.out)
    if a.mode == "standee":
        lab, n = ndi.label(alpha > 0.3)
        if n > 0:
            cnt = np.bincount(lab.ravel()); cnt[0] = 0
            keep = np.isin(lab, np.nonzero(cnt >= cnt.max() * 0.005)[0])
            alpha = alpha * ndi.binary_dilation(keep, iterations=2)
        im = _crop(rgb, alpha, pad=4)
        tw = max(8, int(round(a.width * a.store_scale)))
        im = im.resize((tw, max(8, round(im.height * tw / im.width))), Image.Resampling.LANCZOS)
        atomic_save_image(im, out_p, quality=90, method=a.method)
        rows = np.nonzero(np.asarray(im)[..., 3].max(axis=1) > 40)[0]
        anchor_y = round(float(rows.max()) / im.height * 0.97, 3) if len(rows) else 0.95
        meta = {"file": out_p.name, "w": a.width, "store_scale": a.store_scale, "anchor_y": anchor_y, "size": list(im.size)}
    else:
        gc, gr = int(a.grid[0]), int(a.grid[1])
        names = [x.strip() for x in a.names.split(",") if x.strip()]
        widths = [float(x) for x in a.widths.split(",") if x.strip()] if a.widths else [32.0] * len(names)
        if len(names) != gc * gr:
            raise SystemExit(f"Expected {gc*gr} names for {gc}x{gr} grid, got {len(names)}")
        H, W = alpha.shape
        lab, _ = ndi.label(alpha > 0.3)
        cnt = np.bincount(lab.ravel()); cnt[0] = 0
        yy, xx = np.mgrid[0:H, 0:W]
        cx_a = np.bincount(lab.ravel(), weights=xx.ravel()) / np.maximum(cnt, 1)
        cy_a = np.bincount(lab.ravel(), weights=yy.ravel()) / np.maximum(cnt, 1)
        cw, ch = W / gc, H / gr
        big = cnt >= cw * ch * 0.0012
        frames = []
        for idx, (nm, dw) in enumerate(zip(names, widths)):
            gx, gy = idx % gc, idx // gc
            keep = big & ((cx_a // cw) == gx) & ((cy_a // ch) == gy)
            keep[0] = False
            m = keep[lab]
            if not m.any():
                raise SystemExit(f"prop-kit grid cell {idx} ({nm}) is empty")
            im = _crop(rgb, alpha * ndi.binary_dilation(m, iterations=2), pad=2)
            tw = max(4, int(round(dw * a.store_scale)))
            im = im.resize((tw, max(4, round(im.height * tw / im.width))), Image.Resampling.LANCZOS)
            frames.append((im, nm, dw))
        Wt = sum(f[0].width for f in frames) + 4 * (len(frames) + 1)
        Ht = max(f[0].height for f in frames) + 8
        atlas = Image.new("RGBA", (Wt, Ht), (0, 0, 0, 0))
        x, rects = 4, []
        for im, nm, dw in frames:
            y = Ht - 4 - im.height
            atlas.alpha_composite(im, (x, y))
            rects.append({"x": x, "y": y, "w": im.width, "h": im.height, "kind": nm, "len": dw})
            x += im.width + 4
        atomic_save_image(atlas, out_p, quality=90, method=a.method)
        meta = {"file": out_p.name, "store": a.store_scale, "frames": rects}
    if a.meta:
        atomic_write_json(a.meta, meta)
    print(f"prop-kit -> {out_p} ({meta.get('size') or len(meta['frames'])})")


def cmd_forest_extract(a: argparse.Namespace) -> None:
    """Extract painted forest canopies into removable per-hex WebPs + Telea-healed base (whole-canopy split + SHA-1 guard)."""
    store = TileStore(a.pyramid)
    proj = HexProjection.from_hex_map(a.hex_map)
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    back = Path(a.backup) if a.backup else (out_dir.parent / "_backup_pre_forest")
    man_p = back / "manifest.json"
    guard_foreign_edits(store.root, man_p, skip_prefixes=("3/",), force=a.force)

    S = proj.hex_size
    f_meta: Dict[str, Any] = {"_doc": "Removable per-hex forest canopy overlays", "hexes": {}}
    pad = int(S * 1.15)
    for hid in sorted(a.hexes):
        cx, cy = proj.hex_center(hid)
        x0, y0 = max(0, int(cx) - pad), max(0, int(cy) - pad)
        lv2, _ = store.level_info(2)
        x1, y1 = min(int(lv2["width"]), int(cx) + pad), min(int(lv2["height"]), int(cy) + pad)
        rgb = np.asarray(store.crop(2, x0, y0, x1, y1), dtype=np.float32)
        L = lum(rgb)
        dark_green = ((L < float(a.lum_max)) & (rgb[..., 1] >= rgb[..., 0] - float(a.rg_tol))).astype(np.uint8)
        # Whole-tree canopy assignment: keep entire connected component whose centroid lies inside this hex
        n, cc, st, cen = cv2.connectedComponentsWithStats(dark_green, 8)
        tree = np.zeros(dark_green.shape, dtype=bool)
        for i in range(1, n):
            if st[i, 4] < int(a.min_area):
                continue
            dx, dy = float(cen[i][0]) + x0 - cx, float(cen[i][1]) + y0 - cy
            if bool(HexProjection.in_flat_hex(dx, dy, S * 0.96)):
                tree |= (cc == i)
        if not tree.any():
            continue
        al = np.clip(gblur(tree.astype(np.float32), 1.0) * 1.3, 0.0, 1.0)
        ys, xs = np.nonzero(al > 0.05)
        bx0, by0, bx1, by1 = max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2), min(rgb.shape[1], int(xs.max()) + 3), min(rgb.shape[0], int(ys.max()) + 3)
        overlay = np.dstack([rgb[by0:by1, bx0:bx1], al[by0:by1, bx0:bx1] * 255.0]).clip(0, 255).astype(np.uint8)
        fn = hid.replace(",", "_") + ".webp"
        atomic_save_image(Image.fromarray(overlay, "RGBA"), out_dir / fn, quality=90, method=a.method)
        f_meta["hexes"][hid] = {"file": fn, "dx": round(x0 + bx0 - cx, 2), "dy": round(y0 + by0 - cy, 2),
                                "w": bx1 - bx0, "h": by1 - by0, "kind": "extracted"}
        if not a.dry:
            healed = cv2.inpaint(rgb.astype(np.uint8), cv2.dilate(tree.astype(np.uint8) * 255, np.ones((5, 5), np.uint8)), 7, cv2.INPAINT_TELEA)
            for L_info in store.meta["levels"]:
                z = int(L_info["z"])
                _, sc = store.level_info(z)
                zx0, zy0, zx1, zy1 = int(round(x0 * sc)), int(round(y0 * sc)), max(1, int(round(x1 * sc))), max(1, int(round(y1 * sc)))
                if zx1 <= zx0 or zy1 <= zy0:
                    continue
                h_im = np.asarray(Image.fromarray(healed, "RGB").resize((zx1 - zx0, zy1 - zy0), Image.Resampling.LANCZOS), np.uint8)
                m_im = np.asarray(Image.fromarray((tree * 255).astype(np.uint8)).resize((zx1 - zx0, zy1 - zy0), Image.Resampling.BILINEAR), np.float32) / 255.0
                base_z = np.asarray(store.crop(z, zx0, zy0, zx1, zy1), np.float32)
                comp_z = np.clip(base_z * (1.0 - m_im[..., None]) + h_im * m_im[..., None] + 0.5, 0, 255).astype(np.uint8)
                store.patch_box(z, (zx0, zy0, zx1, zy1), comp_z, mask=m_im, backup_root=back, method=a.method)
                T = store.tile
                for rr in range(zy0 // T, (zy1 - 1) // T + 1):
                    for cc_ in range(zx0 // T, (zx1 - 1) // T + 1):
                        tp = store.tile_path(z, cc_, rr)
                        if tp.exists():
                            record_manifest_hash(man_p, f"{z}/{cc_}_{rr}.webp", tp)
    atomic_write_json(out_dir / "forest.json", f_meta)
    print(f"forest-extract: {len(f_meta['hexes'])} hex(es) -> {out_dir / 'forest.json'}")


def _farthest_points(cand: np.ndarray, n: int, x0: int, y0: int, q: int) -> List[List[int]]:
    ys, xs = np.nonzero(cand)
    if len(ys) < n:
        raise SystemExit(f"Only {len(ys)} probe candidates available, need {n}")
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    chosen = [0]
    dist = np.full(len(pts), np.inf, dtype=np.float32)
    for _ in range(n - 1):
        dist = np.minimum(dist, ((pts - pts[chosen[-1]]) ** 2).sum(axis=1))
        chosen.append(int(np.argmax(dist)))
    return sorted([int(x0 + pts[i][0] * q + q * 0.5), int(y0 + pts[i][1] * q + q * 0.5)] for i in chosen)


def cmd_basin_wash(a: argparse.Namespace) -> None:
    """Phase S/W (D-267): DEM-contour regional low-freq biome recolor across z0-z3 + regression probes."""
    store = TileStore(a.pyramid)
    proj = HexProjection.from_hex_map(a.hex_map)
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    mark = str(spec["marker"])
    back = Path(a.backup) if a.backup else (Path(a.pyramid).parent / f"_backup_{mark}")

    if a.restore:
        if not back.exists():
            print("no backup to restore"); return
        n = 0
        for p in sorted(back.rglob("*.webp")):
            shutil.copy2(p, store.root / p.relative_to(back)); n += 1
        store.meta.pop(mark, None)
        store.save_meta()
        shutil.rmtree(back)
        print(f"restored {n} tiles for {mark}")
        return

    if store.meta.get(mark) and a.publish:
        if back.exists():
            for p in sorted(back.rglob("*.webp")):
                shutil.copy2(p, store.root / p.relative_to(back))
            store.meta.pop(mark, None); store.reload()
        else:
            raise SystemExit(f"pyramid.json already has marker {mark!r} and backup {back} is missing (fail-closed)")

    x0, y0, x1, y1 = [int(v) for v in spec["window_z2"]]
    q = max(1, int(spec.get("mask_q", 2)))
    wq, hq = max(8, (x1 - x0) // q), max(8, (y1 - y0) // q)
    cx, cy = proj.hex_center(spec["seed_hex"])
    sx, sy = max(0, min(wq - 1, int((cx - x0) / q))), max(0, min(hq - 1, int((cy - y0) / q)))

    xs = np.arange(wq) * q + x0 + q * 0.5
    ys = np.arange(hq) * q + y0 + q * 0.5
    X, Y = np.meshgrid(xs, ys)
    if "real_seed_lonlat" in spec:
        rlon, rlat = float(spec["real_seed_lonlat"][0]), float(spec["real_seed_lonlat"][1])
        sq_e = float(spec.get("east_squeeze", 1.0))
        dx = X - cx
        LO = rlon + np.where(dx > 0, dx * sq_e, dx) / (proj.ppd_lat * proj.kx)
        LA = rlat - (Y - cy) / proj.ppd_lat
    else:
        LO, LA = proj.px_to_lonlat(X, Y)
    elev = sample_dem_npz(a.dem, LO, LA, fill_nan=9999.0)
    win = max(3, int(round(float(spec.get("relief_km", 7.0)) / max(1e-3, proj.km_per_px * q))))
    relief = ndi.maximum_filter(elev, size=win) - ndi.minimum_filter(elev, size=win)
    plain = (elev < float(spec["elev_max_m"])) & (relief < float(spec["relief_max_m"]))
    plain = ndi.binary_opening(plain, iterations=1)
    lab, _ = ndi.label(plain)
    if not lab[sy, sx]:
        raise SystemExit(f"Seed hex {spec['seed_hex']} is not inside DEM basin criteria")
    plain = ndi.binary_fill_holes(lab == lab[sy, sx])

    near_q = np.asarray(store.crop(2, x0, y0, x1, y1).resize((wq, hq), Image.Resampling.LANCZOS), dtype=np.float32)
    water = ((near_q[..., 2] - near_q[..., 0]) > -10) & ((near_q[..., 1] - near_q[..., 0]) > 4) & (near_q.mean(-1) > 65)
    guard = 1.0 - smoothstep(gblur(ndi.binary_dilation(water, iterations=2).astype(np.float32), 1.5), 0.05, 0.6)
    sd = (ndi.distance_transform_edt(plain) - ndi.distance_transform_edt(~plain)) * q
    wg = (smoothstep(sd, -float(spec.get("feather_out_px", 36)), float(spec.get("feather_in_px", 28))) * guard).astype(np.float32)
    target = np.array(spec["target_rgb"], dtype=np.float32)
    gain = float(spec.get("gain", 0.90))

    for L_info in store.all_levels():
        z = int(L_info["z"])
        _, k = store.level_info(z)
        zx0, zy0 = int(round(x0 * k)), int(round(y0 * k))
        zx1, zy1 = min(int(L_info["width"]), int(round(x1 * k))), min(int(L_info["height"]), int(round(y1 * k)))
        if zx1 <= zx0 or zy1 <= zy0:
            continue
        is_sparse = "tiles" in L_info
        arr = np.asarray(store.crop(z, zx0, zy0, zx1, zy1, fallback_z=2 if is_sparse else None), dtype=np.float32)
        g_z = np.asarray(Image.fromarray(wg, mode="F").resize((zx1 - zx0, zy1 - zy0), Image.Resampling.BILINEAR), dtype=np.float32)
        Lp = lum(arr)
        dark = gblur(Lp, max(1.0, 8.0 * k)) - gblur(Lp, max(0.5, 0.8 * k))
        ok = (~(gblur((dark > 7.0).astype(np.float32), max(1.0, 2.0 * k)) > 0.12)).astype(np.float32) + 1e-3
        low = nconv(arr, ok, max(3.0, 24.0 * k))
        ratio = np.clip(lum(low) / max(1.0, float(lum(target))), 0.8, 1.2) ** 0.5
        out = np.clip(arr + (g_z * gain)[..., None] * (target[None, None] * ratio[..., None] - low) + 0.5, 0, 255).astype(np.uint8)
        if a.publish:
            rw = store.patch_box(z, (zx0, zy0, zx1, zy1), out, mask=g_z, backup_root=back, method=a.method)
            print(f"  z{z}: rewrote {rw} tile(s)")

    if a.publish:
        store.meta[mark] = {"levels": [int(l["z"]) for l in store.all_levels()], "target_rgb": spec["target_rgb"]}
        store.save_meta()
        if a.probes_out:
            p_n = int(spec.get("probe_count", 8))
            p_in = float(spec.get("probe_in_px", 24))
            po0, po1 = [float(v) for v in spec.get("probe_out_px", [60, 120])]
            frame = np.zeros_like(water); frame[4:max(5, hq - 4), 4:max(5, wq - 4)] = True
            wat_d = ndi.binary_dilation(water, iterations=4)
            probes = {
                "_doc": f"Auto-generated pixel regression probes for {mark}",
                "marker": mark,
                "metric": spec.get("probe_metric", "g_minus_r"),
                "radius": int(spec.get("probe_radius_px", 12)),
                "min_inside_mean": float(spec.get("min_inside_mean", -4.0)),
                "min_inside_each": float(spec.get("min_inside_each", -14.0)),
                "max_outside_each": float(spec.get("max_outside_each", -20.0)),
                "inside": _farthest_points((sd >= p_in) & ~wat_d & frame, p_n, x0, y0, q),
                "outside": _farthest_points((sd <= -po0) & (sd >= -po1) & ~wat_d & frame, p_n, x0, y0, q),
            }
            atomic_write_json(a.probes_out, probes)
            print(f"  wrote probes -> {a.probes_out}")
    else:
        print(f"basin-wash dry-run: plain_px={int(plain.sum()) * q * q} green_px={int((wg > 0.5).sum()) * q * q}")


def cmd_check_probes(a: argparse.Namespace) -> None:
    """Generic pixel regression check across all pyramid levels (PFT-066 / D-267)."""
    store = TileStore(a.pyramid)
    pr = json.loads(Path(a.probes).read_text(encoding="utf-8"))
    rad = float(pr.get("radius", 12))
    metric = pr.get("metric", "g_minus_r")

    def sample(z: int, k: float, cx: float, cy: float, *, fallback_z: Optional[int] = None) -> float:
        half = max(2.0, rad * k)
        im = store.crop(z, int(math.floor(cx * k - half)), int(math.floor(cy * k - half)),
                        int(math.ceil(cx * k + half)), int(math.ceil(cy * k + half)),
                        fallback_z=fallback_z)
        im = im.filter(ImageFilter.GaussianBlur(max(1.0, 2.5 * k)))
        arr = np.asarray(im, dtype=np.float32)
        land = (arr[..., 0] - arr[..., 2]) > 15.0
        px = arr[land] if land.any() else arr.reshape(-1, 3)
        m = px.mean(axis=0)
        if metric == "g_minus_r":
            return float(m[1] - m[0])
        if metric == "b_minus_r":
            return float(m[2] - m[0])
        return float(m[0] * 0.299 + m[1] * 0.587 + m[2] * 0.114)

    failed = 0
    for L in store.all_levels():
        z = int(L["z"])
        _, k = store.level_info(z)
        fb = 2 if "tiles" in L else None
        gi = [sample(z, k, x, y, fallback_z=fb) for x, y in pr["inside"]]
        go = [sample(z, k, x, y, fallback_z=fb) for x, y in pr["outside"]]
        ok = (float(np.mean(gi)) >= pr["min_inside_mean"]
              and min(gi) >= pr["min_inside_each"]
              and max(go) <= pr["max_outside_each"])
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] z{z}: inside mean={np.mean(gi):+.1f} min={min(gi):+.1f} | outside max={max(go):+.1f}")
        if not ok:
            failed += 1
    if failed:
        raise SystemExit(1)


def build_parser(sub: Optional[argparse._SubParsersAction] = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__) if sub is None else sub.add_parser("layer", help="Hex probes, prop kits, removable forests, basin wash")
    sp = ap.add_subparsers(dest="layer_cmd", required=True)

    is_ = sp.add_parser("imp-sites"); is_.add_argument("--pyramid", required=True); is_.add_argument("--hex-map", required=True)
    is_.add_argument("--cities", default=""); is_.add_argument("--out", required=True)
    is_.add_argument("--step", type=float, default=0.20); is_.add_argument("--inset", type=float, default=0.84)
    is_.add_argument("--probe-r", type=float, default=7.0); is_.add_argument("--skip-terrains", nargs="*", default=["impassable", "lake"])
    is_.set_defaults(fn=cmd_imp_sites)

    ps = sp.add_parser("pasture-sites"); ps.add_argument("--pyramid", required=True); ps.add_argument("--hex-map", required=True)
    ps.add_argument("--cities", default=""); ps.add_argument("--out", required=True)
    ps.add_argument("--atlas-raw", default=""); ps.add_argument("--atlas-out", default="")
    ps.add_argument("--terrains", nargs="*", default=["steppe", "oasis"])
    ps.add_argument("--max-tufts", type=int, default=9); ps.add_argument("--min-dist", type=float, default=0.30)
    ps.add_argument("--inset", type=float, default=0.88); ps.add_argument("--trials", type=int, default=600)
    ps.add_argument("--hue-min", type=float, default=51.0); ps.add_argument("--hue-max", type=float, default=200.0)
    ps.add_argument("--pale-hue-min", type=float, default=45.0); ps.add_argument("--pale-sat-min", type=float, default=0.25)
    ps.set_defaults(fn=cmd_pasture_sites)

    pk = sp.add_parser("prop-kit"); pk.add_argument("--src", required=True); pk.add_argument("--out", required=True)
    pk.add_argument("--mode", choices=["grid", "standee"], default="grid"); pk.add_argument("--grid", type=int, nargs=2, default=[3, 3])
    pk.add_argument("--names", default=""); pk.add_argument("--widths", default=""); pk.add_argument("--width", type=float, default=96.0)
    pk.add_argument("--store-scale", type=float, default=3.0); pk.add_argument("--sat", type=float, default=0.82)
    pk.add_argument("--contrast", type=float, default=0.92); pk.add_argument("--lift", type=float, default=4.0)
    pk.add_argument("--warm", type=float, nargs=3, default=[1.02, 1.0, 0.94]); pk.add_argument("--meta", default="")
    pk.add_argument("--method", type=int, default=4); pk.set_defaults(fn=cmd_prop_kit)

    fe = sp.add_parser("forest-extract"); fe.add_argument("--pyramid", required=True); fe.add_argument("--hex-map", required=True)
    fe.add_argument("--hexes", nargs="+", required=True); fe.add_argument("--out", required=True)
    fe.add_argument("--backup", default=""); fe.add_argument("--lum-max", type=float, default=112.0)
    fe.add_argument("--rg-tol", type=float, default=8.0); fe.add_argument("--min-area", type=int, default=24)
    fe.add_argument("--dry", action="store_true"); fe.add_argument("--force", action="store_true"); fe.add_argument("--method", type=int, default=4)
    fe.set_defaults(fn=cmd_forest_extract)

    bw = sp.add_parser("basin-wash"); bw.add_argument("--pyramid", required=True); bw.add_argument("--hex-map", required=True)
    bw.add_argument("--dem", required=True); bw.add_argument("--spec", required=True); bw.add_argument("--backup", default="")
    bw.add_argument("--probes-out", default=""); bw.add_argument("--publish", action="store_true")
    bw.add_argument("--restore", action="store_true"); bw.add_argument("--method", type=int, default=4)
    bw.set_defaults(fn=cmd_basin_wash)

    cp = sp.add_parser("check-probes"); cp.add_argument("--pyramid", required=True); cp.add_argument("--probes", required=True)
    cp.set_defaults(fn=cmd_check_probes)
    return ap


def main(argv: Optional[list] = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
