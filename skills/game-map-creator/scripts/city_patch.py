#!/usr/bin/env python3
"""Step 5: In-place settled city/landmark patching (Phase V / D-085), surgical local era-fix
(Task 19/19b), and read-only multi-level blend audit (`audit_city_blend`).

Why NEVER use `#FF00FF` isolated stickers for fixed cities:
  - Hard cel-shaded edges clash with painted ground and bake fake grass/rivers ("double river" bug).
  - Instead: crop a CLEAN, patch-free high-res base window -> AI paints city IN PLACE ->
    register & affine color-match strictly on the outer ring (r_e > 1.2) ->
    `lock_ground` STOPPED AT OUTER WALL FOOT (never dyes interior roofs green or washes them white!) ->
    dual-threshold hysteresis differential cutout inside elliptical permit zone (everything outside
    r_e > 1.08 is 100% discarded!) -> premultiplied composite onto z3/z2/z1/z0 real basemaps
    (feather band RGB == level basemap itself -> Delta-E == 0!) + 1px transparent border guard.

Subcommands:
  context       --pyramid pyramid/ --hex-map hex_map.json --spec city_spec.json --work work/ [ids...]
  compose       --pyramid pyramid/ --hex-map hex_map.json --spec city_spec.json --work work/ [--cities cities/] [--ver N] [ids...]
  publish       --pyramid pyramid/ --hex-map hex_map.json --spec city_spec.json --work work/ --cities cities/ [--backup back/] [--ver N] [ids...]
  surgical-fix  --cities cities/ --id qiu_ci --ai edited_z3.png --box fx0 fy0 fx1 fy1 [--out preview/] [--publish]
  audit         --pyramid pyramid/ --hex-map hex_map.json --cities cities/ --out audit/ [--levels 2 1 0]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from _img import (
    HexProjection,
    TileStore,
    atomic_save_image,
    atomic_write_json,
    backup_once,
    fine_shift_bandpass,
    gblur,
    load_font,
    load_rgb,
    lum,
    resize_premul_rgba,
    rgb_to_lab,
    save_rgb,
    smoothstep,
)

DEFAULT_STYLE_TMPL = (
    "The image is a crop of a hand-painted antique map: fine tapered ink linework with light matte "
    "mineral washes, high oblique 3/4 bird's-eye angle. Paint ONE small settlement at the exact center: {desc} "
    "Match the exact brush hand and muted palette of the surrounding terrain (no uniform vector lines). "
    "Built-up core spans ~25% of image width; entire settlement including trees/plots MUST fit inside the central "
    "{fw}% width x {fh}% height. Sit directly on the existing ground: NO base plate, NO pale halo/glow ring, "
    "NO dark smudge, NO drop-shadow box. {terrain} "
    "Everything outside the central area — rivers, lakes, mountains, dunes, trees, colors, paper grain — "
    "must stay pixel-for-pixel unchanged. No text, labels, flags, banners, or borders."
)


def _ellipse_field(size_px: int, rx_px: float, ry_px: float) -> np.ndarray:
    yy, xx = np.mgrid[0:size_px, 0:size_px].astype(np.float32)
    return np.hypot((xx - size_px * 0.5) / max(1.0, rx_px), (yy - size_px * 0.5) / max(1.0, ry_px))


def _outer_color_match(ai: np.ndarray, ref: np.ndarray, ring: np.ndarray) -> np.ndarray:
    out = ai.copy()
    la, lr = gblur(ai, 6.0), gblur(ref, 6.0)
    m = ring > 0.5
    if m.sum() < 16:
        return out
    for c in range(3):
        xa, xr = la[..., c][m].astype(np.float64), lr[..., c][m].astype(np.float64)
        if xa.std() < 1e-3:
            g = 1.0
        else:
            g = float(np.polyfit(xa, xr, 1)[0])
        g = float(np.clip(g, 0.80, 1.25))
        o = float(xr.mean() - g * xa.mean())
        out[..., c] = ai[..., c] * g + o
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def lock_ground_to_wall_foot(ai: np.ndarray, ref: np.ndarray, core: np.ndarray, strong: float, sig: float = 14.0) -> np.ndarray:
    """Lock low-frequency ground drift outside the solid city body strictly up to the outer wall foot.

    CRITICAL (Phase V / D-085): Do NOT apply inside `solid`! Locking the city interior pulls roofs
    toward grass green (green terraces) or bleaches roofs white to offset dark interior ink lines.
    """
    D = gblur(np.abs(ai - ref).max(axis=-1), 2.0)
    close_it = max(2, min(5, min(ai.shape[:2]) // 100))
    open_it = max(2, min(12, min(ai.shape[:2]) // 64))
    solid = ndi.binary_fill_holes(ndi.binary_closing(core & (D > strong), iterations=close_it))
    solid = ndi.binary_opening(solid, iterations=open_it)
    lab, n = ndi.label(solid)
    if n > 0:
        area = ndi.sum(solid, lab, range(1, n + 1))
        solid = np.isin(lab, [i + 1 for i in range(n) if area[i] >= 0.3 * float(area.max())])
    w = np.clip(1.0 - gblur(solid.astype(np.float32), 4.0) * 1.5, 0.0, 1.0)[..., None] + 1e-3
    drift = gblur((ref - ai) * w, sig) / gblur(np.broadcast_to(w, ai.shape).copy(), sig)
    erode_it = max(1, min(5, min(ai.shape[:2]) // 128))
    inner = ndi.binary_erosion(solid, iterations=erode_it).astype(np.float32)
    mask_apply = 1.0 - np.clip(gblur(inner, 4.0) * 1.4, 0.0, 1.0)
    return np.clip(ai + drift * mask_apply[..., None], 0.0, 255.0).astype(np.float32)


def composite_onto_base(layer_rgb_a01: np.ndarray, base_crop: Image.Image, scale: float, *,
                        soften: float = 0.0, texture: float = 0.0, pad_px: int = 7, feather: float = 3.2) -> Image.Image:
    """Composite premultiplied city layer onto level basemap with dark ridge-ink suppression.

    Feather-zone RGB equals the basemap itself -> zero halo color delta!
    Also zeroes the outermost 1px alpha ring to prevent WebP edge bleed.
    """
    base = np.asarray(base_crop.convert("RGB"), dtype=np.float32)
    rgb, al = layer_rgb_a01[..., :3].copy(), layer_rgb_a01[..., 3:4].copy()
    if soften > 0:
        pm = gblur(np.dstack([rgb * al, al]), soften)
        al = np.clip(pm[..., 3:4], 0.0, 1.0)
        rgb = np.where(al > 1e-4, pm[..., :3] / np.maximum(al, 1e-4), 0.0)
    # Suppress dark mountain ridge ink beneath city core so lines don't show through washes
    sig_b = 5.0 * max(scale, 0.5)
    base_sm = gblur(base, sig_b)
    ink_under = np.clip(gblur((al[..., 0] > 0.12).astype(np.float32), 3.0 * max(scale, 0.5)) * 1.8, 0.0, 1.0)[..., None]
    base_clean = base + np.maximum(0.0, base_sm - base - 4.0) * ink_under * 0.88
    if texture > 0:
        low = gblur(base_clean, 2.2) + 1.0
        t = 1.0 + (np.clip(base_clean / low, 0.95, 1.05) - 1.0) * texture
        rgb = rgb * t.mean(axis=-1, keepdims=True)
    comp = base_clean * (1.0 - al) + rgb * al
    cov = ndi.binary_dilation(al[..., 0] > 0.04, iterations=max(1, round(pad_px * scale)))
    m = np.clip(gblur(cov.astype(np.float32), feather * max(scale, 0.45)) * 1.25 - 0.12, 0.0, 1.0)
    out = np.dstack([np.clip(comp + 0.5, 0, 255), np.clip(m * 255.0 + 0.5, 0, 255)]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def _load_spec(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _work_level(store: TileStore) -> Tuple[int, float]:
    zs = [int(l["z"]) for l in store.all_levels()]
    if 3 in zs:
        return 3, 2.0
    return 2, 1.0


def _window_for(proj: HexProjection, spec: Dict[str, Any], cid: str, work_scale: float) -> Tuple[int, int, float, float, int]:
    entry = spec["cities"][cid]
    win_z2 = int(spec.get("window_z2", 512))
    ai_px = int(round(win_z2 * work_scale))
    hx, hy = proj.hex_center(entry["hex"])
    ox, oy = entry.get("site_offset", [0.0, 0.0])
    X0 = int(round((hx + ox) * work_scale)) - ai_px // 2
    Y0 = int(round((hy + oy) * work_scale)) - ai_px // 2
    return X0, Y0, hx, hy, ai_px


def _latest_ai(cwork: Path, ver: Optional[int], pick: Optional[int]) -> Path:
    want = pick if ver is None else ver
    hits = []
    for ext in ("png", "jpg", "jpeg", "webp"):
        for p in cwork.glob(f"ai_v*.{ext}"):
            v = int(p.stem.split("_v")[1])
            if want is None or v == want:
                hits.append((v, p))
    if not hits:
        raise SystemExit(f"Missing AI result in {cwork}/ai_v{want if want is not None else '*'}.*")
    return max(hits)[1]


def extract_city_layer(store: TileStore, proj: HexProjection, spec: Dict[str, Any], work: Path, cid: str,
                       ver: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any], List[float], float]:
    wz, wsc = _work_level(store)
    X0, Y0, hx, hy, AI = _window_for(proj, spec, cid, wsc)
    entry = spec["cities"][cid]
    rx, ry = float(entry["ellipse_z2"][0]), float(entry["ellipse_z2"][1])
    ox, oy = float(entry.get("site_offset", [0, 0])[0]), float(entry.get("site_offset", [0, 0])[1])
    src = _latest_ai(work / cid, ver, entry.get("pick_ver"))
    ref = np.asarray(store.crop(wz, X0, Y0, X0 + AI, Y0 + AI, fallback_z=2 if wz == 3 else None), dtype=np.float32)
    ai = np.asarray(Image.open(src).convert("RGB").resize((AI, AI), Image.Resampling.LANCZOS), dtype=np.float32)

    rr = _ellipse_field(AI, rx * wsc, ry * wsc)
    ring = (rr > 1.2).astype(np.float32)
    # Coarse-to-fine translation registration strictly on outer unchanged ring
    q = lambda x: x[::4, ::4]
    _, (cx, cy), _ = fine_shift_bandpass(q(gblur(ai, 2.0)), q(gblur(ref, 2.0)), q(ring), span=min(8, max(2, AI // 32)))
    ai = np.roll(ai, (cy * 4, cx * 4), (0, 1))
    h_ = lambda x: x[::2, ::2]
    _, (fx, fy), ncc = fine_shift_bandpass(h_(ai), h_(ref), h_(ring), span=3)
    dx, dy = cx * 4 + fx * 2, cy * 4 + fy * 2
    ai = np.roll(ai, (fy * 2, fx * 2), (0, 1))
    ai = _outer_color_match(ai, ref, ring)

    diff = lambda im: gblur(np.abs(im - ref).max(axis=-1), 2.0)
    noise = float(np.percentile(diff(ai)[ring > 0.5], 85)) if (ring > 0.5).any() else 5.0
    t_hi, t_lo = max(22.0, 2.2 * noise), max(12.0, 1.15 * noise)
    min_area = max(36, int((AI / 1024.0) ** 2 * 400))

    def body_of(D: np.ndarray) -> np.ndarray:
        m = ndi.binary_fill_holes(ndi.binary_closing((D > t_hi) & (rr < 1.0), iterations=max(2, min(5, AI // 160))))
        lab, n = ndi.label(m)
        if not n:
            raise SystemExit(f"{cid}: AI image shows zero diff inside permit ellipse (no city painted)")
        idx = range(1, n + 1)
        area, near = ndi.sum(m, lab, idx), ndi.minimum(rr, lab, idx)
        near_areas = [a for a, r in zip(area, near) if r < 0.78]
        if not near_areas:
            raise SystemExit(f"{cid}: AI image has no feature near hex center")
        big = max(near_areas)
        return np.isin(lab, [i + 1 for i in range(n) if near[i] < 0.78 and area[i] >= max(min_area, 0.06 * big)])

    body = body_of(diff(ai))
    ai = lock_ground_to_wall_foot(ai, ref, body, 1.5 * t_hi, sig=max(6.0, 14.0 * wsc * 0.5))
    D = diff(ai)
    body = body_of(D)
    dil_it = max(2, min(9, AI // 96))
    core = ((D > t_lo) & ndi.binary_dilation(body, iterations=dil_it) & (rr < 1.0)) | body
    core = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(core, iterations=3)), iterations=1) | body
    al = np.clip(gblur(ndi.binary_dilation(core, iterations=2).astype(np.float32), 2.2) * 1.15, 0.0, 1.0) * (1.0 - smoothstep(rr, 0.92, 1.08))

    ys, xs = np.nonzero(body)
    bcy, bcx = float(ys.mean()), float(xs.mean())
    band = np.abs(xs - bcx) < max(6.0, 24.0 * wsc * 0.5)
    top = int(ys[band].min())
    fx_p = float(np.median(xs[band & (ys < top + 14)]))
    flag = [round((fx_p - AI / 2.0) / wsc + 8.0 + ox, 1), round((top - AI / 2.0) / wsc + 4.0 + oy, 1)]
    layer = np.dstack([ai, al]).astype(np.float32)

    shrink = float(entry.get("shrink", 1.0))
    if abs(shrink - 1.0) > 1e-4:
        cy_m, cx_m = (float(v) for v in ndi.center_of_mass(body))
        small = resize_premul_rgba(layer, shrink)
        layer = np.zeros_like(layer)
        sy0, sx0 = int(round(cy_m * (1.0 - shrink))), int(round(cx_m * (1.0 - shrink)))
        sh, sw = small.shape[:2]
        ix0, iy0 = max(0, sx0), max(0, sy0)
        ix1, iy1 = min(AI, sx0 + sw), min(AI, sy0 + sh)
        layer[iy0:iy1, ix0:ix1] = small[iy0 - sy0:iy1 - sy0, ix0 - sx0:ix1 - sx0]
        fx_p, top = cx_m + (fx_p - cx_m) * shrink, cy_m + (top - cy_m) * shrink
        flag = [round((fx_p - AI / 2.0) / wsc + 8.0 + ox, 1), round((top - AI / 2.0) / wsc + 4.0 + oy, 1)]

    mx, my = [float(v) for v in entry.get("move_z2", [0.0, 0.0])]
    if mx or my:
        layer = ndi.shift(layer, (my * wsc, mx * wsc, 0), order=0, mode="constant", cval=0.0)
        flag = [round(flag[0] + mx, 1), round(flag[1] + my, 1)]

    resid = float(np.abs(ai - ref).max(axis=-1)[ring > 0.5].mean()) if (ring > 0.5).any() else 0.0
    qc = {
        "method": "phase_v in-place repaint", "src": src.name, "work_z": wz,
        "shift": [int(dx), int(dy)], "ncc": round(float(ncc), 3), "noise": round(noise, 1),
        "core_frac": round(float(core.sum() / max(1, (rr < 1.0).sum())), 3), "ring_resid": round(resid, 1),
    }
    return layer, qc, flag, wsc


def _patch_for_level(store: TileStore, proj: HexProjection, spec: Dict[str, Any], cid: str,
                     layer: np.ndarray, wsc: float, z: int) -> Tuple[Image.Image, Dict[str, Any]]:
    X0, Y0, hx, hy, _ = _window_for(proj, spec, cid, wsc)
    lv, sc = store.level_info(z)
    lay = resize_premul_rgba(layer, sc / wsc)
    h, w = lay.shape[:2]
    Xl, Yl = int(round(X0 / wsc * sc)), int(round(Y0 / wsc * sc))
    cx0, cy0 = max(0, Xl), max(0, Yl)
    cx1, cy1 = min(int(lv["width"]), Xl + w), min(int(lv["height"]), Yl + h)
    lay = lay[cy0 - Yl:cy1 - Yl, cx0 - Xl:cx1 - Xl]
    crop = store.crop(z, cx0, cy0, cx1, cy1, fallback_z=2 if z == 3 else None)
    p = composite_onto_base(lay, crop, sc, soften=0.0 if sc >= 1.0 else 0.3)
    al = np.asarray(p)[..., 3]
    ys, xs = np.nonzero(al > 2)
    if not len(ys):
        raise SystemExit(f"{cid} z{z}: empty alpha after composite")
    bx0, by0 = max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2)
    bx1, by1 = min(p.width, int(xs.max()) + 3), min(p.height, int(ys.max()) + 3)
    arr = np.asarray(p.crop((bx0, by0, bx1, by1))).copy()
    arr[0, :, 3] = arr[-1, :, 3] = arr[:, 0, 3] = arr[:, -1, 3] = 0
    out_im = Image.fromarray(arr, "RGBA")
    meta = {
        "dx": round((cx0 + bx0) / sc - hx, 2),
        "dy": round((cy0 + by0) / sc - hy, 2),
        "w": round(out_im.width / sc, 2),
        "h": round(out_im.height / sc, 2),
    }
    return out_im, meta


def cmd_context(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    proj = HexProjection.from_hex_map(a.hex_map)
    spec = _load_spec(a.spec)
    tmpl = spec.get("style_prompt", DEFAULT_STYLE_TMPL)
    win_z2 = int(spec.get("window_z2", 512))
    wz, wsc = _work_level(store)
    ids = a.ids or sorted(spec["cities"])
    for cid in ids:
        entry = spec["cities"][cid]
        X0, Y0, _, _, AI = _window_for(proj, spec, cid, wsc)
        im = store.crop(wz, X0, Y0, X0 + AI, Y0 + AI, fallback_z=2 if wz == 3 else None)
        d = Path(a.work) / cid
        d.mkdir(parents=True, exist_ok=True)
        atomic_save_image(im, d / "input.png")
        rx, ry = entry["ellipse_z2"]
        prompt = tmpl.format(
            desc=entry["desc"],
            terrain=entry.get("terrain", ""),
            fw=round(rx * 2.0 / win_z2 * 100.0 * 0.65),
            fh=round(ry * 2.0 / win_z2 * 100.0 * 0.65),
        )
        (d / "prompt.txt").write_text(prompt, encoding="utf-8")
        print(f"  {cid}: z{wz} ({AI}x{AI}) -> {d / 'input.png'}")


def cmd_compose(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    proj = HexProjection.from_hex_map(a.hex_map)
    spec = _load_spec(a.spec)
    work = Path(a.work)
    zs = [int(l["z"]) for l in store.all_levels()]
    ids = a.ids or sorted(spec["cities"])
    for cid in ids:
        layer, qc, flag, wsc = extract_city_layer(store, proj, spec, work, cid, a.ver)
        d = work / cid
        _, _, hx, hy, _ = _window_for(proj, spec, cid, wsc)
        pad = int(spec.get("preview_pad_z2", 180))
        for z in sorted(zs, reverse=True):
            _, sc = store.level_info(z)
            x0, y0 = int(round((hx - pad) * sc)), int(round((hy - pad) * sc))
            n = max(16, int(round(2 * pad * sc)))
            old = store.crop(z, x0, y0, x0 + n, y0 + n, fallback_z=2 if z == 3 else None)
            new = old.copy()
            p, m = _patch_for_level(store, proj, spec, cid, layer, wsc, z)
            q = p.resize((max(1, round(m["w"] * sc)), max(1, round(m["h"] * sc))), Image.Resampling.LANCZOS)
            new.paste(q, (round((hx + m["dx"]) * sc) - x0, round((hy + m["dy"]) * sc) - y0), q)
            S = min(720, max(240, n))
            pair = Image.new("RGB", (S * 2 + 6, S), (20, 20, 20))
            pair.paste(old.resize((S, S), Image.Resampling.LANCZOS), (0, 0))
            pair.paste(new.resize((S, S), Image.Resampling.LANCZOS), (S + 6, 0))
            atomic_save_image(pair, d / f"preview_z{z}.jpg", quality=90)
        atomic_write_json(d / "compose.json", {"qc": qc, "flag": flag})
        print(f"  {cid}: {qc} flag={flag}")


def cmd_publish(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    proj = HexProjection.from_hex_map(a.hex_map)
    spec = _load_spec(a.spec)
    work, cdir = Path(a.work), Path(a.cities)
    back = Path(a.backup) if a.backup else (work / "_backup_cities")
    cj_p = cdir / "cities.json"
    cj = json.loads(cj_p.read_text(encoding="utf-8")) if cj_p.exists() else {"levels": {}}
    zs = [int(l["z"]) for l in store.all_levels()]
    ids = a.ids or sorted(spec["cities"])
    for cid in ids:
        entry = spec["cities"][cid]
        layer, qc, flag, wsc = extract_city_layer(store, proj, spec, work, cid, a.ver)
        for z in sorted(zs, reverse=True):
            _, sc = store.level_info(z)
            lv_b = cj.setdefault("levels", {}).setdefault(str(z), {"scale": sc, "sites": {}})
            dst = cdir / str(z) / f"{cid}.webp"
            backup_once(dst, back / cid / f"z{z}_pre.webp")
            p, m = _patch_for_level(store, proj, spec, cid, layer, wsc, z)
            atomic_save_image(p, dst, quality=92, method=a.method)
            st = lv_b["sites"].setdefault(cid, {})
            st.update(m)
            st["hex"] = entry["hex"]
            st["file"] = f"{z}/{cid}.webp"
            st["window"] = "REPAINT_V"
            st["flag"] = flag
            st["qc"] = qc
        print(f"  published {cid} across z{sorted(zs)}")
    atomic_write_json(cj_p, cj)


def cmd_surgical_fix(a: argparse.Namespace) -> None:
    """Task 19/19b minimal-invasion era-fix: ECC affine reg + ring color match + local RGB swap.

    Preserves existing patch alpha channel, exact pixel dimensions, and cities.json anchors bit-for-bit!
    """
    cdir = Path(a.cities)
    top_z = 3 if (cdir / "3" / f"{a.id}.webp").exists() else 2
    src_p = cdir / str(top_z) / f"{a.id}.webp"
    if not src_p.exists():
        raise FileNotFoundError(src_p)
    orig = np.asarray(Image.open(src_p).convert("RGBA"), dtype=np.float32)
    H, W = orig.shape[:2]
    bg = np.array(a.bg, dtype=np.float32)
    al0 = orig[..., 3:4] / 255.0
    ref_rgb = orig[..., :3] * al0 + bg * (1.0 - al0)
    ai_rgb = np.asarray(Image.open(a.ai).convert("RGB").resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32)

    fx0, fy0, fx1, fy1 = [float(v) for v in a.box]
    x0, y0, x1, y1 = int(fx0 * W), int(fy0 * H), int(fx1 * W), int(fy1 * H)
    box_m = np.zeros((H, W), dtype=np.float32)
    box_m[y0:y1, x0:x1] = 1.0
    outer = ((1.0 - cv2.dilate(box_m, np.ones((7, 7), np.uint8))) > 0.5) & (al0[..., 0] > 0.5)

    # ECC affine registration on unchanged pixels (graceful fallback to identity)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
        cv2.findTransformECC(lum(ref_rgb), lum(ai_rgb), warp, cv2.MOTION_AFFINE, crit, outer.astype(np.uint8))
        ai_reg = cv2.warpAffine(ai_rgb, warp, (W, H), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    except cv2.error:
        ai_reg = ai_rgb.copy()

    if outer.sum() >= 16:
        ai_reg = _outer_color_match(ai_reg, ref_rgb, outer.astype(np.float32))
    diff = np.abs(ai_reg - ref_rgb).max(axis=-1) * box_m
    dm = (diff > float(a.diff_thresh)).astype(np.uint8)
    dm = cv2.morphologyEx(dm, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    dm = cv2.dilate(dm, np.ones((5, 5), np.uint8))
    fe = np.clip(gblur(dm.astype(np.float32), float(a.feather)), 0.0, 1.0) * gblur(box_m, max(1.0, float(a.feather)))
    new_top = orig.copy()
    new_top[..., :3] = orig[..., :3] * (1.0 - fe[..., None]) + ai_reg * fe[..., None]
    out_u8 = np.clip(new_top + 0.5, 0, 255).astype(np.uint8)

    if a.out:
        od = Path(a.out); od.mkdir(parents=True, exist_ok=True)
        pair = Image.new("RGB", (W * 2 + 4, H), (220, 210, 190))
        pair.paste(Image.fromarray(orig.astype(np.uint8), "RGBA").convert("RGB"), (0, 0))
        pair.paste(Image.fromarray(out_u8, "RGBA").convert("RGB"), (W + 4, 0))
        atomic_save_image(pair, od / f"{a.id}_surgical_cmp.jpg", quality=92)
    if a.publish:
        back = Path(a.backup) if a.backup else (cdir.parent / "_backup_surgical")
        for z in range(top_z, -1, -1):
            zp = cdir / str(z) / f"{a.id}.webp"
            if not zp.exists():
                continue
            backup_once(zp, back / a.id / f"z{z}_pre.webp")
            cur_z = np.array(Image.open(zp).convert("RGBA"), dtype=np.uint8, copy=True)
            zh, zw = cur_z.shape[:2]
            if z == top_z:
                cur_z[..., :3] = out_u8[..., :3]
            else:
                rgb_s = np.asarray(Image.fromarray(out_u8[..., :3]).resize((zw, zh), Image.Resampling.LANCZOS), np.float32)
                m_s = np.asarray(Image.fromarray((fe * 255).astype(np.uint8)).resize((zw, zh), Image.Resampling.BILINEAR), np.float32) / 255.0
                cur_z[..., :3] = np.clip(cur_z[..., :3] * (1.0 - m_s[..., None]) + rgb_s * m_s[..., None] + 0.5, 0, 255).astype(np.uint8)
            atomic_save_image(Image.fromarray(cur_z, "RGBA"), zp, quality=92, method=a.method)
        print(f"  surgical-fix published {a.id} (alpha & anchors preserved bit-for-bit)")
    else:
        print(f"  surgical-fix dry-run ok: changed_frac={float((fe > 0.1).mean()):.3f}")


def cmd_audit(a: argparse.Namespace) -> None:
    """Read-only blend quality audit (feather dE, p90, dL, outer ring tone, border alpha)."""
    store = TileStore(a.pyramid)
    proj = HexProjection.from_hex_map(a.hex_map)
    cdir = Path(a.cities)
    cj = json.loads((cdir / "cities.json").read_text(encoding="utf-8"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    metrics: Dict[str, Any] = {}
    fnt = load_font(16)
    for z in a.levels:
        _, s = store.level_info(z)
        base = store.stitch_level(z)
        sites = cj.get("levels", {}).get(str(z), {}).get("sites", {})
        cards = []
        for sid, st in sorted(sites.items()):
            p = Image.open(cdir / st["file"]).convert("RGBA")
            hx, hy = proj.hex_center(st["hex"])
            X0, Y0 = round((hx + st["dx"]) * s), round((hy + st["dy"]) * s)
            tw, th = max(1, round(st["w"] * s)), max(1, round(st["h"] * s))
            p = p.resize((tw, th), Image.Resampling.LANCZOS)
            pa = np.asarray(p, dtype=np.float32)
            alpha = pa[..., 3] / 255.0
            under = np.asarray(base.crop((X0, Y0, X0 + tw, Y0 + th)), dtype=np.uint8)
            pl, ul = rgb_to_lab(pa[..., :3]), rgb_to_lab(under)
            dfe = np.linalg.norm(pl - ul, axis=-1)
            fz = (alpha > 0.15) & (alpha < 0.85)
            ab = float(np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]]).mean())
            m = {
                "feather": round(float(dfe[fz].mean()), 2) if fz.any() else 0.0,
                "feather_p90": round(float(np.percentile(dfe[fz], 90)), 2) if fz.any() else 0.0,
                "feather_dL": round(float((pl[..., 0][fz] - ul[..., 0][fz]).mean()), 2) if fz.any() else 0.0,
                "alpha_border": round(ab, 4),
                "size": [tw, th],
            }
            metrics.setdefault(sid, {})[f"z{z}"] = m
            comp = base.copy(); comp.paste(p, (X0, Y0), p)
            pad = int(max(tw, th) * 0.6)
            cr = comp.crop((max(0, X0 - pad), max(0, Y0 - pad), min(base.width, X0 + tw + pad), min(base.height, Y0 + th + pad)))
            card = Image.new("RGB", (cr.width, cr.height + 24), (20, 20, 20))
            card.paste(cr, (0, 24))
            ImageDraw.Draw(card).text((4, 3), f"{sid} z{z} f={m['feather']} p90={m['feather_p90']} ab={ab:.3f}", fill=(255, 255, 255), font=fnt)
            cards.append(card)
        if cards:
            tw_c = 420
            resized = [c.resize((tw_c, max(1, round(c.height * tw_c / c.width)))) for c in cards]
            cols = min(3, len(resized))
            rows = math.ceil(len(resized) / cols)
            rh = max(c.height for c in resized)
            sheet = Image.new("RGB", (cols * tw_c, rows * rh), (12, 12, 12))
            for i, c in enumerate(resized):
                sheet.paste(c, ((i % cols) * tw_c, (i // cols) * rh))
            atomic_save_image(sheet, out / f"sheet_z{z}.jpg", quality=86)
        print(f"[audit z{z}] {len(sites)} site(s)")
    atomic_write_json(out / "metrics.json", metrics)


def build_parser(sub: Optional[argparse._SubParsersAction] = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__) if sub is None else sub.add_parser("city", help="In-place city patch, surgical fix, blend audit")
    sp = ap.add_subparsers(dest="city_cmd", required=True)

    for nm, fn in (("context", cmd_context), ("compose", cmd_compose), ("publish", cmd_publish)):
        p = sp.add_parser(nm)
        p.add_argument("--pyramid", required=True); p.add_argument("--hex-map", required=True)
        p.add_argument("--spec", required=True); p.add_argument("--work", required=True)
        if nm in ("compose", "publish"):
            p.add_argument("--ver", type=int)
        if nm == "publish":
            p.add_argument("--cities", required=True); p.add_argument("--backup", default="")
            p.add_argument("--method", type=int, default=4)
        p.add_argument("ids", nargs="*")
        p.set_defaults(fn=fn)

    sf = sp.add_parser("surgical-fix", help="Minimal-invasion local RGB era-fix (Task 19/19b)")
    sf.add_argument("--cities", required=True); sf.add_argument("--id", required=True)
    sf.add_argument("--ai", required=True); sf.add_argument("--box", type=float, nargs=4, required=True)
    sf.add_argument("--bg", type=float, nargs=3, default=[220.0, 206.0, 178.0])
    sf.add_argument("--diff-thresh", type=float, default=18.0); sf.add_argument("--feather", type=float, default=2.5)
    sf.add_argument("--out", default=""); sf.add_argument("--backup", default="")
    sf.add_argument("--publish", action="store_true"); sf.add_argument("--method", type=int, default=4)
    sf.set_defaults(fn=cmd_surgical_fix)

    au = sp.add_parser("audit", help="Read-only city blend audit")
    au.add_argument("--pyramid", required=True); au.add_argument("--hex-map", required=True)
    au.add_argument("--cities", required=True); au.add_argument("--out", required=True)
    au.add_argument("--levels", type=int, nargs="*", default=[2, 1, 0])
    au.set_defaults(fn=cmd_audit)
    return ap


def main(argv: Optional[list] = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
