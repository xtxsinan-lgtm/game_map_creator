#!/usr/bin/env python3
"""Step 2b: Lossless DEM-guided optical-flow alignment across all pyramid levels (z0-z3).

Instead of repainting an entire map when oblique AI peaks drift ~1 hex from real terrain,
solve a smooth strain-capped displacement field pushing painted mountain ink/energy mask `P`
toward DEM local relief `D`, damp displacement to zero around anchored cities/passes/forests,
and warp every pyramid level (`z0..z3`) with the exact same scaled field so cross-level NCC ~0.95.

Optical-flow backend (`--method auto|tvl1|dis|farneback`):
  - `auto` uses `skimage.registration.optical_flow_tvl1` if installed, else `cv2.DISOpticalFlow`
    (variational edge-preserving flow built into standard opencv-python — zero scikit-image needed!).

Subcommands:
  solve    --pyramid pyramid/ --hex-map hex_map.json --dem dem.npz --out dem_warp/ [--strain 0.36 --limit 200]
  publish  --pyramid pyramid/ --flow dem_warp/dem_flow_eighth.npz --hex-map hex_map.json [--cities cities.json] [--forest forest.json] [--backup back/] [--dry] [--force]
  restore  --pyramid pyramid/ --backup back/
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from _img import (
    DEFAULT_QUALITY,
    HexProjection,
    TileStore,
    atomic_save_image,
    atomic_write_json,
    load_font,
    smoothstep,
)
from dem_tools import sample_dem_npz


def _painted_mountain_mask(img_q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quarter-res painted map -> (mountain probability P in [0,1], cloud/snow-margin mask)."""
    img = img_q.astype(np.float32)
    L = img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    sat = (img.max(axis=2) - img.min(axis=2)) / (img.max(axis=2) + 1.0)
    band = ndi.gaussian_filter(L, 1.0) - ndi.gaussian_filter(L, 5.0)
    energy = np.sqrt(ndi.gaussian_filter(band ** 2, 6.0))
    water = ndi.gaussian_filter(((img[..., 2] > img[..., 0] + 6) & (img[..., 1] > img[..., 0])).astype(np.float32), 2.0)
    cloud = ndi.gaussian_filter(((L > 185) & (sat < 0.22)).astype(np.float32), 16.0) > 0.45
    cloud = ndi.binary_dilation(cloud, iterations=10)
    ink = ((ndi.gaussian_filter(L, 8.0) - L) > 24.0) & (L < 130.0)
    inkd = ndi.gaussian_filter(ink.astype(np.float32), 5.0)
    P = smoothstep(inkd, 0.03, 0.10) * smoothstep(ndi.gaussian_filter(energy, 3.0), 5.0, 10.0) * (1.0 - smoothstep(water, 0.3, 0.6))
    P = ndi.gaussian_filter(ndi.grey_closing(P, size=7), 2.0)
    return P.astype(np.float32), cloud


def _dem_relief(dem_path: Path | str, proj: HexProjection, w_q: int, h_q: int, k_q: int, window_km: float = 7.0) -> np.ndarray:
    xs = (np.arange(w_q, dtype=np.float64) + 0.5) * k_q
    ys = (np.arange(h_q, dtype=np.float64) + 0.5) * k_q
    lo_1d, _ = proj.px_to_lonlat(xs, 0.0)
    _, la_1d = proj.px_to_lonlat(0.0, ys)
    LO, LA = np.meshgrid(lo_1d, la_1d)
    es = ndi.gaussian_filter(sample_dem_npz(dem_path, LO, LA), 0.6)
    win = max(3, int(round(window_km / max(1e-3, proj.km_per_px * k_q))))
    return (ndi.maximum_filter(es, size=win) - ndi.minimum_filter(es, size=win)).astype(np.float32)


def _strain(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    uy, ux = np.gradient(u)
    vy, vx = np.gradient(v)
    return np.sqrt(ux * ux + uy * uy + vx * vx + vy * vy)


def _compute_dense_flow(Ds: np.ndarray, Ps: np.ndarray, method: str = "auto") -> Tuple[np.ndarray, np.ndarray, str]:
    """Compute backward flow (u, v) so Ps(y+v, x+u) aligns with Ds(y, x)."""
    chosen = method
    if chosen == "auto":
        try:
            import skimage.registration  # type: ignore  # noqa: F401
            chosen = "tvl1"
        except ImportError:
            chosen = "dis" if hasattr(cv2, "DISOpticalFlow_create") else "farneback"

    if chosen == "tvl1":
        from skimage.registration import optical_flow_tvl1  # type: ignore
        v, u = optical_flow_tvl1(Ds.astype(np.float32), Ps.astype(np.float32),
                                 attachment=4, tightness=0.3, num_warp=8, num_iter=40, prefilter=True)
        return u.astype(np.float32), v.astype(np.float32), "skimage.tvl1"

    d8 = np.clip(Ds * 255.0, 0, 255).astype(np.uint8)
    p8 = np.clip(Ps * 255.0, 0, 255).astype(np.uint8)
    if chosen == "dis":
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setVariationalRefinementIterations(12)
        dis.setFinestScale(1)
        flow = dis.calc(d8, p8, None)
        return flow[..., 0].astype(np.float32), flow[..., 1].astype(np.float32), "cv2.dis"

    flow = cv2.calcOpticalFlowFarneback(d8, p8, None, 0.5, 4, 15, 5, 5, 1.2, 0)
    return flow[..., 0].astype(np.float32), flow[..., 1].astype(np.float32), "cv2.farneback"


def solve_flow(
    P: np.ndarray,
    D: np.ndarray,
    relief: np.ndarray,
    cloud: np.ndarray,
    *,
    scale_total: int,
    limit_px: float,
    strain_cap: float,
    method: str = "auto",
    kf: int = 2,
    min_blob: int = 250,
    low_relief_m: float = 110.0,
    high_relief_m: float = 450.0,
) -> Tuple[np.ndarray, np.ndarray, int, str]:
    Pn, Dn = P[::kf, ::kf], D[::kf, ::kf]
    rl = ndi.gaussian_filter(relief, 2.0)[::kf, ::kf]
    cl = cloud[::kf, ::kf]
    sig_s = max(1.5, min(6.0, min(Pn.shape) / 40.0))
    Ps = ndi.gaussian_filter(P, sig_s)[::kf, ::kf]
    Ds = ndi.gaussian_filter(D, sig_s)[::kf, ::kf]
    u, v, backend = _compute_dense_flow(Ds, Ps, method=method)
    lim = float(limit_px) / max(1, scale_total)
    fac = np.minimum(1.0, lim / (np.hypot(u, v) + 1e-6))
    u, v = u * fac, v * fac

    conf = ((Pn > 0.55) & (rl < low_relief_m)) | ((Pn < 0.25) & (rl > high_relief_m))
    conf = ndi.binary_opening(conf, iterations=max(1, min(3, min(Pn.shape) // 40)))
    lab, n = ndi.label(conf)
    blobs = 0
    if n > 0:
        sz = ndi.sum(conf, lab, np.arange(1, n + 1))
        thr = max(8, min(min_blob, int(Pn.size * 0.002)))
        keep_ids = np.where(sz > thr)[0] + 1
        blobs = int(len(keep_ids))
        conf = np.isin(lab, keep_ids)
    gate_it = max(3, min(22, min(Pn.shape) // 12))
    gate = ndi.gaussian_filter(ndi.binary_dilation(conf, iterations=gate_it).astype(np.float32), max(2.0, gate_it * 0.4))
    gate[cl] = 0.0
    gate = ndi.gaussian_filter(gate, max(1.5, gate_it * 0.2))
    sm = max(1.5, min(7.0, min(Pn.shape) / 25.0))
    u = ndi.gaussian_filter(ndi.gaussian_filter(u, sm) * gate, sm)
    v = ndi.gaussian_filter(ndi.gaussian_filter(v, sm) * gate, sm)
    for _ in range(60):
        s = _strain(u, v)
        if float(s.max()) <= strain_cap:
            break
        w = np.clip(ndi.gaussian_filter(np.clip((s - strain_cap * 0.8) / max(1e-4, strain_cap * 0.4), 0.0, 1.0), 4.0) * 1.5, 0.0, 1.0)
        u = u * (1.0 - w) + ndi.gaussian_filter(u, 6.0) * w
        v = v * (1.0 - w) + ndi.gaussian_filter(v, 6.0) * w
    return u.astype(np.float32), v.astype(np.float32), blobs, backend


def _anchored_boxes(proj: HexProjection, cities_json: Optional[Path], forest_json: Optional[Path]) -> List[Tuple[float, float, float, float]]:
    boxes: List[Tuple[float, float, float, float]] = []
    if cities_json and cities_json.exists():
        cj = json.loads(cities_json.read_text(encoding="utf-8"))
        for grp in (cj.get("levels", {}), cj.get("imp_patches", {})):
            for _, lv in grp.items():
                sites = lv["sites"] if isinstance(lv, dict) and "sites" in lv else lv
                for key, s in sites.items():
                    cx, cy = proj.hex_center(s.get("hex", key))
                    boxes.append((cx + s["dx"], cy + s["dy"], cx + s["dx"] + s["w"], cy + s["dy"] + s["h"]))
    if forest_json and forest_json.exists():
        fj = json.loads(forest_json.read_text(encoding="utf-8"))
        for hid, s in fj.get("hexes", {}).items():
            cx, cy = proj.hex_center(hid)
            boxes.append((cx + s["dx"], cy + s["dy"], cx + s["dx"] + s["w"], cy + s["dy"] + s["h"]))
    return boxes


def _damping_mask(shape_f: Tuple[int, int], scale_total: int, boxes: Sequence[Tuple[float, float, float, float]],
                  pad_px: float = 80.0, sigma_px: float = 130.0) -> np.ndarray:
    hf, wf = shape_f
    if not boxes:
        return np.ones((hf, wf), dtype=np.float32)
    k = max(1.0, scale_total / 2.0)
    m = np.zeros((hf * 2, wf * 2), dtype=np.float32)
    for x0, y0, x1, y1 in boxes:
        r0, r1 = max(0, int((y0 - pad_px) / k)), min(m.shape[0], int((y1 + pad_px) / k) + 1)
        c0, c1 = max(0, int((x0 - pad_px) / k)), min(m.shape[1], int((x1 + pad_px) / k) + 1)
        if r1 > r0 and c1 > c0:
            m[r0:r1, c0:c1] = 1.0
    m = np.clip(ndi.gaussian_filter(m, sigma_px / k) * 2.0, 0.0, 1.0)
    return (1.0 - m[::2, ::2][:hf, :wf]).astype(np.float32)


def cmd_solve(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    proj = HexProjection.from_hex_map(a.hex_map)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    near_im = store.stitch_level(2)
    near = np.asarray(near_im, dtype=np.uint8)
    H8, W8 = near.shape[:2]
    k_q = int(a.quarter)
    kf = int(a.flow_sub)
    wq, hq = max(16, W8 // k_q), max(16, H8 // k_q)
    nq = np.asarray(near_im.resize((wq, hq), Image.Resampling.LANCZOS), dtype=np.uint8)
    relief = _dem_relief(a.dem, proj, wq, hq, k_q, window_km=a.relief_km)
    D = smoothstep(ndi.gaussian_filter(relief, 2.0), a.relief_lo, a.relief_hi)
    P, cloud = _painted_mountain_mask(nq)
    P[cloud] = D[cloud]
    u, v, blobs, backend = solve_flow(
        P, D, relief, cloud,
        scale_total=k_q * kf, limit_px=a.limit, strain_cap=a.strain,
        method=a.method, kf=kf, low_relief_m=a.mismatch_lo, high_relief_m=a.mismatch_hi,
    )
    flow_path = out / "dem_flow_eighth.npz"
    np.savez_compressed(flow_path, flow=np.stack([u, v]).astype(np.float16), scale=np.int32(k_q * kf))

    # Measure warped preview independently (never self-validate with warped mask)
    s = k_q * kf
    yy, xx = np.mgrid[0:hq, 0:wq].astype(np.float32)
    gy, gx = (yy + 0.5) / kf - 0.5, (xx + 0.5) / kf - 0.5
    Uq = ndi.map_coordinates(u, [gy, gx], order=1, mode="nearest") * kf
    Vq = ndi.map_coordinates(v, [gy, gx], order=1, mode="nearest") * kf
    warped_q = np.stack([ndi.map_coordinates(nq[..., c], [yy + Vq, xx + Uq], order=1, mode="nearest") for c in range(3)], axis=-1).astype(np.uint8)
    P2, _ = _painted_mountain_mask(warped_q)
    P2[cloud] = D[cloud]

    mag = np.hypot(u, v) * s
    iou = lambda a_, b_: float((a_ & b_ & ~cloud).sum() / max(1, (a_ | b_ & ~cloud).sum()))
    rep = {
        "backend": backend,
        "scale_divisor": s,
        "strain_cap": a.strain,
        "strain_max": round(float(_strain(u, v).max()), 4),
        "limit_px": a.limit,
        "mismatch_blobs": blobs,
        "displacement_px": {
            "max": round(float(mag.max()), 1),
            "p95": round(float(np.percentile(mag, 95)), 1),
            "moved_over_20px_frac": round(float((mag > 20.0).mean()), 4),
        },
        "mountain_iou_before": round(iou(P > 0.5, D > 0.5), 3),
        "mountain_iou_after": round(iou(P2 > 0.5, D > 0.5), 3),
    }
    atomic_write_json(out / "report.json", rep)

    # Save magenta-contour before/after preview sheet
    dem_m = ndi.gaussian_filter((relief > 0.5 * (a.relief_lo + a.relief_hi)).astype(np.float32), 2.0) > 0.5
    edge = dem_m ^ ndi.binary_erosion(dem_m, iterations=1)
    panels = []
    fnt = load_font(14)
    for lbl, arr in (("Before (magenta = DEM relief)", nq), ("After warp", warped_q)):
        vis = arr.copy()
        vis[edge] = [255, 0, 255]
        pim = Image.fromarray(vis, "RGB")
        dr = ImageDraw.Draw(pim)
        dr.rectangle([0, 0, min(pim.width, 280), 22], fill=(255, 255, 255))
        dr.text((6, 4), lbl, fill=(0, 0, 0), font=fnt)
        panels.append(pim)
    sheet = Image.new("RGB", (wq, hq * 2 + 4), (255, 255, 255))
    sheet.paste(panels[0], (0, 0))
    sheet.paste(panels[1], (0, hq + 4))
    atomic_save_image(sheet, out / "compare_quarter.jpg", quality=88)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


def cmd_publish(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    proj = HexProjection.from_hex_map(a.hex_map)
    back = Path(a.backup) if a.backup else (Path(a.pyramid).parent / "_backup_pre_dem_warp")
    done = list(store.meta.get("dem_warp", {}).get("levels", []))
    target_lvs = [L for L in store.all_levels() if a.levels is None or int(L["z"]) in a.levels]
    if not a.force:
        skip = [L["z"] for L in target_lvs if L["z"] in done]
        if skip:
            print(f"  already warped: z{skip} -> skipped (pass --force only for freshly recut levels)")
        target_lvs = [L for L in target_lvs if L["z"] not in done]
    if not target_lvs:
        return

    fd = np.load(a.flow)
    flow = fd["flow"].astype(np.float32)
    scale_div = int(fd["scale"]) if "scale" in fd else 8
    boxes = _anchored_boxes(proj, Path(a.cities) if a.cities else None, Path(a.forest) if a.forest else None)
    damp = _damping_mask(flow.shape[1:], scale_div, boxes, pad_px=a.pad, sigma_px=a.sigma)
    u, v = flow[0] * damp, flow[1] * damp
    print(f"  anchored_boxes={len(boxes)} damped_frac={float((damp < 0.5).mean()):.3f} max_disp={float(np.hypot(u, v).max() * scale_div):.1f}px")

    W2 = store.base_near_width()
    T = store.tile
    for L in target_lvs:
        z = int(L["z"])
        f = float(L["width"]) / float(W2)
        s = scale_div * f
        names = set(store.tile_coords(z))
        margin = int(np.hypot(u, v).max() * s) + 4
        if not a.dry and (back / str(z)).exists():
            shutil.rmtree(back / str(z))
        cache: Dict[Tuple[int, int], Optional[np.ndarray]] = {}

        def read_orig(c: int, r: int) -> Optional[np.ndarray]:
            if (c, r) not in cache:
                bp = back / str(z) / f"{c}_{r}.webp"
                p = bp if bp.exists() else store.tile_path(z, c, r)
                cache[(c, r)] = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) if ((c, r) in names and p.exists()) else None
                if len(cache) > 48:
                    cache.pop(next(iter(cache)))
            return cache[(c, r)]

        rewritten = 0
        for c, r in sorted(names, key=lambda t: (t[1], t[0])):
            x0, y0 = c * T, r * T
            x1, y1 = min(int(L["width"]), x0 + T), min(int(L["height"]), y0 + T)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            gy, gx = (yy + 0.5) / s - 0.5, (xx + 0.5) / s - 0.5
            U = ndi.map_coordinates(u, [gy, gx], order=1, mode="nearest") * s
            V = ndi.map_coordinates(v, [gy, gx], order=1, mode="nearest") * s
            if max(float(np.abs(U).max()), float(np.abs(V).max())) < 0.3:
                continue
            ax0, ay0 = max(0, x0 - margin), max(0, y0 - margin)
            ax1, ay1 = min(int(L["width"]), x1 + margin), min(int(L["height"]), y1 + margin)
            src = np.zeros((ay1 - ay0, ax1 - ax0, 3), dtype=np.uint8)
            have = np.zeros(src.shape[:2], dtype=bool)
            for rr in range(ay0 // T, (ay1 - 1) // T + 1):
                for cc_ in range(ax0 // T, (ax1 - 1) // T + 1):
                    t = read_orig(cc_, rr)
                    if t is None:
                        continue
                    tx0, ty0 = cc_ * T, rr * T
                    ix0, iy0 = max(ax0, tx0), max(ay0, ty0)
                    ix1, iy1 = min(ax1, tx0 + t.shape[1]), min(ay1, ty0 + t.shape[0])
                    src[iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0] = t[iy0 - ty0:iy1 - ty0, ix0 - tx0:ix1 - tx0]
                    have[iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0] = True
            if not have.all() and have.any():
                idx = ndi.distance_transform_edt(~have, return_distances=False, return_indices=True)
                src = src[idx[0], idx[1]]
            new = np.stack([
                ndi.map_coordinates(src[..., ch], [yy + V - ay0, xx + U - ax0], order=1, mode="nearest")
                for ch in range(3)
            ], axis=-1).astype(np.uint8)
            old = read_orig(c, r)
            if old is None or int(np.abs(new.astype(np.int16) - old).max()) <= 2:
                continue
            rewritten += 1
            if not a.dry:
                bp = back / str(z) / f"{c}_{r}.webp"
                bp.parent.mkdir(parents=True, exist_ok=True)
                if not bp.exists():
                    shutil.copy2(store.tile_path(z, c, r), bp)
                atomic_save_image(Image.fromarray(new, "RGB"), store.tile_path(z, c, r),
                                  quality=DEFAULT_QUALITY.get(z, 86), method=a.method)
        print(f"  z{z}: {'would rewrite' if a.dry else 'rewrote'} {rewritten}/{len(names)} tiles (margin={margin}px)")
    if not a.dry:
        store.meta["dem_warp"] = {
            "flow": Path(a.flow).name,
            "levels": sorted(set(done) | {int(L["z"]) for L in target_lvs}),
            "note": "tiles already warped by dem_warp.py; do not re-apply",
        }
        store.save_meta()


def cmd_restore(a: argparse.Namespace) -> None:
    store = TileStore(a.pyramid)
    back = Path(a.backup)
    if not back.exists():
        raise SystemExit(f"Backup directory not found: {back}")
    n = 0
    for p in sorted(back.glob("*/*.webp")):
        dst = store.root / p.parent.name / p.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        n += 1
    store.meta.pop("dem_warp", None)
    store.save_meta()
    print(f"restored {n} tiles from {back}")


def build_parser(sub: Optional[argparse._SubParsersAction] = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__) if sub is None else sub.add_parser("warp", help="Lossless DEM optical-flow warp across z0-z3")
    sp = ap.add_subparsers(dest="warp_cmd", required=True)

    s = sp.add_parser("solve", help="Solve strain-capped DEM optical flow field")
    s.add_argument("--pyramid", required=True)
    s.add_argument("--hex-map", required=True)
    s.add_argument("--dem", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--method", choices=["auto", "tvl1", "dis", "farneback"], default="auto")
    s.add_argument("--strain", type=float, default=0.36)
    s.add_argument("--limit", type=float, default=200.0)
    s.add_argument("--quarter", type=int, default=4)
    s.add_argument("--flow-sub", type=int, default=2)
    s.add_argument("--relief-km", type=float, default=7.0)
    s.add_argument("--relief-lo", type=float, default=170.0)
    s.add_argument("--relief-hi", type=float, default=420.0)
    s.add_argument("--mismatch-lo", type=float, default=110.0)
    s.add_argument("--mismatch-hi", type=float, default=450.0)
    s.set_defaults(fn=cmd_solve)

    p = sp.add_parser("publish", help="Apply saved flow field identically to z0-z3 tiles")
    p.add_argument("--pyramid", required=True)
    p.add_argument("--flow", required=True)
    p.add_argument("--hex-map", required=True)
    p.add_argument("--cities", default="")
    p.add_argument("--forest", default="")
    p.add_argument("--backup", default="")
    p.add_argument("--levels", type=int, nargs="*")
    p.add_argument("--pad", type=float, default=80.0)
    p.add_argument("--sigma", type=float, default=130.0)
    p.add_argument("--method", type=int, default=4)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_publish)

    r = sp.add_parser("restore", help="Restore pre-warp tile backup and clear pyramid marker")
    r.add_argument("--pyramid", required=True)
    r.add_argument("--backup", required=True)
    r.set_defaults(fn=cmd_restore)
    return ap


def main(argv: Optional[list] = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
