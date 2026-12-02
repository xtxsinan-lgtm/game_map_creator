#!/usr/bin/env python3
"""Step 1: Geographic calibration map, FLAT 3-5 band elevation guide, and overlapping AI tile cutter.

Key anti-pitfall rule (from Phase A/D):
  NEVER feed a 3D hillshaded DEM to the AI generator — it causes plastic satellite relief.
  Always quantize smoothed elevation into 3-5 flat color bands + single-line rivers (`semantic_sketch.png`)
  so the AI paints stylized oblique mountain silhouettes and authentic brushwork.

Vector inputs support standard GeoJSON (zero dependency!) and inline JSON lists in the project config;
optional Natural Earth `.shp` shapefiles also work if `pyshp` is installed.

Subcommands:
  render          --config project.json --dem dem.npz --out out/
  make-tiles      --config project.json --guide-dir out/ [--cols 4 --rows 3 --overlap 256]
  simple-context  --config project.json --dem dem.npz --tiles-dir out/tiles --id T00 [--sigma 10]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from _img import HexProjection, atomic_save_image, atomic_write_json, compute_hillshade, gblur, load_font
from dem_tools import sample_dem_npz

DEFAULT_BANDS = [
    {"max_m": 0, "rgb": [128, 168, 186], "label": "sea"},
    {"max_m": 600, "rgb": [212, 200, 166], "label": "lowland"},
    {"max_m": 1500, "rgb": [204, 184, 144], "label": "upland"},
    {"max_m": 2800, "rgb": [166, 138, 108], "label": "foothill"},
    {"max_m": 4000, "rgb": [132, 114, 98], "label": "mountain"},
    {"max_m": 99999, "rgb": [196, 196, 200], "label": "alpine"},  # off-white, not pure #fff
]


def _hex_to_rgb(val: Any) -> Tuple[int, int, int]:
    if isinstance(val, (list, tuple)) and len(val) == 3:
        return int(val[0]), int(val[1]), int(val[2])
    s = str(val).lstrip("#")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def _load_geojson_geoms(path: Path, kind: str) -> List[List[Tuple[float, float]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    feats = data.get("features", [data] if "geometry" in data else [])
    out: List[List[Tuple[float, float]]] = []
    for ft in feats:
        g = ft.get("geometry") or {}
        gt, co = g.get("type"), g.get("coordinates") or []
        if kind == "line":
            if gt == "LineString":
                out.append([(float(p[0]), float(p[1])) for p in co])
            elif gt == "MultiLineString":
                for line in co:
                    out.append([(float(p[0]), float(p[1])) for p in line])
        elif kind == "poly":
            if gt == "Polygon" and co:
                out.append([(float(p[0]), float(p[1])) for p in co[0]])
            elif gt == "MultiPolygon":
                for poly in co:
                    if poly:
                        out.append([(float(p[0]), float(p[1])) for p in poly[0]])
    return out


def _load_shapefile_geoms(path: Path) -> List[List[Tuple[float, float]]]:
    try:
        import shapefile  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            f"Reading {path} requires optional `pyshp` (`pip install pyshp`), "
            "or convert the shapefile to GeoJSON (zero dependency)."
        ) from exc
    r = shapefile.Reader(str(path))
    out: List[List[Tuple[float, float]]] = []
    for sr in r.iterShapeRecords():
        pts = sr.shape.points
        parts = list(sr.shape.parts) + [len(pts)]
        for i in range(len(parts) - 1):
            out.append([(float(p[0]), float(p[1])) for p in pts[parts[i]:parts[i + 1]]])
    return out


def _collect_vectors(cfg: Dict[str, Any], cfg_dir: Path, key: str, kind: str) -> List[List[Tuple[float, float]]]:
    out: List[List[Tuple[float, float]]] = []
    for item in cfg.get(key, []):
        if isinstance(item, dict) and "pts" in item:
            out.append([(float(p[0]), float(p[1])) for p in item["pts"]])
        elif isinstance(item, (str, dict)):
            rel = item["file"] if isinstance(item, dict) else item
            p = (cfg_dir / rel).resolve()
            if not p.exists():
                raise FileNotFoundError(f"Vector asset missing: {p}")
            if p.suffix.lower() in (".geojson", ".json"):
                out.extend(_load_geojson_geoms(p, kind))
            elif p.suffix.lower() == ".shp":
                out.extend(_load_shapefile_geoms(p))
            else:
                raise ValueError(f"Unsupported vector format: {p}")
    return out


def _region_weights(cfg: Dict[str, Any], lon_grid: np.ndarray, lat_grid: np.ndarray) -> Tuple[List[str], np.ndarray]:
    """Compute smooth inverse-distance weights across ecoregion seed points (H, W, K)."""
    zones = cfg.get("ecoregions", [])
    if not zones:
        return ["default"], np.ones(lon_grid.shape + (1,), dtype=np.float32)
    h, w = lon_grid.shape
    # Downsample grid for fast smooth weight computation
    ds = max(1, min(h, w) // 160)
    lo, la = lon_grid[::ds, ::ds], lat_grid[::ds, ::ds]
    kx = math.cos(math.radians(float(np.mean(lat_grid))))
    names = [z["id"] for z in zones]
    blend = max(0.05, float(cfg.get("ecoregion_blend_deg", 1.2)))
    ws = np.zeros(lo.shape + (len(zones),), dtype=np.float32)
    for zi, z in enumerate(zones):
        seeds = z.get("seeds") or []
        if not seeds:
            continue
        d2_min = np.full(lo.shape, 1e12, dtype=np.float32)
        for s in seeds:
            dx = (lo - float(s[0])) * kx
            dy = la - float(s[1])
            d2_min = np.minimum(d2_min, dx * dx + dy * dy)
        ws[..., zi] = np.exp(-np.sqrt(d2_min) / blend)
    tot = ws.sum(axis=-1, keepdims=True)
    ws = np.where(tot > 1e-6, ws / np.maximum(tot, 1e-6), 1.0 / len(zones))
    full = np.stack([
        np.asarray(Image.fromarray(ws[..., i], mode="F").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
        for i in range(len(zones))
    ], axis=-1)
    return names, full


def _projection_from_cfg(cfg: Dict[str, Any]) -> HexProjection:
    ext = cfg["extent"]
    grid = cfg["hex_grid"]
    return HexProjection.from_bounds(
        tuple(ext["lon"]),
        tuple(ext["lat"]),
        int(cfg["canvas_width"]),
        int(grid["cols"]),
        int(grid["rows"]),
        lat_ref=ext.get("lat0"),
    )


def cmd_render(a: argparse.Namespace) -> None:
    cfg_path = Path(a.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    proj = _projection_from_cfg(cfg)
    W, H = proj.canvas_w, proj.canvas_h

    xs = np.arange(W, dtype=np.float64) + 0.5
    ys = np.arange(H, dtype=np.float64) + 0.5
    lon_1d, _ = proj.px_to_lonlat(xs, 0.0)
    _, lat_1d = proj.px_to_lonlat(0.0, ys)
    lon_g, lat_g = np.meshgrid(lon_1d, lat_1d)
    elev = sample_dem_npz(a.dem, lon_g, lat_g, fill_nan=0.0)

    # 1. Flat 3-5 band semantic sketch (FOR AI GENERATION — ZERO HILLSHADE!)
    smooth_sig = float(cfg.get("guide_smooth_px", max(2.0, W / 500.0)))
    el_sm = gblur(elev, smooth_sig)
    bands = cfg.get("elevation_bands") or DEFAULT_BANDS
    thresholds = [float(b["max_m"]) for b in bands[:-1]]
    band_cols = np.array([_hex_to_rgb(b["rgb"]) for b in bands], dtype=np.float32)
    idx = np.digitize(el_sm, thresholds)
    sketch = band_cols[idx].copy()

    # Subtle ecoregion base tinting on lowlands only (keeps alpine bands readable)
    zone_names, z_wts = _region_weights(cfg, lon_g, lat_g)
    low_mask = (el_sm > 0) & (el_sm <= float(cfg.get("lowland_tint_max_m", 1600.0)))
    if cfg.get("ecoregions"):
        z_cols = np.array([_hex_to_rgb(z.get("guide_rgb", [204, 184, 144])) for z in cfg["ecoregions"]], dtype=np.float32)
        blended_low = (z_wts[..., None] * z_cols[None, None, :, :]).sum(axis=2)
        sketch[low_mask] = 0.45 * sketch[low_mask] + 0.55 * blended_low[low_mask]

    # Non-playable border haze (e.g. cloud sea mask)
    beyond = cfg.get("beyond_polygons", [])
    sketch_im = Image.fromarray(np.clip(sketch + 0.5, 0, 255).astype(np.uint8), "RGB")
    dr_s = ImageDraw.Draw(sketch_im)

    rivers = _collect_vectors(cfg, cfg_path.parent, "rivers", "line")
    lakes = _collect_vectors(cfg, cfg_path.parent, "lakes", "poly")
    river_col = _hex_to_rgb(cfg.get("river_guide_rgb", [78, 126, 166]))
    lake_col = _hex_to_rgb(cfg.get("lake_guide_rgb", [122, 168, 198]))
    rw = max(2, int(round(W / 1200.0)))
    for poly in lakes:
        pts = [proj.lonlat_to_px(lo, la) for lo, la in poly]
        if len(pts) >= 3:
            dr_s.polygon(pts, fill=lake_col)
    for line in rivers:
        pts = [proj.lonlat_to_px(lo, la) for lo, la in line]
        if len(pts) >= 2:
            dr_s.line(pts, fill=river_col, width=rw, joint="curve")

    for bp in beyond:
        poly = [(proj.lonlat_to_px(lo, la)) for lo, la in bp["polygon"]]
        if len(poly) >= 3:
            col = _hex_to_rgb(bp.get("color", "#E6DCC8"))
            haze = float(bp.get("haze", 0.72))
            ov = Image.new("L", (W, H), 0)
            ImageDraw.Draw(ov).polygon(poly, fill=255)
            f_px = max(4.0, float(bp.get("feather_deg", 0.5)) * proj.ppd_lat)
            m = gblur(np.asarray(ov, dtype=np.float32) / 255.0, f_px * 0.4) * haze
            arr = np.asarray(sketch_im, dtype=np.float32)
            arr = arr * (1.0 - m[..., None]) + np.array(col, dtype=np.float32) * m[..., None]
            sketch_im = Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8), "RGB")

    atomic_save_image(sketch_im, out_dir / "semantic_sketch.png")

    # 2. Save ecoregion weight arrays (.npz supports arbitrary K regions; first 4 also as RGBA PNG)
    np.savez_compressed(out_dir / "ecoregion_weights.npz", names=np.array(zone_names), weights=z_wts.astype(np.float16))

    # 3. Annotated human calibration map (hillshade + rivers + sites — NOT for AI input!)
    cal_w = min(W, int(a.cal_width))
    cal_h = max(1, int(round(H * cal_w / W)))
    sc = cal_w / W
    hs = compute_hillshade(elev, proj.km_per_px * 1000.0)
    cal = np.asarray(sketch_im, dtype=np.float32) * (0.45 + 0.65 * hs[..., None])
    cal_im = Image.fromarray(np.clip(cal, 0, 255).astype(np.uint8), "RGB").resize((cal_w, cal_h), Image.Resampling.LANCZOS)
    dr = ImageDraw.Draw(cal_im)
    fnt = load_font(max(12, int(round(cal_w / 140.0))))
    for sid, s in sorted(cfg.get("sites", {}).items()):
        px, py = proj.lonlat_to_px(float(s["lon"]), float(s["lat"]))
        x, y = px * sc, py * sc
        if 0 <= x < cal_w and 0 <= y < cal_h:
            dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(210, 35, 30), outline=(255, 255, 255))
            dr.text((x + 6, y - 8), s.get("name", sid), fill=(25, 18, 12), font=fnt)
    atomic_save_image(cal_im, out_dir / "geo_calibration.jpg", quality=88)
    atomic_write_json(out_dir / "projection.json", proj.raw)
    print(f"rendered semantic_sketch.png ({W}x{H}), geo_calibration.jpg ({cal_w}x{cal_h}), zones={zone_names}")


def cmd_make_tiles(a: argparse.Namespace) -> None:
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    gdir = Path(a.guide_dir)
    tdir = Path(a.out) if a.out else (gdir / "tiles")
    tdir.mkdir(parents=True, exist_ok=True)
    proj = HexProjection(json.loads((gdir / "projection.json").read_text(encoding="utf-8")))
    sketch = Image.open(gdir / "semantic_sketch.png").convert("RGB")
    W, H = sketch.size
    wz_data = np.load(gdir / "ecoregion_weights.npz")
    zone_names = [str(x) for x in wz_data["names"]]
    wts = wz_data["weights"].astype(np.float32)
    concept_map = {z["id"]: z.get("concept_ref", "") for z in cfg.get("ecoregions", [])}

    feats: List[Tuple[str, float, float, str]] = [
        (s.get("name", sid), float(s["lon"]), float(s["lat"]), "site")
        for sid, s in sorted(cfg.get("sites", {}).items())
    ]
    for kind in ("range", "basin", "river", "region"):
        for item in cfg.get("labels", {}).get(kind, []):
            feats.append((str(item["name"]), float(item["lon"]), float(item["lat"]), kind))

    cols, rows, overlap = int(a.cols), int(a.rows), int(a.overlap)
    tw, th = W / cols, H / rows
    tiles = []
    for r in range(rows):
        for c in range(cols):
            core = [round(c * tw), round(r * th), round((c + 1) * tw), round((r + 1) * th)]
            box = [
                max(0, core[0] - overlap),
                max(0, core[1] - overlap),
                min(W, core[2] + overlap),
                min(H, core[3] + overlap),
            ]
            tid = f"T{r}{c}"
            atomic_save_image(sketch.crop(box), tdir / f"{tid}_sketch.png")
            mean_w = wts[box[1]:box[3], box[0]:box[2]].reshape(-1, len(zone_names)).mean(axis=0)
            share = {k: round(float(v), 3) for k, v in zip(zone_names, mean_w)}
            anchors = [
                concept_map[k]
                for k, v in sorted(share.items(), key=lambda kv: -kv[1])
                if v >= 0.12 and concept_map.get(k)
            ][:2]
            inside = []
            for nm, lo, la, kind in feats:
                x, y = proj.lonlat_to_px(lo, la)
                if box[0] <= x < box[2] and box[1] <= y < box[3]:
                    inside.append({
                        "name": nm,
                        "kind": kind,
                        "x_pct": round(100.0 * (x - box[0]) / max(1, box[2] - box[0]), 1),
                        "y_pct": round(100.0 * (y - box[1]) / max(1, box[3] - box[1]), 1),
                    })
            lo_w, la_s = proj.px_to_lonlat(box[0], box[3])
            lo_e, la_n = proj.px_to_lonlat(box[2], box[1])
            tiles.append({
                "id": tid, "row": r, "col": c, "core_px": core, "box_px": box,
                "lon": [round(float(lo_w), 4), round(float(lo_e), 4)],
                "lat": [round(float(la_s), 4), round(float(la_n), 4)],
                "zone_share": share, "concept_anchors": anchors, "features": inside,
            })
    meta = {
        "canvas_px": [W, H],
        "cols": cols,
        "rows": rows,
        "overlap": overlap,
        "tiles": tiles,
    }
    atomic_write_json(tdir / "tiles.json", meta)
    print(f"cut {len(tiles)} tiles ({cols}x{rows}, overlap={overlap}px) -> {tdir / 'tiles.json'}")


def cmd_simple_context(a: argparse.Namespace) -> None:
    """Simplified 3-band flat context for extreme alpine tiles (prevents AI copying DEM noise)."""
    cfg_path = Path(a.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tdir = Path(a.tiles_dir)
    meta = json.loads((tdir / "tiles.json").read_text(encoding="utf-8"))
    proj = HexProjection(json.loads((tdir.parent / "projection.json").read_text(encoding="utf-8")))
    t = next((x for x in meta["tiles"] if x["id"] == a.id), None)
    if t is None:
        raise SystemExit(f"Unknown tile id: {a.id}")
    ctx_p = tdir / f"{a.id}_context.png"
    mask_p = tdir / f"{a.id}_context_mask.png"
    if ctx_p.exists() and mask_p.exists():
        ctx = Image.open(ctx_p).convert("RGB")
        mask = Image.open(mask_p).convert("L").resize(ctx.size)
        W, H = ctx.size
    else:
        sk = Image.open(tdir / f"{a.id}_sketch.png").convert("RGB")
        ctx = sk
        mask = Image.new("L", sk.size, 255)
        W, H = sk.size
    b = t["box_px"]
    xs = b[0] + (np.arange(W) + 0.5) * (b[2] - b[0]) / W
    ys = b[1] + (np.arange(H) + 0.5) * (b[3] - b[1]) / H
    lo_1d, _ = proj.px_to_lonlat(xs, 0.0)
    _, la_1d = proj.px_to_lonlat(0.0, ys)
    LON, LAT = np.meshgrid(lo_1d, la_1d)
    elev = gblur(sample_dem_npz(a.dem, LON, LAT), float(a.sigma))
    t0, t1 = float(a.breaks[0]), float(a.breaks[1])
    cols = np.array([[212, 190, 150], [150, 128, 104], [196, 196, 200]], dtype=np.uint8)
    sim = Image.fromarray(cols[np.digitize(elev, [t0, t1])], "RGB")
    dr = ImageDraw.Draw(sim)

    def to_local(lo: float, la: float) -> Tuple[float, float]:
        gx, gy = proj.lonlat_to_px(lo, la)
        return (gx - b[0]) * W / max(1, b[2] - b[0]), (gy - b[1]) * H / max(1, b[3] - b[1])

    for poly in _collect_vectors(cfg, cfg_path.parent, "lakes", "poly"):
        pts = [to_local(lo, la) for lo, la in poly]
        if len(pts) >= 3:
            dr.polygon(pts, fill=(140, 185, 215))
    for line in _collect_vectors(cfg, cfg_path.parent, "rivers", "line"):
        pts = [to_local(lo, la) for lo, la in line]
        if len(pts) >= 2:
            dr.line(pts, fill=(70, 120, 170), width=max(2, int(round(W / 260.0))), joint="curve")
    m = (np.asarray(mask) > 127)[..., None]
    out = np.where(m, np.asarray(sim), np.asarray(ctx))
    dst = tdir / f"{a.id}_context_simple.png"
    atomic_save_image(Image.fromarray(out.astype(np.uint8), "RGB"), dst)
    print(f"wrote {dst} ({W}x{H})")


def build_parser(sub: Optional[argparse._SubParsersAction] = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__) if sub is None else sub.add_parser("guide", help="Flat elevation guide & AI tile cutter")
    sp = ap.add_subparsers(dest="guide_cmd", required=True)

    r = sp.add_parser("render", help="Render flat semantic_sketch.png & annotated geo_calibration.jpg")
    r.add_argument("--config", required=True)
    r.add_argument("--dem", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--cal-width", type=int, default=2400)
    r.set_defaults(fn=cmd_render)

    mt = sp.add_parser("make-tiles", help="Slice guide into overlapping cols x rows AI tiles")
    mt.add_argument("--config", required=True)
    mt.add_argument("--guide-dir", required=True)
    mt.add_argument("--out", default="")
    mt.add_argument("--cols", type=int, default=4)
    mt.add_argument("--rows", type=int, default=3)
    mt.add_argument("--overlap", type=int, default=256)
    mt.set_defaults(fn=cmd_make_tiles)

    sc = sp.add_parser("simple-context", help="3-band simplified flat context for alpine tiles")
    sc.add_argument("--config", required=True)
    sc.add_argument("--dem", required=True)
    sc.add_argument("--tiles-dir", required=True)
    sc.add_argument("--id", required=True)
    sc.add_argument("--sigma", type=float, default=10.0)
    sc.add_argument("--breaks", type=float, nargs=2, default=[1500.0, 3600.0])
    sc.set_defaults(fn=cmd_simple_context)
    return ap


def main(argv: Optional[list] = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
