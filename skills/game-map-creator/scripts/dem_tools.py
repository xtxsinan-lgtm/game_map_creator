#!/usr/bin/env python3
"""DEM fetcher & synthetic fantasy heightmap generator (zero tifffile/GDAL needed).

Real-world source: AWS Open Data Copernicus GLO-90 (`copernicus-dem-90m`, no auth).
Reads float32 Cloud-Optimized GeoTIFF directly via Pillow (supports N/S & E/W hemispheres).
Synthetic mode: generates deterministic multi-octave fBm + tectonic ridge heightmaps
for fictional/fantasy worlds so the exact same map pipeline runs without Earth data.

Subcommands:
  fetch   --lon 66 111.5 --lat 35.2 50.5 --out cache/dem.npz [--cell-per-deg 300] [--workers 8]
  synth   --lon 0 20 --lat 30 42 --out cache/dem.npz [--seed 42] [--cell-per-deg 60]
  import  --src heightmap.png --lon 0 20 --lat 30 42 --elev-min -100 --elev-max 5200 --out cache/dem.npz
  info    --dem cache/dem.npz [--preview dem_preview.jpg]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from _img import atomic_save_image, atomic_write_json, compute_hillshade, gblur

BUCKET = "https://copernicus-dem-90m.s3.amazonaws.com"


def copernicus_tile_name(lat0: int, lon0: int) -> str:
    """Format Copernicus GLO-90 1x1 deg tile ID for all 4 hemispheres."""
    ns = "N" if lat0 >= 0 else "S"
    ew = "E" if lon0 >= 0 else "W"
    return f"Copernicus_DSM_COG_30_{ns}{abs(lat0):02d}_00_{ew}{abs(lon0):03d}_00_DEM"


def copernicus_tile_url(lat0: int, lon0: int) -> str:
    name = copernicus_tile_name(lat0, lon0)
    return f"{BUCKET}/{name}/{name}.tif"


def _download_curl(url: str, dst: Path, timeout: int = 180) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + f".{os.getpid()}.part")
    cmd = [
        "curl", "-fsSL", "--retry", "4", "--retry-delay", "2",
        "--connect-timeout", "20", "--max-time", str(timeout),
        "-A", "game-map-creator/1.0", "-o", str(part), url,
    ]
    for attempt in range(1, 4):
        try:
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode == 0 and part.exists() and part.stat().st_size >= 1000:
                os.replace(part, dst)
                return True
            if part.exists():
                part.unlink()
            if r.returncode == 22:  # HTTP 404 (ocean tile without DEM coverage)
                return False
        except OSError:
            if part.exists():
                part.unlink()
            if attempt == 3:
                raise
        time.sleep(1.2 * attempt)
    return False


def _read_cog_float_pillow(tif_path: Path, cell_per_deg: int = 300) -> np.ndarray:
    """Read float32 GeoTIFF via Pillow (preferring matching overview page to save RAM)."""
    with Image.open(tif_path) as im:
        n_frames = getattr(im, "n_frames", 1)
        chosen = 0
        for idx in range(n_frames):
            im.seek(idx)
            w, h = im.size
            if w == cell_per_deg and h == cell_per_deg:
                chosen = idx
                break
            if w >= cell_per_deg and h >= cell_per_deg:
                chosen = idx
        im.seek(chosen)
        arr = np.asarray(im, dtype=np.float32)
    if arr.shape == (cell_per_deg, cell_per_deg):
        return arr
    if arr.shape[0] % cell_per_deg == 0 and arr.shape[1] % cell_per_deg == 0:
        ky, kx = arr.shape[0] // cell_per_deg, arr.shape[1] // cell_per_deg
        block = arr.reshape(cell_per_deg, ky, cell_per_deg, kx).astype(np.float64)
        valid = np.isfinite(block)
        s = np.where(valid, block, 0.0).sum(axis=(1, 3))
        c = valid.sum(axis=(1, 3))
        out = np.full((cell_per_deg, cell_per_deg), np.nan, dtype=np.float32)
        m = c > 0
        out[m] = (s[m] / c[m]).astype(np.float32)
        return out
    # High latitudes have fewer longitude pixels per degree (e.g. 800x1200 above 50N)
    clean = np.nan_to_num(arr, nan=0.0)
    return np.asarray(
        Image.fromarray(clean, mode="F").resize((cell_per_deg, cell_per_deg), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )


def fetch_tile(lat0: int, lon0: int, tile_cache: Path, cell_per_deg: int = 300,
               timeout: int = 180) -> Optional[np.ndarray]:
    """Fetch & cache a single 1x1 deg tile as float32 .npy (None if ocean/no coverage)."""
    ns = "N" if lat0 >= 0 else "S"
    ew = "E" if lon0 >= 0 else "W"
    npy = tile_cache / f"{ns}{abs(lat0):02d}_{ew}{abs(lon0):03d}_{cell_per_deg}.npy"
    if npy.exists():
        return np.load(npy).astype(np.float32)
    # Also reuse legacy N{lat}_E{lon}.npy cached at 300/deg if present
    if lat0 >= 0 and lon0 >= 0 and cell_per_deg == 300:
        legacy = tile_cache / f"N{lat0:02d}_E{lon0:03d}.npy"
        if legacy.exists():
            return np.load(legacy).astype(np.float32)
    tile_cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gmc_dem_") as td:
        tif = Path(td) / "tile.tif"
        if not _download_curl(copernicus_tile_url(lat0, lon0), tif, timeout=timeout):
            return None
        arr = _read_cog_float_pillow(tif, cell_per_deg=cell_per_deg)
    tmp_npy = npy.with_suffix(".tmp.npy")
    np.save(tmp_npy, arr)
    os.replace(tmp_npy, npy)
    return arr


def save_dem_preview(elev: np.ndarray, cellsize_deg: float, out_path: Path, width: int = 1800) -> None:
    finite = elev[np.isfinite(elev)]
    med = float(np.nanmedian(finite)) if finite.size else 0.0
    filled = np.where(np.isfinite(elev), elev, med).astype(np.float32)
    hs = compute_hillshade(filled, cellsize_deg * 111320.0)
    lo = float(np.percentile(filled, 2)) if filled.size else 0.0
    hi = float(np.percentile(filled, 99)) if filled.size else 1000.0
    t = np.clip((filled - lo) / max(1.0, hi - lo), 0.0, 1.0)
    rgb = np.zeros(filled.shape + (3,), dtype=np.float32)
    rgb[..., 0] = 0.54 + 0.36 * t
    rgb[..., 1] = 0.64 + 0.18 * (1.0 - t)
    rgb[..., 2] = 0.46 + 0.18 * t
    ocean = filled <= 0.0
    if ocean.any():
        rgb[ocean] = np.array([0.42, 0.58, 0.66], dtype=np.float32)
    rgb *= hs[..., None] * 0.82 + 0.18
    im = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), "RGB")
    if im.width > width:
        im = im.resize((width, max(1, int(round(im.height * width / im.width)))), Image.Resampling.LANCZOS)
    atomic_save_image(im, out_path, quality=86)


def sample_dem_npz(npz_path: Path | str, lon: np.ndarray, lat: np.ndarray, fill_nan: float = 0.0) -> np.ndarray:
    """Bilinear sample (lon, lat) arrays from saved dem.npz."""
    from scipy import ndimage as ndi

    d = np.load(npz_path)
    elev = np.where(np.isfinite(d["elev"]), d["elev"], fill_nan).astype(np.float32)
    lon0, lat_top, cs = float(d["lon0"]), float(d["lat_top"]), float(d["cellsize"])
    fy = (lat_top - np.asarray(lat, dtype=np.float64)) / cs
    fx = (np.asarray(lon, dtype=np.float64) - lon0) / cs
    return ndi.map_coordinates(elev, [fy, fx], order=1, mode="nearest").astype(np.float32)


def _write_dem_bundle(out_path: Path, elev: np.ndarray, lon0: float, lat_top: float, cs: float,
                      source: str, extra: Optional[dict] = None, preview_path: Optional[Path] = None) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    elev = elev.astype(np.float32)
    elev[~np.isfinite(elev)] = np.nan
    elev[(elev < -12000) | (elev > 10000)] = np.nan
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, elev=elev, lon0=np.float64(lon0), lat_top=np.float64(lat_top), cellsize=np.float64(cs))
    os.replace(tmp, out_path)
    finite = elev[np.isfinite(elev)]
    meta = {
        "source": source,
        "cellsize_deg": cs,
        "cellsize_m_approx": round(cs * 111320.0, 1),
        "lon0": lon0,
        "lat_top": lat_top,
        "lon_max": lon0 + elev.shape[1] * cs,
        "lat_min": lat_top - elev.shape[0] * cs,
        "nrows": int(elev.shape[0]),
        "ncols": int(elev.shape[1]),
        "elev_min": round(float(finite.min()), 1) if finite.size else None,
        "elev_max": round(float(finite.max()), 1) if finite.size else None,
        "finite_frac": round(float(np.isfinite(elev).mean()), 4),
    }
    if extra:
        meta.update(extra)
    atomic_write_json(out_path.with_suffix(".json"), meta)
    if preview_path is not None:
        save_dem_preview(elev, cs, preview_path)
    return meta


def cmd_fetch(a: argparse.Namespace) -> None:
    lon0, lon1 = a.lon[0] - a.pad_deg, a.lon[1] + a.pad_deg
    lat0, lat1 = a.lat[0] - a.pad_deg, a.lat[1] + a.pad_deg
    n = int(a.cell_per_deg)
    cs = 1.0 / n
    glon0, glon1 = math.floor(lon0), math.ceil(lon1)
    glat0, glat1 = math.floor(lat0), math.ceil(lat1)
    elev = np.full(((glat1 - glat0) * n, (glon1 - glon0) * n), np.nan, dtype=np.float32)
    jobs = [(la, lo) for la in range(glat0, glat1) for lo in range(glon0, glon1)]
    out_p = Path(a.out)
    tcache = Path(a.tile_cache) if a.tile_cache else (out_p.parent / "dem_tiles_native")
    ok = miss = 0
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = {ex.submit(fetch_tile, la, lo, tcache, n, a.timeout): (la, lo) for la, lo in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            la, lo = futs[fut]
            arr = fut.result()
            if arr is None:
                miss += 1
                continue
            r0 = (glat1 - 1 - la) * n
            c0 = (lo - glon0) * n
            elev[r0:r0 + n, c0:c0 + n] = arr
            ok += 1
            if i % 20 == 0 or i == len(jobs):
                print(f"  [{i}/{len(jobs)}] ok={ok} empty/ocean={miss}", flush=True)
    if ok == 0:
        raise SystemExit("No DEM tiles downloaded (check coordinates or network).")
    ca = max(0, int(math.floor((lon0 - glon0) / cs)))
    cb = min(elev.shape[1], int(math.ceil((lon1 - glon0) / cs)))
    ra = max(0, int(math.floor((glat1 - lat1) / cs)))
    rb = min(elev.shape[0], int(math.ceil((glat1 - lat0) / cs)))
    elev = elev[ra:rb, ca:cb]
    if a.ocean_zero:
        elev = np.where(np.isfinite(elev), elev, 0.0)
    prev = Path(a.preview) if a.preview else out_p.with_suffix(".preview.jpg")
    meta = _write_dem_bundle(
        out_p, elev, glon0 + ca * cs, glat1 - ra * cs, cs,
        source="Copernicus GLO-90 (AWS Open Data copernicus-dem-90m, Pillow reader)",
        extra={"tiles_ok": ok, "tiles_empty": miss, "cell_per_deg": n},
        preview_path=None if a.no_preview else prev,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_synth(a: argparse.Namespace) -> None:
    """Generate a deterministic fictional/fantasy terrain DEM with mountain spines & basins."""
    lon0, lon1 = float(a.lon[0]), float(a.lon[1])
    lat0, lat1 = float(a.lat[0]), float(a.lat[1])
    cs = 1.0 / float(a.cell_per_deg)
    ncols = max(32, int(round((lon1 - lon0) / cs)))
    nrows = max(32, int(round((lat1 - lat0) / cs)))
    rng = np.random.default_rng(a.seed)

    # Multi-octave smoothed value noise + ridged noise for dramatic ranges
    fbm = np.zeros((nrows, ncols), dtype=np.float32)
    ridge = np.zeros((nrows, ncols), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    for oct_i in range(5):
        sig = max(1.0, min(nrows, ncols) / (5.0 * (2 ** oct_i)))
        noise = gblur(rng.standard_normal((nrows, ncols)).astype(np.float32), sig)
        noise = noise / (noise.std() + 1e-6)
        fbm += noise * amp
        ridge += (1.0 - np.abs(np.clip(noise * 0.5, -1.0, 1.0))) ** 2.2 * amp
        norm += amp
        amp *= 0.52
    fbm /= norm
    ridge /= norm

    yy, xx = np.mgrid[0:nrows, 0:ncols].astype(np.float32)
    u, v = xx / max(1, ncols - 1), yy / max(1, nrows - 1)
    # Two curved tectonic ranges separating a central lowland basin
    spine1 = np.exp(-((v - (0.28 + 0.08 * np.sin(u * 5.2))) / 0.085) ** 2)
    spine2 = np.exp(-((v - (0.76 - 0.07 * np.cos(u * 4.5))) / 0.095) ** 2)
    basin = np.exp(-(((u - 0.48) / 0.28) ** 2 + ((v - 0.52) / 0.17) ** 2))
    elev = (
        a.base_elev
        + 450.0 * fbm
        + a.peak_elev * (0.55 * spine1 + 0.65 * spine2) * (0.45 + 0.75 * ridge)
        - 650.0 * basin
    )
    elev = np.clip(elev, a.min_elev, a.base_elev + a.peak_elev).astype(np.float32)
    out_p = Path(a.out)
    prev = Path(a.preview) if a.preview else out_p.with_suffix(".preview.jpg")
    meta = _write_dem_bundle(
        out_p, elev, lon0, lat1, cs,
        source=f"synthetic-fbm-ridge (seed={a.seed})",
        extra={"seed": a.seed},
        preview_path=None if a.no_preview else prev,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_import(a: argparse.Namespace) -> None:
    """Import an 8-bit/16-bit grayscale PNG or float TIFF heightmap into dem.npz."""
    im = Image.open(a.src)
    arr = np.asarray(im, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    t = (arr - lo) / max(1e-6, hi - lo)
    elev = a.elev_min + t * (a.elev_max - a.elev_min)
    lon0, lon1 = float(a.lon[0]), float(a.lon[1])
    lat0, lat1 = float(a.lat[0]), float(a.lat[1])
    cs = (lon1 - lon0) / elev.shape[1]
    out_p = Path(a.out)
    prev = Path(a.preview) if a.preview else out_p.with_suffix(".preview.jpg")
    meta = _write_dem_bundle(
        out_p, elev, lon0, lat1, cs,
        source=f"imported:{Path(a.src).name}",
        preview_path=None if a.no_preview else prev,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_info(a: argparse.Namespace) -> None:
    p = Path(a.dem)
    d = np.load(p)
    e = d["elev"].astype(np.float32)
    fin = e[np.isfinite(e)]
    info = {
        "file": str(p),
        "shape": list(e.shape),
        "lon0": float(d["lon0"]),
        "lat_top": float(d["lat_top"]),
        "cellsize_deg": float(d["cellsize"]),
        "elev_min": round(float(fin.min()), 2) if fin.size else None,
        "elev_max": round(float(fin.max()), 2) if fin.size else None,
        "elev_p50": round(float(np.median(fin)), 2) if fin.size else None,
        "finite_frac": round(float(np.isfinite(e).mean()), 4),
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    if a.preview:
        save_dem_preview(e, float(d["cellsize"]), Path(a.preview))
        print("preview ->", a.preview)


def build_parser(sub: Optional[argparse._SubParsersAction] = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__) if sub is None else sub.add_parser("dem", help="DEM fetch / synthetic / import")
    sp = ap.add_subparsers(dest="dem_cmd", required=True)

    f = sp.add_parser("fetch", help="Download Copernicus GLO-90 from AWS S3 (no auth, no tifffile)")
    f.add_argument("--lon", type=float, nargs=2, required=True, metavar=("WEST", "EAST"))
    f.add_argument("--lat", type=float, nargs=2, required=True, metavar=("SOUTH", "NORTH"))
    f.add_argument("--out", required=True)
    f.add_argument("--tile-cache", default="")
    f.add_argument("--cell-per-deg", type=int, default=300, help="300 (~370m) matches COG overview 2")
    f.add_argument("--pad-deg", type=float, default=0.05)
    f.add_argument("--workers", type=int, default=8)
    f.add_argument("--timeout", type=int, default=180)
    f.add_argument("--ocean-zero", action="store_true", help="Fill missing ocean tiles with 0 m")
    f.add_argument("--preview", default="")
    f.add_argument("--no-preview", action="store_true")
    f.set_defaults(fn=cmd_fetch)

    s = sp.add_parser("synth", help="Generate deterministic fictional/fantasy DEM")
    s.add_argument("--lon", type=float, nargs=2, default=[0.0, 20.0])
    s.add_argument("--lat", type=float, nargs=2, default=[30.0, 42.0])
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--cell-per-deg", type=int, default=60)
    s.add_argument("--base-elev", type=float, default=900.0)
    s.add_argument("--peak-elev", type=float, default=4200.0)
    s.add_argument("--min-elev", type=float, default=-100.0)
    s.add_argument("--preview", default="")
    s.add_argument("--no-preview", action="store_true")
    s.set_defaults(fn=cmd_synth)

    im = sp.add_parser("import", help="Import grayscale PNG/TIFF heightmap into dem.npz")
    im.add_argument("--src", required=True)
    im.add_argument("--lon", type=float, nargs=2, required=True)
    im.add_argument("--lat", type=float, nargs=2, required=True)
    im.add_argument("--elev-min", type=float, default=0.0)
    im.add_argument("--elev-max", type=float, default=5000.0)
    im.add_argument("--out", required=True)
    im.add_argument("--preview", default="")
    im.add_argument("--no-preview", action="store_true")
    im.set_defaults(fn=cmd_import)

    inf = sp.add_parser("info", help="Inspect dem.npz stats")
    inf.add_argument("--dem", required=True)
    inf.add_argument("--preview", default="")
    inf.set_defaults(fn=cmd_info)
    return ap


def main(argv: Optional[list] = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
