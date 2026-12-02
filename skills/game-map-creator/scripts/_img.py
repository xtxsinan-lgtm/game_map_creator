#!/usr/bin/env python3
"""Shared imaging, color-space, projection, tile-pyramid, and atomic-IO helpers.

Dependencies: stdlib + numpy + Pillow + scipy (optional fallback in gblur) + cv2 (only where noted).
Compatible with Python 3.9+.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFont
from scipy import ndimage as ndi

Image.MAX_IMAGE_PIXELS = None
SQRT3 = math.sqrt(3.0)

DEFAULT_QUALITY: Dict[int, int] = {0: 88, 1: 88, 2: 88, 3: 78}

_FONT_CANDIDATES = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/arial.ttf",
)


def load_font(size: int = 16) -> ImageFont.ImageFont:
    """Cross-platform TrueType loader with guaranteed bitmap fallback."""
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, max(8, int(size)))
            except OSError:
                continue
    return ImageFont.load_default()


# ------------------------------------------------------------------ Atomic I/O
def sha1_file(path: Path | str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path | str, data: bytes) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, dst)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def atomic_write_json(path: Path | str, obj: Any, *, compact: bool = False) -> None:
    if compact:
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
    else:
        text = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_save_image(im: Image.Image, path: Path | str, **save_kwargs: Any) -> None:
    """Save via same-directory temp file + os.replace to prevent half-written assets."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ext = dst.suffix.lower()
    fmt = save_kwargs.pop("format", None)
    if fmt is None:
        fmt = {
            ".webp": "WEBP",
            ".png": "PNG",
            ".jpg": "JPEG",
            ".jpeg": "JPEG",
            ".tif": "TIFF",
            ".tiff": "TIFF",
        }.get(ext)
    fd, tmp = tempfile.mkstemp(prefix=f".{dst.stem}.", suffix=f".tmp{ext}", dir=str(dst.parent))
    os.close(fd)
    try:
        if fmt:
            im.save(tmp, format=fmt, **save_kwargs)
        else:
            im.save(tmp, **save_kwargs)
        os.replace(tmp, dst)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def backup_once(src: Path | str, backup_dst: Path | str) -> bool:
    """Copy src -> backup_dst only if src exists and backup_dst does not yet exist."""
    s, d = Path(src), Path(backup_dst)
    if not s.exists() or d.exists():
        return False
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(s, d)
    return True


def backup_dir_once(src_dir: Path | str, dst_dir: Path | str, pattern: str = "*.webp") -> int:
    s, d = Path(src_dir), Path(dst_dir)
    if d.is_dir() and any(d.iterdir()):
        return 0
    files = sorted(s.glob(pattern))
    if not files:
        return 0
    d.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, d / f.name)
    return len(files)


def guard_foreign_edits(
    base_dir: Path | str,
    manifest_path: Path | str,
    *,
    skip_prefixes: Sequence[str] = (),
    force: bool = False,
) -> List[str]:
    """Abort if any previously written tile was modified by another pipeline."""
    mp = Path(manifest_path)
    if not mp.exists():
        return []
    man: Dict[str, str] = json.loads(mp.read_text(encoding="utf-8"))
    root = Path(base_dir)
    changed: List[str] = []
    for rel in sorted(man):
        if any(rel.startswith(px) for px in skip_prefixes):
            continue
        p = root / rel
        if p.exists() and sha1_file(p) != man[rel]:
            changed.append(rel)
    if changed and not force:
        joined = "\n  ".join(changed[:20])
        extra = f"\n  ... (+{len(changed) - 20} more)" if len(changed) > 20 else ""
        raise SystemExit(
            f"[ABORT] {len(changed)} file(s) changed outside this pipeline since last run:\n"
            f"  {joined}{extra}\n"
            "Merge those changes into the backup first, or pass --force if overwrite is intentional."
        )
    return changed


def record_manifest_hash(manifest_path: Path | str, rel_key: str, file_path: Path | str) -> None:
    mp = Path(manifest_path)
    man: Dict[str, str] = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    man[rel_key] = sha1_file(file_path)
    atomic_write_json(mp, man)


# --------------------------------------------------------------- Color & Math
def load_rgb(path: Path | str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def load_rgba(path: Path | str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32)


def save_rgb(arr: np.ndarray, path: Path | str, **kwargs: Any) -> Image.Image:
    im = Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8), "RGB")
    atomic_save_image(im, path, **kwargs)
    return im


def save_rgba(arr: np.ndarray, path: Path | str, **kwargs: Any) -> Image.Image:
    im = Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8), "RGBA")
    atomic_save_image(im, path, **kwargs)
    return im


def smoothstep(x: np.ndarray | float, a: float, b: float) -> np.ndarray:
    t = np.clip((np.asarray(x, dtype=np.float32) - a) / (b - a + 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lum(rgb: np.ndarray) -> np.ndarray:
    return (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114).astype(np.float32)


def gblur(arr: np.ndarray, sigma: float | Tuple[float, float]) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if isinstance(sigma, (tuple, list)):
        sy, sx = float(sigma[0]), float(sigma[1])
        if sy <= 0.15 and sx <= 0.15:
            return a.copy()
        sig = (sy, sx, 0.0) if a.ndim == 3 else (sy, sx)
        return ndi.gaussian_filter(a, sig, mode="nearest").astype(np.float32)
    s = float(sigma)
    if s <= 0.15:
        return a.copy()
    sig = (s, s, 0.0) if a.ndim == 3 else s
    return ndi.gaussian_filter(a, sig, mode="nearest").astype(np.float32)


def nconv(arr: np.ndarray, weight: np.ndarray, sigma: float | Tuple[float, float], eps: float = 1e-4) -> np.ndarray:
    """Normalized Gaussian convolution over valid weight mask."""
    w = np.asarray(weight, dtype=np.float32)
    den = np.maximum(gblur(w, sigma), eps)
    if arr.ndim == 3:
        num = gblur(arr.astype(np.float32) * w[..., None], sigma)
        return num / den[..., None]
    return gblur(arr.astype(np.float32) * w, sigma) / den


def resize_float(arr: np.ndarray, size_wh: Tuple[int, int], resample: int = Image.Resampling.BILINEAR) -> np.ndarray:
    if arr.ndim == 2:
        return np.asarray(Image.fromarray(arr.astype(np.float32), mode="F").resize(size_wh, resample), dtype=np.float32)
    return np.stack([resize_float(arr[..., c], size_wh, resample) for c in range(arr.shape[2])], axis=-1)


def resize_premul_rgba(layer_rgb_a01: np.ndarray, scale: float) -> np.ndarray:
    """Resize straight-alpha float RGBA (RGB 0..255, alpha 0..1) in premultiplied space."""
    if abs(scale - 1.0) < 1e-6:
        return layer_rgb_a01.copy()
    h, w = layer_rgb_a01.shape[:2]
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    al = layer_rgb_a01[..., 3:4]
    pm = np.dstack([layer_rgb_a01[..., :3] * al, al])
    out = resize_float(pm, (nw, nh), Image.Resampling.LANCZOS)
    oa = np.clip(out[..., 3:4], 0.0, 1.0)
    rgb = np.where(oa > 1e-4, out[..., :3] / np.maximum(oa, 1e-4), 0.0)
    return np.dstack([np.clip(rgb, 0.0, 255.0), oa]).astype(np.float32)


def rgb_to_hsv(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sRGB [0..255] -> (hue in degrees [-180..180], sat [0..1], val [0..1])."""
    r, g, b = rgb[..., 0] / 255.0, rgb[..., 1] / 255.0, rgb[..., 2] / 255.0
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn + 1e-6
    h = np.where(mx == r, ((g - b) / d) % 6.0, np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) * 60.0
    h = np.where(h > 180.0, h - 360.0, h)
    s = (mx - mn) / (mx + 1e-6)
    return h.astype(np.float32), s.astype(np.float32), mx.astype(np.float32)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB [0..255] -> CIE Lab (D65)."""
    a = np.clip(np.asarray(rgb, dtype=np.float32) / 255.0, 0.0, 1.0)
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    M = np.array(
        [[0.4124564, 0.3575761, 0.1804375],
         [0.2126729, 0.7151522, 0.0721750],
         [0.0193339, 0.1191920, 0.9503041]],
        dtype=np.float32,
    )
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(np.maximum(xyz, 0.0)), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    A = 500.0 * (f[..., 0] - f[..., 1])
    B = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, A, B], axis=-1).astype(np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """CIE Lab (D65) -> sRGB [0..255]."""
    L, a_, b_ = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx, fz = fy + a_ / 500.0, fy - b_ / 200.0

    def finv(t: np.ndarray) -> np.ndarray:
        return np.where(t > 6.0 / 29.0, t ** 3, 3.0 * (6.0 / 29.0) ** 2 * (t - 4.0 / 29.0))

    xyz = np.stack([finv(fx) * 0.95047, finv(fy), finv(fz) * 1.08883], axis=-1)
    M = np.array(
        [[3.2404542, -1.5371385, -0.4985314],
         [-0.9692660, 1.8760108, 0.0415560],
         [0.0556434, -0.2040259, 1.0572252]],
        dtype=np.float32,
    )
    lin = np.clip(xyz @ M.T, 0.0, 1.0)
    v = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return (v * 255.0).astype(np.float32)


def band_energy(rgb: np.ndarray, lo: float = 0.25, hi: float = 0.5) -> float:
    """Hann-windowed 2D FFT spectral energy inside [lo, hi] * f_Nyquist ring."""
    L = lum(rgb)
    L = (L - L.mean()) * np.outer(np.hanning(L.shape[0]), np.hanning(L.shape[1]))
    P = np.abs(np.fft.rfft2(L)) ** 2
    fy = np.fft.fftfreq(L.shape[0])[:, None]
    fx = np.fft.rfftfreq(L.shape[1])[None, :]
    r = np.hypot(fx, fy) / 0.5
    return float(P[(r >= lo) & (r < hi)].sum())


def lowfreq_de(a: np.ndarray, b: np.ndarray, sigma: float = 48.0) -> Tuple[float, float]:
    """Mean and p95 CIE Lab Delta-E after Gaussian low-pass blur."""
    d = rgb_to_lab(gblur(a, sigma)) - rgb_to_lab(gblur(b, sigma))
    de = np.sqrt((d ** 2).sum(axis=-1))
    return float(de.mean()), float(np.percentile(de, 95))


def substrate_texture(w: int, h: int, seed: int = 7, pitch: float = 3.0, strength: float = 1.0,
                      weave: bool = True) -> np.ndarray:
    """Procedural zero-mean unit-std paper/silk/parchment grain (warp/weft + fiber + blotch)."""
    rng = np.random.default_rng(seed)
    fib = rng.standard_normal((h, w)).astype(np.float32)
    fib = resize_float(resize_float(fib, (max(1, w // 6), h)), (w, h))
    blot = gblur(rng.standard_normal((h, w)).astype(np.float32), max(4.0, max(w, h) / 120.0))
    blot /= blot.std() + 1e-6
    if weave:
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        jx = gblur(rng.standard_normal((h, w)).astype(np.float32), 6.0) * 8.0
        jy = gblur(rng.standard_normal((h, w)).astype(np.float32), 6.0) * 8.0
        warp = np.sin((xs + jx) * (2.0 * math.pi / pitch))
        weft = np.sin((ys + jy) * (2.0 * math.pi / (pitch * 1.15)))
        t = 0.35 * warp * weft + 0.25 * (warp + weft) * 0.5 + 0.35 * fib + 0.30 * blot
    else:
        fine = rng.standard_normal((h, w)).astype(np.float32)
        t = 0.25 * fine + 0.40 * fib + 0.35 * blot
    t = (t - t.mean()) / (t.std() + 1e-6)
    return (t * strength).astype(np.float32)


def apply_substrate(img: np.ndarray, tex: np.ndarray, amp: float,
                    warm_tint: Optional[Tuple[float, float, float]] = (1.0, 0.75, 0.35)) -> np.ndarray:
    """Luminance-modulated substrate overlay (stronger on bright paper, weaker on dark ink)."""
    if amp <= 0:
        return img.copy()
    k = 0.35 + 0.65 * (img.mean(axis=-1, keepdims=True) / 255.0)
    out = img + tex[..., None] * amp * k
    if warm_tint is not None:
        wt = np.array(warm_tint, dtype=np.float32)
        out = out + gblur(tex, 3.0)[..., None] * wt * amp * 0.35
    return out.astype(np.float32)


def water_mask_relative(rgb: np.ndarray) -> np.ndarray:
    """Detect cool blue/cyan water relative to local warmth (works for muted mineral rivers)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    L = rgb.mean(axis=-1)
    shallow = (g - r > -4.0) & (b - r > -26.0) & (L > 55.0) & (L < 210.0)
    deep = (b - r > 18.0) & (L > 35.0)
    blue_ex = (b - r) - gblur(b - r, 12.0)
    m = (shallow & (blue_ex > 4.0)) | deep
    return ndi.median_filter(m.astype(np.float32), size=3)


def ncc_register_scale_shift(
    img: np.ndarray,
    ref: np.ndarray,
    valid: Optional[np.ndarray] = None,
    *,
    search: float = 0.08,
    scale_steps: int = 7,
    step: int = 8,
    min_ncc: float = 0.70,
) -> Tuple[np.ndarray, np.ndarray, float, float, Tuple[int, int]]:
    """Coarse-grid scale+shift registration maximizing masked NCC on downsampled luminance."""
    H, W = ref.shape[:2]
    sm = 1.0 / max(1, step)
    rw, rh = max(8, int(round(W * sm))), max(8, int(round(H * sm)))
    R = resize_float(lum(ref), (rw, rh))
    if valid is None:
        V = np.ones((rh, rw), dtype=bool)
    else:
        V = resize_float(valid.astype(np.float32), (rw, rh), Image.Resampling.NEAREST) > 0.5
    ys, xs = np.nonzero(V)
    if len(ys) < 32:
        a = img.astype(np.float32).copy()
        return a, np.ones((H, W), np.float32), 0.0, 1.0, (0, 0)
    src_u8 = Image.fromarray(np.clip(img + 0.5, 0, 255).astype(np.uint8), "RGB")
    src_l = src_u8.convert("L")
    best = (-2.0, 1.0, 0, 0)
    span = max(1, int(round(max(rw, rh) * search)) + 1)
    scales = [1.0] if scale_steps <= 1 or search <= 0 else np.linspace(1.0 - search, 1.0 + search, scale_steps)
    for sc in scales:
        sw, sh = max(4, int(round(rw * sc))), max(4, int(round(rh * sc)))
        S = np.asarray(src_l.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
        for oy in range(-span, span + 1):
            sy = ys - oy
            oky = (sy >= 0) & (sy < sh)
            if oky.sum() < 32:
                continue
            ys_k, xs_k, sy_k = ys[oky], xs[oky], sy[oky]
            for ox in range(-span, span + 1):
                sx = xs_k - ox
                ok = (sx >= 0) & (sx < sw)
                if ok.sum() < 32:
                    continue
                a = R[ys_k[ok], xs_k[ok]]
                b = S[sy_k[ok], sx[ok]]
                a = a - a.mean()
                b = b - b.mean()
                denom = math.sqrt(float((a * a).sum() * (b * b).sum())) + 1e-6
                c = float((a * b).sum()) / denom
                if c > best[0]:
                    best = (c, float(sc), ox, oy)
    ncc, sc, ox, oy = best
    off = (ox * step, oy * step)
    if ncc < min_ncc:
        a = img.astype(np.float32).copy()
        return a, np.ones((H, W), np.float32), ncc, 1.0, (0, 0)
    big = src_u8.resize((max(1, int(round(W * sc))), max(1, int(round(H * sc)))), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    canvas.paste(big, off)
    arr = np.asarray(canvas, dtype=np.float32)
    mask_im = Image.new("L", (W, H), 0)
    mask_im.paste(Image.new("L", big.size, 255), off)
    valid_out = (np.asarray(mask_im, dtype=np.float32) > 127).astype(np.float32)
    return arr, valid_out, ncc, sc, off


def fine_shift_bandpass(
    img: np.ndarray,
    ref: np.ndarray,
    weight: Optional[np.ndarray] = None,
    span: int = 5,
) -> Tuple[np.ndarray, Tuple[int, int], float]:
    """Integer-pixel bandpass registration inside [-span, +span]."""
    a = gblur(lum(img), 1.2) - gblur(lum(img), 8.0)
    b = gblur(lum(ref), 1.2) - gblur(lum(ref), 8.0)
    if weight is None:
        m = span + 6
        if a.shape[0] <= 2 * m + 4 or a.shape[1] <= 2 * m + 4:
            return img.copy(), (0, 0), 1.0
        w = np.zeros_like(a)
        w[m:-m, m:-m] = 1.0
    else:
        w = weight.astype(np.float32)
    bw = b * w
    nb = math.sqrt(float((bw * b).sum())) + 1e-6
    best = (-2.0, 0, 0)
    for dy in range(-span, span + 1):
        for dx in range(-span, span + 1):
            s = np.roll(a, (dy, dx), (0, 1))
            c = float((s * bw).sum()) / (math.sqrt(float((s * s * w).sum())) * nb + 1e-6)
            if c > best[0]:
                best = (c, dx, dy)
    ncc, dx, dy = best
    if dx or dy:
        return np.roll(img, (dy, dx), (0, 1)), (dx, dy), ncc
    return img.copy(), (0, 0), ncc


# ----------------------------------------------------------- Hex & Projection
class HexProjection:
    """Single source of truth for flat-top odd-q equirectangular map projection."""

    def __init__(self, proj: Dict[str, Any]):
        for key in ("lon", "lat", "canvas_px", "hex_size_px", "origin_px", "px_per_deg_lat"):
            if key not in proj:
                raise KeyError(f"projection missing required key: {key!r}")
        self.raw = proj
        self.lon0, self.lon1 = float(proj["lon"][0]), float(proj["lon"][1])
        self.lat0, self.lat1 = float(proj["lat"][0]), float(proj["lat"][1])
        self.lat_ref = float(proj.get("lat0", 0.5 * (self.lat0 + self.lat1)))
        self.kx = float(proj.get("kx", math.cos(math.radians(self.lat_ref))))
        self.canvas_w, self.canvas_h = int(proj["canvas_px"][0]), int(proj["canvas_px"][1])
        self.hex_size = float(proj["hex_size_px"])
        self.ox, self.oy = float(proj["origin_px"][0]), float(proj["origin_px"][1])
        self.ppd_lat = float(proj["px_per_deg_lat"])
        self.km_per_px = float(proj.get("km_per_px", 111.32 / self.ppd_lat))

    @classmethod
    def from_hex_map(cls, path: Path | str) -> "HexProjection":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "projection" not in data:
            raise KeyError(f"{path}: missing top-level 'projection' block")
        return cls(data["projection"])

    @classmethod
    def from_bounds(cls, lon_rng: Tuple[float, float], lat_rng: Tuple[float, float],
                    width_px: int, cols: int, rows: int, lat_ref: Optional[float] = None) -> "HexProjection":
        lon0, lon1 = float(lon_rng[0]), float(lon_rng[1])
        lat0, lat1 = float(lat_rng[0]), float(lat_rng[1])
        lref = float(0.5 * (lat0 + lat1) if lat_ref is None else lat_ref)
        kx = math.cos(math.radians(lref))
        ppd = width_px / ((lon1 - lon0) * kx)
        height_px = int(round((lat1 - lat0) * ppd))
        sx = width_px / (1.5 * cols + 0.5)
        sy = height_px / (SQRT3 * (rows + 0.5))
        hex_size = min(sx, sy)
        ox = 0.5 * (width_px - hex_size * (1.5 * cols + 0.5))
        oy = 0.5 * (height_px - hex_size * SQRT3 * (rows + 0.5))
        return cls({
            "type": "equirectangular",
            "lon": [lon0, lon1],
            "lat": [lat0, lat1],
            "lat0": lref,
            "kx": kx,
            "px_per_deg_lat": ppd,
            "km_per_px": 111.32 / ppd,
            "canvas_px": [int(width_px), height_px],
            "hex_size_px": hex_size,
            "origin_px": [ox, oy],
        })

    def lonlat_to_px(self, lon: float | np.ndarray, lat: float | np.ndarray):
        return (lon - self.lon0) * self.kx * self.ppd_lat, (self.lat1 - lat) * self.ppd_lat

    def px_to_lonlat(self, x: float | np.ndarray, y: float | np.ndarray):
        return self.lon0 + x / (self.kx * self.ppd_lat), self.lat1 - y / self.ppd_lat

    def hex_center(self, hid: str) -> Tuple[float, float]:
        c, r = map(int, hid.split(","))
        S = self.hex_size
        return self.ox + S * (1.5 * c + 1.0), self.oy + S * SQRT3 * (r + 0.5 * (c & 1) + 0.5)

    def hex_polygon(self, hid: str) -> List[Tuple[float, float]]:
        cx, cy = self.hex_center(hid)
        S = self.hex_size
        return [(cx + S * math.cos(math.radians(60 * i)), cy + S * math.sin(math.radians(60 * i))) for i in range(6)]

    @staticmethod
    def in_flat_hex(dx: float | np.ndarray, dy: float | np.ndarray, radius: float):
        return (np.abs(dy) <= SQRT3 * 0.5 * radius) & (SQRT3 * 0.5 * np.abs(dx) + np.abs(dy) * 0.5 <= SQRT3 * 0.5 * radius)


# ------------------------------------------------------------------ TileStore
class TileStore:
    """SSOT reader/writer for WebP pyramid directories (supports sparse_levels)."""

    def __init__(self, pyramid_dir: Path | str):
        self.root = Path(pyramid_dir)
        self.meta_path = self.root / "pyramid.json"
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Missing pyramid manifest: {self.meta_path}")
        self.meta: Dict[str, Any] = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.tile = int(self.meta.get("tile", 1024))
        self._cache: Dict[Tuple[int, int, int], Optional[np.ndarray]] = {}

    def reload(self) -> None:
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.tile = int(self.meta.get("tile", 1024))
        self._cache.clear()

    def save_meta(self) -> None:
        atomic_write_json(self.meta_path, self.meta)

    def all_levels(self) -> List[Dict[str, Any]]:
        return sorted(list(self.meta.get("levels", [])) + list(self.meta.get("sparse_levels", [])), key=lambda l: l["z"])

    def base_near_width(self) -> int:
        return int(self.meta["levels"][-1]["width"])

    def level_info(self, z: int) -> Tuple[Dict[str, Any], float]:
        for lv in self.all_levels():
            if int(lv["z"]) == int(z):
                return lv, float(lv["width"]) / float(self.base_near_width())
        raise KeyError(f"Pyramid level z={z} not found in {self.meta_path}")

    def tile_path(self, z: int, col: int, row: int) -> Path:
        return self.root / str(z) / f"{col}_{row}.webp"

    def tile_coords(self, z: int) -> List[Tuple[int, int]]:
        lv, _ = self.level_info(z)
        if "tiles" in lv:
            return sorted((tuple(map(int, t.split("_"))) for t in lv["tiles"]), key=lambda x: (x[1], x[0]))
        return [(c, r) for r in range(lv["rows"]) for c in range(lv["cols"])]

    def read_tile(self, z: int, col: int, row: int) -> Optional[np.ndarray]:
        k = (z, col, row)
        if k not in self._cache:
            p = self.tile_path(z, col, row)
            self._cache[k] = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) if p.exists() else None
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[k]

    def crop(self, z: int, x0: int, y0: int, x1: int, y1: int, *, fallback_z: Optional[int] = None) -> Image.Image:
        """Read [x0:x1, y0:y1] at level z directly from published tiles (reflect-pads outside canvas if needed)."""
        lv, sc = self.level_info(z)
        W, H, T = int(lv["width"]), int(lv["height"]), self.tile
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        out = np.zeros((max(0, cy1 - cy0), max(0, cx1 - cx0), 3), dtype=np.uint8)
        have = np.zeros(out.shape[:2], dtype=bool)
        if cx1 > cx0 and cy1 > cy0:
            for r in range(cy0 // T, (cy1 - 1) // T + 1):
                for c in range(cx0 // T, (cx1 - 1) // T + 1):
                    t = self.read_tile(z, c, r)
                    if t is None:
                        continue
                    tx0, ty0 = c * T, r * T
                    ix0, iy0 = max(cx0, tx0), max(cy0, ty0)
                    ix1, iy1 = min(cx1, tx0 + t.shape[1]), min(cy1, ty0 + t.shape[0])
                    if ix1 > ix0 and iy1 > iy0:
                        out[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0] = t[iy0 - ty0:iy1 - ty0, ix0 - tx0:ix1 - tx0]
                        have[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0] = True
            if fallback_z is not None and not have.all():
                _, fsc = self.level_info(fallback_z)
                ratio = fsc / sc
                fx0, fy0 = int(math.floor(cx0 * ratio)), int(math.floor(cy0 * ratio))
                fx1, fy1 = max(fx0 + 1, int(math.ceil(cx1 * ratio))), max(fy0 + 1, int(math.ceil(cy1 * ratio)))
                fb = self.crop(fallback_z, fx0, fy0, fx1, fy1).resize((cx1 - cx0, cy1 - cy0), Image.Resampling.LANCZOS)
                out[~have] = np.asarray(fb, dtype=np.uint8)[~have]
        pad = ((cy0 - y0, y1 - cy1), (cx0 - x0, x1 - cx1), (0, 0))
        if any(a > 0 or b > 0 for a, b in pad[:2]):
            if out.size == 0:
                out = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
            else:
                out = np.pad(out, pad, mode="reflect")
        return Image.fromarray(out, "RGB")

    def stitch_level(self, z: int) -> Image.Image:
        lv, _ = self.level_info(z)
        return self.crop(z, 0, 0, int(lv["width"]), int(lv["height"]))

    def write_level_image(self, z: int, im: Image.Image, *, quality: Optional[int] = None,
                          backup_root: Optional[Path] = None, method: int = 6) -> int:
        im = im.convert("RGB")
        T = self.tile
        zdir = self.root / str(z)
        zdir.mkdir(parents=True, exist_ok=True)
        if backup_root is not None:
            backup_dir_once(zdir, backup_root / str(z))
        q = DEFAULT_QUALITY.get(z, 88) if quality is None else int(quality)
        cols = (im.width + T - 1) // T
        rows = (im.height + T - 1) // T
        count = 0
        for r in range(rows):
            for c in range(cols):
                box = (c * T, r * T, min(im.width, (c + 1) * T), min(im.height, (r + 1) * T))
                atomic_save_image(im.crop(box), self.tile_path(z, c, r), quality=q, method=method)
                self._cache.pop((z, c, r), None)
                count += 1
        return count

    def patch_box(self, z: int, box: Tuple[int, int, int, int], arr_u8: np.ndarray, *,
                  mask: Optional[np.ndarray] = None, quality: Optional[int] = None,
                  backup_root: Optional[Path] = None, method: int = 6) -> int:
        """Write modified RGB box [x0, y0, x1, y1] back into overlapping existing tiles only."""
        x0, y0, x1, y1 = box
        T = self.tile
        q = DEFAULT_QUALITY.get(z, 88) if quality is None else int(quality)
        rewritten = 0
        for r in range(max(0, y0 // T), (y1 - 1) // T + 1):
            for c in range(max(0, x0 // T), (x1 - 1) // T + 1):
                p = self.tile_path(z, c, r)
                if not p.exists():
                    continue
                tx0, ty0 = c * T, r * T
                tile = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8).copy()
                ix0, iy0 = max(x0, tx0), max(y0, ty0)
                ix1, iy1 = min(x1, tx0 + tile.shape[1]), min(y1, ty0 + tile.shape[0])
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                sy = slice(iy0 - y0, iy1 - y0)
                sx = slice(ix0 - x0, ix1 - x0)
                if mask is not None and not (mask[sy, sx] > 0.004).any():
                    continue
                if backup_root is not None:
                    backup_once(p, backup_root / str(z) / f"{c}_{r}.webp")
                tile[iy0 - ty0:iy1 - ty0, ix0 - tx0:ix1 - tx0] = arr_u8[sy, sx]
                atomic_save_image(Image.fromarray(tile, "RGB"), p, quality=q, method=method)
                self._cache.pop((z, c, r), None)
                rewritten += 1
        return rewritten


def hex_neighbors_oddq(c: int, r: int, cols: int, rows: int) -> List[Tuple[int, int]]:
    """6-adjacent neighbors for flat-top odd-q hex coordinates."""
    deltas = (
        ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (0, -1))
        if (c & 1)
        else ((1, -1), (1, 0), (0, 1), (-1, 0), (-1, -1), (0, -1))
    )
    out = []
    for dc, dr in deltas:
        nc, nr = c + dc, r + dr
        if 0 <= nc < cols and 0 <= nr < rows:
            out.append((nc, nr))
    return out


def compute_hillshade(elev: np.ndarray, px_m: float, az: float = 315.0, alt: float = 40.0, exag: float = 2.5) -> np.ndarray:
    gy, gx = np.gradient(elev.astype(np.float32) * exag, max(1.0, float(px_m)))
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    azr, altr = math.radians(360.0 - az + 90.0), math.radians(alt)
    hs = np.sin(altr) * np.cos(slope) + np.cos(altr) * np.sin(slope) * np.cos(azr - aspect)
    return np.clip(hs, 0.0, 1.0).astype(np.float32)
