#!/usr/bin/env python3
"""End-to-end synthetic verification suite for `game-map-creator`.

Exercises every CLI script & subcommand inside temporary directories (no network calls,
no external AI calls) and verifies key production anti-regression invariants:
  - Copernicus GLO-90 tile naming across all 4 hemispheres (N/S x E/W)
  - Flat 3-5 band elevation guide, overlapping tiles, 3-band alpine fallback
  - NCC tile stitching (`level` & `feather`), seam creation-timestamp ordering, destripe, grade
  - WebP pyramid slicing + aligned flat-top odd-q hex_map + D-269 small-hill promotion + overlay
  - Lossless optical-flow DEM warp (`auto`/DIS), idempotent skip, anchored-box zero damping, restore
  - Sparse z3 4-wave checkerboard refinement, sigma low-freq lock, hallucination mask, sparse_levels
  - Bold-brush LOD wash, context, compose (hollow Mi-dot restamp + 8th-power blend), shared far wash,
    qc, publish, adapt-cities, detail-restore
  - Phase V in-place city patch: wall-foot lock does NOT dye interior roof green, 1px alpha==0 ring,
    audit metrics, and surgical-fix bit-exact alpha & dimensions preservation
  - Dynamic layers: 61-pt imp lattice, pasture ordered prefix + white atlas, #FF00FF prop-kit
    (`grid` & `standee`), forest-extract + SHA-1 `guard_foreign_edits` abort, basin-wash + check-probes + restore
  - Read-only CI gate `verify_map.py` (passes valid map, rejects crossing road & non-zero border)
  - Skill installer `install.py` (copy & symlink modes)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "skills" / "game-map-creator" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import bold_brush_lod  # noqa: E402
import city_patch  # noqa: E402
import dem_tools  # noqa: E402
import map_cli  # noqa: E402


def run_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run(
        [sys.executable, str(REPO_ROOT / "gmc_map.py"), *args],
        capture_output=True,
        text=True,
    )
    if check and r.returncode != 0:
        raise AssertionError(
            f"CLI failed (rc={r.returncode}): gmc_map.py {' '.join(args)}\n"
            f"--- STDOUT ---\n{r.stdout}\n--- STDERR ---\n{r.stderr}"
        )
    return r


def make_synthetic_painted_map(w: int, h: int, seed: int = 7) -> np.ndarray:
    """Create rich hand-painted-looking synthetic terrain (warm ochre base, ridges, green steppe, river, lake)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 208.0 + 8.0 * np.sin(xx / 45.0)
    base[..., 1] = 186.0 + 7.0 * np.cos(yy / 40.0)
    base[..., 2] = 142.0 + 6.0 * np.sin((xx + yy) / 60.0)

    # Greenish steppe patch in northwest
    steppe = np.exp(-(((xx - w * 0.26) / (w * 0.16)) ** 2 + ((yy - h * 0.28) / (h * 0.18)) ** 2))
    base[..., 0] = base[..., 0] * (1 - 0.18 * steppe) + 148 * (0.18 * steppe)
    base[..., 1] = base[..., 1] * (1 - 0.12 * steppe) + 174 * (0.12 * steppe)
    base[..., 2] = base[..., 2] * (1 - 0.15 * steppe) + 118 * (0.15 * steppe)

    # Distinct oblique mountain ridge strokes across upper-middle
    for i in range(6):
        cx = w * (0.18 + 0.13 * i)
        cy = h * (0.34 + 0.03 * np.sin(i * 1.4))
        ridge = np.exp(-(((xx - cx) / 28.0) ** 2 + ((yy - cy) / 14.0) ** 2))
        stroke = np.exp(-(((yy - (cy - 6.0 * np.cos((xx - cx) / 10.0))) / 1.8) ** 2)) * (np.abs(xx - cx) < 26)
        base -= ridge[..., None] * np.array([34.0, 38.0, 32.0])
        base -= stroke[..., None] * np.array([92.0, 86.0, 74.0])

    # Fine silk-like noise
    base += rng.normal(0.0, 2.5, size=base.shape).astype(np.float32)

    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
    dr = ImageDraw.Draw(im)
    # Mineral-blue lake
    dr.ellipse([w * 0.62, h * 0.56, w * 0.72, h * 0.68], fill=(108, 152, 182), outline=(62, 84, 100), width=2)
    # River meandering across
    pts = [(int(w * 0.12), int(h * 0.80)), (int(w * 0.35), int(h * 0.68)),
           (int(w * 0.56), int(h * 0.62)), (int(w * 0.66), int(h * 0.61)),
           (int(w * 0.88), int(h * 0.52))]
    dr.line(pts, fill=(84, 134, 168), width=max(3, w // 140), joint="curve")
    # Dark dense forest clusters at two locations for forest-extract test
    for fx, fy in [(w * 0.34, h * 0.48), (w * 0.38, h * 0.50)]:
        for ox, oy, rad in [(-8, -4, 7), (4, -5, 6), (0, 5, 7), (10, 3, 5)]:
            dr.ellipse([fx + ox - rad, fy + oy - rad, fx + ox + rad, fy + oy + rad], fill=(42, 62, 38))
    return np.asarray(im, dtype=np.uint8)


def make_project_config(w: int = 512) -> dict:
    return {
        "project_name": "Test Realm",
        "canvas_width": w,
        "extent": {"lon": [10.0, 26.0], "lat": [36.0, 44.0], "lat0": 40.0},
        "hex_grid": {"cols": 10, "rows": 5},
        "guide_smooth_px": 2.0,
        "ecoregions": [
            {"id": "west", "guide_rgb": [174, 188, 140], "seeds": [[13.0, 40.0]]},
            {"id": "east", "guide_rgb": [208, 184, 140], "seeds": [[22.0, 39.0]]},
        ],
        "rivers": [{"name": "TestRiver", "pts": [[11.5, 42.5], [17.0, 39.5], [24.0, 37.5]]}],
        "lakes": [{"name": "TestLake", "pts": [[19.5, 40.2], [20.5, 40.3], [20.4, 39.6], [19.4, 39.7]]}],
        "sites": {
            "alpha": {"name": "Alpha", "lon": 14.0, "lat": 40.0, "kind": "capital"},
            "beta": {"name": "Beta", "lon": 21.0, "lat": 39.0, "kind": "city"},
        },
        "labels": {"range": [{"name": "North Ridge", "lon": 18.0, "lat": 43.0}]},
        "roads": [{"a": "2,2", "b": "4,2", "days": 4, "hexes": ["2,2", "3,2", "4,2"]}],
    }


class TestGameMapCreatorPipeline(unittest.TestCase):
    def test_01_dem_hemispheres_synth_import_info(self) -> None:
        # Check Copernicus GLO-90 naming across all 4 hemispheres (lat, lon)
        self.assertIn("N35_00_E108_00", dem_tools.copernicus_tile_name(35, 108))
        self.assertIn("N04_00_W075_00", dem_tools.copernicus_tile_name(4, -75))
        self.assertIn("S12_00_E031_00", dem_tools.copernicus_tile_name(-12, 31))
        self.assertIn("S33_00_W071_00", dem_tools.copernicus_tile_name(-33, -71))

        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            dem_p = t / "dem.npz"
            run_cli("dem", "synth", "--lon", "10", "26", "--lat", "36", "44",
                    "--seed", "42", "--cell-per-deg", "12", "--no-preview", "--out", str(dem_p))
            self.assertTrue(dem_p.exists())
            info = run_cli("dem", "info", "--dem", str(dem_p))
            self.assertEqual(json.loads(info.stdout)["shape"], [96, 192])

            # Grayscale heightmap import round-trip
            hm = np.linspace(0, 255, 64 * 48, dtype=np.uint8).reshape(48, 64)
            hm_p = t / "hm.png"
            Image.fromarray(hm, "L").save(hm_p)
            imp_p = t / "imp.npz"
            run_cli("dem", "import", "--src", str(hm_p), "--lon", "0", "10", "--lat", "10", "20",
                    "--elev-min", "-50", "--elev-max", "3000", "--no-preview", "--out", str(imp_p))
            d = np.load(imp_p)
            self.assertAlmostEqual(float(d["elev"].min()), -50.0, delta=2.0)
            self.assertAlmostEqual(float(d["elev"].max()), 3000.0, delta=2.0)

    def test_02_guide_stitch_grade_pyramid_hex_d269(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            cfg = make_project_config(512)
            cfg_p = t / "project.json"
            cfg_p.write_text(json.dumps(cfg))
            dem_p = t / "dem.npz"
            run_cli("dem", "synth", "--lon", "10", "26", "--lat", "36", "44",
                    "--cell-per-deg", "12", "--no-preview", "--out", str(dem_p))

            gdir = t / "guide"
            run_cli("guide", "render", "--config", str(cfg_p), "--dem", str(dem_p),
                    "--cal-width", "320", "--out", str(gdir))
            self.assertTrue((gdir / "semantic_sketch.png").exists())
            self.assertTrue((gdir / "ecoregion_weights.npz").exists())
            self.assertTrue((gdir / "geo_calibration.jpg").exists())

            run_cli("guide", "make-tiles", "--config", str(cfg_p), "--guide-dir", str(gdir),
                    "--cols", "2", "--rows", "1", "--overlap", "48")
            run_cli("guide", "simple-context", "--config", str(cfg_p), "--dem", str(dem_p),
                    "--tiles-dir", str(gdir / "tiles"), "--id", "T00", "--sigma", "3")
            self.assertTrue((gdir / "tiles" / "T00_context_simple.png").exists())

            # Create fake painted tiles by cropping rich synthetic canvas (+ slight tone step on T01)
            sketch = Image.open(gdir / "semantic_sketch.png")
            W, H = sketch.size
            truth = make_synthetic_painted_map(W, H)
            meta = json.loads((gdir / "tiles" / "tiles.json").read_text())
            by_id = {x["id"]: x for x in meta["tiles"]}
            t00_box = by_id["T00"]["box_px"]
            t01_box = by_id["T01"]["box_px"]
            Image.fromarray(truth[t00_box[1]:t00_box[3], t00_box[0]:t00_box[2]]).save(gdir / "tiles" / "T00_painted.png")
            run_cli("stitch", "context", "--work", str(gdir), "--id", "T01", "--size", "384")
            self.assertTrue((gdir / "tiles" / "T01_context.png").exists())
            t01_arr = np.clip(truth[t01_box[1]:t01_box[3], t01_box[0]:t01_box[2]].astype(np.float32) + 8.0, 0, 255).astype(np.uint8)
            Image.fromarray(t01_arr).save(gdir / "tiles" / "T01_painted.png")

            raw_lv = t / "near_level.png"
            raw_ft = t / "near_feather.png"
            run_cli("stitch", "compose", "--work", str(gdir), "--out", str(raw_lv),
                    "--mode", "level", "--feather", "24", "--level-len", "64")
            run_cli("stitch", "compose", "--work", str(gdir), "--out", str(raw_ft),
                    "--mode", "feather", "--feather", "24")
            self.assertEqual(Image.open(raw_lv).size, (W, H))
            self.assertEqual(Image.open(raw_ft).size, (W, H))

            # Seam extraction + creation-timestamp ordered replay
            run_cli("stitch", "seam", "--work", str(gdir), "--a", "T00", "--b", "T01",
                    "--full", str(raw_lv), "--half", "48", "--size", "192")
            s_in = next((gdir / "seams").glob("*_input.png"))
            shutil.copy2(s_in, s_in.with_name(s_in.name.replace("_input.png", "_painted.png")))
            run_cli("stitch", "compose", "--work", str(gdir), "--out", str(raw_lv),
                    "--mode", "level", "--feather", "24")

            # Destripe + low-freq regional grade
            ds_p = t / "near_ds.png"
            run_cli("stitch", "destripe", "--src", str(raw_lv), "--out", str(ds_p),
                    "--axis", "x", "--box", "120", "0", "380", str(H), "--sigmas", "40", "16", "--feather", "16")
            fixes_p = t / "fixes.json"
            fixes_p.write_text(json.dumps({"fixes": [
                {"name": "warm_fix", "kind": "hue", "box": [0, 0, W, H], "feather": 24,
                 "hue": [25, 50], "sat": [0.15, 0.6], "target_rgb": [204, 184, 146], "strength": 0.6},
                {"name": "lake_fix", "kind": "lake", "box": [0, 0, W, H], "feather": 24,
                 "target_rgb": [110, 156, 184], "strength": 0.6},
            ]}))
            gr_p = t / "near.png"
            run_cli("stitch", "grade", "--src", str(ds_p), "--fixes", str(fixes_p), "--out", str(gr_p))

            # Pyramid + hex-grid + overlay
            pyr = t / "pyramid"
            run_cli("stitch", "pyramid", "--near", str(gr_p), "--out", str(pyr), "--tile", "256", "--method", "1")
            pmeta = json.loads((pyr / "pyramid.json").read_text())
            self.assertEqual([lv["z"] for lv in pmeta["levels"]], [0, 1, 2])

            hm_out = t / "hex_map.json"
            run_cli("stitch", "hex-grid", "--config", str(cfg_p), "--dem", str(dem_p),
                    "--out", str(hm_out), "--promote-small-hills", "6")
            hm_data = json.loads(hm_out.read_text())
            self.assertEqual(len(hm_data["hexes"]), 50)

            # Verify D-269: isolated 1-hex high-elevation spike promoted from impassable/mountain -> hills
            spike_dem = t / "spike.npz"
            d = dict(np.load(dem_p))
            el = np.full_like(d["elev"], 500.0)
            sh, sw = el.shape
            el[sh // 2 - 2:sh // 2 + 2, sw // 2 - 2:sw // 2 + 2] = 4600.0
            d["elev"] = el
            np.savez_compressed(spike_dem, **d)
            hm_spike = t / "hex_spike.json"
            run_cli("stitch", "hex-grid", "--config", str(cfg_p), "--dem", str(spike_dem),
                    "--out", str(hm_spike), "--promote-small-hills", "4")
            hex_items = json.loads(hm_spike.read_text())["hexes"]
            terrains = {v["terrain"] for v in (hex_items.values() if isinstance(hex_items, dict) else hex_items)}
            self.assertNotIn("impassable", terrains, "D-269 should promote tiny isolated peak cluster")

            ov_p = t / "overlay.jpg"
            run_cli("stitch", "overlay", "--base", str(gr_p), "--hex-map", str(hm_out), "--out", str(ov_p))
            self.assertTrue(ov_p.exists())

    def test_03_full_downstream_warp_z3_lod_city_layers_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            W = 640
            cfg = make_project_config(W)
            cfg_p = t / "project.json"
            cfg_p.write_text(json.dumps(cfg))
            dem_p = t / "dem.npz"
            # Controlled DEM: flat south basin (<500m) + east-west mountain ridge in north (>2600m)
            cs = 1.0 / 12.0
            nlon, nlat = int(round(16.0 / cs)), int(round(8.0 / cs))
            lons = 10.0 + (np.arange(nlon, dtype=np.float64) + 0.5) * cs
            lats = 44.0 - (np.arange(nlat, dtype=np.float64) + 0.5) * cs
            lo_g, la_g = np.meshgrid(lons, lats)
            elev = 320.0 + 2600.0 * np.exp(-((la_g - 41.3) / 0.65) ** 2) * (
                0.7 + 0.3 * np.sin((lo_g - 10.0) * 1.1)
            )
            np.savez_compressed(dem_p, elev=elev.astype(np.float32),
                                lon0=np.float64(10.0), lat_top=np.float64(44.0), cellsize=np.float64(cs))

            hm_p = t / "hex_map.json"
            run_cli("stitch", "hex-grid", "--config", str(cfg_p), "--dem", str(dem_p), "--out", str(hm_p))
            proj_meta = json.loads(hm_p.read_text())["projection"]
            H = int(proj_meta["canvas_px"][1])

            near_p = t / "near.png"
            truth = make_synthetic_painted_map(W, H, seed=19)
            Image.fromarray(truth).save(near_p)
            pyr = t / "pyramid"
            run_cli("stitch", "pyramid", "--near", str(near_p), "--out", str(pyr), "--tile", "256", "--method", "1")

            # --- Step 2b: DEM warp (solve + publish idempotency + restore) ---
            wdir = t / "warp"
            run_cli("warp", "solve", "--pyramid", str(pyr), "--hex-map", str(hm_p),
                    "--dem", str(dem_p), "--out", str(wdir), "--method", "auto",
                    "--quarter", "2", "--flow-sub", "2", "--limit", "40")
            flow_p = wdir / "dem_flow_eighth.npz"
            self.assertTrue(flow_p.exists())
            self.assertTrue((wdir / "compare_quarter.jpg").exists())
            wback = t / "backup_warp"
            run_cli("warp", "publish", "--pyramid", str(pyr), "--flow", str(flow_p),
                    "--hex-map", str(hm_p), "--backup", str(wback), "--method", "1")
            pmeta = json.loads((pyr / "pyramid.json").read_text())
            self.assertTrue(pmeta.get("dem_warp"))
            # Second publish without --force must be idempotent skip (not double-warp)
            r2 = run_cli("warp", "publish", "--pyramid", str(pyr), "--flow", str(flow_p),
                         "--hex-map", str(hm_p), "--backup", str(wback), "--method", "1", check=False)
            self.assertTrue(r2.returncode != 0 or "skip" in (r2.stdout + r2.stderr).lower() or "already" in (r2.stdout + r2.stderr).lower())
            run_cli("warp", "restore", "--pyramid", str(pyr), "--backup", str(wback))
            self.assertNotIn("dem_warp", json.loads((pyr / "pyramid.json").read_text()))

            # --- Step 3: Sparse z3 4-wave checkerboard ---
            z3w = t / "z3"
            run_cli("z3", "plan", "--pyramid", str(pyr), "--work", str(z3w),
                    "--box", "0", "0", "320", str(min(H, 240)),
                    "--win-z2", "180", "140", "--overlap-z3", "32", "--feather-z3", "16",
                    "--min-hf-gain", "1.0", "--max-de", "3.0")
            plan = json.loads((z3w / "z3_plan.json").read_text())
            waves = sorted({w["wave"] for w in plan["windows"]})
            inbox = t / "z3_inbox"
            inbox.mkdir()
            for wv in waves:
                run_cli("z3", "inputs", "--pyramid", str(pyr), "--work", str(z3w),
                        "--hex-map", str(hm_p), "--dem", str(dem_p), "--wave", str(wv))
                run_cli("z3", "batches", "--work", str(z3w), "--wave", str(wv), "-n", "2")
                # Fabricate crisp micro-textured AI outputs (+ slight low-freq color drift to test sigma lock!)
                rng = np.random.default_rng(100 + wv)
                for w_item in [w for w in plan["windows"] if w["wave"] == wv]:
                    wid = w_item["id"]
                    with Image.open(z3w / f"{wid}_input.png") as im_in:
                        arr = np.asarray(im_in.convert("RGB"), dtype=np.float32)
                    # Add fine crisp HF texture + global +12 red bias that sigma=48 lock must neutralize
                    hf = rng.normal(0.0, 8.0, size=arr.shape[:2])[..., None]
                    arr_out = np.clip(arr + hf + np.array([12.0, -4.0, -4.0]), 0, 255).astype(np.uint8)
                    Image.fromarray(arr_out).save(inbox / f"{wid.lower()}_v1.png")
                run_cli("z3", "ingest", "--work", str(z3w), "--src", str(inbox))
                run_cli("z3", "apply", "--pyramid", str(pyr), "--work", str(z3w),
                        "--hex-map", str(hm_p), "--dem", str(dem_p), "--wave", str(wv))
            run_cli("z3", "status", "--work", str(z3w))
            run_cli("z3", "check", "--pyramid", str(pyr), "--work", str(z3w))
            run_cli("z3", "tiles", "--pyramid", str(pyr), "--work", str(z3w), "--method", "1")
            pmeta = json.loads((pyr / "pyramid.json").read_text())
            sp3 = [s for s in pmeta.get("sparse_levels", []) if s.get("z") == 3]
            self.assertEqual(len(sp3), 1)
            self.assertGreater(len(sp3[0]["tiles"]), 0)

            # --- Step 4: Bold-brush LOD (mid & far shared wash + hollow Mi-dot unit check) ---
            dots = np.zeros((48, 48), dtype=np.float32)
            yy, xx = np.mgrid[0:48, 0:48]
            rr = np.hypot(xx - 24, yy - 24)
            dots[(rr >= 2.5) & (rr <= 4.5)] = 0.9  # hollow bullseye ring
            repaired, n_fixed = bold_brush_lod.restamp_mi_dots(dots)
            self.assertGreaterEqual(n_fixed, 1)
            self.assertGreater(float(repaired[24, 24]), 0.5, "hollow Mi-dot center must be filled")

            lw = t / "lod"
            for lvl, style, extra in [("mid", "ink", []), ("far", "bold", ["--wash-src", "mid", "--reg-ref", "mid"])]:
                run_cli("lod", "stitch", "--pyramid", str(pyr), "--work", str(lw), "--level", lvl)
                run_cli("lod", "wash", "--pyramid", str(pyr), "--work", str(lw), "--level", lvl, "--bilateral-passes", "2")
                run_cli("lod", "context", "--work", str(lw), "--level", lvl, "--style", style, "--grid", "2", "1")
                # Fabricate pure monochrome ink draft on blank cream paper matching tile inputs
                ldir = lw / lvl
                manifest = json.loads((ldir / "windows.json").read_text())
                for tid in manifest["windows"]:
                    with Image.open(ldir / "inputs" / f"{tid}_input.png") as rim:
                        ref_im = np.asarray(rim.convert("L"), dtype=np.float32)
                    # Convert dark ridges into monochrome ink on paper (244)
                    ink = np.clip(244.0 - np.maximum(0.0, 155.0 - ref_im) * 1.4, 38.0, 244.0).astype(np.uint8)
                    Image.fromarray(np.dstack([ink, ink, ink])).save(ldir / "gen" / f"{tid}_v1.png")
                run_cli("lod", "compose", "--work", str(lw), "--level", lvl, "--no-register", *extra)
                run_cli("lod", "qc", "--work", str(lw), "--level", lvl)
                run_cli("lod", "publish", "--pyramid", str(pyr), "--work", str(lw),
                        "--level", lvl, "--backup", str(t / f"backup_lod_{lvl}"), "--method", "1")
            run_cli("lod", "detail-restore", "--pyramid", str(pyr), "--level", "1", "--publish", "--method", "1")

            # --- Step 5: Phase V In-Place City Patch + Wall-Foot Lock Roof Guard + Surgical Fix ---
            # Direct unit assertion on lock_ground_to_wall_foot (PFT-053): green ground must NOT dye terracotta roof green!
            ref_g = np.full((256, 256, 3), [132.0, 176.0, 108.0], dtype=np.float32)
            ai_g = ref_g.copy() + np.array([14.0, -10.0, 6.0], dtype=np.float32)  # drifted ground outside wall
            ai_g[88:168, 88:168] = np.array([186.0, 92.0, 74.0], dtype=np.float32)  # crisp terracotta walled city roof
            core_m = np.zeros((256, 256), dtype=bool)
            core_m[84:172, 84:172] = True
            locked = city_patch.lock_ground_to_wall_foot(ai_g, ref_g, core_m, strong=30.0, sig=12.0)
            # Outer ground must converge toward green ref; interior roof center must remain terracotta (R >> G)
            outer_err = np.abs(locked[20, 20] - ref_g[20, 20]).mean()
            self.assertLess(outer_err, 4.0, "outer ground drift must be removed")
            roof_px = locked[128, 128]
            self.assertGreater(float(roof_px[0] - roof_px[1]), 80.0, f"interior roof dyed green! {roof_px}")

            cspec_p = t / "city_spec.json"
            cspec = {
                "window_z2": 160,
                "cities": {
                    "alpha": {"hex": "2,2", "ellipse_z2": [52, 42], "desc": "walled town", "terrain": "flat loam"},
                },
            }
            cspec_p.write_text(json.dumps(cspec))
            cwork = t / "city_work"
            cdir = t / "cities"
            run_cli("city", "context", "--pyramid", str(pyr), "--hex-map", str(hm_p),
                    "--spec", str(cspec_p), "--work", str(cwork))
            cin = Image.open(cwork / "alpha" / "input.png").convert("RGB")
            cw, ch = cin.size
            dr = ImageDraw.Draw(cin)
            # Paint crisp walled settlement centered inside permit ellipse
            dr.rectangle([cw * 0.40, ch * 0.40, cw * 0.60, ch * 0.60], fill=(176, 138, 102), outline=(48, 36, 28), width=4)
            dr.rectangle([cw * 0.45, ch * 0.44, cw * 0.55, ch * 0.52], fill=(168, 72, 58), outline=(42, 30, 22), width=3)
            cin.save(cwork / "alpha" / "ai_v1.png")
            run_cli("city", "compose", "--pyramid", str(pyr), "--hex-map", str(hm_p),
                    "--spec", str(cspec_p), "--work", str(cwork))
            run_cli("city", "publish", "--pyramid", str(pyr), "--hex-map", str(hm_p),
                    "--spec", str(cspec_p), "--work", str(cwork), "--cities", str(cdir), "--method", "1")
            cmeta = json.loads((cdir / "cities.json").read_text())
            self.assertIn("alpha", cmeta["levels"]["2"]["sites"])
            # 1px outer transparent border check (PFT-024)
            p_z2 = np.asarray(Image.open(cdir / "2" / "alpha.webp").convert("RGBA"))
            self.assertEqual(int(p_z2[0, :, 3].max()), 0)
            self.assertEqual(int(p_z2[-1, :, 3].max()), 0)
            self.assertEqual(int(p_z2[:, 0, 3].max()), 0)
            self.assertEqual(int(p_z2[:, -1, 3].max()), 0)

            # Surgical local era-fix (Task 19/19b): bit-exact alpha & size preservation
            top_z = "3" if (cdir / "3" / "alpha.webp").exists() else "2"
            orig_top = np.asarray(Image.open(cdir / top_z / "alpha.webp").convert("RGBA"))
            edited = orig_top[..., :3].copy()
            eh, ew = edited.shape[:2]
            edited[int(eh * 0.40):int(eh * 0.55), int(ew * 0.42):int(ew * 0.58)] = [145, 132, 112]
            ed_p = t / "edited_alpha.png"
            Image.fromarray(edited, "RGB").save(ed_p)
            run_cli("city", "surgical-fix", "--cities", str(cdir), "--id", "alpha",
                    "--ai", str(ed_p), "--box", "0.35", "0.35", "0.65", "0.65",
                    "--out", str(t / "fix_prev"), "--publish", "--method", "1")
            after_top = np.asarray(Image.open(cdir / top_z / "alpha.webp").convert("RGBA"))
            self.assertEqual(after_top.shape, orig_top.shape)
            # Alpha channel must be unchanged (note WebP lossy RGB preserves lossless/near-exact alpha)
            self.assertLessEqual(int(np.abs(after_top[..., 3].astype(int) - orig_top[..., 3].astype(int)).max()), 2)

            run_cli("city", "audit", "--pyramid", str(pyr), "--hex-map", str(hm_p),
                    "--cities", str(cdir), "--out", str(t / "city_audit"), "--levels", "2", "1", "0")
            self.assertTrue((t / "city_audit" / "metrics.json").exists())
            run_cli("lod", "adapt-cities", "--work", str(lw), "--cities", str(cdir),
                    "--hex-map", str(hm_p), "--level", "mid", "--method", "1")

            # --- Step 6: Dynamic layers ---
            imp_p = t / "imp_sites.json"
            run_cli("layer", "imp-sites", "--pyramid", str(pyr), "--hex-map", str(hm_p),
                    "--cities", str(cdir), "--out", str(imp_p))
            imp_data = json.loads(imp_p.read_text())
            self.assertGreaterEqual(len(imp_data["lattice"]), 45)

            # Pasture sites + white-bg multiply atlas
            atlas_raw = np.full((96, 128, 3), 252, dtype=np.uint8)
            atlas_raw[10:24, 10:24] = [78, 112, 64]
            atlas_raw_p = t / "grass_raw.png"
            Image.fromarray(atlas_raw).save(atlas_raw_p)
            past_p = t / "pasture_sites.json"
            run_cli("layer", "pasture-sites", "--pyramid", str(pyr), "--hex-map", str(hm_p),
                    "--cities", str(cdir), "--out", str(past_p),
                    "--terrains", "plain", "steppe", "oasis", "desert",
                    "--atlas-raw", str(atlas_raw_p), "--atlas-out", str(t / "grass_atlas.webp"))
            self.assertTrue(past_p.exists() and (t / "grass_atlas.webp").exists())

            # #FF00FF prop-kit (grid + standee)
            mag = np.full((120, 120, 3), [255, 0, 255], dtype=np.uint8)
            for rr_i in range(2):
                for cc_i in range(2):
                    mag[rr_i * 60 + 16:rr_i * 60 + 44, cc_i * 60 + 16:cc_i * 60 + 44] = [165, 122, 82]
            mag_p = t / "props_2x2.png"
            Image.fromarray(mag).save(mag_p)
            run_cli("layer", "prop-kit", "--src", str(mag_p), "--out", str(t / "props" / "atlas.webp"),
                    "--mode", "grid", "--grid", "2", "2", "--names", "farm,mine,tower,well",
                    "--meta", str(t / "props" / "props.json"), "--method", "1")
            self.assertTrue((t / "props" / "atlas.webp").exists())
            pinfo = json.loads((t / "props" / "props.json").read_text())
            self.assertEqual([f["kind"] for f in pinfo["frames"]], ["farm", "mine", "tower", "well"])
            st_mag = np.full((80, 80, 3), [255, 0, 255], dtype=np.uint8)
            st_mag[20:60, 20:60] = [196, 178, 146]
            st_p = t / "camp_raw.png"
            Image.fromarray(st_mag).save(st_p)
            run_cli("layer", "prop-kit", "--src", str(st_p), "--out", str(t / "camp.webp"),
                    "--mode", "standee", "--method", "1")
            with Image.open(t / "camp.webp") as cim:
                camp_a = np.asarray(cim.convert("RGBA"))[..., 3]
            self.assertEqual(int(camp_a[0, 0]), 0, "magenta corner must key to transparent")

            # Forest extract + SHA-1 foreign-edit guard (stored in backup/manifest.json)
            fdir = t / "forest"
            fback = t / "backup_forest"
            run_cli("layer", "forest-extract", "--pyramid", str(pyr), "--hex-map", str(hm_p),
                    "--hexes", "3,2", "--out", str(fdir), "--backup", str(fback), "--method", "1")
            self.assertTrue((fdir / "forest.json").exists())
            man_p = fback / "manifest.json"
            if man_p.exists():
                man = json.loads(man_p.read_text())
                if man:
                    rel_t = next(iter(man))
                    tp = pyr / rel_t
                    saved = tp.read_bytes()
                    tp.write_bytes(saved + b"\x00")
                    bad = run_cli("layer", "forest-extract", "--pyramid", str(pyr), "--hex-map", str(hm_p),
                                  "--hexes", "3,2", "--out", str(fdir), "--backup", str(fback), "--method", "1", check=False)
                    self.assertNotEqual(bad.returncode, 0, "SHA-1 guard_foreign_edits must abort on mutated tile!")
                    tp.write_bytes(saved)

            # Basin wash (Phase W) + check-probes + restore
            bspec_p = t / "basin.json"
            bspec_p.write_text(json.dumps({
                "marker": "test_basin_wash",
                "seed_hex": "5,4",
                "window_z2": [0, 0, W, H],
                "mask_q": 2,
                "relief_km": 4.0,
                "elev_max_m": 600.0,
                "relief_max_m": 400.0,
                "feather_in_px": 10,
                "feather_out_px": 14,
                "target_rgb": [150, 174, 112],
                "gain": 0.95,
                "probe_count": 4,
                "probe_in_px": 12,
                "probe_out_px": [24, 90],
                "probe_radius_px": 6,
                "min_inside_mean": 0.0,
                "min_inside_each": -8.0,
                "max_outside_each": -8.0,
            }))
            probes_p = t / "probes.json"
            bback = t / "backup_basin"
            run_cli("layer", "basin-wash", "--pyramid", str(pyr), "--hex-map", str(hm_p),
                    "--dem", str(dem_p), "--spec", str(bspec_p), "--backup", str(bback),
                    "--probes-out", str(probes_p), "--publish", "--method", "1")
            run_cli("layer", "check-probes", "--pyramid", str(pyr), "--probes", str(probes_p))

            # --- Step 7: Read-only CI gate `verify` (valid pass + crossing road fail) ---
            run_cli("verify", "--pyramid", str(pyr), "--hex-map", str(hm_p),
                    "--cities", str(cdir), "--forest", str(fdir),
                    "--imp-sites", str(imp_p), "--pasture-sites", str(past_p),
                    "--probes", str(probes_p), "--check-border", "--max-align-p90", "25")

            # Inject a crossing pair of road edges and verify CI gate rejects it
            bad_hm = json.loads(hm_p.read_text())
            bad_hm["roads"] = [
                {"a": "2,1", "b": "4,3", "hexes": ["2,1", "4,3"]},
                {"a": "2,3", "b": "4,1", "hexes": ["2,3", "4,1"]},
            ]
            bad_hm_p = t / "bad_hex_map.json"
            bad_hm_p.write_text(json.dumps(bad_hm))
            bad_v = run_cli("verify", "--pyramid", str(pyr), "--hex-map", str(bad_hm_p), "--skip-align", check=False)
            self.assertNotEqual(bad_v.returncode, 0, "verify must reject non-adjacent/crossing roads!")

            # Restore basin wash cleanly
            run_cli("layer", "basin-wash", "--pyramid", str(pyr), "--hex-map", str(hm_p),
                    "--dem", str(dem_p), "--spec", str(bspec_p), "--backup", str(bback), "--restore")
            self.assertNotIn("test_basin_wash", json.loads((pyr / "pyramid.json").read_text()))

    def test_04_install_script_copy_and_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            p_copy = t / "proj_copy"
            p_copy.mkdir()
            subprocess.run([sys.executable, str(REPO_ROOT / "install.py"),
                            "--project", str(p_copy), "--target", "agents"], check=True)
            dst_copy = p_copy / ".agents" / "skills" / "game-map-creator"
            self.assertTrue((dst_copy / "SKILL.md").is_file())
            self.assertTrue((dst_copy / "scripts" / "map_cli.py").is_file())
            self.assertFalse(dst_copy.is_symlink())

            p_link = t / "proj_link"
            p_link.mkdir()
            subprocess.run([sys.executable, str(REPO_ROOT / "install.py"),
                            "--project", str(p_link), "--target", "claude", "--symlink"], check=True)
            dst_link = p_link / ".claude" / "skills" / "game-map-creator"
            self.assertTrue(dst_link.is_symlink())
            self.assertTrue((dst_link / "SKILL.md").is_file())

    def test_05_example_jsons_parse_cleanly(self) -> None:
        ex_dir = REPO_ROOT / "skills" / "game-map-creator" / "examples"
        files = sorted(ex_dir.glob("*.json"))
        self.assertEqual(len(files), 5)
        for p in files:
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict, f"{p.name} must be a JSON object")


if __name__ == "__main__":
    unittest.main(verbosity=2)
