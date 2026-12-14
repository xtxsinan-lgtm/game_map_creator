#!/usr/bin/env python3
"""Unified CLI for the `game-map-creator` 2D painted strategic map production pipeline.

Commands:
  dem      Fetch real Copernicus GLO-90 DEM (zero tifffile) or synthesize fantasy DEM
  guide    Render flat 3-5 band elevation guide & slice overlapping AI tiles
  stitch   Neighbor context, NCC compose, seam windows, destripe, grade, pyramid, hex-grid
  warp     Lossless optical-flow DEM alignment across z0-z3 in pixel register
  z3       Sparse z3 4-wave checkerboard 2x micro-detail refinement pipeline
  lod      Constant-screen-brush-width Mid/Far monochrome ink x bilateral wash LOD
  city     In-place settled city repaint (wall-foot color lock), surgical era-fix, blend audit
  layer    61-pt lattice imp-sites, hue-gated pasture tufts, magenta prop kits, forest extract, basin wash
  carto    Province ID picking maps, Pole-of-Inaccessibility labels, tile edge guttering & CVD palette audit
  verify   Read-only CI gate (pyramid tiles, FFT cross-level alignment, roads, probes)
  preview  Launch a local no-cache HTTP server for interactive map pyramid inspection
"""
from __future__ import annotations

import argparse
import functools
import http.server
import os
import shutil
import sys
from pathlib import Path
from typing import Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bold_brush_lod  # noqa: E402
import carto_tools  # noqa: E402
import city_patch  # noqa: E402
import dem_tools  # noqa: E402
import dem_warp  # noqa: E402
import dynamic_layers  # noqa: E402
import geo_guide  # noqa: E402
import tile_stitch  # noqa: E402
import verify_map  # noqa: E402
import z3_refine  # noqa: E402


class _NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        super().end_headers()


def _cmd_preview(a: argparse.Namespace) -> None:
    root = Path(a.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    tmpl = SKILL_DIR / "templates" / "preview_viewer.html"
    dst = root / "preview_viewer.html"
    if a.copy_viewer or not dst.exists():
        shutil.copy2(tmpl, dst)
    handler = functools.partial(_NoCacheHandler, directory=str(root))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", int(a.port)), handler)
    url = f"http://127.0.0.1:{a.port}/preview_viewer.html?pyramid={a.pyramid}"
    if a.hex_map:
        url += f"&hexmap={a.hex_map}"
    if a.cities:
        url += f"&cities={a.cities}"
    print(f"Serving {root} (no-cache) at:\n  {url}\nPress Ctrl-C to stop.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        srv.server_close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="gmc_map", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    dem_tools.build_parser(sub)
    geo_guide.build_parser(sub)
    tile_stitch.build_parser(sub)
    dem_warp.build_parser(sub)
    z3_refine.build_parser(sub)
    bold_brush_lod.build_parser(sub)
    city_patch.build_parser(sub)
    dynamic_layers.build_parser(sub)
    carto_tools.build_parser(sub)
    verify_map.build_parser(sub)

    pv = sub.add_parser("preview", help="Serve interactive z0-z3 offline map pyramid inspector")
    pv.add_argument("--root", default=".", help="Directory containing pyramid/, hex_map.json, cities/")
    pv.add_argument("--port", type=int, default=8780)
    pv.add_argument("--pyramid", default="pyramid")
    pv.add_argument("--hex-map", default="")
    pv.add_argument("--cities", default="")
    pv.add_argument("--copy-viewer", action="store_true", help="Overwrite preview_viewer.html from template")
    pv.set_defaults(fn=_cmd_preview)
    return ap


def main(argv: Optional[list] = None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
