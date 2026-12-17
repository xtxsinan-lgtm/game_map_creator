# Game Map Creator

A complete, theme-agnostic **AI Agent Skill + Python CLI Toolchain + Zero-Dep Canvas 2D ES Runtime + Interactive HTML Inspector** for building production **2D hand-painted strategic world maps** (`z0–z3` WebP tile pyramids, real-Earth or synthetic fantasy DEM guides, optical-flow alignment, constant-screen-brush LODs, zero-halo in-place city patches, dynamic hex layers, animated cloud fog / scroll wash / camp transitions, and automated CI verification) with **near first-try success**.

Distilled from **23 production phases (`A → W` + Tasks `18/19/19b`) across ~197 commits** on a full 2D historical 4X strategy game (`9682×4381` canonical `z2`, `19364×8762` sparse `z3`, `72×28` flat-top `odd-q` hexes, `39` settlements, constant-brush `z1`/`z0` LODs, removable forests, offline hex probes) — generalized so any new game (historical, medieval, fantasy watercolor, ukiyo-e, retro sci-fi atlas) skips every early dead end from Day 1.

> **中文简介**：开箱即用的跨题材 **2D 彩绘战略大地图生产 Skill 与完整工具链**。内置真实地球 Copernicus GLO-90 DEM 拉取（零 `tifffile`/`GDAL`）与架空奇幻 DEM 合成、平涂色带底图引导、NCC 拼接与去条纹调色、无损光流 DEM 对齐、稀疏 `z3` 四色棋盘格 2× 超分、等屏笔宽纯水墨×双边底色 `z1`/`z0` LOD、零光晕原地城池重绘（墙脚止步锁色）与局部 ECC 考据手术修复、动态地块探针/牧草/可砍伐森林/盆地着色、Canvas 2D 零依赖运行时（含漂移云雾、卷轴墨韵过渡、行帐拔营/扎营单次动画播放器）以及只读 CI 门禁。

## Why This Pipeline Works

| Failure Mode in Naive AI Map Workflows | How `game_map_creator` Solves It |
| :--- | :--- |
| Plastic satellite-like 3D mountains | **Flat 3–5 band `semantic_sketch.png`** (`guide render`, zero hillshade) + Five Do-Not-Paints |
| AI tiles drift 1–5% & show harsh vertical seams | **NCC scale+shift registration** (`stitch compose --mode level`), linear edge stretch, timestamp-ordered center-50% seams & background-only `destripe` |
| Serial 72-window AI restyle drifts tone & stalls | Replaced by **low-freq regional grading** (`stitch grade`), **DEM optical-flow warp** (`warp`), and **sparse `z3` 4-wave checkerboard** (`z3`) |
| Oblique painted peaks sit ~1 hex off real DEM | **Strain-capped variational optical flow** (`dem_warp.py`, `skimage` TV-L1 or built-in `cv2.DISOpticalFlow`) synced across `z0–z3` with anchored-box zero damping |
| Shrinking `z2` makes `z1`/`z0` strokes thin & muddy | **Constant-screen-brush LOD** (`bold_brush_lod.py`): Telea de-ink + 5× bilateral `wash_base` (shared `z1→z0`, zero k-means blotches!) × AI pure monochrome ink draft (`4–6 px` / `7–10 px`) |
| `#FF00FF` city stickers have hard halos & double rivers | **Phase V in-place painting** (`city_patch.py`): clean window → outer-ring reg → **`lock_ground_to_wall_foot`** (never dyes roofs green!) → hysteresis cutout → 0-ΔE per-level composite + 1 px transparent ring |
| Fixing 1 anachronistic motif re-cuts city alpha | **`city surgical-fix`**: ECC-affine local RGB-only swap across `z3→z0`, bit-exact alpha/size/anchors |
| Later LOD rebuild wipes regional basin color | **`layer basin-wash --probes-out`** emits farthest-point inside/outside pixel regression probes (`PFT-066`) |
| Sparse `z3` causes 404 storms on zoom | **`sparse_levels` whitelist** in `pyramid.json`; `PaintedMapPyramid` gracefully falls back to `z2` |
| Missing libraries across machines | Eliminated `tifffile`, `skia-python`, `shapely`, `GDAL`, `cwebp`, `node` — needs only **4 pip packages** |

## Quickstart

### 1. Install Dependencies (Python 3.9+, Only 4 Core Packages)

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Core packages: `numpy>=1.24`, `pillow>=10.0`, `scipy>=1.10`, `opencv-python>=4.8`.
Optional extras: `scikit-image` (TV-L1 optical flow; otherwise auto-falls back to `cv2.DISOpticalFlow`), `pyshp` (for `.shp` shapefiles; GeoJSON & inline JSON work with zero extras). System `curl` is only needed for `dem fetch`.

### 2. Install as a Self-Contained Agent Skill

```sh
# Copy into a target game repo (.agents/skills/game-map-creator)
python3 install.py --project /path/to/your-game

# Or symlink so repo updates propagate automatically
python3 install.py --project /path/to/your-game --symlink

# Supports --target agents | claude | cursor, or global install:
python3 install.py --global --symlink
```

Everything required by an AI agent (`SKILL.md`, all Python scripts, Canvas 2D ES runtime, HTML viewer, example configs, and reference docs) lives inside [`skills/game-map-creator/`](skills/game-map-creator/).

### 3. End-to-End Pipeline Flow

```mermaid
flowchart LR
    S0["0. Style Charter<br/>& project.json"] --> S1["1. DEM Fetch/Synth<br/>& Flat-Band Guide"]
    S1 --> S2["2. z2 AI Tiles,<br/>NCC Stitch & Grade"]
    S2 --> S2B["2b. DEM Optical-Flow<br/>Warp (z0-z3)"]
    S2B --> S3["3. Sparse z3 (2x)<br/>4-Wave Checkerboard"]
    S3 --> S4["4. Constant-Brush LOD<br/>Ink x Bilateral Wash"]
    S4 --> S5["5. In-Place Cities<br/>(Wall-Foot Lock)"]
    S5 --> S6["6. Dynamic Layers<br/>& Basin Wash"]
    S6 --> S7["7. CI Verify Gate<br/>& HTML Preview"]
```

Use the unified CLI entry point:

```sh
python3 gmc_map.py --help
python3 gmc_map.py dem synth --lon 10 34 --lat 36 48 --seed 42 --out work/dem.npz
python3 gmc_map.py guide render --config skills/game-map-creator/examples/project_fantasy_minimal.json --dem work/dem.npz --out work/guide
python3 gmc_map.py preview --root . --pyramid assets/pyramid --port 8780
```

### 4. Run Automated Verification Suites

```sh
# Full synthetic Python E2E suite covering all 10 scripts & subcommands + install.py
python3 -m unittest discover -s tests -v

# Zero-dependency JS runtime ES module tests (macOS JavaScriptCore or Node.js)
/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc -m tests/test_runtime.js
```

## Cross-Machine Audit Highlights

Full forensic details live in [`skills/game-map-creator/references/missing_tools_audit.md`](skills/game-map-creator/references/missing_tools_audit.md):

- Identified all 19 commits authored on the secondary machine (`xtxsinannor-ctrl`, incl. `fetch_dem.py`, TV-L1 warp, Skia cities, Phases R/S/T) and missing `.venv` packages (`tifffile`, `imagecodecs`, `skia-python`, `shapely`, plus omitted `scikit-image`, `pyshp`, `opencv-python`).
- Removed hard dependencies on `tifffile`, `skia-python`, and `shapely`; made `scikit-image` and `pyshp` optional with clean built-in fallbacks (`cv2.DISOpticalFlow`, pure-Python GeoJSON).
- Recovered & promoted previously untracked local helper workflows (`round.sh`, Task 18 nomad standees, Task 19/19b surgical ECC RGB-only stupa removal) into first-class CLI commands.
- Kept the entire pipeline **100% AI-model agnostic** — drop images from Antigravity `image-generator`, Gemini, GPT Image, Flux, ComfyUI, or human artists into the working folder.

## Repository Layout

```text
game_map_creator/
├── gmc_map.py                                 # Root CLI wrapper -> scripts/map_cli.py
├── install.py                                 # Skill installer (copy/symlink, project/global)
├── requirements.txt                           # 4 core pip dependencies (+ optional notes)
├── pyproject.toml                             # Package metadata
├── skills/game-map-creator/                   # Self-contained installable Agent Skill
│   ├── SKILL.md                               # Master 8-step runbook & 7 anti-rework red lines
│   ├── scripts/
│   │   ├── map_cli.py                         # Unified CLI dispatcher + no-cache preview server
│   │   ├── _img.py                            # Atomic I/O, SHA-1 guard, color, FFT, NCC, HexProjection, TileStore
│   │   ├── dem_tools.py                       # Copernicus GLO-90 fetcher (curl+PIL), fantasy fBm synth, import
│   │   ├── geo_guide.py                       # Flat 3-5 band sketch, ecoregion weights, overlapping tiles
│   │   ├── tile_stitch.py                     # Context, NCC compose, seams, destripe, grade, pyramid, hex-grid
│   │   ├── dem_warp.py                        # Strain-capped optical-flow warp (TV-L1 / DIS / Farneback)
│   │   ├── z3_refine.py                       # Sparse z3 4-wave checkerboard 2x micro-detail pipeline
│   │   ├── bold_brush_lod.py                  # Telea+bilateral wash x monochrome ink z1/z0 LOD
│   │   ├── city_patch.py                      # In-place Phase V cities, wall-foot lock, surgical-fix, audit
│   │   ├── dynamic_layers.py                  # 61-pt imp probes, pasture tufts, #FF00FF props, forests, basin wash
│   │   └── verify_map.py                      # Read-only CI gate (tiles, FFT align, borders, roads, probes)
│   ├── runtime/                               # Zero-dependency Canvas 2D ES modules
│   │   ├── painted_map_pyramid.js             # Multi-level WebP pyramid, sparse whitelist, async img.decode() + frame-yielding decode
│   │   ├── roads_renderer.js                  # Traffic-weighted roads w/ safe-disc capsule contraction
│   │   ├── site_layout.js                     # Offline 61-pt lattice decoder & stable-prefix pasture tufts
│   │   ├── territory_borders.js               # Odd-q outer contour extractor w/ signed-area winding guard
│   │   ├── scroll_paper_view.js               # Single analytic Logistic ink-wash overview blend
│   │   ├── cloud_fog_deck.js                  # Animated 2.5:1 drifting cloud deck + D-469 smooth feathered 4-tier fog washes
│   │   ├── map_label_scale.js                 # Unified S0-S3 label zoom scaling, min-legibility culling, far-scroll strip & unit fade
│   │   └── camp_transition.js                 # One-shot camp pack/unpack sprite-strip player
│   ├── templates/preview_viewer.html          # Standalone pan/zoom z0-z3 & candidate inspector
│   ├── examples/                              # Fantasy & Xiyu starter configs, city/grade/basin specs
│   └── references/                            # Phases A->W history, missing-tools audit, prompt cookbook, runtime docs
└── tests/
    ├── test_pipeline.py                       # End-to-end synthetic Python unittest suite
    ├── test_carto_tools.py                    # Province ID map, Pole-of-Inaccessibility, gutter & CVD tests
    ├── test_runtime.js                        # Headless ES module test suite (JSC / Node)
    └── test_runtime_js.py                     # Pytest wrapper executing test_runtime.js & skill contract checks
```

## Sibling Creator Toolkits

| Repo | Responsibility |
| :--- | :--- |
| **`game_map_creator`** *(this repo)* | 2D hand-painted strategic world maps (`z0–z3`), DEM alignment, fixed cities, roads, borders, drifting cloud fog & camp transition playback |
| `game_sprite_animation_creator` | Animated 2D map tokens (8-clip FSM), combat units, dual-keyframe camp pack/unpack AI-video morph strips & SSOT unit cards |
| `game_city_landscape_creator` | Interior full-screen city panorama & architectural landscape screens |
| `game_music_creator` | Adaptive game BGM & foley SFX production |
