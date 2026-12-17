---
name: game-map-creator
description: Builds production 2D hand-painted strategic game world maps (z0-z3 multi-resolution WebP pyramids, real Copernicus GLO-90 or synthetic fantasy DEM guides, optical-flow DEM alignment, sparse z3 2x checkerboard refinement, constant-screen-brush monochrome-ink x bilateral-wash LOD, zero-halo in-place city patches with wall-foot color lock, surgical local era-fixes, dynamic hex layers, CI verification gates, and Canvas 2D ES runtime modules). Use when creating, repainting, upscaling, aligning, patching, or auditing a 2D hex/strategy world map in any genre (historical, fantasy, watercolor, ukiyo-e, sci-fi atlas).
---

# Game Map Creator — 2D Painted Strategic World Map Runbook

> **Pipeline Repo**: `game_map_creator`
> - **Sync-before-use**: Sync from upstream `game_map_creator` (or install via `install.py --symlink`) before running map production or updating Canvas 2D map runtime modules in any downstream game repo.
> - **Upstream-only iteration**: All generic pipeline upgrades, CLI/QA fixes, Canvas 2D runtime rendering/visibility helpers, and cartographic tools MUST land in `game_map_creator` first — never fork ad-hoc copies in downstream game repos.

Complete, genre-agnostic, **AI-backend-agnostic** workflow distilled from 23 production phases (`A→W` + Tasks `18/19/19b` + runtime visibility/readability passes `D-463/D-465/D-469`) across ~200+ commits. Uses only **4 core Python packages** (`numpy`, `pillow`, `scipy`, `opencv-python`) — zero `tifffile`, `GDAL`, `skia-python`, `shapely`, or `scikit-image` required (`scikit-image` TV-L1 and `pyshp` remain optional drop-in enhancers).

> **Scope note:** This skill builds the **2D world map** plus animated map layers (drifting cloud fog, zoom/scroll ink-wash morph, banner anchors, one-shot camp pack/unpack transition player). For AI-video **character/unit sprite sheets** and dual-keyframe camp morph video generation, use sibling `game-sprite-animation-creator`; for **interior city panorama screens**, use sibling `game-city-landscape-creator`.

## Core Axiom: Three-Way Separation of Powers

1. **Position, projection & low-frequency color** → **Deterministic code** (DEM flat bands, NCC stitch, optical-flow warp, bilateral wash, `σ` color lock).
2. **Local brushwork & architecture** → **In-context AI** painting on a **clean patch-free map window** (for `z2`, `z3`, fixed cities) or **pure monochrome ink on blank paper** (for `z1`/`z0` LOD).
3. **Cutout, multi-level propagation & anti-regression** → **Differential math + automated CI gates** (wall-foot lock, hysteresis mask, cross-level FFT phase correlation, pixel probes).

---

## 7 Anti-Rework Red Lines (Never Violate)

1. **NEVER feed a 3D hillshaded DEM to the AI.** Use flat 3–5 band `semantic_sketch.png` only (`guide render`); hillshading makes AI render plastic satellite relief.
2. **NEVER omit the "Five Do-Not-Paints"** on basemap prompts: no text/labels, no hex grid, no borders/frames, no buildings/cities/roads, no people/animals.
3. **NEVER run a serial 72-window full-map AI restyle** (Phase O failed at 45/72 from tone drift, blocked mountain passes, and `503` outages). Use low-freq `stitch grade`, `dem_warp`, or `lod` instead.
4. **NEVER paint fixed cities on `#FF00FF` chroma-key backgrounds.** Isolated stickers produce cel edges and "double rivers". Always paint fixed cities **in place** on clean `z3`/`z2` ground (`city context`). Reserve `#FF00FF` strictly for relocatable camps and micro-props (`layer prop-kit`).
5. **NEVER run low-frequency `lock_ground` across the interior of a painted city** (`PFT-053`). Stop strictly at the outer wall foot (`lock_ground_to_wall_foot`), or roofs dye green / bleach white.
6. **NEVER use k-means posterization for `z1`/`z0` color washes.** It produces camouflage blotches. Use Telea de-ink + 5-pass bilateral filter (`lod wash`), and share `z1`'s wash into `z0` (`--wash-src mid`).
7. **NEVER overwrite published tiles without backup + markers / SHA-1 guards**, and pace external image-generator calls sequentially (concurrent `≥ 2` often triggers `429`/`503` quota cooldowns).

---

## One-Shot 8-Step Production SOP

Invoke the bundled CLI via `python3 scripts/map_cli.py <cmd> ...` (relative to this skill directory) or root `python3 gmc_map.py <cmd> ...`. Prompt text for every AI step lives in [`references/prompt_cookbook.md`](references/prompt_cookbook.md).

### Step 0 — Style Charter & Project Config
- Pick/author 1 `project.json` (start from [`examples/project_fantasy_minimal.json`](examples/project_fantasy_minimal.json) or [`examples/xiyu_silk_road_config.json`](examples/xiyu_silk_road_config.json)).
- Lock a **7:2:1 palette** (70% muted ground, 20% secondary relief/flora, 10% hero accents) and **1 concept reference image per ecoregion**.
- Write an **anti-anachronism checklist** (roofs, walls, forbidden religious/era motifs) before painting any settlement.

### Step 1 — DEM Heightmap & Flat-Band Guide
```sh
# Real Earth (AWS Copernicus GLO-90, all 4 hemispheres, curl + Pillow — no tifffile):
python3 scripts/map_cli.py dem fetch --lon 66 109 --lat 34 49 --out cache/dem.npz
# OR Fictional / Fantasy world (deterministic fBm + tectonic ridges):
python3 scripts/map_cli.py dem synth --lon 10 34 --lat 36 48 --seed 42 --out cache/dem.npz
# OR Import existing 8/16-bit heightmap PNG/TIFF:
python3 scripts/map_cli.py dem import --src heightmap.png --lon 10 34 --lat 36 48 --elev-min -100 --elev-max 5200 --out cache/dem.npz

# Render flat 3-5 band semantic_sketch.png (AI input) + geo_calibration.jpg (human ref only!)
python3 scripts/map_cli.py guide render --config project.json --dem cache/dem.npz --out work/guide
python3 scripts/map_cli.py guide make-tiles --config project.json --guide-dir work/guide --cols 4 --rows 3 --overlap 256
# Optional: for very noisy alpine zones, collapse a single tile to 3 smoothed bands:
python3 scripts/map_cli.py guide simple-context --config project.json --dem cache/dem.npz --tiles-dir work/guide/tiles --id T00
```

### Step 2 — Base Map (`z2`) Assembly, Grading & Pyramid
Paint the central seed tile first (e.g. `T11` or `T21`), save as `work/guide/tiles/T11_painted.png`, then radiate outward using already-painted neighbors as locked context:
```sh
python3 scripts/map_cli.py stitch context --work work/guide --id T12 --size 1536
# ... generate AI image for each tile -> T12_painted.png ...
python3 scripts/map_cli.py stitch compose --work work/guide --out work/near_raw.png --mode level

# Heal any visible seam (center-50% AI patch, applied in creation-timestamp order):
python3 scripts/map_cli.py stitch seam --work work/guide --a T11 --b T12 --half 768 --core 0.5 --size 1536
# Algorithmic background-only destripe + low-freq regional hue/lake grading:
python3 scripts/map_cli.py stitch destripe --src work/near_raw.png --out work/near_ds.png --axis x --box 1200 0 1800 4096 --sigmas 160 50 25
python3 scripts/map_cli.py stitch grade --src work/near_ds.png --fixes examples/grade_fixes_example.json --out work/near.png

# Slice initial z0/z1/z2 WebP pyramid + aligned flat-top odd-q hex_map.json (w/ D-269 small-hill promotion)
python3 scripts/map_cli.py stitch pyramid --near work/near.png --out assets/pyramid --tile 1024
python3 scripts/map_cli.py stitch hex-grid --config project.json --dem cache/dem.npz --out data/hex_map.json
python3 scripts/map_cli.py stitch overlay --base work/near.png --hex-map data/hex_map.json --out work/hex_overlay.jpg
```

### Step 2b — Lossless DEM Optical-Flow Alignment *(when oblique AI peaks drift ~1 hex)*
Uses `skimage` TV-L1 if installed, otherwise `cv2.DISOpticalFlow` (`--method auto`). Always preserves pixel register across `z0–z3` and zero-damps anchored regions:
```sh
python3 scripts/map_cli.py warp solve --pyramid assets/pyramid --hex-map data/hex_map.json --dem cache/dem.npz --out work/warp --method auto
# Inspect work/warp/compare_quarter.jpg (magenta DEM contour check), then publish atomically:
python3 scripts/map_cli.py warp publish --pyramid assets/pyramid --flow work/warp/dem_flow_eighth.npz --hex-map data/hex_map.json --backup work/backup_pre_warp
# Roll back anytime:
python3 scripts/map_cli.py warp restore --pyramid assets/pyramid --backup work/backup_pre_warp
```

### Step 3 — Sparse `z3` (2×) 4-Wave Checkerboard Refinement *(Optional HiDPI)*
Refines only playable/high-interest regions (no giant uncompressed full canvas). Waves `(col & 1, row & 1)` are disjoint for safe batching; later waves inherit finalized margins:
```sh
python3 scripts/map_cli.py z3 plan --pyramid assets/pyramid --work work/z3
python3 scripts/map_cli.py z3 inputs --pyramid assets/pyramid --work work/z3 --dem cache/dem.npz --hex-map data/hex_map.json --wave 0
python3 scripts/map_cli.py z3 batches --work work/z3 --wave 0
# ... run AI generator per window prompt -> drop outputs in work/z3/inbox/ ...
python3 scripts/map_cli.py z3 ingest --work work/z3 --src work/z3/inbox
python3 scripts/map_cli.py z3 apply --pyramid assets/pyramid --work work/z3 --wave 0
# Repeat waves 1, 2, 3. Check hard gates (NCC>=0.80, hf_gain>=2.5x, dE<=1.0, reject<=6%):
python3 scripts/map_cli.py z3 check --pyramid assets/pyramid --work work/z3
python3 scripts/map_cli.py z3 tiles --pyramid assets/pyramid --work work/z3
```

### Step 4 — Constant-Screen-Brush Mid (`z1`) & Far (`z0`) LOD
`"Same brush across 3 scales — fewer strokes, NOT thinner lines."` Color comes from Telea de-ink + 5× bilateral `wash_base.png`; AI paints **pure monochrome ink on blank paper**:
```sh
python3 scripts/map_cli.py lod stitch --pyramid assets/pyramid --work work/lod --level mid
python3 scripts/map_cli.py lod wash --pyramid assets/pyramid --work work/lod --level mid
python3 scripts/map_cli.py lod context --work work/lod --level mid --style ink
# ... AI draws pure monochrome ink (4-6 px for mid/z1; 7-10 px bold for far/z0) ...
python3 scripts/map_cli.py lod compose --work work/lod --level mid
python3 scripts/map_cli.py lod qc --work work/lod --level mid
python3 scripts/map_cli.py lod publish --pyramid assets/pyramid --work work/lod --level mid --backup work/backup_lod
# For far (z0), reuse mid (z1) wash via `--wash-src mid` for zero color shift between zooms:
python3 scripts/map_cli.py lod compose --work work/lod --level far --wash-src mid --reg-ref mid
```

### Step 5 — In-Place Fixed Cities (Phase V) & Surgical Era-Fixes
```sh
python3 scripts/map_cli.py city context --pyramid assets/pyramid --hex-map data/hex_map.json --spec examples/city_spec_example.json --work work/cities
# ... AI paints settlement in place -> work/cities/<id>/ai_v1.png ...
python3 scripts/map_cli.py city compose --pyramid assets/pyramid --hex-map data/hex_map.json --spec examples/city_spec_example.json --work work/cities
python3 scripts/map_cli.py city publish --pyramid assets/pyramid --hex-map data/hex_map.json --spec examples/city_spec_example.json --work work/cities --cities assets/cities --backup work/backup_cities
python3 scripts/map_cli.py city audit --pyramid assets/pyramid --hex-map data/hex_map.json --cities assets/cities --out work/city_audit

# Tiny local anachronism fix (preserves alpha, size & anchors bit-for-bit across z3->z0):
python3 scripts/map_cli.py city surgical-fix --cities assets/cities --id oasis_01 --ai edited_z3.png --box 0.38 0.30 0.56 0.48 --out work/fix_preview --publish
```

### Step 6 — Dynamic Hex Layers & Regional Basin Wash
```sh
python3 scripts/map_cli.py layer imp-sites --pyramid assets/pyramid --hex-map data/hex_map.json --cities assets/cities --out data/imp_sites.json
python3 scripts/map_cli.py layer pasture-sites --pyramid assets/pyramid --hex-map data/hex_map.json --cities assets/cities --out data/pasture_sites.json
python3 scripts/map_cli.py layer prop-kit --src raw_3x3_magenta.png --out assets/props/props_atlas.webp --meta assets/props/props.json --mode grid --grid 3 3 --names farm,mine,tower,camp,depot,orchard,well,shrine,dock
python3 scripts/map_cli.py layer forest-extract --pyramid assets/pyramid --hex-map data/hex_map.json --hexes 12,6 13,6 --out assets/forest --backup work/backup_forest
# Regional DEM-contour recolor across z0-z3 + auto regression probes (PFT-066):
python3 scripts/map_cli.py layer basin-wash --pyramid assets/pyramid --hex-map data/hex_map.json --dem cache/dem.npz --spec examples/basin_wash_example.json --backup work/backup_basin --probes-out data/basin_probes.json --publish
python3 scripts/map_cli.py layer check-probes --pyramid assets/pyramid --probes data/basin_probes.json
```

### Step 7 — Read-Only CI Gate & Interactive Visual Inspection
```sh
python3 scripts/map_cli.py verify --pyramid assets/pyramid --hex-map data/hex_map.json --cities assets/cities --forest assets/forest --imp-sites data/imp_sites.json --pasture-sites data/pasture_sites.json --probes data/basin_probes.json --check-border
# Launch zero-cache local preview server with templates/preview_viewer.html:
python3 scripts/map_cli.py preview --root . --pyramid assets/pyramid --hex-map data/hex_map.json --cities assets/cities --port 8780

# Strategy-map cartographic extras (Paradox Province ID picking map, Pole-of-Inaccessibility labels,
# GPU tile edge guttering against sub-pixel seams, & Viénot/Brettel colorblind palette check):
python3 scripts/map_cli.py carto cvd-check --palette data/faction_palette.json --min-dist 28
python3 scripts/map_cli.py carto gutter --src assets/pyramid/z2/0_0.webp --out work/gutter/0_0.png --gutter 2
```
Always inspect `z0`, `z1`, `z2`, and `z3` cross-fades in [`templates/preview_viewer.html`](templates/preview_viewer.html) before shipping (remember to mute audio if inspecting inside a full game page), and log AI map-generation provenance for Steam 2026 player-facing disclosure compliance.

---

## Bundled Resources Index

- **Deep References (`./references/`)**
  - [`evolution_phases_a_to_w.md`](references/evolution_phases_a_to_w.md) — Full Phases A→W chronicle, Mermaid map, `D-xxx`/`PFT-xxx` ledger, sibling scope boundary.
  - [`missing_tools_audit.md`](references/missing_tools_audit.md) — Cross-machine forensic audit of absent packages/datasets/scripts & how every gap was resolved.
  - [`prompt_cookbook.md`](references/prompt_cookbook.md) — Genre-parameterized copy-paste AI prompts for every stage + 5-genre Style Swap Table.
  - [`runtime_integration.md`](references/runtime_integration.md) — L0–L5 Canvas 2D draw order, projection/zoom math, canonical JSON schemas, CI recipes.
- **Executable Toolchain (`./scripts/`)**: `map_cli.py`, `_img.py`, `dem_tools.py`, `geo_guide.py`, `tile_stitch.py`, `dem_warp.py`, `z3_refine.py`, `bold_brush_lod.py`, `city_patch.py`, `dynamic_layers.py`, `carto_tools.py`, `verify_map.py`.
- **Zero-Dep Canvas 2D ES Runtime (`./runtime/`)**: `painted_map_pyramid.js` (w/ async `img.decode()` & frame-yielding decode), `roads_renderer.js`, `site_layout.js`, `territory_borders.js`, `scroll_paper_view.js`, `cloud_fog_deck.js` (w/ D-469 smooth feathered 4-tier fog washes), `map_label_scale.js` (S0–S3 zoom scaling, min-legibility culling, far-scroll frame strip, unit zoom/paper fade), `camp_transition.js`.
- **Interactive Inspector (`./templates/`)**: `preview_viewer.html` (supports `?cand_z0=...` side-by-side candidate check, hex/city/tile overlays).
- **Starter Configs (`./examples/`)**: `project_fantasy_minimal.json`, `xiyu_silk_road_config.json`, `city_spec_example.json`, `grade_fixes_example.json`, `basin_wash_example.json`.
