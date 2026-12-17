# CODEMAP.md — `game_map_creator` (≤60 lines)

> 产出模型：Gemini Pro Next（Effort: Medium）

- `gmc_map.py` — Thin CLI launcher (`skills/game-map-creator/scripts/map_cli.py`).
- `install.py` — Symlink/copy installer for `skills/game-map-creator/`.
- `skills/game-map-creator/`
  - `SKILL.md` — 8-step 2D hand-painted strategic world map SOP, standard upstream header & 7 anti-rework red lines.
  - `references/` — `evolution_phases_a_to_w.md`, `missing_tools_audit.md`, `prompt_cookbook.md`, `runtime_integration.md`.
  - `scripts/`
    - `map_cli.py` — Unified CLI (`dem`, `guide`, `stitch`, `warp`, `z3`, `lod`, `city`, `layer`, `carto`, `verify`, `preview`).
    - `_img.py` / `dem_tools.py` / `geo_guide.py` — Copernicus GLO-90 / synthetic DEM & flat 3–5 band semantic sketch guides.
    - `tile_stitch.py` / `dem_warp.py` / `z3_refine.py` / `bold_brush_lod.py` — NCC stitching, optical-flow DEM alignment, sparse z3 refinement, monochrome-ink × bilateral-wash LOD.
    - `city_patch.py` / `dynamic_layers.py` / `verify_map.py` — In-place city patches (wall-foot lock), surgical era fixes, hex sites/props/basin-wash, read-only CI verifier.
    - `carto_tools.py` — Paradox-style flat-RGB Province ID picking maps, Pole-of-Inaccessibility label placement + collision solver, tile edge guttering, and Viénot/Brettel colorblind (CVD) palette audit.
  - `runtime/` — Zero-dependency Canvas 2D ES modules (`painted_map_pyramid.js` w/ async `img.decode()` & frame-yielding decode, `roads_renderer.js`, `site_layout.js`, `territory_borders.js`, `scroll_paper_view.js`, `cloud_fog_deck.js` w/ D-469 smooth feathered 4-tier fog washes, `map_label_scale.js` w/ S0–S3 scaling & overworld readability fade, `camp_transition.js`).
  - `templates/preview_viewer.html` & `examples/*.json`.
- `tests/` — `test_pipeline.py`, `test_carto_tools.py`, `test_runtime.js`, `test_runtime_js.py`.
