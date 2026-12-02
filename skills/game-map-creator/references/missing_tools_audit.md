# Cross-Machine Forensic Audit: Missing Tools, Packages, Datasets & Scripts

Full audit of `xiyu_strategy` git history (`main` at `9cc6ac91`, all remote branches, deleted files via `git log --diff-filter=D`, `_workbench/`, `tools/map_art/cache/`, and `xiyu_strategy_archive/`) checking for any tool used on another computer that was absent on the local machine.

## 1. Multi-Machine Author History

| Git Author Identity | Commits | Environment / Role | Notable Map Commits |
| :--- | :---: | :--- | :--- |
| `Tongxin Xu <xtxsinan@google.com>` | 751 | Primary Mac (Antigravity) | Phases A–O, city audit, sparse `z3`, Phases U/V/W |
| `xtxsinannor-ctrl <xtxsinannor@gmail.com>` | 19 | **Other computer** (Cursor / Claude Sonnet 5.5 / Fable 5.2) | `3c8fb6d0` (`fetch_dem.py` + `requirements.txt`), `62ca823a` (DEM optical-flow warp + `render_v3.py`), `a93af5ad`/`4e8157f9` (Skia code cities), `db499b37` (`z0–z3` warp + `phase_q_city_reblend.py`), `97ee42de` (Phase R), `f0d421a6`/`2a9b4a9e` (Phase S Guanzhong), `47663be8` (Phase R r2 + Phase T Hexi), `ebc10576`/`b99bb934` (iPad Xcode shell) |
| `Claude <noreply@anthropic.com>` | 32 | Claude Code isolated worktrees | Various maintenance & sprite/map tooling |
| `Tongxin Xu <xtxsinan@gmail.com>` | 12 | Secondary personal git config | Misc commits |
| `Cursor Agent` / `xtxsinan-lgtm` | 2 / 1 | Remote/automated commits | Misc commits |

*Unmerged remote branches inspected:*
- `origin/city-redraw` (+2 commits `62ca823a`, `a93af5ad` — equivalents already merged/superseded on `main`).
- `origin/claude/upbeat-albattani-mmthi9` (`12408fe6` — contains `tools/map_art/hunter_meat_cart.py`, a unit sprite helper rather than basemap tooling).

---

## 2. Missing Python Packages & Virtual Environment

On the local Mac, **`tools/map_art/.venv` was absent** (created on the other machine). Local system `/usr/bin/python3` (`3.9.6`) had `numpy 2.0.2`, `Pillow 11.3.0` (with WebP + libtiff), `opencv-python 5.0.0`, and `scipy 1.13.1`.

| Package | Imported By in `xiyu_strategy` | Listed in Original `requirements.txt`? | Present Locally? | How `game_map_creator` Eliminates or Handles It |
| :--- | :--- | :---: | :---: | :--- |
| **`tifffile` + `imagecodecs`** | `fetch_dem.py`, `phase_s_guanzhong_plain.py` | Yes | **NO** | **Removed dependency.** `dem_tools.py fetch` downloads AWS Copernicus GLO-90 via `curl` and decodes float32 GeoTIFF directly with Pillow (`libtiff`), just like `phase_w_guanzhong_green.py`. |
| **`scikit-image`** | `phase_p_dem_warp.py` (`optical_flow_tvl1`), `render_v3.py` (`measure`) | **NO (omitted!)** | **NO** | **Optionalized.** `dem_warp.py solve --method auto` uses `skimage` TV-L1 if installed, otherwise transparently falls back to `cv2.DISOpticalFlow` (variational edge-preserving flow built into `opencv-python`) or `farneback`. |
| **`skia-python`** | `city_kit.py` (had `skia_fallback.py`), `render_v3.py` | Yes | **NO** | **Removed dependency.** Skia vector cities (Phase Q) & `render_v3.py` were aesthetically rejected and superseded by Phase V in-place AI cities + Pillow/OpenCV compositing. |
| **`pyshp` (`shapefile`)** | `render_geo_guide.py` | **NO (omitted!)** | **NO** | **Optionalized.** `geo_guide.py` reads standard GeoJSON and inline JSON coordinates with **zero extra dependency**; `.shp` still works if optional `pyshp` is installed (fail-loud error with install hint otherwise). |
| **`opencv-python` (`cv2`)** | 9 scripts incl. `phase_u_core.py` | **NO (omitted!)** | Yes (`5.0.0`) | **Explicitly pinned** in `requirements.txt` (`opencv-python>=4.8`). |
| **`shapely`** | Pinned in `requirements.txt` | Yes | **NO** | **Removed dependency.** Pure NumPy/Pillow polygon rasterization and vector checks suffice. |

**Result:** `game_map_creator` runs 100% end-to-end with just **4 core pip packages**: `numpy`, `pillow`, `scipy`, `opencv-python` (plus Python 3.9+ stdlib and system `curl` only when fetching real Earth DEM).

---

## 3. Missing CLI Binaries Checked

| Binary | Present Locally? | Needed by `game_map_creator`? |
| :--- | :---: | :--- |
| `node`, `cwebp`, `ffmpeg`, `gdalwarp`, `magick`, `aws` | **NO** | **NO** — WebP uses Pillow, GeoTIFF uses Pillow, S3 public bucket uses `curl`, JS tests run on macOS `jsc` or Node.js. |
| `/usr/bin/curl` | Yes | Optional (only for `dem fetch` from AWS Open Data). |
| `/System/Library/Frameworks/JavaScriptCore.framework/.../jsc` | Yes | Used for zero-Node JS runtime tests (`tests/test_runtime.js`). |
| `/usr/bin/osascript` | Yes | Only needed by sibling `game_sprite_animation_creator` JXA runner. |

---

## 4. Missing External Cached Datasets (`tools/map_art/cache/`)

Only `cache/dem_tiles_native/` (752 `.npy` 1° tiles) existed locally. Absent caches:

| Missing Cache File | Original Source | Recovery / Replacement in `game_map_creator` |
| :--- | :--- | :--- |
| `cache/etopo.asc` | NOAA ETOPO1 1 arc-min via ERDDAP (**no fetch script ever committed**) | Replaced by `dem_tools.py fetch` (higher-res Copernicus GLO-90, reproducible CLI, all 4 hemispheres) or `dem_tools.py synth` / `import`. |
| `cache/ne_10m_*` | Natural Earth 10m rivers, lakes & playas shapefiles | Download GeoJSON directly from Natural Earth (`naturalearthdata.com`) or pass inline polylines/polygons in `project.json` (`.shp` also accepted if `pyshp` installed). |
| `cache/dem_glo90_400m.npz` | AWS Open Data `s3://copernicus-dem-90m` (no auth) | Re-fetchable one command: `python3 gmc_map.py dem fetch --lon 66 111.5 --lat 34 50 --out cache/dem.npz`. |
| `cache/dem_guanzhong_400m.npz` | Same AWS Copernicus GLO-90 bucket | Re-fetchable with same `dem fetch` command using the Guanzhong bounding box. |

---

## 5. Deleted, Ephemeral & Untracked Local Scripts

| Artifact | Status in `xiyu_strategy` | Disposition in `game_map_creator` |
| :--- | :--- | :--- |
| `tools/map_art/_deprecated_phase_o/{phase_o_restyle.py, phase_o_step.sh, phase_o_replay.sh, README.md}` + `docs/_deprecated/map_restyle_handoff.md` | Deleted in `f8ba3f9c` (recoverable at git `3be8ba7a` and in `xiyu_strategy_archive/old_versions/xiyu_strategy_unused/`). | Intentionally **NOT** resurrected (aborted 45/72 serial restyle); failure lessons captured in [`evolution_phases_a_to_w.md`](evolution_phases_a_to_w.md). |
| `brain/8541b608-.../scratch/win_prompt.py` + 6 ephemeral `brain/` dirs (`284e4009`, `82773976`, `8799d025`, `f5535756`, `8541b608`, `b91bf7fd`) | Deleted on disk (scratch workspace). | Superseded by `phase_e_prompts.py` and distilled into [`prompt_cookbook.md`](prompt_cookbook.md). |
| `tools/map_art/out/z3_refine/round.sh` | Untracked local helper (`ingest → apply → status → batches`). | Subsumed into `z3_refine.py` subcommands (`ingest`, `apply`, `status`, `batches`). |
| `_workbench/intermediate/{city_repaint_stupa/stupa_fix.py, task19b_yutian_jingjue/fix_19b.py}` | Untracked local Task 19/19b scripts (surgical stupa removal). | **Promoted & generalized** into `city_patch.py surgical-fix` (ECC-affine RGB-only swap preserving alpha/anchors bit-for-bit across `z3→z0`). |
| `_workbench/intermediate/task18/process.py` | Untracked local Task 18 script (6 nomad camp standees). | **Promoted & generalized** into `dynamic_layers.py prop-kit --mode standee`. |
| `preview_helper.py`, `check_legacy_images.py`, `tools/overlay_hex_on_art.py` | Verified **present** (inside `.agents/skills/` and `tools/`). | Minimal generic equivalents included: `gmc_map.py preview`, `tile_stitch.py overlay`, `templates/preview_viewer.html`. |

---

## 6. External AI Image / Video Generation Runtimes (Not Stored in Git)

No standalone image-generation API script or API key was ever committed to `xiyu_strategy`:

- **Primary image backend**: Antigravity built-in `image-generator` subagent (used across Phases A, C, D, E, F, H, K, L, N, O, P-`z3`, U, V, Tasks 18/19/19b). **Operational caveat observed in logs**: running `≥ 2` concurrent image-generator calls frequently triggered `429 RESOURCE_EXHAUSTED`, `503 MODEL_CAPACITY_EXHAUSTED`, and ~4-hour quota cooldowns — pace calls sequentially or in tiny batches, and always persist outputs immediately via `z3 ingest` / versioned `ai_vN.png`.
- **Early fallback**: Manual Gemini Web UI image upload (`gemini_prompts_v2.md`).
- **Map-level model-agnostic design**: Every script in `game_map_creator` writes plain `*_input.png` + `*_prompt.txt` files and ingests plain PNG/JPG/WebP files — works with **any** image generator (Antigravity `image-generator`, Gemini Image, GPT Image, Flux, Nano Banana, ComfyUI, manual artist repaint).
- **Animated camp/unit video backend**: Google AI Studio video models via external Chrome JXA — packaged separately in sibling repo `game_sprite_animation_creator`.
