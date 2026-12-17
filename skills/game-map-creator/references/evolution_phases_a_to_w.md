# Production Evolution Chronicle: Phases A → W (plus Tasks 18/19/19b)

Forensic distillation of ~197 map-related commits on `xiyu_strategy` (2026-11 to 2026-12), explaining **every early static-map experiment, dead end, root cause, and breakthrough** so future games skip straight to the winning architecture.

## Core Axiom: Three-Way Separation of Powers

Every failed phase violated at least one of these three responsibilities:

1. **Position, projection & low-frequency color** → **Deterministic code** (DEM, flat elevation bands, NCC registration, optical-flow warp, bilateral wash, `σ`-band color lock).
2. **Local brushwork & architecture** → **In-context AI** painting either on a **real patch-free map window** (never `#FF00FF` for fixed cities) or as **pure monochrome ink on blank paper** (for far/mid LOD).
3. **Cutout, multi-level propagation & anti-regression** → **Differential math + automated CI gates** (wall-foot lock, hysteresis mask, cross-level FFT phase correlation, pixel probes).

```mermaid
flowchart TD
    PA["Phase A-B (152a759a)<br/>4x3 flat-band z2 8192x4381<br/>+ NCC stitch + low-freq grade"] --> PC["Phase C (07b9c5af)<br/>39 #FF00FF city standees<br/>(dead end: cel edges & double rivers)"]
    PA --> PD["Phase D (ed91201c)<br/>West ext -> 9682x4381<br/>72x28 odd-q hex (0.389 km/px)"]
    PD --> PE["Phase E (20d453c1, c85240d2)<br/>In-painted city ellipses<br/>(still had spotlight halos)"]
    PD --> PFG["Phase F-G (20d453c1)<br/>12 AI seam windows +<br/>3-pass bg destripe"]
    PFG --> PHI["Phase H-I (20d453c1)<br/>AI z1/z0 failed align (NCC 0.65)<br/>-> Color-mid x Texture-near (0.99)"]
    PHI --> PJN["Phase J-N (20b2ff05)<br/>River windows, steppe ink,<br/>de-orange, west-seam blur"]
    PJN --> POX["Phase O Restyle (3dc06aed)<br/>ABORTED at 45/72 windows<br/>(tone drift + 503 + blocked passes)"]
    PJN --> POF["Phase O-forest (117e0889)<br/>Whole-canopy removable hex<br/>overlays + SHA-1 guard"]
    PJN --> PP["Phase P (62ca823a, db499b37, e83132b5)<br/>TV-L1 DEM warp (z0-z3) +<br/>Sparse z3 19364x8762 (216 wins)"]
    PP --> PQ["Phase Q (4e8157f9)<br/>Skia vector cities<br/>(zero halo, rejected as stiff)"]
    PP --> PRST["Phase R/S/T (97ee42de..47663be8)<br/>z0/z1 detail restore, Wei basin,<br/>Hexi tone flattening"]
    PRST --> PU["Phase U (52154251..463fe6dc)<br/>Constant-brush z1/z0 LOD<br/>Monochrome ink x bilateral wash"]
    PU --> PV["Phase V (2b69bd97..fedd3031)<br/>In-place z3 city repaint<br/>+ wall-foot ground lock (0 dE)"]
    PV --> PW["Phase W (f4adb33d)<br/>DEM-contour basin green wash<br/>+ 16-probe regression test"]
    PV --> T19["Tasks 18/19/19b + f8426be4<br/>Camp standees, surgical ECC era-fix,<br/>AI-video camp pack/unpack"]
```

---

## Complete Phase-by-Phase Table

| Phase | Key Commits | Objective & Method | Metrics / Outcome | Key Lesson Carried Into Toolkit |
| :--- | :--- | :--- | :--- | :--- |
| **A** | `152a759a` | 4×3 overlapping grid (`T00–T23`) on `8192×4381`, overlap `256 px/side` (`512 px` total). Order `T21,T22,T20,T23,T11,T12,T10,T13,T01,T02,T00,T03`. Flat 5-band sketch (after 3D hillshade failed). NCC scale+shift (`min_ncc=0.70`), `--mode level` (`feather=96, decay=400, skip_ncc=0.93`), `fill_canvas_edges` (`480 px`), 7 center-50% seam windows sorted by `created` timestamp. | First coherent continent-scale painted basemap with zero plastic satellite look. | **Never** feed 3D hillshade to AI. Enforce the "Five Do-Not-Paints" (text, hex grid, borders, buildings, people). Stretch canvas borders instead of mirroring. Apply seam patches in creation-timestamp order. |
| **B** | `152a759a` | Low-freq regional hue replacement (`σ=40`), procedural `silk_texture`, LANCZOS `derive` (`z1` 4K, `z0` 2K), `1024²` WebP `q=88`. | Unified warm antique silk feel without losing brushwork. | Always modify low-frequency residual (`target - lf`) and add back to crisp RGB. |
| **C** | `07b9c5af`, `266d12d4` | 11 archetypes → 39 isolated `#FF00FF` city standees (`despill` before bottom-ground alpha fade). | **Superseded for fixed cities.** Retained only for relocatable nomad camps & micro-props. | Fixed cities on `#FF00FF` produce cel-shaded sticker edges & baked fake rivers ("double river" on `yi_lie`). `despill` must precede alpha fade or green halo appears. |
| **D** | `ed91201c` | West extension `73.0→65.9974°E` (`+1490 px` exact) → **`9682×4381`** (`z0` `2420×1095` [6], `z1` `4841×2190` [15], `z2` `9682×4381` [50]). `72×28 = 2,016` flat-top `odd-q` hex grid (`LAT0=42°N`, `kx=0.743145`, `hex_size_px=88.75`, `0.389 km/px`). | Exact real-world equirectangular projection SSOT. Added `simple_context.py` 3-band alpine smoothing for Pamir. | Lock projection constants in one SSOT `projection.json` / `hex_map.json`. Too many elevation contours in alpine zones confuse AI; collapse to 3 bands when needed. |
| **E** | `20d453c1`, `c85240d2` | In-painted city ellipses: v1 solid paste caused verbatim copy; 55% alpha ghosted; v2 (`c85240d2`) "one city, one sprite" (+27 unique archetypes); v3 river-side. | Much better than `#FF00FF`, yet still exhibited pale spotlight halos (`jing_jue` feather ΔE `8.33`, `yu_tian` p90 `18.9` / tone `16.0`). | Elliptical pasting without matching feather-zone RGB to the target level basemap creates bright/dark rings around cities. |
| **F / G** | `20d453c1` | Phase F: 12 vertical seam AI windows at `x=1746/3538/5586/7634` (`1536×2048`, NCC `0.96–0.99`). Phase G: algorithmic band leveling + 3-pass background-only `destripe` (`σx=160/50/25`). | Eliminated visible column strip steps between `T*` tiles. | Mask out dark ink & bright highlights (`lum_lo..lum_hi`) before 1D anisotropic destriping so mountains stay crisp. |
| **H / I** | `20d453c1` | Phase H: AI re-painted `z1` (`12× 1408×1056`) & `z0` (`2× 1456×1095`, overlap `492 px`). Great color separation (`ΔE≥15`), terrible mountain drift (`NCC 0.765 / 0.655`). Phase I: pure-code **color-follows-mid, texture-follows-near**. | Raised cross-level NCC to `0.990 / 0.985`, median `ΔE 0.7–0.8`. | Never ship direct AI-repainted color LODs without alignment; measure cross-level drift via FFT phase correlation. |
| **J–N** | `20b2ff05` | J: Junggar base tint; K: 10× `1024²` river windows (`NCC≥0.986`, 21 cities hex-shifted beside rivers); L: 4× `1536×1152` Junggar steppe brushwork (`σ=110` color lock); M: Taklamakan de-oranging (`(213,163,90)→(205,182,140)`); N: west seam `T1-1\|T10` anisotropic horizontal blur (`σx=420, σy=70`). | Fixed desert harshness, bare steppe, and missing riverbanks without altering hex geography. | Any local AI enrichment MUST pass a low-freq color lock (`σ=48..110`) to prevent regional patch squares. |
| **O (Restyle)** | `3dc06aed` → `a848e2c2` → `f8ba3f9c` | **ABORTED at 45/72 windows.** 72× `1376×768` serial full-map AI restyle with DP min-cost seam (`FADE_FRAC=0.45`, `WORK_PAPER=[224,214,184]`). | Deleted from `HEAD` in `f8ba3f9c`. Triggered `map_method_rethink.md` & pure-code `render_v3.py` (also too stiff/regular; never shipped full-map). | **Do NOT run serial 72-window full-map AI restyles.** Chaining AI outputs causes global tone convergence, wrong-ref contamination, hallucinated mountains blocking corridors, `503` stalls, and zero reproducibility. |
| **O-forest** | `117e0889`, `5aa9116d`, `5030ec57` | Removable per-hex forest layers (`28→108` hexes): extract whole connected tree canopies overlapping hex (no arc slicing), Telea-heal underlying `z0–z3`, record SHA-1 manifest guard. | Crisp runtime deforestation/clearing with zero stump scars or foreign-edit overwrite bugs. | Always extract whole connected components (never clip at hex boundary) and guard published tiles via SHA-1 (`guard_foreign_edits`). |
| **P (DEM Warp)** | `62ca823a`, `db499b37` | Variational optical flow (`TV-L1`, strain cap `|∇d|≤0.36`, `limit=200 px`) pulling painted ink×energy mask `P` toward DEM relief `D`, stored in `dem_flow_eighth.npz`, applied to `z0–z3` simultaneously with zero damping on anchored boxes. | Fixed ~1-hex oblique peak drift without repainting. Cross-level register preserved. | Always measure alignment on an **independently warped mask** (never trust flow residual alone). Read untouched backup margins so adjacent tiles never double-warp. Record idempotent marker in `pyramid.json`. |
| **P (Sparse `z3`)** | `e83132b5` | Sparse 2× micro-detail `z3` (`19364×8762`, `216/216` windows, `171` tiles, `28.8 MB`, WebP `q=78`). 4-wave checkerboard `(col&1, row&1)` `1200×896`, overlap `120 px`, feather `52 px`, canvas-first `3×3` DEM prompt, `σ=48` lock, `invented_mask` + `tamper_mask`. | Hard gates passed: `NCC≥0.80`, `hf_gain≥2.5×`, `lowfreq_dE≤1.0`, reject `≤6%`. | Never materialize a full 19K uncompressed canvas. Use 4-wave checkerboard so intra-wave windows are disjoint and parallel-safe. **Canvas-first rule:** flat vs mountain follows painted `z2`, injecting DEM ridge angle only where painted AND DEM agree. |
| **Q / R / S / T** | `4e8157f9`, `97ee42de`, `f0d421a6`, `47663be8`, `2a9b4a9e` | Q: Skia code-drawn cities (`feather ΔE 2.1–8.3 → 0.9–1.7`, aesthetically rejected as uniform-stroke vector boxes). R: `z0/z1` detail restore from `z2`. S: shifted Wei-basin DEM flattening. T: Hexi corridor robust tone flattening. | Proved zero-halo math while confirming AI brushwork beats uniform procedural strokes for settlements. | Keep procedural code for color/masks/blending; keep AI brushwork for organic ink outlines and architectural irregularity. |
| **U (Bold-Brush LOD)** | `52154251`, `c2c87ad7`, `463fe6dc` | Constant screen-space brush width: `"same brush across 3 scales — fewer strokes, not thinner lines"` (`4–6 px` `z1`, `7–10 px` `z0`). R1 `hybrid` k-means produced camouflage blotches → R2/R3 **`ink` mode**: Telea de-ink + 5× bilateral `wash_base` (shared `z1→z0` via `--wash-src mid`) × AI pure monochrome ink draft (`D = 1 - L/paper`). | `z1`: max ΔE `2.0`, `143/143` lakes. `z0`: max ΔE `3.5`, `95/95` lakes, file size `581→304 KB`. | Never use k-means for `wash_base`. Fix AI hollow bullseye Mi-dots (`restamp_mi_dots`), backfill omitted small hills (`mid_ink_fill`, 20 patches), raise overlap blend power `4→8` to eliminate double-lines, Telea-remove bright specks. |
| **V (In-Place Cities)** | `2b69bd97`, `926b9401`, `fedd3031` | In-place `z3` `1024²` city repaint (`14+2` cities) on clean patch-free window. Early global `lock_ground` dyed `yu_cheng` green (`c081cb3`) and bleached roofs white (`7306cb0`) → fixed by stopping lock at outer wall foot (`solid` closing+opening, eroded 5 px `inner`). | Zero-ΔE feather band across `z0–z3`, crisp architectural roofs, 1 px zero-alpha border. | **Always stop `lock_ground` at the outer wall foot.** Composite feather band RGB against each target level's actual basemap (`z3/z2/z1/z0`). |
| **W (Basin Wash)** | `f4adb33d` | Chang'an Wei-River basin stone-green (`RGB(158,168,112)`) across `z0–z3` with east-arm linear squeeze (`~2.5×`, `125→50 km` to painted Yellow River bank), gated by pixel regression `test_guanzhong_green.py`. | `8` inside probes `G-R ≥ -4`, `8` outside `≤ -22` across every pyramid level. | Any regional color grade touching all zoom levels must emit automated inside/outside regression probes (`PFT-066`). |
| **Tasks 18/19/19b & Video** | `2c898b0e`, `c9b050a7`, `c87c7169`, `f8426be4` | Task 18: 6 nomad camp standees (`#FF00FF`). Tasks 19/19b: surgical ECC-affine local RGB stupa removal (pre-Buddhist 119 BCE accuracy). `f8426be4`: AI-video pack/unpack camp morph strips. | Fixed anachronistic stupas without altering city alpha, dimensions, or flag anchors by a single pixel. | When fixing one small motif inside an already-shipped patch, swap **local RGB only** with ECC alignment; never re-cut alpha. |

---

## Key Architectural Decisions & Pitfalls Ledger

### Architectural Decisions (`D-xxx`)
| ID | Summary | Where Implemented in `game-map-creator` |
| :--- | :--- | :--- |
| `D-001` / `D-004` | Single canonical flat-top `odd-q` hex projection & real-world scale | [`_img.py`](../scripts/_img.py) (`HexProjection`) |
| `D-042` / `D-046` | WebP multi-level tile pyramid (`1024²`) + smooth zoom cross-fade | [`tile_stitch.py`](../scripts/tile_stitch.py), [`painted_map_pyramid.js`](../runtime/painted_map_pyramid.js) |
| `D-050` / `D-055` | Flat-band semantic sketch (zero hillshade) + Five Do-Not-Paints | [`geo_guide.py`](../scripts/geo_guide.py), [`prompt_cookbook.md`](prompt_cookbook.md) |
| `D-073` / `D-076` | Soft organic road rendering + capsule contraction to safe center disc | [`roads_renderer.js`](../runtime/roads_renderer.js) |
| `D-085` | In-place Phase V city painting with wall-foot ground lock & 0-ΔE feather | [`city_patch.py`](../scripts/city_patch.py) |
| `D-087` | 61-point triangular hex lattice offline probe (`FREE\|WATER\|RRGGBB\|ANG`) | [`dynamic_layers.py`](../scripts/dynamic_layers.py) (`imp-sites`), [`site_layout.js`](../runtime/site_layout.js) |
| `D-089` | Ordered prefix pasture tufts gated by dual-channel hue+saturation | [`dynamic_layers.py`](../scripts/dynamic_layers.py) (`pasture-sites`), [`site_layout.js`](../runtime/site_layout.js) |
| `D-091` | Whole-canopy removable per-hex forest overlay + Telea heal | [`dynamic_layers.py`](../scripts/dynamic_layers.py) (`forest-extract`) |
| `D-112` / `D-116` | Read-only production asset CI gate + sparse `z3` whitelist (`sparse_levels`) | [`verify_map.py`](../scripts/verify_map.py), [`z3_refine.py`](../scripts/z3_refine.py) |
| `D-135` | Analytic single-Logistic ink-wash scroll paper view (zero zoom seam) | [`scroll_paper_view.js`](../runtime/scroll_paper_view.js) |
| `D-200` / `D-202` | Anisotropic drifting cloud fog deck (2.5:1 wind ratio) with peak unmask | [`cloud_fog_deck.js`](../runtime/cloud_fog_deck.js) |
| `D-215` / `D-218` | Lossless optical-flow DEM warp with anchored-box zero damping | [`dem_warp.py`](../scripts/dem_warp.py) |
| `D-225` / `D-231` / `D-233` | Constant-screen-brush monochrome ink × bilateral wash LOD (`z1`/`z0`) | [`bold_brush_lod.py`](../scripts/bold_brush_lod.py) |
| `D-267` | DEM-contour regional basin wash propagated across `z0–z3` | [`dynamic_layers.py`](../scripts/dynamic_layers.py) (`basin-wash`) |
| `D-269` | Promote tiny `1–2` hex isolated mountain clusters (`passable` hills) | [`tile_stitch.py`](../scripts/tile_stitch.py) (`hex-grid`) |
| `D-463` | Overworld token readability (mid-zoom 1.0→1.35× boost, far-scroll fade, offline contrast + silhouette local desaturation, S0–S3 label scaling & `paperBlend >= 0.85` frame strip) + async `img.decode()` | [`map_label_scale.js`](../runtime/map_label_scale.js), [`painted_map_pyramid.js`](../runtime/painted_map_pyramid.js), [`runtime_integration.md`](runtime_integration.md) |
| `D-465` / `D-469` | Smooth feathered 4-tier fog-of-war washes (`CloudFogTierWashes`: noise-free nested blurred hex masks, gated `color` desaturation, `fogRgb`-harmonized veil/lip, T0 territory re-lay, `0.85` peak floor & folded coast fade) replacing noisy scalar mist | [`cloud_fog_deck.js`](../runtime/cloud_fog_deck.js), [`runtime_integration.md`](runtime_integration.md) |

### Pitfalls Prevented (`PFT-xxx`)
| ID | Failure Mode | Guardrail Built Into `game-map-creator` |
| :--- | :--- | :--- |
| `PFT-018` | Territory border winding inversion fills outside instead of inside / leaves broken hole loops | `signedArea` winding check + explicit `includeHoles` flag in [`territory_borders.js`](../runtime/territory_borders.js) |
| `PFT-024` | WebP bilinear sampling bleeds opaque outer border pixels into black/colored hairlines | 1 px transparent outer ring guard + `--check-border` in [`verify_map.py`](../scripts/verify_map.py) |
| `PFT-037` | Unclamped city or improvement patch overwrites foreign tile edits silently | SHA-1 manifest `guard_foreign_edits` + idempotent `pyramid.json` markers |
| `PFT-053` | Global low-freq color lock over city interior tints roofs green or bleaches them white | `lock_ground_to_wall_foot` stops strictly outside eroded solid wall mask |
| `PFT-058` | Sparse `z3` tile request 404 storm when viewer zooms over unrefined ocean/desert | `sparse_levels` whitelist in `pyramid.json`; `PaintedMapPyramid` falls back to `z2` |
| `PFT-059` | Double-warping margin strips on re-running DEM warp or basin wash | Untouched `backup/` read + fail-closed idempotent marker in `pyramid.json` |
| `PFT-066` | Later LOD rebuild silently wipes out regional basin green wash on `z0`/`z1` | Auto-generated farthest-point inside/outside pixel probes (`layer check-probes`) |
| `PFT-068` | Era anachronisms (e.g. Buddhist stupas in 119 BCE, upturned Ming eaves) | Anti-anachronism checklist in `prompt_cookbook.md` + `city surgical-fix` RGB-only repair |
| `PFT-155` | City plaque flow box pushes plaque onto northern neighbor hex & steals clicks; inverted zoom scaling swells secondary badges | Hex-hug `plaqueAnchorBottomY` (`dipFrac=0.22`) + unified `MAP_LABEL_TIERS` (`S0–S3`) & `mapLabelVisible` culling in [`map_label_scale.js`](../runtime/map_label_scale.js) |
| `D-469` | Noisy scalar mist variance exceeds narrow 1-hex tier separation; `L0` yellow vs `T0` white seam; low peak floor (`0.45`) leaks unexplored snow peaks | Noise-free nested blurred hex masks, `fogTint=0.55` hue harmonization, `elevFloor=0.85`, & folded `exploredFade` coast mask in [`cloud_fog_deck.js`](../runtime/cloud_fog_deck.js) |
| `1a698691` | Synchronous WebP decode on first `drawImage` after `img.onload` stalls pan/zoom frames; evicted tile fires stale load callback | `bindAsyncImageDecode` (`img.decode()` + reject fallback + evicted-`src` guard) & `createFrameYieldingDecoder` in [`painted_map_pyramid.js`](../runtime/painted_map_pyramid.js) |

*(Map-token animation pitfalls `PFT-020 / 050 / 055 / 057` are handled by sibling `game_sprite_animation_creator`.)*

---

## Scope Boundary Index (What Lives in Sibling Repos)

| Domain | Reference Decisions | Where It Lives |
| :--- | :--- | :--- |
| **2D Strategic World Map (`z0–z3`, DEM, cities, roads, fog, dynamic layers)** | `D-001..D-269` above | **This repo** (`game_map_creator`) |
| **Animated Map Tokens, Combat Sprites, Dual-Keyframe Camp Pack/Unpack Video** | `PFT-020/050/055/057` | Sibling `game_sprite_animation_creator` *(runtime one-shot strip player `camp_transition.js` IS included here)* |
| **Interior City Panorama & Landscape Screens** | `D-031, D-049, D-088, D-103, D-220` | Sibling `game_city_landscape_creator` |
| **2D Tactical Battle Stage Backdrops** | `D-235, D-265, D-268` | Separate combat-stage workflow (similar flat-band + monochrome-ink concepts) |
| **Adaptive BGM & Foley SFX** | — | Sibling `game_music_creator` |
