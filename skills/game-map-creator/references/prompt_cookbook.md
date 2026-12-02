# Genre-Parameterized AI Prompt Cookbook

Copy-paste prompt templates distilled from Phases A, D, F, K, L, P (`z3`), U (`z1`/`z0`), V (cities), Tasks 18/19/19b. Replace `{STYLE}`, `{SUBSTRATE}`, `{PALETTE}`, `{ERA_RULES}`, and `{FORBIDDEN_MOTIFS}` using the Style Swap Table at the end.

---

## Global Constant: The "Five Do-Not-Paints" (Append to Every Basemap Prompt)

> `STRICT EXCLUSIONS: Do NOT paint any text, labels, calligraphy, cartographic scale bars, hex/square grids, borders/frames, compass roses, buildings/cities/walls/roads, or human/animal figures. Paint pure uninhabited landscape only.`

---

## Stage 0 — Ecoregion Style Charter & Concept Benchmarks

Generate **1 concept reference (`1376×768` or `1536×1024`) per ecoregion** BEFORE painting any tile. Lock a **7:2:1 palette** (70% muted ground/substrate, 20% secondary landform/vegetation, 10% mineral water/peak accents).

```text
Create a high-oblique 3/4 bird's-eye cartographic landscape benchmark painting for a 2D strategy game world map.
Style: {STYLE} on {SUBSTRATE}.
Palette discipline (7:2:1): ~70% muted base ground ({PALETTE_BASE}), ~20% secondary relief & flora ({PALETTE_ACCENT}), ~10% mineral accents ({PALETTE_HERO}). Low-to-moderate saturation; matte pigment washes; zero glossy 3D shading or satellite photo realism.
Ecoregion subject: {ECOREGION_DESC} — show typical mountain silhouettes, foothills, valley flats, a meandering single-line river/stream, and sparse ground texture.
Stroke discipline: organic tapered hand-drawn ink outlines (NOT uniform vector lines), subtle substrate weave visible through pale washes.
{FIVE_DO_NOT_PAINTS}
```

### Anti-Anachronism Checklist (Fill Before Stage 5 Cities)
- **Roof silhouette**: e.g. straight gable vs hip-and-gable vs flat mudbrick vs slate steep pitch.
- **Wall material & towers**: rammed earth / adobe / rough fieldstone / ashlar limestone / timber palisade.
- **Religious & civic exclusions**: explicitly list motifs that belong to *later* eras (e.g. `NO Buddhist stupas, NO domed mosques, NO upturned Ming-Qing eaves, NO stone Gothic spires, NO cannons`).
- **Lighting**: flat diffused antique cartographic light (never harsh directional sunset cast shadows).

---

## Stage 1 — Flat-Band Base Tile `z2` (Seed Tile `T21` / Continuation Tiles)

**Input image(s):**
- Seed tile: flat 3–5 band `semantic_sketch` tile + 1–2 `concept_ref` images (ZERO hillshade!).
- Continuation tile: `stitch context` composite (already-painted neighbor margins + flat color-band unpainted zone) + matching `concept_ref`.

```text
Attached Image 1 is a flat color-band geographic layout guide (NOT a 3D map):
  - Pale neutral / warm tint = flat lowland plain/basin
  - Medium tan / ochre = upland steppe or desert
  - Warm brown = foothills
  - Dark brown-grey = high mountain ridges
  - Off-white / cool pale grey = alpine snow peaks
  - Solid blue lines/shapes = exact river courses and lakes
{IF_CONTINUATION: Already-painted detailed terrain around the edge(s) is LOCKED reference — continue its exact brushstroke weight, ink color, mineral pigment temperature, substrate grain, and every river/ridge seamlessly across the boundary without creating a vertical or horizontal step.}
Attached Image 2 is the style benchmark ({STYLE} on {SUBSTRATE}).

Repaint the flat-band area into a unified, hand-painted high-oblique 3/4 antique strategy map.
- Keep every coastline, lake, river curve, and mountain chain in its EXACT pixel position (do not shift >1%).
- Convert flat brown/grey elevation bands into clustered stylized oblique mountain ridges with tapered ink contours and layered mineral washes (no flat plastic DEM lighting, no satellite noise).
- Regional flavor: {TILE_LANDFORM_NOTES}.
- Keep open lowlands calm and low-contrast so future game units, roads, and labels remain effortlessly legible.
{FIVE_DO_NOT_PAINTS}
```

---

## Stage 1b — Center-50% Seam Repair Window (`stitch seam`)

**Input:** `seam_input.png` spanning two joined tiles along X or Y.

```text
This image is a crop of a hand-painted antique map ({STYLE}) containing a faint straight joining seam near the center {AXIS_DESC}.
Repaint ONLY the central 40–50% strip to seamlessly heal the tone step, weave, river continuity, and ridge linework across the boundary.
Keep the outer 25% on all four sides PIXEL-FOR-PIXEL IDENTICAL in position, color, and contrast.
Do not invent new large mountains, lakes, or dark blotches. {FIVE_DO_NOT_PAINTS}
```

---

## Stage 3 — Sparse `z3` 2× Micro-Detail Super-Resolution (`z3 inputs`)

**Input:** `1200×896` Lanczos-upscaled `z2` crop with prior-wave `z3` neighbors already pasted onto overlapping margins.

```text
Upscale and enrich the micro-brushwork of this hand-painted antique strategy map crop ({STYLE} on {SUBSTRATE}) to crisp 2× print clarity while staying 100% faithful to the original layout and colors.
Canvas-first 3×3 layout summary (measured on painted pixels):
{AUTO_DESCRIBE_LAYOUT_3X3}
Rules:
1. Preserve EVERY existing river, lake, shoreline, oasis, ridge spine, dune, and flat plain at exact pixel coordinates (target NCC ≥ 0.90).
2. Refine blurry upscaled strokes into crisp tapered ink contours, delicate mineral pigment granulation, tiny dry-brush foothill strata, sparse pebble/scrub stippling, and gentle {SUBSTRATE} weave.
3. Preserve exact low-frequency hue and brightness — NO darker moody shadows, NO new orange/blue saturation boosts.
4. Keep flat basins calm and open; NEVER hallucinate extra snow caps, dark rock towers, rivers, or puddles in flat areas.
5. Where crisp 2× edges already exist along margins from adjacent completed waves, match their exact sharpness and tone seamlessly.
{FIVE_DO_NOT_PAINTS}
```

### 5 Targeted `z3` Retry Clauses (Append Only When `z3 apply` Rejects a Window)
1. **Hallucinated snow (`invented_snow`)**: `Keep all brown/ochre ridges completely SNOW-FREE; add zero new bright white strokes or highlights.`
2. **Dark ink creep / invented hills (`invented_dark`)**: `Keep the {CELL_LIST} region flat, pale, and open; do NOT add dark cliffs, heavy hatching, or extra hillocks.`
3. **Invented water (`invented_water`)**: `Do NOT add any new blue ponds, pools, braided side channels, or marshes.`
4. **Low HF gain (`hf_gain < 2.5×`)**: `Sharpen every blurred grey edge into crisp fine tapered ink linework and visible fine-tip mineral stippling; avoid smooth airbrush blur.`
5. **Alignment drift (`NCC < 0.80`)**: `Trace directly on top of the existing pixel silhouettes without shifting ridges, rivers, or coastlines even a few pixels.`

---

## Stage 4 — Constant-Screen-Brush Monochrome Ink Draft (`lod context --style ink|bold`)

**Key rule:** AI draws **PURE MONOCHROME INK ON BLANK WARM-OFF-WHITE PAPER** (zero color wash, zero lakes fill — procedural `wash_base.png` supplies 100% of color!).

- **Mid (`z1`, `--style ink`, `4–6 px` brush)**:
```text
Translate the attached map crop into a PURE MONOCHROME dark charcoal-sepia INK LINE DRAWING on uniform blank pale cream paper (#F4F1EA).
Role: Mid-zoom cartographic linework (`z1`). Use the SAME expressive hand-drawn brush weight as a finished painting, at 4–6 px stroke width — FEWER, SIMPLER strokes (do NOT shrink strokes to hairlines).
Rules:
- Keep every major mountain ridge spine, foothill outline, cliff face, and river bank at the EXACT same pixel coordinates as the reference.
- Merge tiny noisy crags into clean rhythmic overlapping oblique hill arcs; preserve even small isolated landmark hills.
- For vegetation/scrub dots, draw SOLID ink dots or short flicks — NEVER hollow circles or bullseye rings.
- PURE monochrome ink on FLAT clean paper ONLY: NO color tint, NO blue river fill, NO beige wash, NO paper stains, NO grey background fog, NO text, NO borders, NO buildings.
```

- **Far (`z0`, `--style bold`, `7–10 px` bold brush)**:
```text
Translate the attached map crop into a BOLD, ECONOMICAL PURE MONOCHROME dark charcoal-sepia INK LINE DRAWING on uniform blank pale cream paper (#F4F1EA).
Role: Far strategic overview (`z0`). Simplify aggressively into iconic bold calligraphic mountain silhouettes (7–10 px tapered strokes) — roughly 1/3 as many strokes as the reference, keeping total visual weight crisp and uncluttered at overview zoom.
- Lock every major range spine, pass gap, coastline, and primary river stem to its EXACT pixel position.
- Solid ink foliage dots only (no hollow rings). Keep basins wide open and clean white.
- Zero color wash, zero grey background fill, zero text, zero borders, zero buildings.
```

---

## Stage 5 — In-Place Settled City Repaint (`city context`, Phase V / D-085)

**Input:** Clean patch-free `z3` `1024×1024` (or `z2` `512×512`) crop centered on city hex.

```text
The image is a crop of a hand-painted antique map ({STYLE}): fine tapered ink linework with light matte mineral washes, high oblique 3/4 bird's-eye angle.
Paint ONE small settlement at the exact center: {CITY_DESC}
Era accuracy: {ERA_RULES}. Strictly forbidden: {FORBIDDEN_MOTIFS}.
Scale & bounds: built-up walled core spans ~25% of image width; the ENTIRE settlement (including any outer gardens, trees, or docks) MUST fit inside the central {FW}% width × {FH}% height.
Grounding: sit directly on the existing ground with ZERO base plate, ZERO pale halo/glow ring, ZERO dark smudge, ZERO drop-shadow box. {TERRAIN_NOTE}
Outer lock: EVERYTHING outside the central ellipse — rivers, lakes, mountains, dunes, trees, pigment tint, and {SUBSTRATE} grain — MUST remain PIXEL-FOR-PIXEL unchanged.
No text, labels, faction banners/flags, people, or frame borders.
```

---

## Stage 5b — Surgical Local Era-Fix (`city surgical-fix`, Task 19/19b)

**Input:** Existing shipped `z3` city patch `cities/{id}.webp` (or composite over base).

```text
Perform a TINY SURGICAL EDIT on ONLY the specified motif inside this already-finished settlement painting:
- Replace {ANACHRONISTIC_MOTIF} at {LOCATION_DESC} with {HISTORICAL_REPLACEMENT}.
- Match the exact ink line thickness, warm matte wash, oblique 3/4 angle, and paper texture of the adjacent roofs.
- Keep EVERY other building, wall, tree, river edge, pixel position, scale, and color 100% untouched. Do NOT re-center, zoom, brighten, or re-crop the image.
```

---

## Stage 6 — `#FF00FF` Baseless 3×3 Micro-Prop Kit & Relocatable Camp (`layer prop-kit`)

Use `#FF00FF` **ONLY** for dynamic/relocatable props (mobile camps, farms, mines, watchtowers, orchards, depots) — **never** for fixed walled cities.

```text
Draw a clean 3×3 grid of 9 separate, compact baseless antique-map micro-props ({STYLE}) on a SOLID FLAT UNIFORM PURE MAGENTA (#FF00FF) chroma-key background.
High oblique 3/4 bird's-eye angle matching the world map. Fine tapered dark-sepia ink outlines + light matte mineral pigment (avoid pink, purple, or magenta anywhere inside the props!).
Leave generous empty pure #FF00FF padding between all 9 objects (NO grid lines, NO borders, NO cast drop shadows, NO dark outer glow, NO earth/grass disc plates underneath).
Row 1: {P1} | {P2} | {P3}
Row 2: {P4} | {P5} | {P6}
Row 3: {P7} | {P8} | {P9}
```

---

## Genre Style Swap Table

| Genre / Theme | `{STYLE}` | `{SUBSTRATE}` | `{PALETTE_BASE}` (70%) | `{PALETTE_ACCENT}` (20%) | `{PALETTE_HERO}` (10%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Western Han 119 BCE** *(default ref)* | `baimiao gongbi` blue-green & ochre mineral wash, tapered brush ink | aged warm woven silk (`#DCD0B4`) | `#DCD0B4, #CDBB96, #C8B388` | `#8AA184, #6B868C, #B08A60` | `#B03E2E, #4A6E8A, #9E9B74` |
| **Medieval Europe** | hand-tinted iron-gall quill ink & muted heraldic watercolor | warm laid linen parchment (`#E2D7BD`) | `#E2D7BD, #CFC3A2, #BFA986` | `#8FA07E, #7F8476, #A88D6B` | `#9C3D34, #52738C, #B5924C` |
| **High Fantasy Watercolor** | storybook cartographic dip-pen ink & soft granulating gouache | cold-press cotton rag paper (`#E6DEC8`) | `#E6DEC8, #D2C8A9, #C4B490` | `#7E9E82, #6C8A96, #9E8672` | `#C27A3E, #4C7B9B, #8E6E96` |
| **Edo Ukiyo-e / Sengoku** | crisp woodblock `sumi` outline & flat *bokashi* mineral gradients | warm fibrous *washi* paper (`#E5DAC0`) | `#E5DAC0, #D4C5A0, #BFA982` | `#7A9478, #6C7D7E, #B08C5E` | `#B84232, #3D6282, #C49B46` |
| **Retro Sci-Fi / Dune Atlas** | technical archival drafting pen & dusty dry-pastel contour washes | matte vellum chart stock (`#DBD1BC`) | `#DBD1BC, #C9B99B, #B8A282` | `#848D86, #9E7E62, #7A7F8A` | `#B85A34, #4D7C8A, #C2A458` |
