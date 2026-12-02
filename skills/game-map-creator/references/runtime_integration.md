# Runtime Canvas 2D Integration & Canonical JSON Schemas

All runtime modules in [`../runtime/`](../runtime/) are **zero-dependency ES modules** (`export ...`) usable in any browser game engine or plain HTML5 `<canvas>` loop. Every world coordinate is stored in **canonical `z2` pixel space** (`[0..W, 0..H]`).

---

## 1. Layer Draw Order (`L0 → L5`)

Draw back-to-front in world space (`ctx.translate` + `ctx.scale(zoom, zoom)`):

| Layer | Module | Notes |
| :---: | :--- | :--- |
| **L0** | [`painted_map_pyramid.js`](../runtime/painted_map_pyramid.js) | Base `z0/z1/z2` WebP pyramid + sparse `z3` (`LEVEL_FADE = [0.7, 1.0]`, seamless substrate grain overlay). Optional overview ink-wash scroll blend via [`scroll_paper_view.js`](../runtime/scroll_paper_view.js). |
| **L1** | `forest.json` + `cities.json` *(basemap overlays)* | Removable per-hex forest canopy patches (drawn **only** while hex still has forest), and per-level Phase V city patches (`cities/{z}/{id}.webp` matched to active zoom level; cross-faded cleanly with L0). |
| **L2** | [`roads_renderer.js`](../runtime/roads_renderer.js) | Traffic-weighted double-stroke antique ink/ochre roads with capsule contraction (`dist ≤ 0.38·R`) keeping hex centers clean for cities/tokens. |
| **L3** | [`site_layout.js`](../runtime/site_layout.js) | Deterministic non-overlapping placement of dynamic hex micro-props (`imp_sites.json`) and ordered-prefix pasture grass tufts (`pasture_sites.json`, drawn with `multiply` composite mode). |
| **L4** | [`territory_borders.js`](../runtime/territory_borders.js) | Exact outer boundary loops merged across owned flat-top `odd-q` hexes (`signedArea` winding check prevents `PFT-018` inside-out fills; `includeHoles` optional). |
| **L5** | Units + [`camp_transition.js`](../runtime/camp_transition.js) + [`cloud_fog_deck.js`](../runtime/cloud_fog_deck.js) | Map unit tokens, waving faction banners anchored at `city.flag`, one-shot camp pack/unpack sprite-strip morphs (`MapTransitionTracker`), and animated 2.5:1 wind-drifting volumetric cloud fog (`CloudFogDeck`, unmasking high peaks). |

---

## 2. Minimal Canvas 2D Wiring Example

```js
import { PaintedMapPyramid } from "./runtime/painted_map_pyramid.js";
import { buildRoadNetwork, drawRoadNetwork } from "./runtime/roads_renderer.js";
import { computeImpLayout, activePastureTufts } from "./runtime/site_layout.js";
import { oddQCenter, computeTerritoryOuterLoops, drawTerritoryLoops } from "./runtime/territory_borders.js";
import { bakeInkWashCanvas, computeAutoPaperBlend } from "./runtime/scroll_paper_view.js";
import { CloudFogDeck } from "./runtime/cloud_fog_deck.js";
import { MapTransitionTracker } from "./runtime/camp_transition.js";

const [pyrMeta, hexMap] = await Promise.all([
  fetch("assets/pyramid/pyramid.json").then(r => r.json()),
  fetch("data/hex_map.json").then(r => r.json()),
]);

const pyramid = new PaintedMapPyramid({ baseUrl: "assets/pyramid", meta: pyrMeta });
const proj = hexMap.projection;
const hexCenter = (id) => {
  const [c, r] = id.split(",").map(Number);
  return oddQCenter(c, r, proj.hex_size_px, proj.origin_px[0], proj.origin_px[1]);
};
const roadNet = buildRoadNetwork(hexMap.roads, hexCenter, proj.hex_size_px);
const fog = new CloudFogDeck({ width: proj.canvas_px[0], height: proj.canvas_px[1], windX: 6, windY: 1.5 });
const campFx = new MapTransitionTracker({
  unpack: { frames: 16, fps: 12, w: 128, h: 128 },
  pack:   { frames: 16, fps: 12, w: 128, h: 128 },
});

function render(ctx, camera, timeSec, dpr = 1) {
  ctx.save();
  ctx.setTransform(camera.zoom, 0, 0, camera.zoom, -camera.x * camera.zoom, -camera.y * camera.zoom);

  // L0: Multi-level WebP pyramid + smooth zoom fade + substrate grain
  const viewRect = { x: camera.x, y: camera.y, w: camera.viewW / camera.zoom, h: camera.viewH / camera.zoom };
  pyramid.draw(ctx, viewRect, camera.zoom, dpr);

  // L2: Contracted road network
  drawRoadNetwork(ctx, roadNet, camera.zoom);

  // L4: Faction outer border loops (CW/CCW verified; returns Map<owner, loops>)
  const byFaction = computeTerritoryOuterLoops(ownedHexes, (c, r) => oddQCenter(c, r, proj.hex_size_px, proj.origin_px[0], proj.origin_px[1]), proj.hex_size_px, { includeHoles: false });
  for (const [owner, loops] of byFaction.entries()) {
    drawTerritoryLoops(ctx, loops, { stroke: "#9C3D34", fill: "rgba(156,61,52,0.08)", lineWidth: 2.6 });
  }

  // L5: One-shot camp pack/unpack transitions + animated drifting cloud fog
  campFx.observe("nomad_01", campState, timeSec, (a, b) => (a === "packed" && b === "unpacked" ? "unpack" : "pack"));
  const activeFrame = campFx.sample("nomad_01", timeSec);
  fog.draw(ctx, timeSec, 0.9);

  ctx.restore();
}
```

---

## 3. Canonical Projection & Zoom Math

### Flat-Top `odd-q` Equirectangular Projection
- Reference latitude `lat0` (degrees): horizontal scale factor `kx = cos(lat0 * π / 180)`.
- `px_per_deg_lat = canvas_w / ((lon_max - lon_min) * kx)`.
- `canvas_h = round((lat_max - lat_min) * px_per_deg_lat)`.
- Hex center `(col, row)` with circumradius `hex_size_px` (`R`) and origin `(ox, oy)`:
  - `x = ox + col * 1.5 * R`
  - `y = oy + (row + (col & 1 ? 0.5 : 0)) * sqrt(3) * R`

### Level Selection (`pickPyramidLevel`)
- Given screen zoom `zoom` (screen pixels per canonical `z2` pixel) and device pixel ratio `dpr`, effective scale is `s = zoom * dpr`.
- Each level `z` has native scale `k_z = level.width / z2.width` (`0.25, 0.5, 1.0, 2.0`).
- Cross-fade begins when `s / k_hi` passes `DEFAULT_LEVEL_FADE = [0.7, 1.0]` using cubic `smoothstep`.
- Sparse levels (`z3`) are **only** fetched if `"c_r"` is listed in `pyramid.json -> sparse_levels["3"]` (prevents 404 storms, `PFT-058`).

---

## 4. Canonical JSON Schemas

### `pyramid.json`
```json
{
  "tile_size": 1024,
  "canonical_z": 2,
  "levels": [
    {"z": 0, "width": 2420, "height": 1095, "cols": 3, "rows": 2},
    {"z": 1, "width": 4841, "height": 2190, "cols": 5, "rows": 3},
    {"z": 2, "width": 9682, "height": 4381, "cols": 10, "rows": 5}
  ],
  "sparse_levels": [
    {"z": 3, "width": 19364, "height": 8762, "cols": 19, "rows": 9, "tiles": ["10_4", "11_4", "12_4"]}
  ],
  "dem_warp": {"applied": true, "method": "dis", "strain_cap": 0.36}
}
```

### `hex_map.json`
```json
{
  "cols": 36,
  "rows": 18,
  "projection": {
    "type": "equirectangular",
    "lon": [10.0, 34.0],
    "lat": [36.0, 48.0],
    "lat0": 42.0,
    "kx": 0.743145,
    "px_per_deg_lat": 229.6,
    "km_per_px": 0.485,
    "canvas_px": [4096, 2756],
    "hex_size_px": 74.5,
    "origin_px": [0.0, 44.2]
  },
  "hexes": [
    {"id": "14,8", "col": 14, "row": 8, "terrain": "plain", "elev_m": 410, "relief_m": 65}
  ],
  "roads": [
    {"a": "14,8", "b": "16,9", "days": 4, "hexes": ["14,8", "15,8", "16,9"]}
  ],
  "sites": {
    "high_keep": {"hex": "14,8", "name": "High Keep", "kind": "capital"}
  }
}
```

### `cities/cities.json`
```json
{
  "levels": {
    "2": {
      "scale": 1.0,
      "sites": {
        "high_keep": {
          "hex": "14,8",
          "dx": -118.0,
          "dy": -96.0,
          "w": 236.0,
          "h": 192.0,
          "file": "2/high_keep.webp",
          "window": "REPAINT_V",
          "flag": [12.4, -38.5]
        }
      }
    }
  }
}
```

### `forest/forest.json`
```json
{
  "hexes": {
    "12,6": {"file": "12_6.webp", "dx": -62.0, "dy": -54.0, "w": 124.0, "h": 108.0}
  }
}
```
*(Per-tile SHA-1 hashes for `guard_foreign_edits` are recorded separately inside `<backup>/manifest.json`.)*

### `imp_sites.json` (61-pt triangular lattice, `D-087`)
Each hex stores one compact pipe-delimited string `"FREE|WATER|RRGGBB|ANG"`:
- `FREE`: 16-char hex bitmask of non-blocked lattice points (`<= 61` bits).
- `WATER`: 16-char hex bitmask of river/lake lattice points (for docks/irrigation).
- `RRGGBB`: mean dry-ground hex color for subtle ground-tint matching.
- `ANG`: dominant stroke/terrain angle in degrees (`0..179`).

### `pasture_sites.json` (`D-089`)
```json
{
  "max_tufts": 9,
  "hexes": {
    "18,9": "8C5E5792A49F"
  }
}
```
Each hex stores a packed `"XXYYXXYY..."` hex string of `int8 + 128` canvas offsets (`[dx, dy]`), decoded via `decodePasturePoints`. Always render the **first `round(fertility * pts.length)` points** (`activePastureTufts`) so grass never reshuffles when fertility changes.

---

## 5. Animated Map Layers & Sibling Toolchains

- **Included here (`runtime/`)**:
  - Slow anisotropic wind-drifting volumetric cloud fog (`cloud_fog_deck.js`).
  - Smooth zoom cross-fading & overview antique scroll ink-wash morph (`painted_map_pyramid.js`, `scroll_paper_view.js`).
  - One-shot camp pack/unpack sprite-strip transition player (`camp_transition.js`).
  - Flag/banner anchor coordinates (`city.flag`) emitted automatically by `city_patch.py` for sinusoidal cloth sway.
- **Sibling `game_sprite_animation_creator`**: Use it to generate the actual animated character/army 8-clip sprite sheets and dual-keyframe `[A→B]` / `[B→A]` camp pack/unpack MP4→WebP strips consumed by `camp_transition.js`.
- **Sibling `game_city_landscape_creator`**: Use it for interior full-screen city panorama views.

---

## 6. CI Verification Recipe

Add one command to your repo's push gate:

```sh
python3 path/to/gmc_map.py verify \
  --pyramid assets/art/painted/pyramid \
  --hex-map data/hex_map.json \
  --cities assets/art/painted/cities \
  --forest assets/art/painted/forest \
  --imp-sites data/imp_sites.json \
  --pasture-sites data/pasture_sites.json \
  --probes data/basin_probes.json \
  --check-border
```

Exit code is `0` only if every dense & sparse tile exists, cross-level FFT phase correlation (`z0←z2`, `z1←z2`) is within `--max-align-p90`, all city patches have 1 px transparent outer rings, no road edge violates 6-adjacency or visually crosses another edge, and every pixel regression probe passes across all levels.
