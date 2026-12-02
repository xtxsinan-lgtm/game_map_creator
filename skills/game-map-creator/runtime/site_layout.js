// ============================================================================
// site_layout.js — Deterministic Hex-Lattice Prop & Ordered Foliage Layout
//   - Decodes `imp_sites.json` ("FREE|WATER|RRGGBB|ANG") from `dynamic_layers.py imp-sites`
//   - Automatically swaps water-dependent pieces (e.g. waterwheel) for dry substitutes
//   - Decodes `pasture_sites.json` ("XXYY...") as an ORDERED prefix so shrinking fertility
//     removes tufts one by one WITHOUT reshuffling remaining tufts (D-089)
//   - Pure functions (zero DOM, zero imports)
// ============================================================================

function hashStr(s) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Decode BigInt bitmask hex string into boolean array matching lattice length. */
export function decodeHexMask(hexStr, count) {
  const out = new Array(count).fill(false);
  if (!hexStr) return out;
  const bits = BigInt('0x' + hexStr);
  for (let i = 0; i < count; i++) {
    out[i] = ((bits >> BigInt(i)) & 1n) === 1n;
  }
  return out;
}

/** Decode a single hex entry `"FREE|WATER|RRGGBB|ANG"` from `imp_sites.json`. */
export function decodeImpSite(entryStr, lattice) {
  if (!entryStr || !lattice) return null;
  const parts = String(entryStr).split('|');
  if (parts.length !== 4) return null;
  const [fHex, wHex, rgbHex, angHex] = parts;
  const r = parseInt(rgbHex.slice(0, 2), 16) || 180;
  const g = parseInt(rgbHex.slice(2, 4), 16) || 165;
  const b = parseInt(rgbHex.slice(4, 6), 16) || 130;
  return {
    lattice,
    free: decodeHexMask(fHex, lattice.length),
    water: decodeHexMask(wHex, lattice.length),
    ground: [r, g, b],
    angleDeg: angHex === '--' ? null : parseInt(angHex, 16),
  };
}

/**
 * Deterministic placement of cumulative level micro-props inside a hex without hitting water/rock/cities/center.
 * @param {object} site Result of `decodeImpSite`
 * @param {{levels:string[][], wetFallbacks?:Record<string,string>, widths?:Record<string,number>, centerKeepFrac?:number}} plan
 * @param {number} level 1-based improvement level
 * @param {string} hexId e.g. "12,8"
 * @param {number} scale Canvas-px to world-px multiplier (`painted.k`)
 * @param {number} hexR Hex radius in world pixels
 */
export function computeImpLayout(site, plan, level, hexId, scale, hexR) {
  if (!site || !plan || !plan.levels) return [];
  const lv = Math.max(1, Math.min(plan.levels.length, level | 0 || 1));
  const rand = mulberry32(hashStr(`${hexId}|${plan.id || 'imp'}`));
  const keepR = hexR * (plan.centerKeepFrac ?? 0.34);
  const wetFallbacks = plan.wetFallbacks || {};
  const widths = plan.widths || {};

  const freePts = [];
  const waterPts = [];
  for (let i = 0; i < site.lattice.length; i++) {
    const [dx, dy] = site.lattice[i];
    const wx = dx * scale, wy = dy * scale;
    if (site.water[i]) waterPts.push([wx, wy]);
    else if (site.free[i] && Math.hypot(wx, wy) >= keepR) freePts.push([wx, wy]);
  }
  const hasWater = waterPts.length > 0;
  const wanted = [];
  for (let l = 0; l < lv; l++) {
    for (const rawKind of plan.levels[l]) {
      const kind = (!hasWater && wetFallbacks[rawKind]) ? wetFallbacks[rawKind] : rawKind;
      wanted.push({ kind, wantsWater: Boolean(hasWater && wetFallbacks[rawKind]), w: (widths[kind] || 28) * scale });
    }
  }

  const placed = [];
  for (const item of wanted) {
    let best = null;
    let bestScore = -1e9;
    for (const pt of freePts) {
      let ok = true;
      for (const p of placed) {
        if (Math.hypot(pt[0] - p.x, pt[1] - p.y) < (item.w + p.w) * 0.44) { ok = false; break; }
      }
      if (!ok) continue;
      let sc = rand() * 8;
      if (item.wantsWater) {
        let minW = 1e9;
        for (const wp of waterPts) minW = Math.min(minW, Math.hypot(pt[0] - wp[0], pt[1] - wp[1]));
        sc -= minW * 0.5;
      }
      if (sc > bestScore) { bestScore = sc; best = pt; }
    }
    if (best) placed.push({ kind: item.kind, x: best[0], y: best[1], w: item.w });
  }
  return placed.sort((a, b) => a.y - b.y);
}

/**
 * Decode packed `"XXYYXXYY..."` ordered tuft coordinates from `pasture_sites.json`.
 * Returns array of `[dx_canvas, dy_canvas]`. Prefix order is stable across fertility changes.
 */
export function decodePasturePoints(hexStr) {
  if (!hexStr || hexStr.length < 4) return [];
  const pts = [];
  for (let i = 0; i + 3 < hexStr.length; i += 4) {
    pts.push([parseInt(hexStr.slice(i, i + 2), 16) - 128, parseInt(hexStr.slice(i + 2, i + 4), 16) - 128]);
  }
  return pts;
}

/** Pick active tuft prefix for fertility in [0, 1] without reshuffling surviving tufts. */
export function activePastureTufts(pts, fertility01, hexId = '0,0', framesPerRow = 4) {
  const f = Math.max(0, Math.min(1, fertility01));
  const count = Math.round(pts.length * f);
  // Row 0 = lush, row 1 = mid, row 2 = dry/grazed
  const row = f > 0.66 ? 0 : (f > 0.33 ? 1 : 2);
  const rand = mulberry32(hashStr(`tuft|${hexId}`));
  const out = [];
  for (let i = 0; i < count; i++) {
    const col = Math.floor(rand() * framesPerRow);
    const flip = rand() < 0.5;
    out.push({ dx: pts[i][0], dy: pts[i][1], frame: row * framesPerRow + col, flip });
  }
  return out;
}
