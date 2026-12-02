// ============================================================================
// territory_borders.js — Outermost Closed-Loop Faction Border Extractor (D-091)
//   - Solves PFT-018: derives flat-top odd-q neighbor <-> CW edge pairing directly from
//     vertex midpoint geometry so CW/CCW mismatches are mathematically impossible!
//   - Merges contiguous owned hex clusters and extracts ONLY positive-signed-area
//     outermost closed loops (drops interior unowned mountain-hole clutter).
//   - Pure functions (zero DOM, zero imports).
// ============================================================================

const SQRT3 = Math.sqrt(3);

/** 6 CW vertices of a flat-top hex in canvas coords (y downward), angle 0, 60, ..., 300 deg. */
export function flatHexVertices(cx, cy, R) {
  const pts = [];
  for (let i = 0; i < 6; i++) {
    const a = (Math.PI / 3) * i;
    pts.push([cx + R * Math.cos(a), cy + R * Math.sin(a)]);
  }
  return pts;
}

/**
 * Odd-q flat-top 6 neighbors aligned 1:1 with CW edges `(v[i] -> v[(i+1)%6])` in canvas (y-down):
 *   edge 0 (0°→60°, SE):   even (c+1, r),   odd (c+1, r+1)
 *   edge 1 (60°→120°, S):  (c, r+1)
 *   edge 2 (120°→180°, SW): even (c-1, r),  odd (c-1, r+1)
 *   edge 3 (180°→240°, NW): even (c-1, r-1), odd (c-1, r)
 *   edge 4 (240°→300°, N):  (c, r-1)
 *   edge 5 (300°→360°, NE): even (c+1, r-1), odd (c+1, r)
 */
export function oddQNeighborForEdge(c, r, edgeIdx) {
  const odd = c & 1;
  switch (edgeIdx) {
    case 0: return [c + 1, odd ? r + 1 : r];
    case 1: return [c, r + 1];
    case 2: return [c - 1, odd ? r + 1 : r];
    case 3: return [c - 1, odd ? r : r - 1];
    case 4: return [c, r - 1];
    case 5: return [c + 1, odd ? r : r - 1];
    default: throw new RangeError(`invalid hex edgeIdx: ${edgeIdx}`);
  }
}

/** Standard odd-q flat-top hex center for lattice radius R. */
export function oddQCenter(c, r, R, ox = 0, oy = 0) {
  return [ox + R * (1.5 * c + 1), oy + R * SQRT3 * (r + 0.5 * (c & 1) + 0.5)];
}

/** Signed shoelace area in canvas coords (y-down): positive == CW outer loop, negative == CCW hole. */
export function signedArea(loop) {
  let s = 0;
  for (let i = 0; i < loop.length; i++) {
    const a = loop[i], b = loop[(i + 1) % loop.length];
    s += a[0] * b[1] - b[0] * a[1];
  }
  return 0.5 * s;
}

/**
 * Extract merged outermost closed border loops grouped by faction/owner key.
 * @param {Iterable<{id:string, owner:string}>} ownedHexes
 * @param {(c:number, r:number)=>[number,number]} centerFn
 * @param {number} R Hex radius in world pixels
 * @param {{includeHoles?:boolean}} [opts]
 * @returns {Map<string, Array<Array<[number,number]>>>}
 */
export function computeTerritoryOuterLoops(ownedHexes, centerFn, R, opts = {}) {
  const includeHoles = Boolean(opts.includeHoles);
  const byOwner = new Map();
  for (const item of ownedHexes) {
    if (!item || !item.owner) continue;
    if (!byOwner.has(item.owner)) byOwner.set(item.owner, new Set());
    byOwner.get(item.owner).add(item.id);
  }
  // Quantize vertices to a fine integer grid so shared hex corners stitch cleanly
  const Q = 100 / Math.max(1, R);
  const vKey = (p) => `${Math.round(p[0] * Q)},${Math.round(p[1] * Q)}`;

  const result = new Map();
  for (const owner of [...byOwner.keys()].sort()) {
    const set = byOwner.get(owner);
    const outEdges = new Map(); // startKey -> Array<{a, b, bk, used}>
    const sortedIds = [...set].sort();
    for (const hid of sortedIds) {
      const [c, r] = hid.split(',').map(Number);
      const [cx, cy] = centerFn(c, r);
      const verts = flatHexVertices(cx, cy, R);
      for (let ei = 0; ei < 6; ei++) {
        const [nc, nr] = oddQNeighborForEdge(c, r, ei);
        if (set.has(`${nc},${nr}`)) continue;
        const a = verts[ei], b = verts[(ei + 1) % 6];
        const ak = vKey(a), bk = vKey(b);
        if (!outEdges.has(ak)) outEdges.set(ak, []);
        outEdges.get(ak).push({ a, b, ak, bk, used: false });
      }
    }
    const loops = [];
    for (const ak of [...outEdges.keys()].sort()) {
      for (const e0 of outEdges.get(ak)) {
        if (e0.used) continue;
        const loop = [];
        let cur = e0;
        let guard = 0;
        while (cur && !cur.used && guard++ < 50000) {
          cur.used = true;
          loop.push(cur.a);
          if (cur.bk === e0.ak) break;
          const cands = (outEdges.get(cur.bk) || []).filter((x) => !x.used);
          cur = cands[0] || null;
        }
        if (loop.length >= 3) {
          const area = signedArea(loop);
          if (includeHoles || area > 0) loops.push(loop);
        }
      }
    }
    result.set(owner, loops);
  }
  return result;
}

/** Stroke rounded inward-clipped faction ribbon & crisp outer ink line. */
export function drawTerritoryLoops(ctx, loops, { fill = 'rgba(165, 52, 34, 0.14)', stroke = 'rgba(140, 34, 22, 0.78)', lineWidth = 2.6, ribbonWidth = 10 } = {}) {
  for (const loop of loops) {
    if (loop.length < 3) continue;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(loop[0][0], loop[0][1]);
    for (let i = 1; i < loop.length; i++) ctx.lineTo(loop[i][0], loop[i][1]);
    ctx.closePath();
    ctx.lineJoin = 'round';
    if (ribbonWidth > 0) {
      ctx.save();
      ctx.clip();
      ctx.strokeStyle = fill;
      ctx.lineWidth = ribbonWidth * 2;
      ctx.stroke();
      ctx.restore();
    }
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
    ctx.restore();
  }
}
