// ============================================================================
// roads_renderer.js — Dual-Style Ancient/Fantasy Road Network (D-200/D-202/D-233)
//   - All-pairs Dijkstra edge-betweenness centrality -> organic trunk vs branch widths
//   - Deduplicated edge-graph Laplacian smoothing + Catmull-Rom splines
//   - C^infinity smooth radial contraction strictly inside each hex safe disc & edge capsule
//     (guarantees visual curves NEVER spill into adjacent water/impassable hexes — PFT-058/PFT-059!)
//   - Continuous logistic zoom blend: far calligraphic brush <-> near worn dirt track w/ wheel ruts
//   - Pure functions (zero imports) — works in browser & headless JSC/Node
// ============================================================================

export const DEFAULT_ROAD_STYLE = Object.freeze({
  brushBasePx: 2.4,
  brushTrafficPx: 2.4,
  zoomExp: 0.32,
  brushRgb: '150, 36, 22',
  brushPoolRgb: '84, 22, 12',
  brushHaloRgb: '246, 234, 206',
  earthBase: 12,
  earthTraffic: 14,
  earthRgb: '150, 112, 68',
  earthCoreRgb: '238, 220, 180',
  rutRgb: '86, 58, 34',
  blendZ0: 0.6,
  blendK: 5,
  pressureAmp: 0.45,
  taperPx: 22,
});

const SMOOTH_ITERS = 6;
const SMOOTH_LAMBDA = 0.5;
const HEX_NODE_DISK_FRAC = 0.38;
const HEX_SEG_CAPSULE_FRAC = 0.42;
const SAMPLES_PER_SEG = 8;

function edgeKey(a, b) {
  return a < b ? `${a}|${b}` : `${b}|${a}`;
}

/** C^infinity radial contraction mapping R^2 strictly inside disk radius rMax. */
export function smoothContractVec(dx, dy, rMax) {
  const s = 1 / Math.hypot(1, Math.hypot(dx, dy) / Math.max(1e-6, rMax));
  return [dx * s, dy * s];
}

/** C^infinity contraction keeping point q strictly inside capsule around segment (a, b). */
export function contractToCapsule(q, a, b, rCap) {
  const vx = b[0] - a[0], vy = b[1] - a[1];
  const lenSq = vx * vx + vy * vy;
  if (lenSq < 1e-6) return q;
  const t = ((q[0] - a[0]) * vx + (q[1] - a[1]) * vy) / lenSq;
  const halfLen = 0.5 * Math.sqrt(lenSq);
  const mx = 0.5 * (a[0] + b[0]), my = 0.5 * (a[1] + b[1]);
  const ux = vx / (2 * halfLen), uy = vy / (2 * halfLen);
  const uRaw = (t - 0.5) * 2 * halfLen;
  const nRaw = -(q[0] - mx) * uy + (q[1] - my) * ux;
  const uLim = halfLen + 0.35 * rCap;
  const uSm = uRaw / Math.hypot(1, Math.abs(uRaw) / uLim);
  const nSm = nRaw / Math.hypot(1, Math.abs(nRaw) / rCap);
  return [mx + ux * uSm - uy * nSm, my + uy * uSm + ux * nSm];
}

/** Deterministic all-pairs Dijkstra edge-betweenness normalized to [0, 1]. */
export function computeRoadTrafficWeights(roads) {
  const adj = new Map();
  roads.forEach((rd, idx) => {
    if (!rd || !rd.a || !rd.b || !(rd.days > 0)) return;
    if (!adj.has(rd.a)) adj.set(rd.a, []);
    if (!adj.has(rd.b)) adj.set(rd.b, []);
    adj.get(rd.a).push({ to: rd.b, w: rd.days, idx });
    adj.get(rd.b).push({ to: rd.a, w: rd.days, idx });
  });
  const nodes = [...adj.keys()].sort();
  const counts = new Array(roads.length).fill(0);
  for (const src of nodes) {
    const dist = new Map([[src, 0]]);
    const prevRoad = new Map();
    const prevNode = new Map();
    const done = new Set();
    for (;;) {
      let u = null;
      for (const n of nodes) {
        if (done.has(n) || !dist.has(n)) continue;
        if (u === null || dist.get(n) < dist.get(u)) u = n;
      }
      if (u === null) break;
      done.add(u);
      const du = dist.get(u);
      for (const e of adj.get(u)) {
        const nd = du + e.w;
        if (!dist.has(e.to) || nd < dist.get(e.to)) {
          dist.set(e.to, nd);
          prevRoad.set(e.to, e.idx);
          prevNode.set(e.to, u);
        }
      }
    }
    for (const dst of nodes) {
      if (dst <= src || !prevNode.has(dst)) continue;
      let cur = dst;
      while (cur !== src) {
        counts[prevRoad.get(cur)]++;
        cur = prevNode.get(cur);
      }
    }
  }
  const mx = Math.max(1, ...counts);
  return counts.map((c) => c / mx);
}

function catmullRom(p0, p1, p2, p3, t) {
  const t2 = t * t, t3 = t2 * t;
  return [
    0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
    0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3),
  ];
}

/**
 * Build deduplicated smoothed splines with safe hex-disc contraction.
 * @param {Array<{a:string, b:string, days:number, hexes:string[]}>} roads
 * @param {(hexId:string)=>[number,number]} hexCenterFn
 * @param {number} hexR Hex radius in world pixels
 */
export function buildRoadNetwork(roads, hexCenterFn, hexR = 54) {
  const weights = computeRoadTrafficWeights(roads);
  const nbrs = new Map();
  const rawPos = new Map();
  const anchors = new Set();
  const order = roads.map((_, i) => i).sort((i, j) => weights[j] - weights[i]);
  const ownedEdges = new Set();
  const chains = [];

  for (const idx of order) {
    const hs = roads[idx].hexes || [];
    if (hs.length < 2) continue;
    anchors.add(hs[0]);
    anchors.add(hs[hs.length - 1]);
    let cur = [];
    for (let k = 0; k < hs.length - 1; k++) {
      const u = hs[k], v = hs[k + 1];
      const ek = edgeKey(u, v);
      if (!rawPos.has(u)) rawPos.set(u, hexCenterFn(u));
      if (!rawPos.has(v)) rawPos.set(v, hexCenterFn(v));
      if (!nbrs.has(u)) nbrs.set(u, new Set());
      if (!nbrs.has(v)) nbrs.set(v, new Set());
      nbrs.get(u).add(v);
      nbrs.get(v).add(u);
      if (ownedEdges.has(ek)) {
        if (cur.length >= 2) chains.push({ hexes: cur, weight: weights[idx], roadIdx: idx });
        cur = [];
        continue;
      }
      ownedEdges.add(ek);
      if (cur.length === 0) cur.push(u);
      cur.push(v);
    }
    if (cur.length >= 2) chains.push({ hexes: cur, weight: weights[idx], roadIdx: idx });
  }
  for (const [hid, ns] of nbrs.entries()) {
    if (ns.size >= 3) anchors.add(hid); // Degree-3+ junctions stay pinned
  }

  // Laplacian smooth non-anchor nodes, keeping every point strictly inside its hex safe disc
  const pos = new Map();
  for (const [k, v] of rawPos.entries()) pos.set(k, [v[0], v[1]]);
  const rDisk = hexR * HEX_NODE_DISK_FRAC;
  const rCap = hexR * HEX_SEG_CAPSULE_FRAC;
  const nodeIds = [...pos.keys()].sort();
  for (let it = 0; it < SMOOTH_ITERS; it++) {
    const next = new Map();
    for (const id of nodeIds) {
      if (anchors.has(id)) { next.set(id, pos.get(id)); continue; }
      const ns = [...nbrs.get(id)];
      let mx = 0, my = 0;
      for (const n of ns) { const p = pos.get(n); mx += p[0]; my += p[1]; }
      mx /= ns.length; my /= ns.length;
      const cur = pos.get(id);
      const raw = rawPos.get(id);
      const tx = cur[0] + SMOOTH_LAMBDA * (mx - cur[0]);
      const ty = cur[1] + SMOOTH_LAMBDA * (my - cur[1]);
      const [cdx, cdy] = smoothContractVec(tx - raw[0], ty - raw[1], rDisk);
      next.set(id, [raw[0] + cdx, raw[1] + cdy]);
    }
    for (const [k, v] of next.entries()) pos.set(k, v);
  }

  // Sample Catmull-Rom splines & contract interior samples into segment capsules
  return chains.map((ch) => {
    const pts = ch.hexes.map((h) => pos.get(h));
    const raws = ch.hexes.map((h) => rawPos.get(h));
    const samples = [];
    let arc = 0;
    for (let i = 0; i < pts.length - 1; i++) {
      const p0 = pts[Math.max(0, i - 1)];
      const p1 = pts[i], p2 = pts[i + 1];
      const p3 = pts[Math.min(pts.length - 1, i + 2)];
      const steps = i === pts.length - 2 ? SAMPLES_PER_SEG + 1 : SAMPLES_PER_SEG;
      for (let s = 0; s < steps; s++) {
        const t = s / SAMPLES_PER_SEG;
        const q = contractToCapsule(catmullRom(p0, p1, p2, p3, t), raws[i], raws[i + 1], rCap);
        if (samples.length) {
          const prev = samples[samples.length - 1];
          arc += Math.hypot(q[0] - prev.x, q[1] - prev.y);
        }
        samples.push({ x: q[0], y: q[1], s: arc, nx: 0, ny: 1 });
      }
    }
    for (let i = 0; i < samples.length; i++) {
      const a = samples[Math.max(0, i - 1)], b = samples[Math.min(samples.length - 1, i + 1)];
      const L = Math.hypot(b.x - a.x, b.y - a.y) || 1;
      samples[i].nx = -(b.y - a.y) / L;
      samples[i].ny = (b.x - a.x) / L;
    }
    return { ...ch, length: arc, samples };
  });
}

/** Logistic brush weight: ~1 when zoomed far out, ~0 when zoomed close in (no piecewise kink). */
export function roadBrushBlend(zoom, style = DEFAULT_ROAD_STYLE) {
  return 1 / (1 + Math.pow(Math.max(1e-4, zoom) / style.blendZ0, style.blendK));
}

function fillRibbon(ctx, samples, halfWidthFn, fillStyle) {
  if (samples.length < 2) return;
  ctx.beginPath();
  for (let i = 0; i < samples.length; i++) {
    const p = samples[i], hw = halfWidthFn(p, i);
    const x = p.x + p.nx * hw, y = p.y + p.ny * hw;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  for (let i = samples.length - 1; i >= 0; i--) {
    const p = samples[i], hw = halfWidthFn(p, i);
    ctx.lineTo(p.x - p.nx * hw, p.y - p.ny * hw);
  }
  ctx.closePath();
  ctx.fillStyle = fillStyle;
  ctx.fill();
}

/** Draw entire dual-style road network in world coordinates. */
export function drawRoadNetwork(ctx, network, zoom, style = DEFAULT_ROAD_STYLE) {
  const wBrush = roadBrushBlend(zoom, style);
  const wEarth = 1 - wBrush;
  if (wEarth > 0.02) {
    ctx.save();
    for (const ch of network) {
      const baseW = (style.earthBase + style.earthTraffic * Math.pow(ch.weight, 1.5)) * 0.5;
      ctx.globalCompositeOperation = 'multiply';
      fillRibbon(ctx, ch.samples, (p) => baseW * (0.9 + 0.14 * Math.sin(p.s * 0.09)), `rgba(${style.earthRgb}, ${0.38 * wEarth})`);
      ctx.globalCompositeOperation = 'source-over';
      fillRibbon(ctx, ch.samples, (p) => baseW * 0.58 * (0.92 + 0.1 * Math.cos(p.s * 0.11)), `rgba(${style.earthCoreRgb}, ${0.28 * wEarth})`);
      if (ch.weight > 0.18) {
        ctx.strokeStyle = `rgba(${style.rutRgb}, ${0.25 * wEarth * Math.min(1, ch.weight * 1.4)})`;
        ctx.lineWidth = 1.1;
        for (const side of [-1, 1]) {
          ctx.beginPath();
          ch.samples.forEach((p, i) => {
            const off = side * baseW * 0.34;
            const x = p.x + p.nx * off, y = p.y + p.ny * off;
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          });
          ctx.stroke();
        }
      }
    }
    ctx.restore();
  }
  if (wBrush > 0.02) {
    ctx.save();
    const invZ = 1 / Math.max(0.08, zoom);
    for (const ch of network) {
      const pxW = (style.brushBasePx + style.brushTrafficPx * Math.pow(ch.weight, 1.5)) * Math.pow(zoom, style.zoomExp);
      const halfW = 0.5 * pxW * invZ;
      const taper = (p) => {
        const dEnd = Math.min(p.s, ch.length - p.s);
        return 0.35 + 0.65 * (1 - Math.exp(-dEnd / style.taperPx));
      };
      const press = (p) => 1 + style.pressureAmp * 0.4 * Math.sin(p.s * 0.045 + ch.roadIdx * 1.7);
      fillRibbon(ctx, ch.samples, (p) => halfW * 1.55 * taper(p), `rgba(${style.brushHaloRgb}, ${0.26 * wBrush})`);
      fillRibbon(ctx, ch.samples, (p) => halfW * taper(p) * press(p), `rgba(${style.brushRgb}, ${0.78 * wBrush})`);
      fillRibbon(ctx, ch.samples, (p) => halfW * 0.36 * taper(p), `rgba(${style.brushPoolRgb}, ${0.42 * wBrush})`);
    }
    ctx.restore();
  }
}
