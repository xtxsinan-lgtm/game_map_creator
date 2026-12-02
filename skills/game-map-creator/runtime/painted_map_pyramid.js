// ============================================================================
// painted_map_pyramid.js — Multi-LOD WebP Map Pyramid Renderer (Canvas 2D)
//   - Supports dense levels (z0/z1/z2) + sparse high-res whitelist (sparse_levels e.g. z3)
//   - Smoothstep cross-level fade across LEVEL_FADE = [0.7, 1.0] (~2.5 wheel ticks)
//   - Procedural seamless paper/silk micro-grain overlay anchored in world coordinates
//   - Optional mirrored blur margin bleed for ultra-far zoom scroll frames
//   - Zero dependencies; works in browsers and pure math helpers work in headless JSC/Node
// ============================================================================

export const DEFAULT_LEVEL_FADE = Object.freeze([0.7, 1.0]);
export const DEFAULT_GRAIN_FADE = Object.freeze([0.85, 1.45]);

export function smoothstep(a, b, x) {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/**
 * Pick primary pyramid level & optional finer cross-fade level based on physical pixels per canvas pixel.
 * @param {Array<{z:number, width:number, height:number, tiles?:string[]}>} sortedLevels
 * @param {number} canvasW Near-level (z2) width in canvas px
 * @param {number} devPerCanvasPx Physical screen pixels per 1 near-canvas pixel (= zoom * dpr / k)
 * @param {{levelBias?:Record<number,number>, fade?:boolean, fadeRange?:[number,number]}} [opts]
 */
export function pickPyramidLevel(sortedLevels, canvasW, devPerCanvasPx, opts = {}) {
  const bias = opts.levelBias || {};
  const fade = opts.fade !== false;
  const [f0, f1] = opts.fadeRange || DEFAULT_LEVEL_FADE;
  let idx = sortedLevels.length - 1;
  for (let i = 0; i < sortedLevels.length; i++) {
    const lv = sortedLevels[i];
    const scale = lv.width / canvasW;
    const b = bias[lv.z] || 1.0;
    const ratio = devPerCanvasPx / (scale * b);
    if (ratio <= f1 || i === sortedLevels.length - 1) {
      idx = i;
      break;
    }
  }
  const primary = sortedLevels[idx];
  let next = null;
  let nextAlpha = 0;
  if (fade && idx < sortedLevels.length - 1) {
    const scale = primary.width / canvasW;
    const b = bias[primary.z] || 1.0;
    const ratio = devPerCanvasPx / (scale * b);
    if (ratio > f0) {
      next = sortedLevels[idx + 1];
      nextAlpha = smoothstep(f0, f1, ratio);
    }
  }
  return { primary, next, nextAlpha };
}

/** Generate a seamlessly tileable procedural paper/silk micro-grain canvas (for `multiply` blend). */
export function makeSubstrateGrainCanvas(size = 256, opts = {}) {
  if (typeof document === 'undefined') return null;
  const cv = document.createElement('canvas');
  cv.width = cv.height = size;
  const g = cv.getContext('2d');
  if (!g) return null;
  let seed = (opts.seed ?? 0x9E3779B1) | 0;
  const rnd = () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const TAU = Math.PI * 2;
  const warpN = opts.warpN ?? 64;
  const weftN = opts.weftN ?? 56;
  const weave = opts.weave !== false;
  const warpAmp = Array.from({ length: warpN }, () => 0.7 + 0.6 * rnd());
  const weftAmp = Array.from({ length: weftN }, () => 0.7 + 0.6 * rnd());
  const wobX = [1, 2, 3].map((n) => ({ n, a: rnd() * 0.5, p: rnd() * TAU }));
  const wobY = [1, 2, 3].map((n) => ({ n, a: rnd() * 0.5, p: rnd() * TAU }));
  const wob = (ws, u) => ws.reduce((s, w) => s + w.a * Math.sin(TAU * w.n * u + w.p), 0);
  const fib = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    let v = 0;
    const row = new Float32Array(size);
    for (let x = 0; x < size; x++) { v = v * 0.86 + (rnd() - 0.5); row[x] = v; }
    const d = row[size - 1] - row[0];
    for (let x = 0; x < size; x++) fib[y * size + x] = row[x] - d * (x / (size - 1));
  }
  const img = g.createImageData(size, size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let dark = 0.25 * (0.5 + fib[y * size + x]);
      if (weave) {
        const u = x / size, v = y / size;
        const wu = u * warpN + wob(wobY, v);
        const wv = v * weftN + wob(wobX, u);
        const wi = ((Math.floor(wu) % warpN) + warpN) % warpN;
        const vi = ((Math.floor(wv) % weftN) + weftN) % weftN;
        const wp = (0.5 - 0.5 * Math.cos(TAU * wu)) * warpAmp[wi];
        const wf = (0.5 - 0.5 * Math.cos(TAU * wv)) * weftAmp[vi];
        dark = 0.50 * (1 - wp * wf) + 0.22 * (1 - Math.max(wp, wf)) + 0.16 * fib[y * size + x];
      }
      if (rnd() < 0.012) dark += 0.5 + 0.5 * rnd();
      dark = Math.max(0, Math.min(1, dark));
      const o = (y * size + x) * 4;
      img.data[o] = 255 - dark * 235;
      img.data[o + 1] = 255 - dark * 245;
      img.data[o + 2] = 255 - dark * 255;
      img.data[o + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
  return cv;
}

export class PaintedMapPyramid {
  /**
   * @param {{pyramidUrl:string, pyramid:object, projection?:object, pxPerWorld?:number, padLeft?:number, padTop?:number, levelBase?:Record<number,string>, levelBias?:Record<number,number>, fade?:boolean, grainMaxAlpha?:number, onTileLoad?:()=>void}} opts
   */
  constructor(opts) {
    this.baseUrl = String(opts.pyramidUrl || '').replace(/\/+$/, '');
    this.meta = opts.pyramid;
    this.tile = this.meta.tile || 1024;
    this.levelBase = opts.levelBase || {};
    this.levelBias = opts.levelBias || {};
    this.fade = opts.fade !== false;
    this.grainMaxAlpha = opts.grainMaxAlpha ?? 0.06;
    this.onTileLoad = opts.onTileLoad || null;

    const dense = (this.meta.levels || []).map((l) => ({ ...l, sparse: false, tileSet: null }));
    const sparse = (this.meta.sparse_levels || []).map((l) => ({ ...l, sparse: true, tileSet: new Set(l.tiles || []) }));
    this.levels = dense.concat(sparse).sort((a, b) => a.z - b.z);
    const nearLv = dense[dense.length - 1] || this.levels[this.levels.length - 1];
    this.canvasW = nearLv.width;
    this.canvasH = nearLv.height;

    const proj = opts.projection || null;
    this.pxPerWorld = opts.pxPerWorld ?? 54;
    this.padLeft = opts.padLeft ?? 0;
    this.padTop = opts.padTop ?? 0;
    if (proj && proj.hex_size_px) {
      this.k = this.pxPerWorld / proj.hex_size_px;
      this.ox = this.padLeft - (proj.origin_px?.[0] || 0) * this.k;
      this.oy = this.padTop - (proj.origin_px?.[1] || 0) * this.k;
    } else {
      this.k = 1;
      this.ox = 0;
      this.oy = 0;
    }
    this.worldW = this.canvasW * this.k;
    this.worldH = this.canvasH * this.k;
    this._tiles = new Map();
    this._grain = null;
    this._grainPat = null;
  }

  canvasToWorld(cx, cy) {
    return [this.ox + cx * this.k, this.oy + cy * this.k];
  }

  worldToCanvas(wx, wy) {
    return [(wx - this.ox) / this.k, (wy - this.oy) / this.k];
  }

  _getTile(lv, c, r) {
    const tid = `${c}_${r}`;
    if (lv.sparse && lv.tileSet && !lv.tileSet.has(tid)) return null;
    const key = `${lv.z}/${tid}`;
    let rec = this._tiles.get(key);
    if (!rec) {
      const root = (this.levelBase[lv.z] || this.baseUrl).replace(/\/+$/, '');
      const img = new Image();
      img.decoding = 'async';
      rec = { img, ok: false, fail: false };
      img.onload = () => { rec.ok = true; if (this.onTileLoad) this.onTileLoad(); };
      img.onerror = () => { rec.fail = true; };
      img.src = `${root}/${lv.z}/${tid}.webp`;
      this._tiles.set(key, rec);
    }
    return rec.ok ? rec.img : null;
  }

  _drawLevel(ctx, lv, viewWorld, alpha = 1) {
    const sc = lv.width / this.canvasW;
    const T = this.tile;
    const cx0 = Math.max(0, (viewWorld.x0 - this.ox) / this.k * sc);
    const cy0 = Math.max(0, (viewWorld.y0 - this.oy) / this.k * sc);
    const cx1 = Math.min(lv.width, (viewWorld.x1 - this.ox) / this.k * sc);
    const cy1 = Math.min(lv.height, (viewWorld.y1 - this.oy) / this.k * sc);
    if (cx1 <= cx0 || cy1 <= cy0) return 0;
    const c0 = Math.max(0, Math.floor(cx0 / T));
    const r0 = Math.max(0, Math.floor(cy0 / T));
    const c1 = Math.min(lv.cols - 1, Math.floor((cx1 - 1) / T));
    const r1 = Math.min(lv.rows - 1, Math.floor((cy1 - 1) / T));
    const prevAlpha = ctx.globalAlpha;
    if (alpha < 1) ctx.globalAlpha = prevAlpha * alpha;
    let missing = 0;
    for (let r = r0; r <= r1; r++) {
      for (let c = c0; c <= c1; c++) {
        const im = this._getTile(lv, c, r);
        if (!im) { missing++; continue; }
        const wx = this.ox + (c * T / sc) * this.k;
        const wy = this.oy + (r * T / sc) * this.k;
        const ww = (im.naturalWidth / sc) * this.k;
        const wh = (im.naturalHeight / sc) * this.k;
        ctx.drawImage(im, wx, wy, ww, wh);
      }
    }
    ctx.globalAlpha = prevAlpha;
    return missing;
  }

  /**
   * Draw visible pyramid tiles (with coarse fallback + smoothstep cross-fade + world-locked grain).
   * @param {CanvasRenderingContext2D} ctx Already transformed into world coordinates
   * @param {{x0:number, y0:number, x1:number, y1:number}} viewWorld
   * @param {number} zoom World-to-CSS-pixel zoom scale
   * @param {number} [dpr]
   */
  draw(ctx, viewWorld, zoom, dpr = 1) {
    const devPerCanvasPx = (zoom * dpr) / this.k;
    const pick = pickPyramidLevel(this.levels, this.canvasW, devPerCanvasPx, {
      levelBias: this.levelBias,
      fade: this.fade,
    });
    // Always ensure a dense fallback underneath sparse or still-loading tiles
    const fallbackDense = [...this.levels].reverse().find((l) => !l.sparse && l.z < pick.primary.z);
    if (pick.primary.sparse && fallbackDense) {
      this._drawLevel(ctx, fallbackDense, viewWorld, 1);
    } else if (this.levels[0].z < pick.primary.z) {
      this._drawLevel(ctx, this.levels[0], viewWorld, 1);
    }
    this._drawLevel(ctx, pick.primary, viewWorld, 1);
    if (pick.next && pick.nextAlpha > 0.005) {
      this._drawLevel(ctx, pick.next, viewWorld, pick.nextAlpha);
    }
    // World-anchored substrate micro-grain at high zoom
    if (this.grainMaxAlpha > 0 && devPerCanvasPx > DEFAULT_GRAIN_FADE[0]) {
      if (!this._grain) this._grain = makeSubstrateGrainCanvas(256);
      if (this._grain) {
        if (!this._grainPat) this._grainPat = ctx.createPattern(this._grain, 'repeat');
        const ga = this.grainMaxAlpha * smoothstep(DEFAULT_GRAIN_FADE[0], DEFAULT_GRAIN_FADE[1], devPerCanvasPx);
        ctx.save();
        ctx.globalCompositeOperation = 'multiply';
        ctx.globalAlpha = ga;
        const step = this.k * 0.5;
        ctx.translate(this.ox, this.oy);
        ctx.scale(step, step);
        ctx.fillStyle = this._grainPat;
        ctx.fillRect(0, 0, this.canvasW * 2, this.canvasH * 2);
        ctx.restore();
      }
    }
    return pick;
  }
}
