// ============================================================================
// cloud_fog_deck.js — Whole-Map Continuous Ink-Wash Cloud Fog Deck & Smooth
//   Feathered 4-Tier Fog-of-War Washes (D-073 / D-076 / D-465 / D-469)
//   - Unexplored (L0): continuous anisotropic 2.5:1 drifting cloud deck with
//     raised peak floor (`elevFloor = 0.85`) and smooth coast fade-in mask.
//   - Explored 4-tier sight (T0–T3): noise-free, line-free nested blurred hex
//     washes (D-469) replacing noisy scalar mist:
//       1. Desaturation/ink wash (`color` composite, gated by `allowNonSeparableBlend`)
//       2. Harmonized veil + soft boundary lip + L0->T0 coast haze (`fogTint` aligned)
//       3. Optional territory ownership re-lay over desaturated T0 (clipped inside explored)
//   - Zero dependencies; pure math works in headless JSC/Node, Canvas 2D in browser.
// ============================================================================

export const DEFAULT_FOG_TIER_SPEC = Object.freeze({
  maskScale: 4,
  blurNarrow: 6,
  blurWide: 8,
  blurExplored: 12,
  edge: Object.freeze([0.22, 0.16, 0.14]),
  lip: Object.freeze([0.34, 0.20, 0.12]),
  lipLo: 0.10,
  inkColor: Object.freeze([190, 174, 148]),
  ink: Object.freeze([0.84, 0.32, 0.12]),
  veil: Object.freeze([0.27, 0.10, 0.04]),
  veilMid: 0.30,
  fogTint: 0.55,
  srcWide: Object.freeze([true, false, false]),
  terrFrom: 0.60,
  terrSpan: 0.25,
  l0Lo: 0.08,
  l0Hi: 0.62,
  l0Veil: 0.08,
  deckFadeLo: 0.06,
  deckFadeHi: 0.42,
  fogOffAlpha: 0.36,
  paperFadeMax: 0.65,
  paperSkipAt: 0.95,
  elevFloor: 0.85,
});

function clamp01(x) {
  return x < 0 ? 0 : (x > 1 ? 1 : x);
}

function smoothstep01(a, b, x) {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
}

/**
 * Unexplored peak thinning factor (D-469): raises the minimum cloud density floor
 * to `0.85` (from `0.45`) so unexplored snow peaks never bleed through as explored.
 */
export function fogElevationScale(elevMask, floor = DEFAULT_FOG_TIER_SPEC.elevFloor) {
  const f = clamp01(floor);
  return f + (1 - f) * clamp01(elevMask);
}

/**
 * Compute overall feathered tier wash opacity given overview `paperBlend` and
 * user `showFogVeil` toggle (keeps subtle 0.36 tier readability when cloud veil is off).
 */
export function computeTierRenderAlpha(
  { paperBlend = 0, showFogVeil = true } = {},
  spec = DEFAULT_FOG_TIER_SPEC,
) {
  if (paperBlend >= spec.paperSkipAt) return 0;
  const fadePaper = 1 - Math.max(0, Math.min(spec.paperFadeMax, paperBlend * spec.paperFadeMax));
  const a = (showFogVeil ? 1 : spec.fogOffAlpha) * fadePaper;
  return a < 0.01 ? 0 : a;
}

/**
 * Pure per-pixel evaluator for D-469 smooth feathered 4-tier fog-of-war washes.
 * @param {[number,number,number]} vNarrow Blurred coverage [>=T1, >=T2, >=T3] at narrow blur (0..1)
 * @param {[number,number,number]} vWide Blurred coverage [>=T1, >=T2, >=T3] at wide blur (0..1)
 * @param {number} vExplored Blurred coverage [>=T0] (0..1)
 * @param {{lit?:number[], mid?:number[], fogRgb?:number[]|null}} [palette]
 * @param {typeof DEFAULT_FOG_TIER_SPEC} [spec]
 * @returns {{inkAlpha:number, veilAlpha:number, veilRgb:[number,number,number], terrRelayAlpha:number, coastDeckFade:number}}
 */
export function computeTierWashSample(
  vNarrow,
  vWide,
  vExplored,
  palette = null,
  spec = DEFAULT_FOG_TIER_SPEC,
) {
  const lit = palette?.lit || [244, 238, 224];
  const mid = palette?.mid || [226, 217, 198];
  const fogRgb = palette?.fogRgb || null;

  let keepV = 1;
  let keepI = 1;
  let o1 = 0;
  let lipSum = 0;
  let aSum = 0;

  for (let k = 0; k < 3; k++) {
    const vn = clamp01(vNarrow[k] ?? 0);
    const vw = clamp01(vWide[k] ?? 0);
    const vk = spec.srcWide[k] ? vw : vn;
    const ek = spec.edge[k];
    const out = 1 - smoothstep01(0.5 - ek, 0.5 + ek, vk);
    if (k === 0) o1 = smoothstep01(spec.terrFrom, spec.terrFrom + spec.terrSpan, 1 - vk);
    const lip = smoothstep01(spec.lipLo, 0.5, vw) * out * spec.lip[k];
    const base = spec.veil[k] * out;
    keepV *= 1 - Math.min(0.95, base + lip);
    keepI *= 1 - spec.ink[k] * out;
    lipSum += lip;
    aSum += base + lip;
  }

  const vE = clamp01(vExplored);
  const l0a = spec.l0Veil * (1 - smoothstep01(spec.l0Lo, spec.l0Hi, vE));
  keepV *= 1 - l0a;
  const coastDeckFade = 1 - smoothstep01(spec.deckFadeLo, spec.deckFadeHi, vE);
  const terrRelayAlpha = o1 * smoothstep01(0.5, 0.9, vE);

  const vm = spec.veilMid * (1 - (aSum > 1e-4 ? lipSum / aSum : 0));
  const veilAlpha = 1 - keepV;
  const fw = spec.fogTint
    ? Math.min(1, spec.fogTint + (veilAlpha > 1e-4 ? l0a / veilAlpha : 0) * (1 - spec.fogTint))
    : 0;
  const veilRgb = [0, 0, 0];
  for (let k = 0; k < 3; k++) {
    const baseCol = lit[k] + (mid[k] - lit[k]) * vm;
    veilRgb[k] = fogRgb ? baseCol + (fogRgb[k] - baseCol) * fw : baseCol;
  }

  return {
    inkAlpha: 1 - keepI,
    veilAlpha,
    veilRgb,
    terrRelayAlpha,
    coastDeckFade,
  };
}

const HEX_COS = Array.from({ length: 6 }, (_, i) => Math.cos((i * Math.PI) / 3));
const HEX_SIN = Array.from({ length: 6 }, (_, i) => Math.sin((i * Math.PI) / 3));

/**
 * Canvas 2D renderer for D-469 smooth feathered 4-tier fog-of-war washes.
 * Produces three low-res feathered layers (desaturation ink, harmonized veil,
 * and territory re-lay mask) plus a Float32Array `exploredFade` mask to fold
 * directly into the L0 cloud deck without allocating an extra per-frame canvas.
 */
export class CloudFogTierWashes {
  /**
   * @param {{worldW:number, worldH:number, hexRadius:number, palette?:{lit:number[], mid:number[], fogRgb?:number[]}, spec?:typeof DEFAULT_FOG_TIER_SPEC}} opts
   */
  constructor(opts) {
    this.worldW = opts.worldW;
    this.worldH = opts.worldH;
    this.hexRadius = opts.hexRadius;
    this.spec = { ...DEFAULT_FOG_TIER_SPEC, ...(opts.spec || {}) };
    this.palette = opts.palette || {
      lit: [244, 238, 224],
      mid: [226, 217, 198],
      fogRgb: [232, 224, 206],
    };
    this.ms = Math.max(1, Math.round(this.spec.maskScale || 4));
    this.mw = Math.max(1, Math.ceil(this.worldW / this.ms));
    this.mh = Math.max(1, Math.ceil(this.worldH / this.ms));
    this._empty = true;
    this.exploredFade = null;
    this._terrStale = true;
    this._terrSrc = null;
    this._terrRev = -1;
    this._maskCv = null;
    this._blurCv = null;
    this.inkCanvas = null;
    this.veilCanvas = null;
    this.terrMaskCanvas = null;
    this.terrCanvas = null;
  }

  clear() {
    this._empty = true;
    this.exploredFade = null;
    this._terrStale = true;
    for (const cv of [this.inkCanvas, this.veilCanvas, this.terrCanvas]) {
      if (cv) cv.getContext('2d').clearRect(0, 0, this.mw, this.mh);
    }
  }

  /**
   * Rebuild feathered tier canvases from hex visibility records.
   * @param {Iterable<{x:number, y:number, explored:boolean, tier:number}>} hexStates
   */
  rebuild(hexStates) {
    if (typeof document === 'undefined') return;
    const makeCv = () => {
      const c = document.createElement('canvas');
      c.width = this.mw;
      c.height = this.mh;
      return c;
    };
    if (!this._maskCv) {
      this._maskCv = makeCv();
      this._blurCv = makeCv();
      this.inkCanvas = makeCv();
      this.veilCanvas = makeCv();
      this.terrMaskCanvas = makeCv();
      this.terrCanvas = makeCv();
    }
    const items = Array.isArray(hexStates) ? hexStates : [...hexStates];
    const mctx = this._maskCv.getContext('2d');
    const bctx = this._blurCv.getContext('2d', { willReadFrequently: true });
    const hexR = (this.hexRadius / this.ms) * 1.012;

    const fillMinTier = (minTier, color) => {
      mctx.fillStyle = color;
      mctx.beginPath();
      for (let i = 0; i < items.length; i++) {
        const h = items[i];
        if (!h || !h.explored || (h.tier ?? 0) < minTier) continue;
        const cx = h.x / this.ms;
        const cy = h.y / this.ms;
        mctx.moveTo(cx + hexR, cy);
        for (let k = 1; k < 6; k++) {
          mctx.lineTo(cx + hexR * HEX_COS[k], cy + hexR * HEX_SIN[k]);
        }
        mctx.closePath();
      }
      mctx.fill();
    };

    const blurMask = (px) => {
      bctx.clearRect(0, 0, this.mw, this.mh);
      if ('filter' in bctx) bctx.filter = `blur(${px}px)`;
      bctx.drawImage(this._maskCv, 0, 0);
      if ('filter' in bctx) bctx.filter = 'none';
      return bctx.getImageData(0, 0, this.mw, this.mh).data;
    };

    // Pack >=T1 (R), >=T2 (G), >=T3 (B) into one mask canvas and blur twice
    mctx.globalCompositeOperation = 'source-over';
    mctx.fillStyle = '#000';
    mctx.fillRect(0, 0, this.mw, this.mh);
    mctx.globalCompositeOperation = 'lighter';
    fillMinTier(1, '#f00');
    fillMinTier(2, '#0f0');
    fillMinTier(3, '#00f');
    const mNarrow = blurMask(this.spec.blurNarrow);
    const mWide = blurMask(this.spec.blurWide);

    // Explored mask (>=T0) driving L0->T0 coast haze & cloud-deck coast fade
    mctx.globalCompositeOperation = 'source-over';
    mctx.fillStyle = '#000';
    mctx.fillRect(0, 0, this.mw, this.mh);
    mctx.globalCompositeOperation = 'lighter';
    fillMinTier(0, '#f00');
    const mExplored = blurMask(this.spec.blurExplored);

    const nPix = this.mw * this.mh;
    if (!this.exploredFade || this.exploredFade.length !== nPix) {
      this.exploredFade = new Float32Array(nPix);
    }
    const iCtx = this.inkCanvas.getContext('2d');
    const vCtx = this.veilCanvas.getContext('2d');
    const tCtx = this.terrMaskCanvas.getContext('2d');
    const iImg = iCtx.createImageData(this.mw, this.mh);
    const vImg = vCtx.createImageData(this.mw, this.mh);
    const tImg = tCtx.createImageData(this.mw, this.mh);
    const [ir, ig, ib] = this.spec.inkColor;

    for (let p = 0, o = 0; p < nPix; p++, o += 4) {
      const sample = computeTierWashSample(
        [mNarrow[o] / 255, mNarrow[o + 1] / 255, mNarrow[o + 2] / 255],
        [mWide[o] / 255, mWide[o + 1] / 255, mWide[o + 2] / 255],
        mExplored[o] / 255,
        this.palette,
        this.spec,
      );
      this.exploredFade[p] = sample.coastDeckFade;
      vImg.data[o] = sample.veilRgb[0];
      vImg.data[o + 1] = sample.veilRgb[1];
      vImg.data[o + 2] = sample.veilRgb[2];
      vImg.data[o + 3] = Math.round(sample.veilAlpha * 255);
      iImg.data[o] = ir;
      iImg.data[o + 1] = ig;
      iImg.data[o + 2] = ib;
      iImg.data[o + 3] = Math.round(sample.inkAlpha * 255);
      tImg.data[o + 3] = Math.round(sample.terrRelayAlpha * 255);
    }

    iCtx.putImageData(iImg, 0, 0);
    vCtx.putImageData(vImg, 0, 0);
    tCtx.putImageData(tImg, 0, 0);
    this._terrStale = true;
    this._empty = false;
  }

  /**
   * Draw the 3 feathered tier passes (desaturation ink, harmonized veil, territory re-lay).
   * @param {CanvasRenderingContext2D} ctx
   * @param {{paperBlend?:number, showFogVeil?:boolean, allowNonSeparableBlend?:boolean, territoryCanvas?:HTMLCanvasElement|null, territoryRev?:number}} [state]
   */
  draw(ctx, state = {}) {
    if (this._empty || !this.veilCanvas) return;
    const alpha = computeTierRenderAlpha(state, this.spec);
    if (alpha <= 0) return;

    const allowColor = state.allowNonSeparableBlend !== false;
    const terrSrc = state.territoryCanvas || null;
    const terrRev = state.territoryRev ?? 0;

    ctx.save();
    ctx.imageSmoothingEnabled = true;
    if (allowColor && this.inkCanvas) {
      ctx.globalCompositeOperation = 'color';
      ctx.globalAlpha = alpha;
      ctx.drawImage(this.inkCanvas, 0, 0, this.worldW, this.worldH);
      ctx.globalCompositeOperation = 'source-over';
    }
    ctx.globalAlpha = alpha;
    ctx.drawImage(this.veilCanvas, 0, 0, this.worldW, this.worldH);

    if (terrSrc && terrSrc.width > 0 && this.terrCanvas && this.terrMaskCanvas) {
      if (this._terrStale || this._terrSrc !== terrSrc || this._terrRev !== terrRev) {
        const tc = this.terrCanvas.getContext('2d');
        tc.globalCompositeOperation = 'source-over';
        tc.clearRect(0, 0, this.mw, this.mh);
        tc.drawImage(terrSrc, 0, 0, this.mw, this.mh);
        tc.globalCompositeOperation = 'destination-in';
        tc.drawImage(this.terrMaskCanvas, 0, 0);
        tc.globalCompositeOperation = 'source-over';
        this._terrStale = false;
        this._terrSrc = terrSrc;
        this._terrRev = terrRev;
      }
      ctx.globalAlpha = alpha;
      ctx.drawImage(this.terrCanvas, 0, 0, this.worldW, this.worldH);
    }
    ctx.restore();
  }
}

function hash2(x, y, seed = 1337) {
  let n = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(seed, 1442695041);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function tileableValueNoise(u, v, px, py, seed) {
  const x = ((u % 1) + 1) % 1 * px;
  const y = ((v % 1) + 1) % 1 * py;
  const x0 = Math.floor(x) % px, y0 = Math.floor(y) % py;
  const x1 = (x0 + 1) % px, y1 = (y0 + 1) % py;
  const fx = x - Math.floor(x), fy = y - Math.floor(y);
  const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
  const a = hash2(x0, y0, seed), b = hash2(x1, y0, seed);
  const c = hash2(x0, y1, seed), d = hash2(x1, y1, seed);
  return a + (b - a) * sx + (c + (d - c) * sx - (a + (b - a) * sx)) * sy;
}

/** Anisotropic tileable FBM (2.5:1 horizontal cloud bank ratio per D-076). */
export function sampleCloudBank(u, v, seed = 7) {
  let sum = 0, amp = 0.5, norm = 0;
  const octs = [[4, 10], [8, 20], [16, 40], [32, 80]];
  for (let i = 0; i < octs.length; i++) {
    sum += tileableValueNoise(u, v, octs[i][0], octs[i][1], seed + i * 97) * amp;
    norm += amp;
    amp *= 0.5;
  }
  return sum / norm;
}

export class CloudFogDeck {
  /**
   * @param {{worldW:number, worldH:number, cols:number, rows:number, fieldW?:number, fieldH?:number, palette?:{lit:number[], mid:number[], shade:number[]}, driftPxPerSec?:number, maxAlpha?:number, mistAlpha?:number}} opts
   */
  constructor(opts) {
    this.worldW = opts.worldW;
    this.worldH = opts.worldH;
    this.cols = opts.cols;
    this.rows = opts.rows;
    this.fw = opts.fieldW || 216;
    this.fh = opts.fieldH || 138;
    this.driftPxPerSec = opts.driftPxPerSec ?? 3.8;
    this.maxAlpha = opts.maxAlpha ?? 0.90;
    this.mistAlpha = opts.mistAlpha ?? 0.34;
    this.palette = opts.palette || {
      lit: [244, 238, 224],
      mid: [226, 217, 198],
      shade: [194, 184, 166],
    };
    this._noise = null;
    this._maskCanvas = null;
    this._compCanvas = null;
    this._bakeNoiseTile(320, 192);
  }

  _bakeNoiseTile(w, h) {
    if (typeof document === 'undefined') return;
    const cv = document.createElement('canvas');
    cv.width = w; cv.height = h;
    const ctx = cv.getContext('2d');
    const img = ctx.createImageData(w, h);
    const { lit, mid, shade } = this.palette;
    for (let y = 0; y < h; y++) {
      const v = y / h;
      for (let x = 0; x < w; x++) {
        const u = x / w;
        const n = sampleCloudBank(u, v, 17);
        const nUp = sampleCloudBank(u, v - 1.5 / h, 17);
        const topLit = Math.max(0, Math.min(1, 0.5 + (n - nUp) * 5.0));
        const density = 1 / (1 + Math.exp(-9.5 * (n - 0.44)));
        const o = (y * w + x) * 4;
        const r = shade[0] * (1 - topLit) + (mid[0] * 0.45 + lit[0] * 0.55) * topLit;
        const g = shade[1] * (1 - topLit) + (mid[1] * 0.45 + lit[1] * 0.55) * topLit;
        const b = shade[2] * (1 - topLit) + (mid[2] * 0.45 + lit[2] * 0.55) * topLit;
        img.data[o] = r;
        img.data[o + 1] = g;
        img.data[o + 2] = b;
        img.data[o + 3] = Math.round(density * 255);
      }
    }
    ctx.putImageData(img, 0, 0);
    this._noise = cv;
  }

  /**
   * Rebuild smooth fog/mist mask from per-hex visibility (0 = unexplored, 1 = explored/stale, 2 = live sight).
   * When paired with `CloudFogTierWashes` (D-469), pass `{ unexploredOnly: true, coastFade, coastFadeW, coastFadeH }`
   * to zero explored-area scalar mist and fold the smooth coast fade directly into the L0 deck mask.
   * @param {(c:number, r:number)=>number} getVisFn
   * @param {(u:number, v:number)=>number} [peakKeepFn] Optional 0.85..1.0 factor thinning clouds over peaks
   * @param {{unexploredOnly?:boolean, coastFade?:Float32Array|null, coastFadeW?:number, coastFadeH?:number}|null} [opts]
   */
  rebuild(getVisFn, peakKeepFn = null, opts = null) {
    if (typeof document === 'undefined') return;
    if (!this._maskCanvas) {
      this._maskCanvas = document.createElement('canvas');
      this._maskCanvas.width = this.fw;
      this._maskCanvas.height = this.fh;
    }
    const unexploredOnly = Boolean(opts && opts.unexploredOnly);
    const cf = opts && opts.coastFade ? opts.coastFade : null;
    const cfW = opts && opts.coastFadeW ? opts.coastFadeW : 0;
    const cfH = opts && opts.coastFadeH ? opts.coastFadeH : 0;
    const ctx = this._maskCanvas.getContext('2d');
    const img = ctx.createImageData(this.fw, this.fh);
    for (let y = 0; y < this.fh; y++) {
      const v = (y + 0.5) / this.fh;
      const r = Math.min(this.rows - 1, Math.floor(v * this.rows));
      const cfy = cf && cfH > 0 ? Math.min(cfH - 1, Math.floor(v * cfH)) : 0;
      for (let x = 0; x < this.fw; x++) {
        const u = (x + 0.5) / this.fw;
        const c = Math.min(this.cols - 1, Math.floor(u * this.cols));
        const vis = getVisFn(c, r);
        let a = vis <= 0 ? this.maxAlpha : (!unexploredOnly && vis === 1 ? this.mistAlpha : 0);
        if (peakKeepFn) a *= peakKeepFn(u, v);
        if (cf && cfW > 0 && cfH > 0 && a > 0) {
          const cfx = Math.min(cfW - 1, Math.floor(u * cfW));
          a *= cf[cfy * cfW + cfx];
        }
        const o = (y * this.fw + x) * 4;
        img.data[o] = this.palette.mid[0];
        img.data[o + 1] = this.palette.mid[1];
        img.data[o + 2] = this.palette.mid[2];
        img.data[o + 3] = Math.round(Math.max(0, Math.min(1, a)) * 255);
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  /** Render softly drifting ink-wash mist deck across visible world bounds. */
  draw(ctx, timeSec = 0, opacity = 1) {
    if (!this._maskCanvas || !this._noise || opacity <= 0.005) return;
    if (!this._compCanvas) {
      this._compCanvas = document.createElement('canvas');
      this._compCanvas.width = this.fw * 2;
      this._compCanvas.height = this.fh * 2;
    }
    const cw = this._compCanvas.width, ch = this._compCanvas.height;
    const g = this._compCanvas.getContext('2d');
    g.clearRect(0, 0, cw, ch);
    g.save();
    g.filter = 'blur(3.5px)';
    g.drawImage(this._maskCanvas, 0, 0, cw, ch);
    g.restore();

    const pat = g.createPattern(this._noise, 'repeat');
    const shiftX = (timeSec * this.driftPxPerSec) % this._noise.width;
    g.save();
    g.globalCompositeOperation = 'source-atop';
    g.translate(shiftX, 0);
    g.fillStyle = pat;
    g.fillRect(-this._noise.width, 0, cw + this._noise.width * 2, ch);
    g.restore();

    ctx.save();
    ctx.globalAlpha = opacity;
    ctx.drawImage(this._compCanvas, 0, 0, this.worldW, this.worldH);
    ctx.restore();
  }
}
