// ============================================================================
// cloud_fog_deck.js — Whole-Map Continuous Ink-Wash Cloud Fog Deck (D-073/D-076)
//   - Avoids ugly per-hex stamp grid seams by baking one continuous anisotropic FBM
//     cloud deck across the entire world (~2.5:1 wide horizontal mist banks).
//   - Supports 2-channel vision: unexplored thick cloud (fog=1) + explored out-of-sight thin mist (<=0.34).
//   - Supports optional elevation mask so high snow peaks poke cleanly through the sea of clouds.
//   - Includes subtle continuous wind-drift animation (`timeSec`).
// ============================================================================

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
   * @param {(c:number, r:number)=>number} getVisFn
   * @param {(u:number, v:number)=>number} [peakKeepFn] Optional 0.55..1.0 factor thinning clouds over peaks
   */
  rebuild(getVisFn, peakKeepFn = null) {
    if (typeof document === 'undefined') return;
    if (!this._maskCanvas) {
      this._maskCanvas = document.createElement('canvas');
      this._maskCanvas.width = this.fw;
      this._maskCanvas.height = this.fh;
    }
    const ctx = this._maskCanvas.getContext('2d');
    const img = ctx.createImageData(this.fw, this.fh);
    for (let y = 0; y < this.fh; y++) {
      const v = (y + 0.5) / this.fh;
      const r = Math.min(this.rows - 1, Math.floor(v * this.rows));
      for (let x = 0; x < this.fw; x++) {
        const u = (x + 0.5) / this.fw;
        const c = Math.min(this.cols - 1, Math.floor(u * this.cols));
        const vis = getVisFn(c, r);
        let a = vis <= 0 ? this.maxAlpha : (vis === 1 ? this.mistAlpha : 0);
        if (peakKeepFn) a *= peakKeepFn(u, v);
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
