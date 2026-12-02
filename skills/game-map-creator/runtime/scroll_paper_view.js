// ============================================================================
// scroll_paper_view.js — Smooth Analytic Monochrome Paper/Ink-Wash Bake (D-135)
//   - Ultra-far overview smoothly fades painted z0 into antique monochrome ink/parchment
//   - Single continuous analytic Logistic tone function (ZERO piecewise kinks!)
//   - Pure tone function works in headless JSC/Node; `bakeInkWashCanvas` runs in browser
// ============================================================================

export const DEFAULT_PAPER_SPEC = Object.freeze({
  paperRgb: Object.freeze([241, 239, 232]),
  inkRgb: Object.freeze([18, 17, 16]),
  midpoint: 0.455,
  slope: 8.6,
  sharpenGain: 1.65,
  waterMidpoint: 0.042,
  waterSlope: 44.0,
  waterTarget: 0.76,
  waterWeight: 0.72,
});

/**
 * Single smooth analytic ink-wash tone mapping in (0, 1): 0 = dark ink, 1 = clean paper.
 * @param {number} r 0..255
 * @param {number} g 0..255
 * @param {number} b 0..255
 * @param {number} localAvg 3x3 neighborhood normalized luminance [0, 1]
 * @param {object} [spec]
 */
export function mapInkWashTone(r, g, b, localAvg, spec = DEFAULT_PAPER_SPEC) {
  const lum = (0.26 * r + 0.58 * g + 0.16 * b) / 255;
  const v = lum + (lum - localAvg) * spec.sharpenGain * (1 - localAvg);
  const tBase = 1 / (1 + Math.exp(-spec.slope * (v - spec.midpoint)));
  const teal = (0.62 * (b - r) + 0.38 * (g - r)) / 255;
  const waterW = 1 / (1 + Math.exp(-spec.waterSlope * (teal - spec.waterMidpoint)));
  const waterMix = spec.waterWeight * waterW;
  return tBase * (1 - waterMix) + spec.waterTarget * waterMix;
}

/** Smooth overview auto-paper blend across `[zStart, zEnd]` (D-055). */
export function computeAutoPaperBlend(zoom, overviewZoom, startFactor = 1.25, endFactor = 1.0) {
  const zStart = overviewZoom * startFactor;
  const zEnd = overviewZoom * endFactor;
  const t = Math.max(0, Math.min(1, (zStart - zoom) / Math.max(1e-5, zStart - zEnd)));
  return t * t * (3 - 2 * t);
}

/** Bake a source HTMLCanvasElement / HTMLImageElement into an antique monochrome wash canvas. */
export function bakeInkWashCanvas(srcImage, { scale = 0.45, spec = DEFAULT_PAPER_SPEC } = {}) {
  if (typeof document === 'undefined') return null;
  const w = Math.max(16, Math.round((srcImage.naturalWidth || srcImage.width) * scale));
  const h = Math.max(16, Math.round((srcImage.naturalHeight || srcImage.height) * scale));
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d');
  ctx.drawImage(srcImage, 0, 0, w, h);
  const img = ctx.getImageData(0, 0, w, h);
  const d = img.data;
  const lums = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const o = i * 4;
    lums[i] = (0.26 * d[o] + 0.58 * d[o + 1] + 0.16 * d[o + 2]) / 255;
  }
  const [pr, pg, pb] = spec.paperRgb;
  const [ir, ig, ib] = spec.inkRgb;
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - 1), y1 = Math.min(h - 1, y + 1);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - 1), x1 = Math.min(w - 1, x + 1);
      let s = 0, c = 0;
      for (let yy = y0; yy <= y1; yy++) {
        for (let xx = x0; xx <= x1; xx++) { s += lums[yy * w + xx]; c++; }
      }
      const o = (y * w + x) * 4;
      const t = mapInkWashTone(d[o], d[o + 1], d[o + 2], s / c, spec);
      d[o] = ir + (pr - ir) * t;
      d[o + 1] = ig + (pg - ig) * t;
      d[o + 2] = ib + (pb - ib) * t;
      d[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return cv;
}
