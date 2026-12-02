// ============================================================================
// camp_transition.js — One-Shot Animated Map Transition Controller (f8426be4)
//   - Drives differential one-shot horizontal sprite-strip transitions on the map
//     (e.g. nomad camp pack <-> unpack, building construct/raze, port open/close)
//   - Never reverses video frames for opposite transitions; pair distinct `unpack`
//     and `pack` strips generated via `game-sprite-animation-creator` (AI video).
//   - Pure state machine (zero DOM dependency).
// ============================================================================

export class MapTransitionTracker {
  /**
   * @param {Record<string, {frames:number, fps:number, w:number, h:number, cx?:number, cy?:number, widthFrac?:number}>} strips
   */
  constructor(strips = {}) {
    this.strips = strips;
    this.prevState = new Map();
    this.active = new Map();
  }

  /**
   * Observe current state of an entity (e.g. 'packed' | 'unpacked') and trigger a one-shot strip on change.
   * @param {string} id Entity/settlement id
   * @param {string} state Current discrete state
   * @param {number} nowSec Current animation clock in seconds
   * @param {(from:string, to:string)=>string|null} mapKeyFn Maps state transition to strip key
   */
  observe(id, state, nowSec, mapKeyFn) {
    const prev = this.prevState.get(id);
    this.prevState.set(id, state);
    if (prev === undefined || prev === state) return null;
    const key = mapKeyFn(prev, state);
    if (!key || !this.strips[key]) return null;
    const meta = this.strips[key];
    const rec = { key, startSec: nowSec, frames: meta.frames, fps: meta.fps || 12, meta };
    this.active.set(id, rec);
    return rec;
  }

  /**
   * Sample active frame index for an entity (auto-clears finished one-shot transitions).
   * @returns {{key:string, frameIdx:number, progress:number, meta:object}|null}
   */
  sample(id, nowSec) {
    const rec = this.active.get(id);
    if (!rec) return null;
    const elapsed = Math.max(0, nowSec - rec.startSec);
    const frameIdx = Math.floor(elapsed * rec.fps);
    if (frameIdx >= rec.frames) {
      this.active.delete(id);
      return null;
    }
    return {
      key: rec.key,
      frameIdx,
      progress: frameIdx / Math.max(1, rec.frames - 1),
      meta: rec.meta,
    };
  }

  /** Clear all state (call on save-load / scenario reset to prevent spurious transitions). */
  reset() {
    this.prevState.clear();
    this.active.clear();
  }
}
