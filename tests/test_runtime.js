// Zero-dependency headless test suite for skills/game-map-creator/runtime/*.js
// Run with macOS JavaScriptCore:
//   /System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc -m tests/test_runtime.js
// Or Node.js (>=18):
//   node --input-type=module < ... (or with package.json type=module)

import {
  DEFAULT_LEVEL_FADE,
  smoothstep,
  pickPyramidLevel,
} from '../skills/game-map-creator/runtime/painted_map_pyramid.js';
import {
  smoothContractVec,
  contractToCapsule,
  computeRoadTrafficWeights,
  buildRoadNetwork,
  roadBrushBlend,
} from '../skills/game-map-creator/runtime/roads_renderer.js';
import {
  decodeHexMask,
  decodeImpSite,
  computeImpLayout,
  decodePasturePoints,
  activePastureTufts,
} from '../skills/game-map-creator/runtime/site_layout.js';
import {
  oddQCenter,
  oddQNeighborForEdge,
  flatHexVertices,
  signedArea,
  computeTerritoryOuterLoops,
} from '../skills/game-map-creator/runtime/territory_borders.js';
import {
  mapInkWashTone,
  computeAutoPaperBlend,
} from '../skills/game-map-creator/runtime/scroll_paper_view.js';
import { sampleCloudBank } from '../skills/game-map-creator/runtime/cloud_fog_deck.js';
import { MapTransitionTracker } from '../skills/game-map-creator/runtime/camp_transition.js';

let passed = 0;
function assert(cond, msg) {
  if (!cond) throw new Error(`ASSERTION FAILED: ${msg}`);
}
function test(name, fn) {
  fn();
  passed += 1;
  print(`[PASS] ${name}`);
}
if (typeof print !== 'function') {
  globalThis.print = console.log;
}

test('painted_map_pyramid: smoothstep & pickPyramidLevel cross-fade', () => {
  assert(smoothstep(0.7, 1.0, 0.5) === 0, 'below range must be 0');
  assert(smoothstep(0.7, 1.0, 1.2) === 1, 'above range must be 1');
  assert(Math.abs(smoothstep(0.0, 1.0, 0.5) - 0.5) < 1e-9, 'midpoint must be 0.5');
  assert(DEFAULT_LEVEL_FADE[0] === 0.7 && DEFAULT_LEVEL_FADE[1] === 1.0, 'default fade [0.7,1.0]');

  const levels = [
    { z: 0, width: 1000, height: 500 },
    { z: 1, width: 2000, height: 1000 },
    { z: 2, width: 4000, height: 2000 },
    { z: 3, width: 8000, height: 4000, sparse: true },
  ];
  const far = pickPyramidLevel(levels, 4000, 0.15);
  assert(far.primary.z === 0 && far.nextAlpha === 0, `expected z0 at 0.15, got z${far.primary.z} a=${far.nextAlpha}`);
  const midFade = pickPyramidLevel(levels, 4000, 0.22);
  assert(midFade.primary.z === 0 && midFade.next && midFade.next.z === 1, 'should cross-fade z0->z1');
  assert(midFade.nextAlpha > 0 && midFade.nextAlpha < 1, `alpha should be in (0,1), got ${midFade.nextAlpha}`);
  const near = pickPyramidLevel(levels, 4000, 0.68);
  assert(near.primary.z === 2, `expected z2 primary at 0.68, got z${near.primary.z}`);
  const hi = pickPyramidLevel(levels, 4000, 2.2);
  assert(hi.primary.z === 3 || (hi.next && hi.next.z === 3), 'should select z3 at 2.2x');
});

test('roads_renderer: traffic centrality & safe-disc contraction <= 0.38*R', () => {
  const [cx, cy] = smoothContractVec(500, 0, 20);
  assert(Math.hypot(cx, cy) < 20, 'smoothContractVec must stay strictly inside rMax');
  const q = contractToCapsule([50, 100], [0, 0], [100, 0], 15);
  assert(Math.abs(q[1]) < 15, 'contractToCapsule normal distance must be < rCap');

  // Linear chain A-B-C-D: middle edge B-C has strictly highest betweenness
  const roads = [
    { a: '0,0', b: '1,0', days: 3, hexes: ['0,0', '1,0'] },
    { a: '1,0', b: '2,0', days: 3, hexes: ['1,0', '2,0'] },
    { a: '2,0', b: '3,0', days: 3, hexes: ['2,0', '3,0'] },
  ];
  const w = computeRoadTrafficWeights(roads);
  assert(w[1] > w[0] && w[1] > w[2], `center trunk should dominate: ${JSON.stringify(w)}`);

  const R = 54;
  const centerFn = (id) => {
    const [c, r] = id.split(',').map(Number);
    return oddQCenter(c, r, R, 100, 100);
  };
  // Valid 6-adjacent zig-zag in flat-top odd-q (odd col 1 is shifted +0.5 down -> nbrs of 1,1 on col 2 are 2,1 & 2,2)
  const zigRoads = [
    { a: '0,0', b: '2,1', days: 5, hexes: ['0,0', '1,0', '1,1', '2,1'] },
  ];
  const net = buildRoadNetwork(zigRoads, centerFn, R);
  assert(Array.isArray(net) && net.length === 1 && net[0].samples.length > 8, 'buildRoadNetwork must emit spline chains');
  // Every sample must stay strictly inside its segment capsule (normal < 0.42*R, inside hex inradius 0.866*R)
  const ch = net[0];
  for (let i = 0; i < ch.hexes.length - 1; i++) {
    const a = centerFn(ch.hexes[i]), b = centerFn(ch.hexes[i + 1]);
    const vx = b[0] - a[0], vy = b[1] - a[1], len = Math.hypot(vx, vy);
    const ux = vx / len, uy = vy / len;
    const endS = i === ch.hexes.length - 2 ? 9 : 8;
    for (let s = 0; s < endS; s++) {
      const sp = ch.samples[i * 8 + s];
      const dx = sp.x - a[0], dy = sp.y - a[1];
      const norm = Math.abs(-dx * uy + dy * ux);
      assert(norm <= 0.42 * R + 1e-6, `seg ${i} sample ${s} escaped capsule normal: ${norm} > ${0.42 * R}`);
      // Capsule normal < 0.42*R (< 0.50*R shared-edge half-length) and inside circumradius R of a or b
      const dMin = Math.min(Math.hypot(sp.x - a[0], sp.y - a[1]), Math.hypot(sp.x - b[0], sp.y - b[1]));
      assert(dMin < R, `sample spilled outside adjacent hexes: ${dMin} >= ${R}`);
    }
  }
  const bFar = roadBrushBlend(0.2);
  const bNear = roadBrushBlend(1.5);
  assert(bNear < bFar, `brush blend should fade from far(${bFar}) to near(${bNear})`);
});

test('site_layout: decodeImpSite, wet/dry fallback & stable pasture prefix', () => {
  const mask = decodeHexMask('5', 4);
  assert(mask[0] === true && mask[1] === false && mask[2] === true && mask[3] === false, 'bitmask 0x5');

  const lattice = [
    [0, 0], [30, 0], [-30, 0], [0, 30], [0, -30], [28, 22], [-28, -22],
  ];
  const drySite = decodeImpSite('7f|0|c8b48c|2d', lattice);
  assert(drySite.angleDeg === 0x2d && drySite.ground[0] === 0xc8, 'decode ground & angle');
  const plan = {
    id: 'farm',
    levels: [['waterwheel', 'field'], ['barn']],
    wetFallbacks: { waterwheel: 'well' },
    widths: { waterwheel: 18, well: 18, field: 18, barn: 18 },
  };
  const dryPlaced = computeImpLayout(drySite, plan, 2, '4,5', 1.0, 50);
  assert(dryPlaced.some((p) => p.kind === 'well') && !dryPlaced.some((p) => p.kind === 'waterwheel'),
    'dry hex must swap waterwheel -> well');

  const wetSite = decodeImpSite('7e|2|c8b48c|--', lattice);
  assert(wetSite.angleDeg === null, '-- angle should decode null');
  const wetPlaced = computeImpLayout(wetSite, plan, 1, '4,5', 1.0, 50);
  assert(wetPlaced.some((p) => p.kind === 'waterwheel'), 'wet hex should keep waterwheel');

  // Pasture ordered prefix stability (D-089)
  const packed = '80809070709098886878846c';
  const pts = decodePasturePoints(packed);
  assert(pts.length === 6 && pts[0][0] === 0 && pts[0][1] === 0, 'decodePasturePoints');
  const full = activePastureTufts(pts, 1.0, '10,4');
  const half = activePastureTufts(pts, 0.5, '10,4');
  assert(half.length === 3 && full.length === 6, 'prefix count');
  for (let i = 0; i < half.length; i++) {
    assert(half[i].dx === full[i].dx && half[i].dy === full[i].dy, 'tuft positions must not reshuffle');
  }
});

test('territory_borders: single hex, 2-hex & ring-with-hole winding guard (PFT-018)', () => {
  const R = 40;
  const centerFn = (c, r) => oddQCenter(c, r, R, 200, 200);
  assert(flatHexVertices(0, 0, R).length === 6, '6 vertices');

  const toOwned = (ids) => ids.map((id) => ({ id, owner: 'han' }));
  const single = computeTerritoryOuterLoops(toOwned(['3,3']), centerFn, R).get('han');
  assert(single.length === 1 && single[0].length === 6, 'single hex loop has 6 verts');
  assert(signedArea(single[0]) > 0, 'outer loop must have positive CW area in screen coords');

  const pair = computeTerritoryOuterLoops(toOwned(['3,3', '4,3']), centerFn, R).get('han');
  assert(pair.length === 1 && pair[0].length === 10, `2 adjacent hexes share 1 edge -> 10 verts, got ${pair[0].length}`);

  // 6-hex ring around (5,5)
  const ring = [];
  for (let e = 0; e < 6; e++) {
    const [nc, nr] = oddQNeighborForEdge(5, 5, e);
    ring.push(`${nc},${nr}`);
  }
  const noHoles = computeTerritoryOuterLoops(toOwned(ring), centerFn, R, { includeHoles: false }).get('han');
  const withHoles = computeTerritoryOuterLoops(toOwned(ring), centerFn, R, { includeHoles: true }).get('han');
  assert(noHoles.length === 1 && signedArea(noHoles[0]) > 0, `expected 1 outer loop w/o holes, got ${noHoles.length}`);
  assert(withHoles.length === 2, `expected 2 loops w/ hole, got ${withHoles.length}`);
  const areas = withHoles.map(signedArea).sort((a, b) => a - b);
  assert(areas[0] < 0 && areas[1] > 0, `hole should have opposite winding sign: ${JSON.stringify(areas)}`);
});

test('scroll_paper_view: Logistic tone monotonicity & auto blend', () => {
  const dark = mapInkWashTone(30, 25, 20, 0.5);
  const mid = mapInkWashTone(120, 110, 95, 0.5);
  const bright = mapInkWashTone(230, 222, 205, 0.5);
  assert(dark > 0 && bright < 1, `tone in (0,1): ${dark}, ${bright}`);
  assert(dark < mid && mid < bright, `ink-wash tone must be strictly monotonic: ${dark}, ${mid}, ${bright}`);
  assert(computeAutoPaperBlend(0.25, 0.25) === 1, 'at overview zoom blend == 1');
  assert(computeAutoPaperBlend(1.0, 0.25) === 0, 'far above overview zoom blend == 0');
  const bMid = computeAutoPaperBlend(0.28, 0.25);
  assert(bMid > 0 && bMid < 1, `intermediate blend expected in (0,1), got ${bMid}`);
});

test('cloud_fog_deck: sampleCloudBank bounds & periodic tileability', () => {
  for (let i = 0; i <= 10; i++) {
    const u = i / 10;
    const v = ((i * 3) % 10) / 10;
    const val = sampleCloudBank(u, v, 7);
    assert(val >= 0 && val <= 1, `cloud value out of [0,1]: ${val}`);
  }
  const e0 = sampleCloudBank(0.0, 0.37, 7);
  const e1 = sampleCloudBank(1.0, 0.37, 7);
  assert(Math.abs(e0 - e1) < 1e-4, `horizontal tile seam mismatch: ${e0} vs ${e1}`);
  const t0 = sampleCloudBank(0.42, 0.0, 7);
  const t1 = sampleCloudBank(0.42, 1.0, 7);
  assert(Math.abs(t0 - t1) < 1e-4, `vertical tile seam mismatch: ${t0} vs ${t1}`);
});

test('camp_transition: MapTransitionTracker one-shot lifecycle', () => {
  const tr = new MapTransitionTracker({
    unpack: { frames: 8, fps: 8, w: 64, h: 64 },
    pack: { frames: 8, fps: 8, w: 64, h: 64 },
  });
  const mapper = (a, b) => (a === 'packed' && b === 'unpacked' ? 'unpack' : (a === 'unpacked' && b === 'packed' ? 'pack' : null));
  assert(tr.observe('c1', 'packed', 0.0, mapper) === null, 'initial state must not trigger');
  assert(tr.observe('c1', 'packed', 0.2, mapper) === null, 'same state must not trigger');
  const rec = tr.observe('c1', 'unpacked', 1.0, mapper);
  assert(rec && rec.key === 'unpack', 'state flip must trigger unpack');
  const f0 = tr.sample('c1', 1.0);
  const f4 = tr.sample('c1', 1.55);
  assert(f0.frameIdx === 0 && f4.frameIdx === 4, `unexpected frames: ${f0?.frameIdx}, ${f4?.frameIdx}`);
  assert(tr.sample('c1', 2.05) === null, 'finished one-shot must auto-clear');
  tr.observe('c1', 'packed', 3.0, mapper);
  tr.reset();
  assert(tr.sample('c1', 3.1) === null, 'reset must clear active transitions');
});

print(`\nALL ${passed} JS RUNTIME TESTS PASSED.`);
