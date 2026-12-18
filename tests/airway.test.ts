/**
 * Airway and food passage geometry (respiratory / digestive / skeleton / body):
 *  - the swallowing route (dig_mouth_esophagus) keeps ≥ 4 mm of free space from the fauces down the
 *    oro- and laryngopharynx into the oesophagus, behind the larynx (never through its lumen);
 *  - from the «Вход в нос» point, holding W (a level flight) enters the naris, passes the nasal sill
 *    and glides through the nasal cavity (not skimming the floor) to the nasopharynx;
 *  - the frontal sinus is ≥ 10 mm deep (front → back) with ≥ 1.5 mm of bone on both tables;
 *  - the frontonasal duct opens lateral to the middle concha, below its body (middle meatus);
 *  - the choanae are two oval openings (≈ 13 × 24 mm) separated by the free edge of the vomer;
 *  - the trachea is ≈ 11 cm long and divides at the T4–T5 disc; the right main bronchus is short,
 *    wide and steep, the left one long, narrow and oblique, passing under the arch of the aorta; the
 *    corridors follow them; the oesophagus lies behind the trachea without touching its lumen;
 *  - the lobar bronchi are short (right upper ≈ 1 cm, intermedius ≈ 2 cm, middle 1–2 cm, left upper
 *    1–1.5 cm), B6 leaves each lower lobe bronchus backwards at once, the basal trunks are 1–1.5 cm;
 *    lobar bronchi are 8–10 mm wide, segmental 5–6 mm; the roots lie at T5–T7 with the right upper lobe
 *    bronchus above the artery, the veins in front and below, the left artery arching highest;
 *  - the lungs' mediastinal surfaces, moulded round the airway and its neighbours, leave no loose piece
 *    of a lobe in the mediastinum (each lobe is one piece around the roots), do not wrap into the
 *    middle mediastinum above the left atrium, the para-oesophageal space below the left root or the
 *    aortopulmonary window, and keep ≥ 1.5 mm from the thoracic lymph nodes.
 * Values in metres; the anatomy is built once from the four modules involved.
 */
import { describe, it, expect } from 'vitest';
import { buildAnatomy } from '../src/anatomy/registry';
import { bodyModule } from '../src/anatomy/modules/body';
import { respiratoryModule } from '../src/anatomy/modules/respiratory';
import { skeletonModule } from '../src/anatomy/modules/skeleton';
import { digestiveModule } from '../src/anatomy/modules/digestive';
import { NOSE, CHOANA } from '../src/anatomy/modules/respiratory/nose';
import { TRACHEA, TRACHEA_DIR } from '../src/anatomy/modules/respiratory/trachea';
import { buildTree, forEachBranch, type Branch } from '../src/anatomy/modules/respiratory/bronchi';
import { PULM } from '../src/anatomy/modules/cardio/vessels';
import { lungLobes } from '../src/anatomy/modules/respiratory/thorax';
import { NODES as LYMPH_NODES } from '../src/anatomy/modules/lymphatic/placed';
import { compile } from '../src/sdf/compile';
import { FRONTAL_SINUS, AIRWAY, VERTEBRAE, VESSELS, CORRIDORS, CLEARANCE, TORSO } from '../src/anatomy/landmarks';
import { ESOPHAGUS, ESOPHAGUS_R } from '../src/anatomy/modules/digestive/layout';
import { evalD, evalInfo } from '../src/sdf/evalScalar';
import { prune } from '../src/sdf/prune';
import { PathSpline } from '../src/tours/spline';
import { FlightModel, type FlightSettings, type MoveInput } from '../src/controls/FlightModel';
import { LAYERS } from '../src/anatomy/types';
import type { Box, CNode, V3 } from '../src/sdf/types';
import { cellField } from './lib/cellPrune';
import { toS, toP, boxToS, SCAN_LB } from './lib/scan';

const A = buildAnatomy([bodyModule, respiratoryModule, skeletonModule, digestiveModule]);
// (an atlas box: its place in the runtime space, tests/lib/scan.ts)
const HEAD_BOX: Box = boxToS([-0.04, 1.44, -0.04, 0.04, 1.70, 0.14]);
const local = (n: CNode | null | undefined): CNode | null => {
  if (!n) return null;
  const p = prune(n, HEAD_BOX, 0.006);
  return typeof p === 'string' ? null : p;
};
const solids = LAYERS.filter((l) => A.layers[l].solid && A.layers[l].root)
  .map((l) => local(A.layers[l].geo ?? A.layers[l].root)).filter((n): n is CNode => !!n);
const free = (x: number, y: number, z: number) => { let b = Infinity; for (const g of solids) b = Math.min(b, evalD(g, x, y, z)); return b; };
const lumens = local(A.lumens)!;
const skeleton = local(A.layers.skeleton.root)!;
const info = { d: 0, tid: 0, lid: 0 };
const labelAt = (p: ArrayLike<number>): string => {
  evalInfo(lumens, p[0], p[1], p[2], info, true);
  return info.d < 0 ? A.labels[info.lid]?.key ?? '?' : '-';
};
/** labelAt / the skeleton at an atlas point (probed at its place in the runtime space). */
const labelAtP = (p: ArrayLike<number>): string => labelAt(toS(Array.from(p)));
const boneAtP = (x: number, y: number, z: number): boolean => { const q = toS([x, y, z]); return evalD(skeleton, q[0], q[1], q[2]) < 0; };

describe('food passage', () => {
  it('the swallowing route keeps ≥ 4 mm of free space from the fauces to the oesophagus, behind the larynx', () => {
    const path = A.paths.find((p) => p.id === 'dig_mouth_esophagus');
    expect(path).toBeDefined();
    const sp = new PathSpline(path!.points);
    let s0 = -1, minFree = Infinity, at = '';
    const seen = new Set<string>();
    for (let s = 0; s <= sp.length; s += 0.0005) {
      const p = sp.pointAt(s);
      const key = labelAt(p);
      if (s0 < 0 && key === 'dig_fauces') s0 = s;
      if (s0 < 0) continue;
      seen.add(key);
      const f = free(p[0], p[1], p[2]);
      if (f < minFree) { minFree = f; at = `${key} y ${p[1].toFixed(4)}`; }
    }
    expect(s0).toBeGreaterThan(0);
    expect(minFree, `narrowest point: ${at}`).toBeGreaterThan(0.004 * SCAN_LB);
    // oropharynx → laryngopharynx → oesophagus; never inside the larynx (the airway below the inlet)
    for (const k of ['resp_oropharynx', 'resp_laryngopharynx', 'dig_esophagus']) expect(seen.has(k), k).toBe(true);
    for (const k of seen) expect(k.startsWith('resp_larynx') || k === 'resp_subglottis' || k === 'resp_trachea', k).toBe(false);
  });
});

describe('nose entry', () => {
  it('holding W from «Вход в нос» flies through the naris and the nasal cavity to the nasopharynx', () => {
    const poi = A.pois.find((p) => p.id === 'nose_entry')!;
    let now = 0;
    const m = new FlightModel({ free }, {}, () => now);
    const st: FlightSettings = { collision: true, autoScale: true, userScale: poi.scale };
    m.place(poi.pos, poi.look, poi.scale, st);
    const inp: MoveInput = { forward: 1, right: 0, up: 0, sprint: false };
    const regions: string[] = [];
    let tCavity = -1, minCavityScale = Infinity;
    for (let i = 0; i < 40 * 60; i++) {
      now += 1000 / 60;
      m.update(1 / 60, inp, st);
      if (i % 6 !== 0) continue;
      const key = labelAt(m.pos);
      if (regions[regions.length - 1] !== key) regions.push(key);
      // the middle of the cavity proper (behind the vestibule and the sill, in front of the choanae; atlas z)
      const zP = toP(m.pos)[2];
      if (zP < 0.080 && zP > 0.040 && key === 'resp_nasal_cavity') {
        if (tCavity < 0) tCavity = i / 60;
        minCavityScale = Math.min(minCavityScale, m.scale);
      }
      if (key === 'resp_nasopharynx') break;
    }
    expect(regions, regions.join(' → ')).toContain('resp_nasal_vestibule');
    expect(regions, regions.join(' → ')).toContain('resp_nasopharynx');
    expect(tCavity).toBeGreaterThan(0);
    expect(tCavity).toBeLessThan(15);
    // gliding between the floor and the inferior concha, not skimming the floor at a fraction of a mm
    expect(minCavityScale).toBeGreaterThan(0.0008);
  });
});

describe('frontal sinus and frontonasal duct', () => {
  it('the sinus is ≥ 10 mm deep with ≥ 1.5 mm of bone on both tables', () => {
    let maxDepth = 0, minOuter = Infinity, minInner = Infinity;
    const step = 0.0001;
    for (const y of [1.649, 1.653, 1.657, 1.661, 1.665]) {
      for (const x of [0.007, 0.010, 0.013]) {
        // front → back: skin, outer table, lumen, inner table, cranial cavity
        let z = 0.10, phase = 0, outer = 0, inner = 0, z0 = NaN, z1 = NaN;
        for (; z > 0.04; z -= step) {
          const inLumen = labelAtP([x, y, z]) === 'resp_frontal_sinus';
          const bone = boneAtP(x, y, z);
          if (phase === 0) { if (bone) phase = 1; else if (inLumen) break; }
          if (phase === 1) { if (inLumen) { phase = 2; z0 = z; } else if (bone) outer += step; }
          else if (phase === 2) { if (!inLumen) { phase = 3; z1 = z; } }
          else if (phase === 3) { if (bone) inner += step; else break; }
        }
        if (Number.isNaN(z0) || Number.isNaN(z1)) continue;
        maxDepth = Math.max(maxDepth, z0 - z1);
        minOuter = Math.min(minOuter, outer);
        minInner = Math.min(minInner, inner);
      }
    }
    expect(maxDepth).toBeGreaterThan(0.010);
    expect(minOuter).toBeGreaterThan(0.0015);
    expect(minInner).toBeGreaterThan(0.0015);
  });

  it('the duct opens into the middle meatus lateral to the middle concha, below its body', () => {
    const D = FRONTAL_SINUS.duct, open = D[D.length - 1];
    const C = NOSE.conchaMid;
    expect(open[0]).toBeGreaterThan(C.c[0] + C.body[0] * 0.5);
    expect(open[1]).toBeLessThan(C.c[1]);
    // the opening is open: inside the lumen, with the middle meatus right next to it (medially, below)
    expect(['resp_frontonasal_duct', 'resp_nasal_cavity']).toContain(labelAtP(open));
    expect(labelAtP([open[0] - 0.0015, open[1] - 0.0010, open[2]])).toBe('resp_nasal_cavity');
    // the duct descends lateral to the concha: every centreline point below the concha's top is lateral to its body
    for (const p of D) if (p[1] < C.c[1] + C.body[1]) expect(p[0], `duct at y ${p[1]}`).toBeGreaterThan(C.c[0] + C.body[0] * 0.5);
  });
});

describe('choanae', () => {
  it('two oval openings separated by the free posterior edge of the vomer', () => {
    // in the middle of the choanal frame: one opening on each side, closed at the midline
    const z = (CHOANA.frontZ + CHOANA.cavityEnd) / 2, y = CHOANA.c[1];
    const open = (x: number, yy: number) => { const q = toS([x, yy, z]); return evalD(lumens, q[0], q[1], q[2]) < 0; };
    expect(open(0, y)).toBe(false);
    for (const s of [1, -1]) {
      expect(open(s * CHOANA.c[0], y)).toBe(true);
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (let x = 0; x <= 0.02; x += 0.0001) if (open(s * x, y)) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); }
      for (let yy = 1.575; yy <= 1.625; yy += 0.0001) if (open(s * CHOANA.c[0], yy)) { y0 = Math.min(y0, yy); y1 = Math.max(y1, yy); }
      // ≈ 13 mm wide, ≈ 24 mm high (taller than wide; sizes: tests/choanae.test.ts), ≥ 0.8 mm of vomer
      // on each side of the midline
      expect(x1 - x0).toBeGreaterThan(0.010);
      expect(x1 - x0).toBeLessThan(0.0145);
      expect(y1 - y0).toBeGreaterThan(x1 - x0 + 0.003);
      expect(x0).toBeGreaterThan(0.0008);
    }
  });
});

describe('trachea and main bronchi', () => {
  const T = buildTree();
  const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
  const deg = (a: V3, b: V3) => (Math.acos((a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (len(a) * len(b))) * 180) / Math.PI;
  const segDist = (p: V3, a: V3, b: V3) => {
    const ab = sub(b, a), ap = sub(p, a);
    const t = Math.max(0, Math.min(1, (ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2]) / (ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2)));
    return len(sub(ap, [ab[0] * t, ab[1] * t, ab[2] * t]));
  };
  const polyDist = (p: V3, pts: V3[]) => { let d = Infinity; for (let i = 1; i < pts.length; i++) d = Math.min(d, segDist(p, pts[i - 1], pts[i])); return d; };
  const lerp = (a: V3, b: V3, t: number): V3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

  it('the trachea is 10.5–11.5 cm long and divides at the T4–T5 disc, ≈ 6–7 cm below the jugular notch', () => {
    const L = len(sub(AIRWAY.carina, AIRWAY.tracheaTop));
    expect(L).toBeGreaterThan(0.105);
    expect(L).toBeLessThan(0.115);
    const T4 = VERTEBRAE[10], T5 = VERTEBRAE[11];
    expect(T4.name).toBe('T4');
    expect(AIRWAY.carina[1]).toBeLessThan(T4.c[1] - T4.h + 0.001);
    expect(AIRWAY.carina[1]).toBeGreaterThan(T5.c[1] + T5.h - 0.002);
    expect(TORSO.sternalNotch[1] - AIRWAY.carina[1]).toBeGreaterThan(0.05);
    expect(TORSO.sternalNotch[1] - AIRWAY.carina[1]).toBeLessThan(0.07);
  });

  it('the right main bronchus is short, wide and steep, the left one long, narrow and oblique', () => {
    const O = TRACHEA.bifurcation, R = T.right, Lb = T.left;
    const aR = deg(sub(R.b, O), TRACHEA_DIR), aL = deg(sub(Lb.b, O), TRACHEA_DIR);
    expect(aR).toBeGreaterThan(20);
    expect(aR).toBeLessThan(30);
    expect(aL).toBeGreaterThan(40);
    expect(aL).toBeLessThan(50);
    // lengths from the carina to the upper lobe bronchus (right) / the lobar division (left)
    expect(len(sub(R.b, AIRWAY.carina))).toBeGreaterThan(0.02);
    expect(len(sub(R.b, AIRWAY.carina))).toBeLessThan(0.026);
    expect(len(sub(Lb.b, AIRWAY.carina))).toBeGreaterThan(0.045);
    expect(len(sub(Lb.b, AIRWAY.carina))).toBeLessThan(0.05);
    expect(R.r).toBeGreaterThan(Lb.r);
    // right: upper lobe bronchus + bronchus intermedius (≈ 2 cm) → middle and lower lobe bronchi
    const bi = R.kids.find((k) => k.label === 'resp_bronchus_intermedius')!;
    expect(R.kids.some((k) => k.lobe === 'ru' && k.label === 'resp_bronchus_lobar')).toBe(true);
    expect(len(sub(bi.b, bi.a))).toBeGreaterThan(0.015);
    expect(len(sub(bi.b, bi.a))).toBeLessThan(0.026);
    expect(bi.kids.map((k) => k.lobe).sort()).toEqual(['rl', 'rm']);
    expect(Lb.kids.map((k) => k.lobe).sort()).toEqual(['ll', 'lu']);
    // every lobe is served by its own tree
    for (const id of ['ru', 'rm', 'rl', 'lu', 'll'] as const) expect(T.tipsPerLobe[id], id).toBeGreaterThanOrEqual(T.seedsPerLobe[id]);
  });

  it('the left main bronchus passes under the arch of the aorta, in front of the descending aorta', () => {
    const Lb = T.left, rOut = Lb.r + 0.002;
    let minGap = Infinity;
    for (let i = 4; i <= 40; i++) {
      const p = lerp(Lb.a, Lb.b, i / 40);
      minGap = Math.min(minGap, polyDist(p, VESSELS.aorta) - (VESSELS.aortaRadius + 0.002) - rOut);
      // where the arch crosses it (the bronchus's x within the arch), the arch lies above the bronchus
      // and the descending aorta behind it
      for (const q of VESSELS.aorta.slice(3, 7)) if (Math.abs(q[0] - p[0]) < 0.003 && Math.abs(q[2] - p[2]) < 0.015) expect(q[1], 'arch above').toBeGreaterThan(p[1] + 0.02);
    }
    expect(minGap).toBeGreaterThan(CLEARANCE);
    expect(Lb.b[2]).toBeGreaterThan(VESSELS.aorta[6][2] + 0.03);
  });

  it('the corridors bronchusR / bronchusL follow the main bronchi', () => {
    const bi = T.right.kids.find((k) => k.label === 'resp_bronchus_intermedius')!;
    const cR = CORRIDORS.find((c) => c.name === 'bronchusR')!, cL = CORRIDORS.find((c) => c.name === 'bronchusL')!;
    for (const [b, c] of [[T.right, cR], [bi, cR], [T.left, cL]] as const) {
      // (the bronchi start inside the trachea, 7.5 mm above the carina where the corridors begin)
      for (let i = b === bi ? 0 : 6; i <= 20; i++) expect(polyDist(lerp(b.a, b.b, i / 20), c.pts), b.label).toBeLessThan(0.004);
      expect(c.r).toBeGreaterThanOrEqual(b.r + 0.0019);
    }
  });

  it('the oesophagus lies behind the trachea without touching its lumen (no fistula)', () => {
    const box: Box = boxToS([-0.03, 1.33, -0.04, 0.03, 1.48, 0.05]);
    const air = prune(A.lumenSystems.find((x) => x.module === 'respiratory' && x.id === 'airway')!.root, box, 0.006) as CNode;
    let min = Infinity;
    for (let i = 1; i < ESOPHAGUS.length; i++) {
      const a = ESOPHAGUS[i - 1] as V3, b = ESOPHAGUS[i] as V3;
      for (let t = 0; t <= 1; t += 0.05) {
        const p = lerp(a, b, t);
        // (from the carina up to 1.5 cm below the top of the trachea: above it the oesophagus opens into
        // the laryngopharynx)
        if (p[1] < AIRWAY.carina[1] || p[1] > AIRWAY.tracheaTop[1] - 0.015) continue;
        // behind: the oesophagus axis lies behind the trachea's
        const k = (AIRWAY.tracheaTop[1] - p[1]) / (AIRWAY.tracheaTop[1] - AIRWAY.carina[1]);
        expect(p[2]).toBeLessThan(lerp(AIRWAY.tracheaTop, AIRWAY.carina, k)[2] - 0.012);
        // airway lumen ↔ oesophageal lumen (its centre line minus its lumen radius)
        const q = toS(p);
        min = Math.min(min, evalD(air, q[0], q[1], q[2]));
      }
    }
    // (min − ESOPHAGUS_R > 6 mm; in scan mode the lower bound of the whole distance, tests/lib/scan.ts)
    expect(min).toBeGreaterThan((0.006 + ESOPHAGUS_R) * SCAN_LB);
  });
});

describe('lung roots: lobar and segmental bronchi, hilar vessels', () => {
  const T = buildTree();
  const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
  const L = (b: Branch) => len(sub(b.b, b.a));
  const lobar = (b: Branch, lobe: string) => b.kids.find((k) => k.label === 'resp_bronchus_lobar' && k.lobe === lobe)!;
  const segs = (b: Branch) => b.kids.filter((k) => k.label === 'resp_bronchus_segmental').map((k) => k.seg).sort();
  const all: Branch[] = [];
  forEachBranch(T.right, (b) => { all.push(b); });
  forEachBranch(T.left, (b) => { all.push(b); });

  it('right: upper lobe bronchus ≈ 1 cm → B1–B3, intermedius ≈ 2 cm, middle lobe 1–2 cm → B4, B5, lower lobe B6 at once, basal trunk 1–1.5 cm → B7–B10', () => {
    const rul = lobar(T.right, 'ru'), bi = T.right.kids.find((k) => k.label === 'resp_bronchus_intermedius')!;
    expect(L(rul)).toBeGreaterThan(0.008);
    expect(L(rul)).toBeLessThan(0.014);
    expect(segs(rul)).toEqual(['B1', 'B2', 'B3']);
    expect(L(bi)).toBeGreaterThan(0.018);
    expect(L(bi)).toBeLessThan(0.024);
    const rml = lobar(bi, 'rm'), rll = lobar(bi, 'rl');
    expect(L(rml)).toBeGreaterThan(0.01);
    expect(L(rml)).toBeLessThan(0.02);
    expect(segs(rml)).toEqual(['B4', 'B5']);
    // B6 leaves the back of the lower lobe bronchus within 1 cm of its origin (opposite the middle lobe
    // bronchus); the rest continues as the basal trunk
    expect(L(rll)).toBeLessThan(0.01);
    const b6 = rll.kids.find((k) => k.seg === 'B6')!, basal = lobar(rll, 'rl');
    expect(b6.b[2] - b6.a[2]).toBeLessThan(-0.5 * L(b6));
    expect(L(basal)).toBeGreaterThan(0.01);
    expect(L(basal)).toBeLessThan(0.015);
    expect(segs(basal)).toEqual(['B10', 'B7', 'B8', 'B9']);
  });

  it('left: upper lobe bronchus 1–1.5 cm → upper division (B1+2, B3) and lingula (B4, B5); lower lobe B6 at once, then the basal trunk → B7+8, B9, B10', () => {
    const lul = lobar(T.left, 'lu'), lll = lobar(T.left, 'll');
    expect(L(lul)).toBeGreaterThan(0.01);
    expect(L(lul)).toBeLessThan(0.015);
    const [a, b] = lul.kids;
    expect([segs(a), segs(b)].map((s) => s.join()).sort()).toEqual(['B1+2,B3', 'B4,B5']);
    expect(L(lll)).toBeLessThan(0.0105);
    const b6 = lll.kids.find((k) => k.seg === 'B6')!, basal = lobar(lll, 'll');
    expect(b6.b[2] - b6.a[2]).toBeLessThan(-0.5 * L(b6));
    expect(L(basal)).toBeGreaterThan(0.01);
    expect(L(basal)).toBeLessThan(0.015);
    expect(segs(basal)).toEqual(['B10', 'B7+8', 'B9']);
  });

  it('the bronchi taper: lobar 8–10 mm wide, segmental 5–6 mm; every segment has its own tree', () => {
    const lob = all.filter((b) => b.label === 'resp_bronchus_lobar'), seg = all.filter((b) => b.label === 'resp_bronchus_segmental');
    expect(lob.length).toBe(9);
    expect(seg.length).toBe(18);
    for (const b of lob) { expect(2 * b.r, b.lobe).toBeGreaterThanOrEqual(0.008 - 1e-9); expect(2 * b.r, b.lobe).toBeLessThanOrEqual(0.010 + 1e-9); }
    for (const b of seg) {
      expect(2 * b.r, b.seg).toBeGreaterThanOrEqual(0.005 - 1e-9);
      expect(2 * b.r, b.seg).toBeLessThanOrEqual(0.006 + 1e-9);
      expect(b.tips, `${b.lobe} ${b.seg}`).toBeGreaterThanOrEqual(8);
    }
  });

  it('the roots lie at T5–T7 in their order: right upper lobe bronchus above the artery, veins in front and below, the inferior vein lowest; the left artery arching highest', () => {
    const T5 = VERTEBRAE[11], T8 = VERTEBRAE[14];
    expect(T5.name).toBe('T5');
    const top = T5.c[1] + T5.h, bottom = T8.c[1] - T8.h;
    const ys = (pts: V3[]) => pts.map((p) => p[1]);
    const hilar = [PULM.rpaEnd, PULM.lpaTop, PULM.lpaEnd, PULM.pvRs[0], PULM.pvRi[0], PULM.pvLs[0], PULM.pvLi[0]];
    for (const p of hilar) { expect(p[1]).toBeLessThan(top); expect(p[1]).toBeGreaterThan(bottom); }
    // right: the upper lobe bronchus is the highest (eparterial); the artery passes under the carina in
    // front of the bronchus intermedius; the superior vein in front of and below the artery; the
    // inferior vein lowest
    const rul = lobar(T.right, 'ru'), bi = T.right.kids.find((k) => k.label === 'resp_bronchus_intermedius')!;
    expect(rul.b[1]).toBeGreaterThan(Math.max(...ys([...PULM.rpa, PULM.rpaEnd])));
    expect(Math.max(...ys(PULM.rpa))).toBeLessThan(AIRWAY.carina[1] - 0.02);
    expect(PULM.rpa[PULM.rpa.length - 2][2]).toBeGreaterThan(Math.max(bi.a[2], bi.b[2]) + 0.01);
    expect(PULM.pvRs[0][2]).toBeGreaterThan(PULM.rpaEnd[2]);
    expect(PULM.pvRs[0][1]).toBeLessThan(PULM.rpaEnd[1]);
    expect(PULM.pvRi[0][1]).toBeLessThan(Math.min(PULM.pvRs[0][1], PULM.rpaLow[0][1], rul.b[1], bi.b[1]));
    // left: the artery arches over the main bronchus (highest), the superior vein in front, the inferior
    // vein lowest
    const lul = lobar(T.left, 'lu');
    expect(PULM.lpaTop[1]).toBeGreaterThan(Math.max(T.left.b[1], lul.b[1]) + 0.01);
    expect(PULM.pvLs[0][2]).toBeGreaterThan(Math.max(lul.b[2], PULM.lpaTop[2]));
    expect(PULM.pvLi[0][1]).toBeLessThan(Math.min(PULM.pvLs[0][1], lul.b[1], T.left.b[1]));
  });
});

describe('lungs around the airway', () => {
  it('no loose piece of a lobe is left between the bronchi and their mediastinal neighbours', () => {
    // flood fill of each lobe on a 1.2 mm grid over the mediastinal half of its lung (the trachea,
    // carina, main bronchi, hila, oesophagus, aorta): every piece of lobe in the box must reach the
    // box's walls, i.e. belong to the lobe outside it. Specks thinner than ≈ 0.5 mm (a few voxels,
    // < 0.25 mm deep) do not mesh and are ignored.
    // (The grid is evaluated on the lobe pruned to the 8 mm cell of each point, tests/lib/cellPrune.ts:
    // the same sign everywhere, so the same pieces; a piece that does not reach the walls is measured
    // again on the whole tree.)
    const step = 0.0012;
    for (const l of lungLobes()) {
      const right = l.id[0] === 'r';
      const bb: Box = right ? [-0.075, 1.26, -0.065, 0.002, 1.40, 0.05] : [-0.002, 1.26, -0.065, 0.075, 1.40, 0.05];
      const c0 = compile(l.node, { tissue: () => 0, label: () => 0 });
      const p = prune(c0, bb, 0.004);
      const c = typeof p === 'string' ? c0 : p;
      const f = cellField(c);
      const nx = Math.round((bb[3] - bb[0]) / step) + 1, ny = Math.round((bb[4] - bb[1]) / step) + 1, nz = Math.round((bb[5] - bb[2]) / step) + 1;
      const N = nx * ny * nz, d = new Float32Array(N), seen = new Uint8Array(N);
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        d[i + nx * (j + ny * k)] = f.dist(bb[0] + i * step, bb[1] + j * step, bb[2] + k * step);
      }
      /** Depth-first fill of the piece through s: does it reach the box's walls, its deepest value (val) and voxel. */
      const fill = (s: number, val: (q: number) => number, mark: Uint8Array) => {
        let edge = false, deep = 0, at = s;
        const st = [s];
        mark[s] = 1;
        while (st.length) {
          const q = st.pop()!;
          const v = val(q);
          if (v < deep) { deep = v; at = q; }
          const i = q % nx, j = Math.floor(q / nx) % ny, k = Math.floor(q / (nx * ny));
          if (!i || !j || !k || i === nx - 1 || j === ny - 1 || k === nz - 1) edge = true;
          for (const r of [i ? q - 1 : -1, i < nx - 1 ? q + 1 : -1, j ? q - nx : -1, j < ny - 1 ? q + nx : -1, k ? q - nx * ny : -1, k < nz - 1 ? q + nx * ny : -1]) {
            if (r >= 0 && d[r] < 0 && !mark[r]) { mark[r] = 1; st.push(r); }
          }
        }
        return { edge, deep, at };
      };
      // the whole tree's value at a grid point, as a Float32Array keeps it
      const exact = (q: number) => Math.fround(evalD(c, bb[0] + (q % nx) * step, bb[1] + (Math.floor(q / nx) % ny) * step, bb[2] + Math.floor(q / (nx * ny)) * step));
      const loose: string[] = [], seen2 = new Uint8Array(N);
      for (let s = 0; s < N; s++) {
        if (d[s] >= 0 || seen[s]) continue;
        let r = fill(s, (q) => d[q], seen);
        if (!r.edge) r = fill(s, exact, seen2);
        const { edge, deep, at } = r;
        if (!edge && deep < -0.00025) {
          const ijk = [at % nx, Math.floor(at / nx) % ny, Math.floor(at / (nx * ny))];
          loose.push(`${(deep * 1000).toFixed(2)} mm deep at ${ijk.map((v, a) => (bb[a] + v * step).toFixed(4)).join(', ')}`);
        }
      }
      expect(loose, `${l.id}: loose pieces`).toEqual([]);
    }
  }, 120_000);

  it('no lung in the middle mediastinum, the para-oesophageal space or the aortopulmonary window; ≥ 1.5 mm from the thoracic lymph nodes', () => {
    // (once the roots had risen to T5–T7, the left upper lobe wrapped behind the pulmonary trunk to the
    // midline and the left lower lobe swallowed two para-oesophageal nodes)
    const lobes = lungLobes().map((l) => compile(l.node, { tissue: () => 0, label: () => 0 }));
    const lung = (p: V3) => Math.min(...lobes.map((c) => evalD(c, p[0], p[1], p[2])));
    // lung(p) < 0, decided on the lobes pruned to the 8 mm cell of p (tests/lib/cellPrune.ts: the same sign)
    const inLobes = lobes.map((c) => cellField(c));
    const inLungAt = (p: V3) => inLobes.some((f) => f.inside(p[0], p[1], p[2]));
    const spaces: Record<string, Box> = {
      // above the roof of the left atrium, below the right pulmonary artery, behind the ascending aorta
      // and the pulmonary trunk (transverse / oblique pericardial sinuses, subcarinal nodes)
      'middle mediastinum': [-0.015, 1.292, 0.004, 0.030, 1.320, 0.032],
      // below the left root between the oesophagus, the descending aorta and the left atrium
      'para-oesophageal space': [0.012, 1.272, -0.026, 0.032, 1.312, -0.006],
      // under the arch between the origins of the pulmonary arteries, in front of the left main bronchus
      'aortopulmonary window': [0.020, 1.340, 0.014, 0.034, 1.352, 0.026],
    };
    const inLung: string[] = [];
    for (const [name, b] of Object.entries(spaces)) {
      for (let x = b[0]; x <= b[3] + 1e-9; x += 0.001) for (let y = b[1]; y <= b[4] + 1e-9; y += 0.001) for (let z = b[2]; z <= b[5] + 1e-9; z += 0.001) {
        if (inLungAt([x, y, z])) { inLung.push(`${name}: ${[x, y, z].map((v) => v.toFixed(3)).join(', ')}`); break; }
      }
    }
    expect(inLung).toEqual([]);
    // every thoracic lymph node: its surface (lymphatic/gen.ts CLEARANCE) keeps clear of the lungs
    const close: string[] = [];
    for (const n of LYMPH_NODES) {
      if (n.c[1] < 1.18 || n.c[1] > 1.43 || Math.abs(n.c[0]) > 0.09) continue;
      const a = n.a as V3, b = n.b as V3, c: V3 = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      let mn = Infinity;
      for (let i = 0; i < 16; i++) for (let j = 0; j <= 8; j++) {
        const th = (i / 16) * 2 * Math.PI, ph = (j / 8) * Math.PI;
        const w = Math.cos(ph), u = Math.sin(ph) * Math.cos(th), v = Math.sin(ph) * Math.sin(th);
        mn = Math.min(mn, lung([0, 1, 2].map((k) => n.c[k] + a[k] * n.r[0] * w + b[k] * n.r[1] * u + c[k] * n.r[2] * v) as V3));
      }
      if (mn < CLEARANCE) close.push(`${n.l} at ${n.c.map((v) => (v * 1000).toFixed(1)).join(', ')} mm: ${(mn * 1000).toFixed(2)} mm`);
    }
    expect(close).toEqual([]);
  }, 60_000);
});
