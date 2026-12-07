/**
 * Airway and food passage geometry (respiratory / digestive / skeleton / body):
 *  - the swallowing route (dig_mouth_esophagus) keeps ≥ 4 mm of free space from the fauces down the
 *    oro- and laryngopharynx into the oesophagus, behind the larynx (never through its lumen);
 *  - from the «Вход в нос» point, holding W (a level flight) enters the naris, passes the nasal sill
 *    and glides through the nasal cavity (not skimming the floor) to the nasopharynx;
 *  - the frontal sinus is ≥ 10 mm deep (front → back) with ≥ 1.5 mm of bone on both tables;
 *  - the frontonasal duct opens lateral to the middle concha, below its body (middle meatus);
 *  - the choanae are two oval openings (≈ 12 × 17 mm) separated by the free edge of the vomer;
 *  - the trachea is ≈ 11 cm long and divides at the T4–T5 disc; the right main bronchus is short,
 *    wide and steep, the left one long, narrow and oblique, passing under the arch of the aorta; the
 *    corridors follow them; the oesophagus lies behind the trachea without touching its lumen;
 *  - the lungs' mediastinal surfaces, moulded round the airway and its neighbours, leave no loose piece
 *    of a lobe in the mediastinum (each lobe is one piece around the roots).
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
import { buildTree } from '../src/anatomy/modules/respiratory/bronchi';
import { lungLobes } from '../src/anatomy/modules/respiratory/thorax';
import { compile } from '../src/sdf/compile';
import { FRONTAL_SINUS, AIRWAY, VERTEBRAE, VESSELS, CORRIDORS, CLEARANCE, TORSO } from '../src/anatomy/landmarks';
import { ESOPHAGUS, ESOPHAGUS_R } from '../src/anatomy/modules/digestive/layout';
import { evalD, evalInfo } from '../src/sdf/evalScalar';
import { prune } from '../src/sdf/prune';
import { PathSpline } from '../src/tours/spline';
import { FlightModel, type FlightSettings, type MoveInput } from '../src/controls/FlightModel';
import { LAYERS } from '../src/anatomy/types';
import type { Box, CNode, V3 } from '../src/sdf/types';

const A = buildAnatomy([bodyModule, respiratoryModule, skeletonModule, digestiveModule]);
const HEAD_BOX: Box = [-0.04, 1.44, -0.04, 0.04, 1.70, 0.14];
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
    expect(minFree, `narrowest point: ${at}`).toBeGreaterThan(0.004);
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
      // the middle of the cavity proper (behind the vestibule and the sill, in front of the choanae)
      if (m.pos[2] < 0.080 && m.pos[2] > 0.040 && key === 'resp_nasal_cavity') {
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
          const inLumen = labelAt([x, y, z]) === 'resp_frontal_sinus';
          const bone = evalD(skeleton, x, y, z) < 0;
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
    expect(['resp_frontonasal_duct', 'resp_nasal_cavity']).toContain(labelAt(open));
    expect(labelAt([open[0] - 0.0015, open[1] - 0.0010, open[2]])).toBe('resp_nasal_cavity');
    // the duct descends lateral to the concha: every centreline point below the concha's top is lateral to its body
    for (const p of D) if (p[1] < C.c[1] + C.body[1]) expect(p[0], `duct at y ${p[1]}`).toBeGreaterThan(C.c[0] + C.body[0] * 0.5);
  });
});

describe('choanae', () => {
  it('two oval openings separated by the free posterior edge of the vomer', () => {
    // in the middle of the choanal frame: one opening on each side, closed at the midline
    const z = (CHOANA.frontZ + CHOANA.cavityEnd) / 2, y = CHOANA.c[1];
    const open = (x: number, yy: number) => evalD(lumens, x, yy, z) < 0;
    expect(open(0, y)).toBe(false);
    for (const s of [1, -1]) {
      expect(open(s * CHOANA.c[0], y)).toBe(true);
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (let x = 0; x <= 0.02; x += 0.0001) if (open(s * x, y)) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); }
      for (let yy = 1.575; yy <= 1.625; yy += 0.0001) if (open(s * CHOANA.c[0], yy)) { y0 = Math.min(y0, yy); y1 = Math.max(y1, yy); }
      // ≈ 12 mm wide, ≈ 17 mm high (taller than wide), ≥ 0.8 mm of vomer on each side of the midline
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
    const box: Box = [-0.03, 1.33, -0.04, 0.03, 1.48, 0.05];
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
        min = Math.min(min, evalD(air, p[0], p[1], p[2]) - ESOPHAGUS_R);
      }
    }
    expect(min).toBeGreaterThan(0.006);
  });
});

describe('lungs around the airway', () => {
  it('no loose piece of a lobe is left between the bronchi and their mediastinal neighbours', () => {
    // flood fill of each lobe on a 1.2 mm grid over the mediastinal half of its lung (the trachea,
    // carina, main bronchi, hila, oesophagus, aorta): every piece of lobe in the box must reach the
    // box's walls, i.e. belong to the lobe outside it. Specks thinner than ≈ 0.5 mm (a few voxels,
    // < 0.25 mm deep) do not mesh and are ignored.
    const step = 0.0012;
    for (const l of lungLobes()) {
      const right = l.id[0] === 'r';
      const bb: Box = right ? [-0.075, 1.26, -0.065, 0.002, 1.40, 0.05] : [-0.002, 1.26, -0.065, 0.075, 1.40, 0.05];
      const c0 = compile(l.node, { tissue: () => 0, label: () => 0 });
      const p = prune(c0, bb, 0.004);
      const c = typeof p === 'string' ? c0 : p;
      const nx = Math.round((bb[3] - bb[0]) / step) + 1, ny = Math.round((bb[4] - bb[1]) / step) + 1, nz = Math.round((bb[5] - bb[2]) / step) + 1;
      const N = nx * ny * nz, d = new Float32Array(N), seen = new Uint8Array(N);
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        d[i + nx * (j + ny * k)] = evalD(c, bb[0] + i * step, bb[1] + j * step, bb[2] + k * step);
      }
      const loose: string[] = [];
      for (let s = 0; s < N; s++) {
        if (d[s] >= 0 || seen[s]) continue;
        let edge = false, deep = 0, at = s;
        const st = [s];
        seen[s] = 1;
        while (st.length) {
          const q = st.pop()!;
          if (d[q] < deep) { deep = d[q]; at = q; }
          const i = q % nx, j = Math.floor(q / nx) % ny, k = Math.floor(q / (nx * ny));
          if (!i || !j || !k || i === nx - 1 || j === ny - 1 || k === nz - 1) edge = true;
          for (const r of [i ? q - 1 : -1, i < nx - 1 ? q + 1 : -1, j ? q - nx : -1, j < ny - 1 ? q + nx : -1, k ? q - nx * ny : -1, k < nz - 1 ? q + nx * ny : -1]) {
            if (r >= 0 && d[r] < 0 && !seen[r]) { seen[r] = 1; st.push(r); }
          }
        }
        if (!edge && deep < -0.00025) {
          const ijk = [at % nx, Math.floor(at / nx) % ny, Math.floor(at / (nx * ny))];
          loose.push(`${(deep * 1000).toFixed(2)} mm deep at ${ijk.map((v, a) => (bb[a] + v * step).toFixed(4)).join(', ')}`);
        }
      }
      expect(loose, `${l.id}: loose pieces`).toEqual([]);
    }
  }, 120_000);
});
