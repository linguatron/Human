/**
 * Airway and food passage geometry (respiratory / digestive / skeleton / body):
 *  - the swallowing route (dig_mouth_esophagus) keeps ≥ 4 mm of free space from the fauces down the
 *    oro- and laryngopharynx into the oesophagus, behind the larynx (never through its lumen);
 *  - from the «Вход в нос» point, holding W (a level flight) enters the naris, passes the nasal sill
 *    and glides through the nasal cavity (not skimming the floor) to the nasopharynx;
 *  - the frontal sinus is ≥ 10 mm deep (front → back) with ≥ 1.5 mm of bone on both tables;
 *  - the frontonasal duct opens lateral to the middle concha, below its body (middle meatus).
 * Values in metres; the anatomy is built once from the four modules involved.
 */
import { describe, it, expect } from 'vitest';
import { buildAnatomy } from '../src/anatomy/registry';
import { bodyModule } from '../src/anatomy/modules/body';
import { respiratoryModule } from '../src/anatomy/modules/respiratory';
import { skeletonModule } from '../src/anatomy/modules/skeleton';
import { digestiveModule } from '../src/anatomy/modules/digestive';
import { NOSE } from '../src/anatomy/modules/respiratory/nose';
import { FRONTAL_SINUS } from '../src/anatomy/landmarks';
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
