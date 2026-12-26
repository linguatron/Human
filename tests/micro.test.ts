import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { PROTOS, PROTO_INDEX, PATCH_CELLS, MICRO_MAX_SCALE, scaleVisibility, surfaceProtoFor, visibleProtos } from '../src/micro/catalog';
import { buildMicroGeometry } from '../src/micro/geometries';
import { fitPatch, placeOnPatch, tangentFrame, SurfaceProbe, type ProbeHit, type InstanceSet } from '../src/micro/surface';
import { hash4, Rng } from '../src/micro/random';
import { MicroSystem, kth, HULL_DEPTH_CAP } from '../src/micro/MicroSystem';
import { TISSUES } from '../src/anatomy/tissues';
import { AnatomyRuntime } from '../src/anatomy/runtime';
import { AppState, QUALITY } from '../src/app/state';
import { evalD } from '../src/sdf/evalScalar';
import type { V3 } from '../src/sdf/types';
import * as S from '../src/sdf/build';
import { buildAnatomy } from '../src/anatomy/registry';
import type { AnatomyModule } from '../src/anatomy/types';
import { PROCEDURAL } from './lib/scan';
import { LOOK } from '../src/render/post';

// ── synthetic anatomy: gut tube (villi), artery (rbc), airway (cilia) inside a skin box ──
const GUT_Y = 1.0, ART_Y = 1.2, AIR_Y = 0.8;
const GUT_R = 0.015, ART_R = 0.004, AIR_R = 0.008;

const testModule: AnatomyModule = {
  id: 'microtest',
  name: 'micro test',
  build: () => ({
    hull: [S.tag(S.box([0, 1, 0], [0.2, 0.35, 0.1], { round: 0.02 }), 'skin', 'mt_skin')],
    lumens: [
      { id: 'gut', name: 'gut', node: S.tube([[-0.15, GUT_Y, 0], [0.15, GUT_Y, 0]], GUT_R, { t: 'intestine_mucosa', l: 'mt_gut' }), wall: 0.003, wallLayer: 'body', wallTissue: 'gi_wall' },
      { id: 'art', name: 'artery', node: S.tube([[-0.15, ART_Y, 0], [0.15, ART_Y, 0.01]], ART_R, { t: 'artery_lumen', l: 'mt_art' }), wall: 0.001, wallLayer: 'vessels', wallTissue: 'artery' },
      { id: 'air', name: 'airway', node: S.tube([[-0.15, AIR_Y, 0], [0.15, AIR_Y, 0]], AIR_R, { t: 'airway_mucosa', l: 'mt_air' }), wall: 0.002, wallLayer: 'body', wallTissue: 'airway_wall' },
    ],
    labels: [
      { key: 'mt_skin', name: 'skin', system: 'general', desc: '' },
      { key: 'mt_gut', name: 'gut', system: 'general', desc: '' },
      { key: 'mt_art', name: 'art', system: 'general', desc: '' },
      { key: 'mt_air', name: 'air', system: 'general', desc: '' },
    ],
  }),
};

function buildTestAnatomy() {
  // (a synthetic anatomy: the procedural space also in the scan test mode)
  return buildAnatomy([testModule], PROCEDURAL);
}

const norm = (v: number[]): V3 => { const l = Math.hypot(v[0], v[1], v[2]); return [v[0] / l, v[1] / l, v[2] / l]; };

describe('catalog', () => {
  it('covers every micro key used by the tissue table', () => {
    for (const t of TISSUES) {
      if (!t.micro) continue;
      expect(PROTO_INDEX.has(t.micro), t.micro).toBe(true);
      if (t.micro !== 'rbc') expect(surfaceProtoFor(t.micro)).toBe(PROTO_INDEX.get(t.micro));
    }
    expect(PROTOS[surfaceProtoFor('rbc')].key).toBe('endothelium');
    expect(surfaceProtoFor(undefined)).toBe(-1);
    expect(surfaceProtoFor('nope')).toBe(-1);
    expect(PROTOS.length).toBeGreaterThanOrEqual(20);
  });

  it('real sizes', () => {
    const size = (k: string) => PROTOS[PROTO_INDEX.get(k)!].size;
    expect(size('rbc')).toBeCloseTo(7.5e-6, 9);
    expect(size('villi')).toBeGreaterThanOrEqual(5e-4);
    expect(size('villi')).toBeLessThanOrEqual(1e-3);
    expect(size('cilia')).toBeCloseTo(6e-6, 9);
    expect(size('alveoli')).toBeGreaterThan(1.5e-4);
  });

  it('scale visibility window [size/50, size×far]', () => {
    for (const p of PROTOS) {
      expect(scaleVisibility(p, p.size / 50 * 0.99)).toBe(0);
      expect(scaleVisibility(p, p.size * p.far[0] * 0.99)).toBe(1);
      expect(scaleVisibility(p, p.size * p.far[1] * 1.01)).toBe(0);
      expect(scaleVisibility(p, p.size / 3)).toBe(1);
      // monotonic fade-in at the lower end
      let prev = 0;
      for (let k = 0; k <= 10; k++) {
        const v = scaleVisibility(p, (p.size / 50) * Math.pow(2.5, k / 10));
        expect(v).toBeGreaterThanOrEqual(prev - 1e-12);
        prev = v;
      }
    }
    expect(visibleProtos(MICRO_MAX_SCALE * 1.5)).toEqual([]);
    const at10um = visibleProtos(1e-5).map((i) => PROTOS[i].key);
    expect(at10um).toEqual(expect.arrayContaining(['rbc', 'cilia', 'epithelium', 'skin_cells', 'photoreceptors']));
    const at1mm = visibleProtos(1e-3).map((i) => PROTOS[i].key);
    expect(at1mm).toEqual(expect.arrayContaining(['villi', 'alveoli']));
    expect(at1mm).not.toContain('rbc');
    const at03mm = visibleProtos(3e-4).map((i) => PROTOS[i].key);
    expect(at03mm).toEqual(expect.arrayContaining(['villi', 'alveoli', 'osteons', 'nephrons']));
    const at01mm = visibleProtos(1e-4).map((i) => PROTOS[i].key);
    expect(at01mm).toEqual(expect.arrayContaining(['adipocytes', 'neurons', 'muscle_fibers', 'taste_buds', 'gastric_pits', 'crypts', 'cardiomyocytes']));
  });
});

describe('geometries', () => {
  for (const p of PROTOS) {
    it(`${p.key}: valid low-poly unit geometry`, () => {
      const g = buildMicroGeometry(p.key);
      const pos = g.getAttribute('position'), nor = g.getAttribute('normal'), col = g.getAttribute('color');
      expect(pos.count).toBeGreaterThan(8);
      // (the coiled tubules of a nephron are round tubes with dense hairpins; only the nearest few use this level)
      expect(pos.count).toBeLessThan(p.key === 'nephrons' ? 13000 : 4000);
      expect(nor.count).toBe(pos.count);
      expect(col.count).toBe(pos.count);
      expect(g.index).not.toBeNull();
      let last = 0;
      for (let i = 0; i < g.index!.count; i++) last = Math.max(last, g.index!.getX(i));
      expect(last).toBeLessThan(pos.count);
      for (let i = 0; i < pos.count; i++) {
        expect(Number.isFinite(pos.getX(i) + pos.getY(i) + pos.getZ(i))).toBe(true);
        const nl = Math.hypot(nor.getX(i), nor.getY(i), nor.getZ(i));
        expect(Math.abs(nl - 1)).toBeLessThan(1e-3);
        for (const c of [col.getX(i), col.getY(i), col.getZ(i)]) { expect(c).toBeGreaterThanOrEqual(0); expect(c).toBeLessThanOrEqual(1); }
      }
      g.computeBoundingBox();
      const s = g.boundingBox!.getSize(new THREE.Vector3());
      // unit geometry: ~1 in the main dimension (fibres are long along +X and lie in bundles of 3–4;
      // cells of a mosaic are built at their full radius, the shader cuts them at the neighbours)
      expect(Math.max(s.x, s.y, s.z)).toBeGreaterThan(0.4);
      expect(Math.max(s.y, s.z)).toBeLessThan(p.look === 'fibre' ? 4 : p.key === 'nephrons' ? 3.2 : Math.max(2.5, 2 * (p.mosaic?.cap ?? 0) + 0.1));
      expect(s.x).toBeLessThan(14.5);
      g.dispose();
    });
  }
});

/** Analytic probe for a sphere (solid inside), plane and cylinder. */
const sphereProbe = (c: V3, r: number) => ({ dist: (_l: number, x: number, y: number, z: number) => Math.hypot(x - c[0], y - c[1], z - c[2]) - r });
const planeProbe = (n: V3, o: number) => ({ dist: (_l: number, x: number, y: number, z: number) => x * n[0] + y * n[1] + z * n[2] - o });
/** Cylinder along X (solid outside → a tube lumen; free space inside). */
const tubeProbe = (r: number) => ({ dist: (_l: number, _x: number, y: number, z: number) => r - Math.hypot(y, z) });

describe('patch fit', () => {
  it('plane → zero curvature', () => {
    const n = norm([0.3, 0.9, 0.2]);
    const hit: ProbeHit = { p: [n[0] * 0.5, n[1] * 0.5, n[2] * 0.5], n, tid: 0, layer: 0 };
    const P = fitPatch(planeProbe(n, 0.5), hit, 1e-3);
    expect(P.complex).toBe(false);
    for (const k of ['a', 'b', 'c'] as const) expect(Math.abs(P[k])).toBeLessThan(1e-6);
    expect(Math.abs(P.gu) + Math.abs(P.gv)).toBeLessThan(1e-9);
  });

  it('sphere → isotropic curvature h ≈ −u²/(2ρ)', () => {
    const rho = 0.01;
    const hit: ProbeHit = { p: [0, rho, 0], n: [0, 1, 0], tid: 0, layer: 0 };
    const P = fitPatch(sphereProbe([0, 0, 0], rho), hit, 5e-4);
    expect(P.a).toBeCloseTo(-1 / (2 * rho), 0);
    expect(P.c).toBeCloseTo(-1 / (2 * rho), 0);
    expect(Math.abs(P.b)).toBeLessThan(1);
    expect(P.complex).toBe(false);
  });

  it('cylindrical lumen → fibre direction along the axis', () => {
    const r = 2e-3;
    const n = norm([0, -1, 0.0001]);
    const hit: ProbeHit = { p: [0.01, r, 0], n, tid: 0, layer: 0 };
    const P = fitPatch(tubeProbe(r), hit, 1e-4);
    expect(Math.abs(P.fibre[0])).toBeGreaterThan(0.99);
  });

  it('tangentFrame is orthonormal', () => {
    const rng = new Rng(1);
    for (let i = 0; i < 50; i++) {
      const n = norm([rng.sym(1), rng.sym(1), rng.sym(1)]);
      const [a, b] = tangentFrame(n);
      const d = (x: V3, y: V3) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
      expect(Math.abs(d(a, n))).toBeLessThan(1e-12);
      expect(Math.abs(d(b, n))).toBeLessThan(1e-12);
      expect(Math.abs(d(a, b))).toBeLessThan(1e-12);
      expect(Math.abs(d(a, a) - 1)).toBeLessThan(1e-12);
    }
  });
});

describe('placement on a patch', () => {
  const def = PROTOS[PROTO_INDEX.get('epithelium')!];
  const pi = PROTO_INDEX.get('epithelium')!;
  const sp = def.spacing, C = sp * PATCH_CELLS;

  /** All instances of the patch cells crossing a plane in a block of cells. */
  function placePlane(n: V3, o: number, block = 3): { sets: InstanceSet[]; area: number } {
    const probe = planeProbe(n, o);
    const sets: InstanceSet[] = [];
    for (let ix = 0; ix < block; ix++) for (let iy = -2; iy < block + 2; iy++) for (let iz = 0; iz < block; iz++) {
      const c: V3 = [(ix + 0.5) * C, (iy + 0.5) * C, (iz + 0.5) * C];
      const d = probe.dist(0, ...c);
      if (Math.abs(d) > 0.9 * C) continue;
      const p: V3 = [c[0] - n[0] * d, c[1] - n[1] * d, c[2] - n[2] * d];
      const P = fitPatch(probe, { p, n, tid: 0, layer: 0 }, 0.6 * C);
      sets.push(placeOnPatch(def, pi, P, [ix * PATCH_CELLS, iy * PATCH_CELLS, iz * PATCH_CELLS], PATCH_CELLS));
    }
    // plane area inside the x/z block footprint (plane mostly facing +y)
    const area = (block * C) * (block * C) / Math.abs(n[1]);
    return { sets, area };
  }

  it('is deterministic', () => {
    const a = placePlane(norm([0.2, 1, 0.1]), 0.5 * C).sets;
    const b = placePlane(norm([0.2, 1, 0.1]), 0.5 * C).sets;
    expect(a.map((s) => Array.from(s.pos))).toEqual(b.map((s) => Array.from(s.pos)));
    expect(a.map((s) => Array.from(s.rot))).toEqual(b.map((s) => Array.from(s.rot)));
  });

  it('uniform density (≈ 1/σ²) for any surface orientation, on the surface, no duplicates', () => {
    for (const nn of [[0, 1, 0], [0.2, 1, 0.1], [0.7, 1, 0], [0.6, 1, 0.6]]) {
      const n = norm(nn);
      const { sets, area } = placePlane(n, 0.5 * C);
      const all: number[][] = [];
      for (const s of sets) for (let i = 0; i < s.n; i++) {
        const p = [s.pos[i * 3], s.pos[i * 3 + 1], s.pos[i * 3 + 2]];
        // position = surface point sunk along the (tilted) up axis by embed × sy
        const Y = [s.rot[i * 9 + 3], s.rot[i * 9 + 4], s.rot[i * 9 + 5]];
        const sink = def.embed * s.scl[i * 3 + 1];
        const surf = [p[0] + Y[0] * sink, p[1] + Y[1] * sink, p[2] + Y[2] * sink];
        const d = surf[0] * n[0] + surf[1] * n[1] + surf[2] * n[2] - 0.5 * C;
        expect(Math.abs(d)).toBeLessThan(sp * 1e-6);
        // inside the block footprint
        all.push(surf);
      }
      const inside = all.filter((p) => p[0] >= 0 && p[0] < 3 * C && p[2] >= 0 && p[2] < 3 * C);
      const density = inside.length / area * sp * sp;
      expect(density).toBeGreaterThan(0.8);
      expect(density).toBeLessThan(1.2);
      // no near-duplicates (patch cells partition space)
      const sorted = inside.slice().sort((a, b) => a[0] - b[0]);
      let dup = 0;
      for (let i = 0; i < sorted.length; i++) {
        for (let j = i + 1; j < sorted.length && sorted[j][0] - sorted[i][0] < sp * 0.02; j++) {
          if (Math.hypot(sorted[j][1] - sorted[i][1], sorted[j][2] - sorted[i][2]) < sp * 0.02) dup++;
        }
      }
      expect(dup).toBe(0);
    }
  });

  it('orthonormal orientation with Y close to the normal; tangent prototypes follow the fibre', () => {
    const n = norm([0.2, 1, 0.1]);
    for (const key of ['epithelium', 'axons'] as const) {
      const d = PROTOS[PROTO_INDEX.get(key)!];
      const probe = planeProbe(n, 0);
      const P = fitPatch(probe, { p: [0, 0, 0], n, tid: 0, layer: 0 }, 0.6 * d.spacing * PATCH_CELLS);
      const s = placeOnPatch(d, PROTO_INDEX.get(key)!, P, [-4, -4, -4], PATCH_CELLS);
      expect(s.n).toBeGreaterThan(10);
      for (let i = 0; i < s.n; i++) {
        const r = Array.from(s.rot.slice(i * 9, i * 9 + 9));
        const X = r.slice(0, 3), Y = r.slice(3, 6), Z = r.slice(6, 9);
        const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        for (const v of [X, Y, Z]) expect(Math.abs(dot(v, v) - 1)).toBeLessThan(1e-5);
        expect(Math.abs(dot(X, Y))).toBeLessThan(1e-5);
        expect(Math.abs(dot(Y, Z))).toBeLessThan(1e-5);
        // right-handed
        const cr = [X[1] * Y[2] - X[2] * Y[1], X[2] * Y[0] - X[0] * Y[2], X[0] * Y[1] - X[1] * Y[0]];
        expect(dot(cr, Z)).toBeGreaterThan(0.999);
        // (the sine, not acos: exact near 0 also in 32-bit floats)
        const off = Math.hypot(Y[1] * n[2] - Y[2] * n[1], Y[2] * n[0] - Y[0] * n[2], Y[0] * n[1] - Y[1] * n[0]);
        expect(dot(Y, n)).toBeGreaterThan(0);
        expect(off).toBeLessThanOrEqual(Math.sin(d.tilt) + 1e-6);
        if (d.orient === 'tangent') expect(Math.abs(dot(X, P.fibre))).toBeGreaterThan(d.lane ? 0.93 : Math.cos(d.twist + d.tilt) - 1e-6); // (lanes: a coarse direction shared by whole regions)
      }
    }
  });
});

describe('helpers', () => {
  it('hash and rng are deterministic and well spread', () => {
    expect(hash4(1, 2, 3, 4)).toBe(hash4(1, 2, 3, 4));
    expect(hash4(1, 2, 3, 4)).not.toBe(hash4(1, 2, 4, 3));
    const r = new Rng(42);
    let m = 0;
    for (let i = 0; i < 10000; i++) { const v = r.next(); expect(v).toBeGreaterThanOrEqual(0); expect(v).toBeLessThan(1); m += v; }
    expect(m / 10000).toBeCloseTo(0.5, 1);
  });

  it('kth selects the k-th smallest', () => {
    const r = new Rng(3);
    for (let t = 0; t < 20; t++) {
      const n = 1 + Math.floor(r.next() * 500);
      const a = new Float32Array(n).map(() => r.next());
      const sorted = Array.from(a).sort((x, y) => x - y);
      const k = Math.floor(r.next() * n);
      expect(kth(a, n, k)).toBe(sorted[k]);
    }
  });
});

describe('SurfaceProbe focus region', () => {
  const A = buildTestAnatomy();
  const state = new AppState();

  it('pruned queries match the full trees near the observer', () => {
    const full = new SurfaceProbe(A, () => state.layers);
    const foc = new SurfaceProbe(A, () => state.layers);
    const cam: V3 = [0.01, GUT_Y - GUT_R + 0.001, 0.003];
    foc.focus(cam, 0.004);
    expect(foc.prunes).toBe(1);
    const rng = new Rng(9);
    let hits = 0;
    for (let i = 0; i < 40; i++) {
      const p: V3 = [cam[0] + rng.sym(0.003), cam[1] + rng.sym(0.003), cam[2] + rng.sym(0.003)];
      const a = full.project(p[0], p[1], p[2], 0.004, 1e-4);
      const b = foc.project(p[0], p[1], p[2], 0.004, 1e-4);
      expect(!!a).toBe(!!b);
      if (!a || !b) continue;
      hits++;
      expect(Math.hypot(a.p[0] - b.p[0], a.p[1] - b.p[1], a.p[2] - b.p[2])).toBeLessThan(1e-6);
      expect(a.tid).toBe(b.tid);
      expect(a.n[0] * b.n[0] + a.n[1] * b.n[1] + a.n[2] * b.n[2]).toBeGreaterThan(0.9999);
      // projected point is on the surface, normal points into free space
      expect(Math.abs(full.dist(a.layer, ...a.p))).toBeLessThan(1e-6);
      expect(full.dist(a.layer, a.p[0] + a.n[0] * 1e-4, a.p[1] + a.n[1] * 1e-4, a.p[2] + a.n[2] * 1e-4)).toBeGreaterThan(0);
    }
    expect(hits).toBeGreaterThan(20);
    // pruned evaluations are cheaper: the far artery/airway are gone from the region
    const info = { d: 0, tid: 0, lid: 0 };
    expect(foc.lumenInfo(cam[0], cam[1], cam[2], info).d).toBeLessThan(0);
    expect(A.tissues[info.tid].key).toBe('intestine_mucosa');
  });

  it('re-prunes only when leaving the inner zone or on big scale changes', () => {
    const foc = new SurfaceProbe(A, () => state.layers);
    const c: V3 = [0, GUT_Y, 0];
    expect(foc.focus(c, 0.004)).toBe(true);
    expect(foc.focus([c[0] + 0.0005, c[1], c[2]], 0.004)).toBe(false);
    expect(foc.focus([c[0] + 0.0005, c[1], c[2]], 0.003)).toBe(false);
    expect(foc.focus([c[0] + 0.003, c[1], c[2]], 0.004)).toBe(true);
    expect(foc.focus([c[0] + 0.003, c[1], c[2]], 0.012)).toBe(true);
    expect(foc.focus([c[0] + 0.003, c[1], c[2]], 0.001)).toBe(true);
    expect(foc.prunes).toBe(4);
  });
});

describe('MicroSystem (synthetic anatomy)', () => {
  const A = buildTestAnatomy();

  function run(pos: V3, scale: number, frames = 90, quality = 'medium') {
    const state = new AppState();
    state.quality = QUALITY.find((q) => q.id === quality)!;
    state.effectiveScale = scale;
    const rt = new AnatomyRuntime(A, state);
    const scene = new THREE.Scene();
    const ms = new MicroSystem(scene, rt, state);
    const cam = new THREE.PerspectiveCamera(70, 1.6, scale * 0.02, 60);
    cam.position.set(...pos);
    const times: number[] = [];
    for (let f = 0; f < frames; f++) {
      ms.update(cam, 1 / 60);
      if (f > 3) times.push(ms.stats().frameMs);
    }
    times.sort((a, b) => a - b);
    return { ms, scene, state, cam, rt, median: times[times.length >> 1] ?? 0 };
  }

  /** The visible meshes of a prototype: one per variant and level of detail. */
  const meshes = (scene: THREE.Scene, key: string) =>
    scene.children.filter((c) => c.name === `micro:${key}` && c.visible) as THREE.InstancedMesh[];

  /** World positions of the instances of a prototype (anchor + translation). */
  function instancePositions(scene: THREE.Scene, key: string): V3[] {
    const out: V3[] = [];
    for (const m of meshes(scene, key)) {
      const a = m.instanceMatrix.array as Float32Array;
      for (let i = 0; i < m.count; i++) out.push([m.position.x + a[i * 16 + 12], m.position.y + a[i * 16 + 13], m.position.z + a[i * 16 + 14]]);
    }
    return out;
  }

  it('villi carpet the gut wall within budget and region', () => {
    const s = 1e-4;
    const pos: V3 = [0.01, GUT_Y - GUT_R + 0.0008, 0.002];
    const { ms, scene, state, median } = run(pos, s);
    const st = ms.stats();
    expect(st.active).toBe(true);
    expect(st.perProto.villi).toBeGreaterThan(500);
    expect(st.instances).toBeLessThanOrEqual(Math.round(4000 * state.quality.microDensity / PROTOS[PROTO_INDEX.get('villi')!].cost));
    const P = instancePositions(scene, 'villi');
    expect(P.length).toBeGreaterThan(100);
    expect(P.length).toBeLessThanOrEqual(st.perProto.villi);
    for (const p of P) {
      // base of each villus sits in the wall: radial distance ≈ gut radius (+ small sink)
      const rr = Math.hypot(p[1] - GUT_Y, p[2]);
      expect(rr).toBeGreaterThan(GUT_R - 1e-5);
      expect(rr).toBeLessThan(GUT_R + 2.5e-4);
      expect(Math.hypot(p[0] - pos[0], p[1] - pos[1], p[2] - pos[2])).toBeLessThanOrEqual(40 * s + 1e-9);
    }
    expect(median).toBeLessThan(3);
  });

  it('draws what is in view, all of it, and leaves out the rest', () => {
    const { ms, scene, cam } = run([0.01, GUT_Y - GUT_R + 0.0008, 0.002], 1e-4);
    const sees = () => {
      const pv = new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse.copy(cam.matrixWorld).invert());
      return (p: V3) => { const v = new THREE.Vector4(p[0], p[1], p[2], 1).applyMatrix4(pv); return v.w > 0 && Math.abs(v.x) < v.w && Math.abs(v.y) < v.w; };
    };
    const key = (p: V3) => p.map((x) => x.toFixed(6)).join(',');
    const look = (fov: number, yaw: number) => {
      cam.fov = fov; cam.updateProjectionMatrix(); cam.rotation.set(-0.4, yaw, 0, 'YXZ'); cam.updateMatrixWorld();
      ms.update(cam, 1e-6);
      return instancePositions(scene, 'villi');
    };
    for (const yaw of [0, 2, 4]) {
      const wide = look(150, yaw), narrow = look(60, yaw), inside = sees();
      const drawn = new Set(narrow.map(key));
      const must = wide.filter(inside);
      expect(must.length).toBeGreaterThan(30);
      for (const p of must) expect(drawn.has(key(p))).toBe(true);
      expect(narrow.length).toBeLessThan(0.7 * ms.stats().perProto.villi);
    }
    expect(ms.stats().triangles).toBeGreaterThan(0);
  });

  it('is deterministic between independent systems', () => {
    const pos: V3 = [0, AIR_Y + AIR_R - 4e-5, 0];
    // the fill order depends on the per-frame time budget; once converged the sets are identical.
    // Converged = unchanged over two further rounds of 100 frames (a loaded machine needs more frames)
    const settled = () => {
      const r = run(pos, 8e-6, 300);
      const sig = () => instancePositions(r.scene, 'cilia').map((p) => p.join(',')).sort().join(';');
      let prev = sig(), same = 0;
      for (let i = 0; i < 30 && same < 2; i++) {
        for (let f = 0; f < 100; f++) r.ms.update(r.cam, 1 / 60);
        const cur = sig();
        same = cur === prev ? same + 1 : 0;
        prev = cur;
      }
      return r;
    };
    const a = settled(), b = settled();
    const pa = instancePositions(a.scene, 'cilia').map((p) => p.join(',')).sort();
    const pb = instancePositions(b.scene, 'cilia').map((p) => p.join(',')).sort();
    expect(pa.length).toBeGreaterThan(200);
    // every instance sits at exactly the same place (hash-seeded placement). On a heavily loaded
    // machine the per-frame time budget may cut the survey at other cells, so the 64 most recent
    // foreign-tissue seeds — and with them a few cells at the edge of the region — can differ
    const sa = new Set(pa), sb = new Set(pb);
    const common = pa.filter((x) => sb.has(x)).length;
    const union = sa.size + sb.size - common;
    expect(common / union).toBeGreaterThan(0.99);
    // (up to ~6000 updates of two systems: ≈ 2 s idle, much longer when the machine is loaded)
  }, 60_000);

  it('red blood cells float inside the artery lumen; endothelium lines the wall', () => {
    const s = 1e-5;
    // close to the wall so both are in range
    const pos: V3 = [0, ART_Y + ART_R - 1.5e-4, 0.005];
    const { ms, scene } = run(pos, s, 150);
    const st = ms.stats();
    expect(st.rbc).toBeGreaterThan(100);
    expect(st.perProto.endothelium ?? 0).toBeGreaterThan(50);
    for (const p of instancePositions(scene, 'rbc')) {
      expect(evalD(A.lumens!, p[0], p[1], p[2])).toBeLessThan(0);
    }
  });

  it('instances carry the hull depth of their cell (cavity occlusion seen from outside)', () => {
    const depthOf = (scene: THREE.Scene, key: string) => meshes(scene, key).flatMap((m) => {
      const a = m.geometry.getAttribute('aDepth') as THREE.InstancedBufferAttribute;
      expect(a).toBeInstanceOf(THREE.InstancedBufferAttribute);
      expect(a.itemSize).toBe(1);
      return Array.from((a.array as Float32Array).subarray(0, m.count));
    });
    // the gut lies ≥ 8.5 cm below the skin of the test box: clamped to the cap
    const v = run([0.01, GUT_Y - GUT_R + 0.0008, 0.002], 1e-4, 60);
    const dv = depthOf(v.scene, 'villi');
    expect(dv.length).toBeGreaterThan(100);
    for (const d of dv) expect(d).toBeCloseTo(-HULL_DEPTH_CAP, 6);
    // blood inside vessels: never darkened
    const b = run([0, ART_Y + ART_R - 1.5e-4, 0.005], 1e-5, 90);
    const db = depthOf(b.scene, 'rbc');
    expect(db.length).toBeGreaterThan(50);
    for (const d of db) expect(d).toBe(0);
  });

  it('red cells drift with the flow over time', () => {
    const s = 1e-5;
    const pos: V3 = [0, ART_Y, 0.005];
    const { ms, scene, cam } = run(pos, s, 60);
    const before = instancePositions(scene, 'rbc');
    for (let i = 0; i < 60; i++) ms.update(cam, 1 / 60);
    const after = instancePositions(scene, 'rbc');
    expect(before.length).toBeGreaterThan(50);
    expect(after.length).toBeGreaterThan(50);
    expect(before.slice(0, 10).map(String)).not.toEqual(after.slice(0, 10).map(String));
  });

  it('the light of a vessel: its radius around the observer; none where the vessels are hidden or it is passed through', () => {
    const was = { blood: LOOK.blood, vessel: LOOK.vessel, bore: LOOK.bore };
    try {
      const r = run([0.01, ART_Y, 0.0053], 2e-3, 60);
      expect(LOOK.vessel).toBeCloseTo(1, 2);
      expect(LOOK.blood).toBeCloseTo(1, 2);
      expect(LOOK.bore).toBeGreaterThan(0.8 * ART_R);
      expect(LOOK.bore).toBeLessThan(1.3 * ART_R);
      const settle = () => { for (let i = 0; i < 240; i++) r.ms.update(r.cam, 1 / 60); };
      r.state.setLayer('vessels', false);
      settle();
      expect(LOOK.vessel + LOOK.blood).toBeLessThan(0.01);
      r.state.setLayer('vessels', true);
      r.state.effectiveScale = 0.05;
      settle();
      expect(LOOK.vessel).toBeLessThan(0.01);
    } finally { Object.assign(LOOK, was); }
  });

  it('inactive above 2 mm, and hidden layers remove their structures', () => {
    const big = run([0, GUT_Y, 0], 5e-3, 10);
    expect(big.ms.stats().active).toBe(false);
    expect(big.ms.stats().instances).toBe(0);

    const s = 1e-4;
    const r = run([0.01, GUT_Y - GUT_R + 0.0008, 0.002], s, 60);
    expect(r.ms.stats().perProto.villi).toBeGreaterThan(0);
    r.state.setLayer('body', false);
    for (let i = 0; i < 10; i++) r.ms.update(r.cam, 1 / 60);
    expect(r.ms.stats().perProto.villi ?? 0).toBe(0);
  });

  it('stats are cleared when the observer grows out of the micro range', () => {
    const r = run([0.01, GUT_Y - GUT_R + 0.0008, 0.002], 1e-4, 60);
    expect(r.ms.stats().instances).toBeGreaterThan(0);
    r.state.effectiveScale = 5e-3;
    for (let i = 0; i < 3; i++) r.ms.update(r.cam, 1 / 60);
    const st = r.ms.stats();
    expect(st.active).toBe(false);
    expect(st.instances).toBe(0);
    expect(st.perProto).toEqual({});
    expect(r.scene.children.filter((c) => c.name.startsWith('micro:') && c.visible)).toEqual([]);
  });

  it('higher quality → more instances; dispose cleans the scene', () => {
    const pos: V3 = [0, AIR_Y + AIR_R - 4e-5, 0];
    const lo = run(pos, 8e-6, 80, 'low');
    const hi = run(pos, 8e-6, 80, 'ultra');
    expect(hi.ms.stats().instances).toBeGreaterThan(lo.ms.stats().instances);
    expect(lo.ms.stats().instances).toBeLessThanOrEqual(Math.round(4000 * 0.35 / PROTOS[PROTO_INDEX.get('cilia')!].cost));
    hi.ms.dispose();
    expect(hi.scene.children.filter((c) => /^(micro|plasma):/.test(c.name))).toEqual([]);
  });
});

describe('placement validated against the true surface (iteration 5)', () => {
  const key = 'alveoli';
  const def = PROTOS[PROTO_INDEX.get(key)!];
  const pi = PROTO_INDEX.get(key)!;
  const C = def.spacing * PATCH_CELLS;
  const geo = buildMicroGeometry(key);
  geo.computeBoundingBox();
  const bb = geo.boundingBox!;
  const ext = { below: -bb.min.y, reach: Math.max(-bb.min.x, bb.max.x, -bb.min.z, bb.max.z) };
  const n: V3 = [0, 1, 0];
  /** Instances of one patch cell around the origin on a surface `f` (SDF; tissue below, air above y). */
  const place = (f: (x: number, y: number, z: number) => number, check = true) => {
    const probe = { dist: (_l: number, x: number, y: number, z: number) => f(x, y, z) };
    const P = fitPatch(probe, { p: [C / 2, 0, C / 2], n, tid: 0, layer: 0 }, 0.6 * C);
    return placeOnPatch(def, pi, P, [0, -4, 0], PATCH_CELLS, check ? (x, y, z) => f(x, y, z) : undefined, ext);
  };
  const feet = (s: InstanceSet) => Array.from({ length: s.n }, (_, i) => {
    const Y = [s.rot[i * 9 + 3], s.rot[i * 9 + 4], s.rot[i * 9 + 5]], sink = def.embed * s.scl[i * 3 + 1];
    return [s.pos[i * 3] + Y[0] * sink, s.pos[i * 3 + 1] + Y[1] * sink, s.pos[i * 3 + 2] + Y[2] * sink] as V3;
  });

  it('the geometry extents are what the checks assume (the skirt of a cup reaches below and sideways)', () => {
    expect(ext.below).toBeGreaterThan(0.1);
    expect(ext.reach).toBeGreaterThan(0.5);
    expect(def.open).toBe(true);
  });

  it('a thick flat wall keeps every instance (same set as without the checks)', () => {
    const slab = (x: number, y: number) => y; // half-space y < 0 is tissue
    const a = place(slab, false), b = place(slab, true);
    expect(b.n).toBe(a.n);
    expect(b.n).toBeGreaterThan(20);
  });

  it('a wall thinner than the cups: nothing shows through the other side', () => {
    const t = 0.6 * (def.embed + ext.below) * def.size;
    const thin = (x: number, y: number) => Math.max(y, -t - y); // tissue between y = −t and 0
    expect(place(thin, false).n).toBeGreaterThan(20);
    expect(place(thin, true).n).toBe(0);
  });

  it('a strongly curved surface: feet are snapped onto it (the quadric strays), none hovers in the air', () => {
    // a dome of radius 2 sizes (much smaller than the patch cell): the quadric fit misses it
    const R = 0.9 * C;
    const dome = (x: number, y: number, z: number) => Math.hypot(x - C / 2, y + R, z - C / 2) - R;
    const s = place(dome, true);
    for (const p of feet(s)) expect(Math.abs(dome(...p))).toBeLessThan(0.12 * def.size);
    const u = place(dome, false);
    const off = feet(u).filter((p) => Math.abs(dome(...p)) > 0.12 * def.size).length;
    expect(off).toBeGreaterThan(0);
  });

  it('a convex lip (the rim of a sac seen from the airway): cups near the edge are dropped, those far from it kept', () => {
    // half-space y < 0 cut by the plane x < C/2: a rectangular edge along z at x = C/2, rounded by 0.3 sizes
    const r = 0.3 * def.size;
    const lip = (x: number, y: number) => {
      const qx = x - (C / 2 - r), qy = y + r;
      return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - r;
    };
    const s = place(lip, true);
    expect(s.n).toBeGreaterThan(5);
    for (const p of feet(s)) {
      expect(p[0]).toBeLessThan(C / 2 - 1.2 * def.size);
      expect(Math.abs(lip(p[0], p[1]))).toBeLessThan(0.12 * def.size);
    }
  });

  it('small closed prototypes skip the lateral tests (only the foot and the depth below are checked)', () => {
    const d2 = PROTOS[PROTO_INDEX.get('epithelium')!];
    expect(d2.open).toBe(false);
    const probe = planeProbe(n, 0);
    const P = fitPatch(probe, { p: [0, 0, 0], n, tid: 0, layer: 0 }, 0.6 * d2.spacing * PATCH_CELLS);
    let calls = 0;
    const s = placeOnPatch(d2, PROTO_INDEX.get('epithelium')!, P, [-4, -4, -4], PATCH_CELLS, (x, y, z) => { calls++; return probe.dist(0, x, y, z); });
    expect(s.n).toBeGreaterThan(10);
    expect(calls).toBeLessThanOrEqual(2 * s.n + 2 * PATCH_CELLS * PATCH_CELLS * 2);
  });
});
