/**
 * «В прицеле»: the view-ray trace (runtime.beginAim / AimTrace), the probe task (rings, openings),
 * the HUD selection rule with hysteresis (ui/aim.ts) and the wording (ui/format.ts describeRegion).
 */
import { describe, it, expect } from 'vitest';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import type { CNode, SdfNode, V3 } from '../src/sdf/types';
import type { Anatomy } from '../src/anatomy/registry';
import type { LabelDef, LayerId } from '../src/anatomy/types';
import { AnatomyRuntime } from '../src/anatomy/runtime';
import { AppState, type AimTarget, type Region } from '../src/app/state';
import { Probe, probeNow, probeTask, type ProbeAnswer } from '../src/app/probe';
import { AimSelector, AIM_ENTER, AIM_EXIT, AIM_MISS_GRACE, sameAim, type AimCandidate } from '../src/ui/aim';
import { describeRegion } from '../src/ui/format';
import { geometryOnly } from '../src/sdf/geometry';

// ───────────── a tiny synthetic anatomy ─────────────

const LABELS: LabelDef[] = [
  { key: 'none', name: '—', system: 'general', desc: '' },
  { key: 'skin', name: 'Кожа груди', system: 'integumentary', desc: 'кожа' },
  { key: 'rib', name: 'VII ребро', system: 'skeletal', desc: 'ребро' },
  { key: 'heart', name: 'Сердце', system: 'cardiovascular', desc: 'сердце' },
  { key: 'mouth', name: 'Полость рта', system: 'digestive', desc: 'полость' },
  { key: 'cornea', name: 'Роговица', system: 'sensory', desc: 'роговица' },
  { key: 'lv', name: 'Левый желудочек', system: 'cardiovascular', desc: 'желудочек' },
];
const lidOf = (k?: string) => Math.max(0, LABELS.findIndex((l) => l.key === k));
const C = (n: SdfNode | null): CNode | null => (n ? compile(n, { tissue: () => 1, label: lidOf }) : null);

/**
 * Body: a sphere of radius 0.2 at the origin (skin shell 4 mm), a blind "mouth" tube through it
 * along +z (the only opening) ending in a block of tissue, a "heart" sphere inside, a "rib" capsule just under the skin. A "cornea"
 * membrane floats outside at z = 0.5. Everything else is empty.
 */
function scene(): Anatomy {
  const hullN = S.sphere([0, 0, 0], 0.2, { l: 'skin' });
  const mouth = S.tube([[0, -0.12, 0.3], [0, -0.12, 0.05]], 0.02, { l: 'mouth' });
  // skin shell + a block of tissue around the blind end of the mouth tube (its dark back wall)
  const body = S.subtract(S.union(
    S.subtract(S.sphere([0, 0, 0], 0.2, { l: 'skin' }), S.sphere([0, 0, 0], 0.196, { l: 'skin' })),
    S.sphere([0, -0.12, 0.06], 0.05, { l: 'skin' }),
  ), mouth);
  const organs = S.sphere([0, 0.02, -0.02], 0.06, { l: 'heart' });
  const skeleton = S.capsule([-0.1, 0.12, 0.1], [0.1, 0.12, 0.1], 0.01, { l: 'rib' });
  const glass = S.ellipsoid([0.3, 0, 0.5], [0.02, 0.02, 0.003], { l: 'cornea' });
  const layer = (id: LayerId, n: SdfNode | null, solid = true) => ({ id, root: C(n), solid, leaves: 1 });
  return {
    layers: {
      body: layer('body', body), skeleton: layer('skeleton', skeleton), organs: layer('organs', organs),
      vessels: layer('vessels', null), nervous: layer('nervous', null), glass: layer('glass', glass, false),
      muscles: layer('muscles', null), gut: layer('gut', null),
    },
    hull: C(hullN), lumens: C(mouth), lumenSystems: [], tissues: [], tissueChannels: new Float32Array(0),
    tissuePatterns: new Uint8Array(0), labels: LABELS, pois: [], paths: [], footprints: [], warnings: [],
  } as Anatomy;
}

const A = scene();
const norm = (v: V3): V3 => { const l = Math.hypot(v[0], v[1], v[2]); return [v[0] / l, v[1] / l, v[2] / l]; };
const toward = (p: V3, q: V3) => norm([q[0] - p[0], q[1] - p[1], q[2] - p[2]]);

function setup(opts: { xray?: boolean; layers?: Partial<Record<LayerId, boolean>> } = {}) {
  const state = new AppState();
  for (const [k, v] of Object.entries(opts.layers ?? {})) state.setLayer(k as LayerId, !!v);
  state.xray = !!opts.xray;
  return { state, rt: new AnatomyRuntime(A, state) };
}

describe('aim trace (runtime.beginAim)', () => {
  it('names the skin straight ahead from outside', () => {
    const { rt } = setup();
    const o: V3 = [0, 0.1, 0.6];
    const hit = rt.aim(...o, ...toward(o, [0, 0.1, 0]), 0.01)!;
    expect(hit.label?.key).toBe('skin');
    expect(hit.layer).toBe('body');
    // the sphere surface along z at y = 0.1: z = sqrt(0.2² − 0.1²)
    expect(hit.t).toBeCloseTo(0.6 - Math.sqrt(0.04 - 0.01), 3);
  });

  it('x-ray: the skin is see-through, the ray stops at the structure behind it', () => {
    const { rt } = setup({ xray: true });
    const o: V3 = [0, 0.02, 0.6];
    const hit = rt.aim(...o, 0, 0, -1, 0.01)!;
    expect(hit.label?.key).toBe('heart');
    expect(hit.t).toBeCloseTo(0.6 - (-0.02 + 0.06), 3);
  });

  it('respects hidden layers', () => {
    const { rt } = setup({ layers: { body: false, organs: false } });
    const o: V3 = [0, 0.02, 0.6];
    expect(rt.aim(...o, 0, 0, -1, 0.01)).toBeNull();
    const o2: V3 = [0, 0.12, 0.6];
    expect(rt.aim(...o2, 0, 0, -1, 0.01)?.label?.key).toBe('rib');
  });

  it('looking into an opening of the skin names the cavity, not the dark wall deep inside', () => {
    const { rt } = setup();
    const o: V3 = [0, -0.12, 0.5];
    const hit = rt.aim(...o, 0, 0, -1, 0.01)!;
    expect(hit.opening).toBe(true);
    expect(hit.label?.key).toBe('mouth');
    // the entrance: where the ray crosses the hull
    expect(hit.t).toBeCloseTo(0.5 - Math.sqrt(0.04 - 0.0144), 2);
    // with x-ray there is no opening logic (the skin is see-through anyway)
    const x = setup({ xray: true }).rt.aim(...o, 0, 0, -1, 0.01);
    expect(x?.opening).toBeFalsy();
  });

  it('membranes stop the ray (the cornea in front of the eye)', () => {
    const { rt } = setup();
    const o: V3 = [0.3, 0, 0.7];
    expect(rt.aim(...o, 0, 0, -1, 0.01)?.label?.key).toBe('cornea');
    expect(setup({ layers: { glass: false } }).rt.aim(...o, 0, 0, -1, 0.01)).toBeNull();
  });

  it('evaluates about one layer per step (per-layer lower bounds), not every layer every step', () => {
    const { rt } = setup({ xray: true });
    const tr = rt.beginAim([0, 0.02, 0.6], [0, 0, -1], 0.01);
    tr.run(0);
    expect(tr.hit?.label?.key).toBe('heart');
    expect(tr.evals).toBeLessThan(40);
  });

  it('time slicing gives the same answer as a single run', () => {
    const { rt } = setup();
    const o: V3 = [0.05, 0.1, 0.9];
    const d = toward(o, [0, 0, 0]);
    const full = rt.aim(...o, ...d, 0.01)!;
    const tr = rt.beginAim(o, d, 0.01);
    let slices = 0;
    while (!tr.run(1e-6)) slices++;
    expect(slices).toBeGreaterThan(0);
    expect(tr.hit!.lid).toBe(full.lid);
    expect(tr.hit!.t).toBeCloseTo(full.t, 9);
  });

  it('marches the geometry-only tree and reads the label from the full one (label-only copies)', () => {
    // organs: a sphere + a label-only copy inflated by 50 µm over its upper half (like the gyri)
    const heart = S.sphere([0, 0, 0], 0.06, { l: 'heart' });
    const copy = S.labelOnly(S.inter(S.sphere([0, 0, 0], 0.06005, { l: 'lv' }), S.box([0, 0.05, 0], [0.1, 0.05, 0.1])));
    const root = C(S.union(heart, copy))!;
    const geo = geometryOnly(root)!;
    expect(geo).not.toBe(root);
    const B = { ...A, layers: { ...A.layers, organs: { id: 'organs', root, geo, solid: true, leaves: 2 } } } as Anatomy;
    const state = new AppState();
    state.setLayer('body', false);
    state.setLayer('skeleton', false);
    const rt = new AnatomyRuntime(B, state);
    const hit = rt.aim(0, 0.5, 0, 0, -1, 0, 0.001)!;
    expect(hit.label?.key).toBe('lv');
    // the ray stops at the drawn (geometry-only) surface, not at the 50 µm label copy
    expect(Math.abs(hit.t - 0.44)).toBeLessThan(2e-5);
    // nearest-surface naming and collisions use the same split
    expect(rt.region(0, 0.2, 0).label?.key).toBe('lv');
    expect(rt.region(0, -0.2, 0).label?.key).toBe('heart');
    expect(rt.free(0, 0.2, 0)).toBeCloseTo(0.14, 6);
  });
});

describe('probe task', () => {
  it('outside: region (nearest surface) + aimed structure in one answer', () => {
    const { rt } = setup({ layers: { body: false } });
    // beside the rib, looking at the heart
    const o: V3 = [0.05, 0.14, 0.25];
    const a = probeNow(rt, { p: o, dir: toward(o, [0, 0.02, -0.02]), scale: 0.005, layers: rt['state'].layers, xray: false });
    expect(a.region.where).toBe('outside');
    expect(A.labels[a.region.lid].key).toBe('rib');
    expect(a.region.dist).toBeGreaterThan(0);
    expect(A.labels[a.aim!.lid].key).toBe('heart');
    expect(a.aim!.ring).toBeFalsy();
  });

  it('a crosshair over a gap finds the structure a few degrees off (ring)', () => {
    const { rt } = setup({ layers: { body: false, organs: false } });
    // the ray passes 2.2 cm above the rib from 0.5 m away (≈ 2.5°)
    const o: V3 = [0, 0.142, 0.6];
    const a = probeNow(rt, { p: o, dir: [0, 0, -1], scale: 0.01, layers: rt['state'].layers, xray: false });
    expect(a.aim?.ring).toBe(true);
    expect(A.labels[a.aim!.lid].key).toBe('rib');
  });

  it('inside a cavity there is no aim (the HUD names the cavity)', () => {
    const { rt } = setup();
    const o: V3 = [0, -0.12, 0.15];
    const a = probeNow(rt, { p: o, dir: [0, 0, -1], scale: 0.002, layers: rt['state'].layers, xray: false });
    expect(a.region.where).toBe('lumen');
    expect(a.aim).toBeNull();
  });

  it('runs in slices with a small budget and ends with the same answer', () => {
    const { rt } = setup();
    const q = { p: [0, 0.1, 0.6] as V3, dir: [0, 0, -1] as V3, scale: 0.01, layers: rt['state'].layers, xray: false };
    const ref = probeNow(rt, q);
    const it = probeTask(rt, q, { ms: 1e-6 });
    let n = 0, s = it.next();
    while (!s.done) { n++; s = it.next(); }
    expect(n).toBeGreaterThan(0);
    expect(s.value.aim?.lid).toBe(ref.aim?.lid);
    expect(s.value.region.lid).toBe(ref.region.lid);
  });

  it('without workers the client answers from main-thread slices; a newer query replaces a queued one', () => {
    const { rt } = setup();
    const got: ProbeAnswer[] = [];
    const probe = new Probe(rt, (a) => got.push(a));
    probe.startWorker(); // no Worker in node: stays on the main thread
    const q = (y: number) => ({ p: [0, y, 0.6] as V3, dir: [0, 0, -1] as V3, scale: 0.01, layers: rt['state'].layers, xray: false });
    probe.request(q(0.3));
    probe.request(q(0.1)); // replaces the first (not started yet)
    expect(probe.busy).toBe(true);
    for (let i = 0; i < 1000 && probe.busy; i++) probe.pump(0.5);
    expect(probe.busy).toBe(false);
    expect(probe.remote).toBe(false);
    expect(got.length).toBe(1);
    expect(A.labels[got[0].aim!.lid].key).toBe('skin');
  });
});

// ───────────── selection rule ─────────────

const L = (k: string) => LABELS[lidOf(k)];
const region = (where: Region['where'], dist?: number, k = 'rib'): Region => ({ lid: lidOf(k), label: L(k), where, dist });
const cand = (k: string, t = 0.05, extra: Partial<AimCandidate> = {}): AimCandidate =>
  ({ lid: lidOf(k), label: L(k), layer: k === 'heart' ? 'organs' : 'body', t, ...extra });

describe('AimSelector (when the HUD names the aimed structure)', () => {
  it('near a wall (≤ 2 observer sizes) keeps «рядом», farther switches to «в прицеле»', () => {
    const s = new AimSelector();
    expect(s.update(region('cavity', 0.0019), cand('heart'), 0.001)).toBeNull();
    const a = s.update(region('cavity', 0.0096), cand('heart'), 0.0016);
    expect(a?.label?.key).toBe('heart');
  });

  it('hysteresis: enters above AIM_ENTER, leaves only below AIM_EXIT', () => {
    const s = new AimSelector();
    const sc = 0.01;
    expect(s.update(region('outside', sc * (AIM_ENTER - 0.1)), cand('heart'), sc)).toBeNull();
    expect(s.update(region('outside', sc * (AIM_ENTER + 0.1)), cand('heart'), sc)).not.toBeNull();
    // between the thresholds it stays on…
    expect(s.update(region('outside', sc * (AIM_EXIT + 0.1)), cand('heart'), sc)).not.toBeNull();
    // …and switches off below the exit threshold
    expect(s.update(region('outside', sc * (AIM_EXIT - 0.1)), cand('heart'), sc)).toBeNull();
    // between the thresholds while off: stays off
    expect(s.update(region('outside', sc * (AIM_EXIT + 0.1)), cand('heart'), sc)).toBeNull();
  });

  it('auto-scale (observer = 0.8 × free space) always reads «рядом»', () => {
    const s = new AimSelector();
    expect(s.update(region('cavity', 0.01), cand('heart'), 0.008)).toBeNull();
  });

  it('keeps the target through a few misses, then falls back', () => {
    const s = new AimSelector();
    const first = s.update(region('outside', 1), cand('heart'), 0.01);
    for (let i = 0; i < AIM_MISS_GRACE; i++) expect(s.update(region('outside', 1), null, 0.01)).toBe(first);
    expect(s.update(region('outside', 1), null, 0.01)).toBeNull();
  });

  it('never aims inside a cavity or a solid; resets there', () => {
    const s = new AimSelector();
    expect(s.update(region('outside', 1), cand('heart'), 0.01)).not.toBeNull();
    expect(s.update(region('lumen', undefined, 'mouth'), cand('heart'), 0.01)).toBeNull();
    expect(s.update(region('solid', undefined), cand('heart'), 0.01)).toBeNull();
    // after a reset a miss does not resurrect the old target
    expect(s.update(region('outside', 1), null, 0.01)).toBeNull();
  });

  it('unlabelled hits do not count', () => {
    const s = new AimSelector();
    expect(s.update(region('outside', 1), { lid: 0, label: null, layer: 'organs', t: 0.1 }, 0.01)).toBeNull();
  });

  it('keeps the object while the target is the same (no needless HUD events)', () => {
    const s = new AimSelector();
    const a = s.update(region('outside', 1), cand('heart', 0.05), 0.01);
    const b = s.update(region('outside', 1), cand('heart', 0.06), 0.01);
    expect(b).toBe(a);
    expect(b!.dist).toBe(0.06);
    const c = s.update(region('outside', 1), cand('rib', 0.06), 0.01);
    expect(c).not.toBe(a);
    expect(sameAim(a, b)).toBe(true);
    expect(sameAim(a, c)).toBe(false);
    expect(sameAim(null, null)).toBe(true);
    expect(sameAim(a, null)).toBe(false);
  });
});

// ───────────── wording ─────────────

const aimT = (k: string, layer: LayerId = 'organs', extra: Partial<AimTarget> = {}): AimTarget =>
  ({ lid: lidOf(k), label: L(k), layer, dist: 0.05, ...extra });

describe('HUD wording with an aimed structure', () => {
  it('outside: «Снаружи — в прицеле: …»', () => {
    const w = describeRegion(region('outside', 0.3, 'skin'), false, aimT('heart'));
    expect(w.kicker).toBe('Снаружи — в прицеле:');
    expect(w.title).toBe('Сердце');
    expect(w.line).toBe('Снаружи — в прицеле: Сердце');
    expect(w.label?.key).toBe('heart');
    expect(w.aimed).toBe(true);
  });

  it('body cavity: «Полость тела — в прицеле: …»', () => {
    const w = describeRegion(region('cavity', 0.01, 'rib'), false, aimT('heart'));
    expect(w.line).toBe('Полость тела — в прицеле: Сердце');
  });

  it('without an aim the «где я» wording is unchanged', () => {
    expect(describeRegion(region('outside', 0.3, 'skin')).line).toBe('Снаружи — рядом: Кожа груди');
    expect(describeRegion(region('cavity', 0.01, 'rib'), false, null).line).toBe('Полость тела — рядом: VII ребро');
    expect(describeRegion(region('outside', 0.3, 'skin')).aimed).toBeFalsy();
  });

  it('inside a cavity or a solid the aim is ignored', () => {
    expect(describeRegion(region('lumen', undefined, 'mouth'), false, aimT('heart')).line).toBe('Внутри полости · Полость рта');
    expect(describeRegion({ ...region('solid', undefined, 'rib'), layer: 'skeleton' }, false, aimT('heart')).title).toBe('VII ребро');
  });

  it('far from the body: the overview stays for the skin, the aim shows under the skin (x-ray / skin hidden)', () => {
    expect(describeRegion(region('outside', 2, 'skin'), true, aimT('skin', 'body')).line).toBe('Снаружи · Тело человека');
    expect(describeRegion(region('outside', 2, 'skin'), true, aimT('heart', 'organs')).line).toBe('Снаружи — в прицеле: Сердце');
    // a ring hit (crosshair over a gap) is too loose for a whole-body view
    expect(describeRegion(region('outside', 2, 'skin'), true, aimT('heart', 'organs', { ring: true })).line).toBe('Снаружи · Тело человека');
  });

  it('an aim without a label falls back to the region', () => {
    const w = describeRegion(region('outside', 0.3, 'skin'), false, { lid: 0, label: null, layer: 'organs', dist: 0.1 });
    expect(w.line).toBe('Снаружи — рядом: Кожа груди');
  });
});
