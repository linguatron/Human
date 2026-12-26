/**
 * The 'muscles' layer plumbing: layer order, view links and bookmarks made before the layer,
 * saved settings, teleport points that hide the skin, X-ray hiding the muscles.
 */
import { afterEach, describe, it, expect, vi } from 'vitest';
import { LAYERS, XRAY_HIDES, layerShown, type LayerId, type Poi } from '../src/anatomy/types';
import { decodeViewHash, encodeViewHash, flagLayers, layerFlags, parseView, type SavedView } from '../src/tours/views';
import { assignHotkeys } from '../src/data/pois';
import { AppState } from '../src/app/state';
import { AnatomyRuntime } from '../src/anatomy/runtime';
import { compile } from '../src/sdf/compile';
import * as S from '../src/sdf/build';
import type { Anatomy } from '../src/anatomy/registry';
import type { SdfNode } from '../src/sdf/types';
import { PROCEDURAL } from './lib/scan';

const ALL = Object.fromEntries(LAYERS.map((l) => [l, true])) as Record<LayerId, boolean>;

describe('muscles layer: order', () => {
  it('is appended: the indices of the older layers (links, Shift+digit, per-layer arrays) do not move', () => {
    expect(LAYERS.slice(0, 6)).toEqual(['body', 'skeleton', 'organs', 'vessels', 'nervous', 'glass']);
    expect(LAYERS.indexOf('muscles')).toBe(6);
  });
});

describe('muscles layer: view links', () => {
  // a link made by iteration 4: flags = layers 0–5 + x-ray at bit 6
  const oldLink = (flags: number) => `#v=0.1,1.2,0.5,10,-5,0.03,${flags.toString(16)}`;

  it('old links keep their layers and x-ray; the muscles and the bowels follow the skin', () => {
    // everything visible
    let v = decodeViewHash(oldLink(0x3f))!;
    expect(v.layers).toEqual(ALL);
    expect(v.xray).toBe(false);
    // skin hidden (a view of the organs): the muscles are hidden too
    v = decodeViewHash(oldLink(0x3e))!;
    expect(v.layers).toEqual({ ...ALL, body: false, muscles: false, gut: false });
    // x-ray (bit 6) with everything visible
    v = decodeViewHash(oldLink(0x7f))!;
    expect(v.xray).toBe(true);
    expect(v.layers).toEqual(ALL);
    // skin and skeleton hidden, x-ray off
    v = decodeViewHash(oldLink(0x3c))!;
    expect(v.layers).toEqual({ ...ALL, body: false, skeleton: false, muscles: false, gut: false });
  });

  it('new links round-trip every combination of skin, muscles and bowels: two hex digits, a third where the bowels are unlike the skin', () => {
    for (const body of [true, false]) for (const muscles of [true, false]) for (const gut of [true, false]) for (const xray of [true, false]) {
      const layers = { ...ALL, body, muscles, gut, nervous: false };
      const view: SavedView = { pos: [0, 1, 0.3], yaw: 0, pitch: 0, scale: 0.1, layers, xray };
      const h = encodeViewHash(view);
      expect(h).toMatch(gut === body ? /,[0-9a-f]{1,2}$/ : /,1[0-9a-f]{2}$/);
      const d = decodeViewHash(h)!;
      expect(d.layers).toEqual(layers);
      expect(d.xray).toBe(xray);
    }
  });

  it('links that equal the old format stay identical (muscles and bowels = skin: no bits 7 and 8)', () => {
    expect(layerFlags(ALL, false)).toBe(0x3f);
    expect(layerFlags(ALL, true)).toBe(0x7f);
    expect(layerFlags({ ...ALL, body: false, muscles: false, gut: false }, false)).toBe(0x3e);
    // the muscle teleport points: skin hidden, muscles shown
    expect(layerFlags({ ...ALL, body: false, gut: false }, false)).toBe(0xbe);
    for (let f = 0; f < 512; f++) expect(layerFlags(flagLayers(f).layers, flagLayers(f).xray)).toBe(f);
  });

  it('bookmarks saved before the layer: the muscles follow the skin', () => {
    const old = { pos: [0, 1, 0], yaw: 0, pitch: 0, scale: 0.1, xray: false };
    const L6 = { body: false, skeleton: true, organs: true, vessels: true, nervous: true, glass: true };
    expect(parseView({ ...old, layers: L6 })!.layers.muscles).toBe(false);
    expect(parseView({ ...old, layers: { ...L6, body: true } })!.layers.muscles).toBe(true);
    expect(parseView({ ...old, layers: { ...L6, muscles: true } })!.layers.muscles).toBe(true);
    expect(parseView({ ...old })!.layers).toEqual(ALL);
  });
});

describe('muscles layer: teleport points', () => {
  const P = (layers?: Poi['layers'], xray?: boolean): Poi => ({ id: 'p', name: 'p', group: 'outside', pos: [0, 1, 1], look: [0, 1, 0], scale: 0.1, layers, xray });

  it('a point that hides the skin and does not mention the muscles hides them too', () => {
    expect(assignHotkeys([P({ body: false })])[0].layers).toEqual({ ...ALL, body: false, muscles: false });
    expect(assignHotkeys([P({ body: false, skeleton: false })])[0].layers).toEqual({ ...ALL, body: false, skeleton: false, muscles: false });
  });

  it('points about the muscles keep them; other points show everything', () => {
    expect(assignHotkeys([P({ body: false, muscles: true })])[0].layers).toEqual({ ...ALL, body: false });
    expect(assignHotkeys([P()])[0].layers).toEqual(ALL);
    expect(assignHotkeys([P({ skeleton: false })])[0].layers).toEqual({ ...ALL, skeleton: false });
    expect(assignHotkeys([P({ muscles: false })])[0].layers).toEqual({ ...ALL, muscles: false });
  });
});

describe('muscles layer: saved settings', () => {
  const store = new Map<string, string>();
  const ls = {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, String(v)),
    removeItem: (k: string) => void store.delete(k),
  };
  afterEach(() => { vi.unstubAllGlobals(); store.clear(); });

  it('settings saved before the layer: the muscles follow the skin', () => {
    vi.stubGlobal('localStorage', ls);
    const six = { body: false, skeleton: true, organs: false, vessels: true, nervous: true, glass: true };
    store.set('hv-settings', JSON.stringify({ quality: 'medium', layers: six }));
    let s = new AppState();
    s.load();
    expect(s.layers).toEqual({ ...six, muscles: false, gut: false });
    store.set('hv-settings', JSON.stringify({ quality: 'medium', layers: { ...six, body: true } }));
    s = new AppState();
    s.load();
    expect(s.layers.muscles).toBe(true);
  });

  it('the muscles choice is saved and restored; untrusted values are ignored', () => {
    vi.stubGlobal('localStorage', ls);
    const a = new AppState();
    a.setLayer('body', false);
    a.save();
    const b = new AppState();
    b.load();
    expect(b.layers).toEqual({ ...ALL, body: false });
    store.set('hv-settings', JSON.stringify({ layers: { body: true, muscles: 'no' } }));
    const c = new AppState();
    c.load();
    expect(c.layers.muscles).toBe(true);
  });

  it('the bowels, hidden by a point that looks behind them, come back with the skin or the organs', () => {
    const point = { ...ALL, body: false, muscles: false, gut: false };
    for (const l of ['body', 'organs'] as const) {
      const s = new AppState();
      for (const [k, on] of Object.entries(point)) s.setLayer(k as keyof typeof point, on);
      expect(s.layers).toEqual(point);
      s.setLayer(l, true);
      expect(s.layers.gut, l).toBe(true);
    }
    const s = new AppState();
    s.setLayer('organs', false);
    s.setLayer('body', true);
    expect(s.layers.gut).toBe(false);
  });

  it('«Физиология»: switched on when it was off by default, it is the choice of the player', () => {
    vi.stubGlobal('localStorage', ls);
    const saved = (v: object) => { store.set('hv-settings', JSON.stringify(v)); const s = new AppState(); s.load(); return [s.physio, s.physioChosen]; };
    expect(saved({ physio: true })).toEqual([true, true]);
    expect(saved({ physio: false })[1]).toBe(false);
    expect(saved({ physio: false, physioChosen: true })).toEqual([false, true]);
  });
});

describe('muscles layer: X-ray', () => {
  it('X-ray hides the muscles and only them', () => {
    expect(XRAY_HIDES).toEqual(['muscles']);
    for (const id of LAYERS) {
      expect(layerShown({ layers: ALL, xray: false }, id)).toBe(true);
      expect(layerShown({ layers: ALL, xray: true }, id)).toBe(id !== 'muscles');
      expect(layerShown({ layers: { ...ALL, [id]: false }, xray: false }, id)).toBe(false);
    }
  });

  it('the runtime neither collides with nor names the muscles in X-ray', () => {
    const C = (n: SdfNode | null) => (n ? compile(n, { tissue: () => 0, label: (k?: string) => (k === 'm' ? 1 : k === 's' ? 2 : 0) }) : null);
    // skin: sphere shell r 0.2 (4 mm); a muscle block just under it in front; nothing else
    const hull = S.sphere([0, 0, 0], 0.2, { l: 's' });
    const body = S.subtract(hull, S.sphere([0, 0, 0], 0.196));
    const muscle = S.box([0, 0, 0.17], [0.05, 0.05, 0.02], { l: 'm' });
    const layer = (id: LayerId, n: SdfNode | null, solid = true) => {
      const root = C(n);
      return { id, root, geo: root, solid, leaves: 1 };
    };
    const A = {
      layers: {
        body: layer('body', body), skeleton: layer('skeleton', null), organs: layer('organs', null), vessels: layer('vessels', null),
        nervous: layer('nervous', null), glass: layer('glass', null, false), muscles: layer('muscles', muscle), gut: layer('gut', null),
      },
      hull: C(hull), hullGeo: C(hull), lumens: null, lumenSystems: [], tissues: [], tissueChannels: new Float32Array(0),
      tissuePatterns: new Uint8Array(0),
      labels: [{ key: 'none', name: '—', system: 'general', desc: '' }, { key: 'm', name: 'Мышца', system: 'muscular', desc: '' },
        { key: 's', name: 'Кожа', system: 'integumentary', desc: '' }],
      pois: [], paths: [], footprints: [], warnings: [],
    } as unknown as Anatomy;
    const s = new AppState();
    const rt = new AnatomyRuntime(A, s);
    // a point between the skin and the muscle (in the body cavity): the muscle is 1 cm in front
    const p: [number, number, number] = [0, 0, 0.14];
    expect(rt.free(...p)).toBeCloseTo(0.01, 3);
    expect(rt.aim(0, 0, 0, 0, 0, 1, 0.001)?.layer).toBe('muscles');
    s.set('xray', true);
    expect(rt.free(...p)).toBeGreaterThan(0.05);
    // the ray passes the (hidden) muscle and the see-through skin
    expect(rt.aim(0, 0, 0, 0, 0, 1, 0.001)).toBeNull();
    s.set('xray', false);
    expect(rt.free(...p)).toBeCloseTo(0.01, 3);
    // skin hidden, from outside: the region names the muscle
    s.setLayer('body', false);
    expect(rt.region(0, 0, 0.3).label?.key).toBe('m');
  });
});

describe('muscles layer: registry', () => {
  it('solids marked outsideLumens are not carved by the lumens; the others are', async () => {
    const { buildAnatomy } = await import('../src/anatomy/registry');
    const { evalD } = await import('../src/sdf/evalScalar');
    const lumen = { id: 'tube', name: 'tube', node: S.capsule([0, 0, -1], [0, 0, 1], 0.01, { t: 'mucosa' }), wall: 0.002, wallLayer: 'organs' as const, wallTissue: 'mucosa' };
    const mod = (outsideLumens: boolean) => ({
      id: 'm', name: 'm',
      build: () => ({ lumens: [lumen], solids: [{ layer: 'muscles' as const, node: S.sphere([0, 0, 0], 0.05, { t: 'muscle' }), outsideLumens }] }),
    });
    // (a synthetic anatomy: the procedural space also in the scan test mode)
    const carved = buildAnatomy([mod(false)], PROCEDURAL).layers.muscles.root!;
    const free = buildAnatomy([mod(true)], PROCEDURAL).layers.muscles.root!;
    // the centre of the sphere lies in the lumen: free space when carved, inside the solid when not
    expect(evalD(carved, 0, 0, 0)).toBeGreaterThan(0);
    expect(evalD(free, 0, 0, 0)).toBeLessThan(0);
    // away from the lumen both are the same solid
    expect(evalD(carved, 0.03, 0, 0)).toBeCloseTo(evalD(free, 0.03, 0, 0), 6);
  });
});
