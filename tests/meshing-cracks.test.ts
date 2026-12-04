import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { backgroundMask, crackCandidates, probeCracks, rayHits } from '../src/meshing/crackProbe';

/** A w×h background mask (1 = background) with a geometry disk, optional 1-px crack and wide hole. */
function scene(w: number, h: number, { crack = 0, hole = 0 } = {}): Uint8Array {
  const m = new Uint8Array(w * h).fill(1);
  const cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.45;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (Math.hypot(x + 0.5 - cx, y + 0.5 - cy) < r) m[y * w + x] = 0;
  // a vertical crack (1 px wide) left of the centre, a square hole right of it
  for (let k = 0; k < crack; k++) m[(Math.round(cy) - (crack >> 1) + k) * w + Math.round(cx) - 6] = 1;
  for (let y = 0; y < hole; y++) for (let x = 0; x < hole; x++) m[(Math.round(cy) - (hole >> 1) + y) * w + Math.round(cx) + 2 + x] = 1;
  return m;
}

describe('crack probe', () => {
  it('finds thin gaps enclosed by geometry, not wide openings or the background around the body', () => {
    const w = 96, h = 72;
    const plain = crackCandidates(scene(w, h), w, h);
    expect(plain.enclosed).toBe(0);
    expect(plain.candidates.length).toBe(0);
    expect(plain.background).toBeGreaterThan(1000);
    // a 1-px crack 10 px long: every pixel of it
    const cr = crackCandidates(scene(w, h, { crack: 10 }), w, h);
    expect(cr.enclosed).toBe(10);
    expect(cr.candidates.length).toBe(10);
    // a 12-px hole (a nostril seen from outside): enclosed, but no pixel has geometry within 4 px on
    // both sides along a line — only along the rims, which have geometry on one side
    const ho = crackCandidates(scene(w, h, { hole: 12 }), w, h);
    expect(ho.enclosed).toBe(144);
    expect(ho.candidates.length).toBe(0);
    // a 3-px gap is a crack all over (geometry within 4 px on both sides); of a 6-px one the middle
    // two rows and columns
    expect(crackCandidates(scene(w, h, { hole: 3 }), w, h).candidates.length).toBe(9);
    expect(crackCandidates(scene(w, h, { hole: 6 }), w, h).candidates.length).toBe(20);
  });

  it('tells background from geometry by the change of the clear colour', () => {
    const a = new Uint8Array([0, 255, 0, 255, 90, 90, 90, 255, 0, 200, 0, 255]);
    const b = new Uint8Array([255, 0, 255, 255, 90, 90, 90, 255, 255, 120, 255, 255]);
    // pure background, geometry, an edge pixel half covered (differs by 80 only)
    expect([...backgroundMask(a, b, 3, 1)]).toEqual([1, 0, 0]);
  });

  it('traces rays against the distance to the visible solids', () => {
    const ball = (x: number, y: number, z: number) => Math.hypot(x, y, z + 0.5) - 0.1;
    const o = new THREE.Vector3(0, 0, 0);
    expect(rayHits(ball, o, new THREE.Vector3(0, 0, -1), 0.001, 1.5)).toBe(true);
    expect(rayHits(ball, o, new THREE.Vector3(0, 0, 1), 0.001, 1.5)).toBe(false);
    expect(rayHits(ball, o, new THREE.Vector3(0.3, 0, -1).normalize(), 0.001, 1.5)).toBe(false);
    // beyond the trace length
    expect(rayHits(ball, o, new THREE.Vector3(0, 0, -1), 0.001, 0.3)).toBe(false);
  });

  it('probes a frame: two renders over two clear colours, defects where the ray hits a surface, state restored', () => {
    const w = 64, h = 48, mask = scene(w, h, { crack: 8, hole: 12 });
    let clear = new THREE.Color(0x123456), alpha = 0.5, renders = 0;
    const px = new Uint8Array(w * h * 4);
    const gl = {
      drawingBufferWidth: w, drawingBufferHeight: h, RGBA: 0, UNSIGNED_BYTE: 0,
      readPixels: (_x: number, _y: number, _w: number, _h: number, _f: number, _t: number, out: Uint8Array) => out.set(px),
    };
    const backdrop = new THREE.Object3D();
    const renderer = {
      getContext: () => gl,
      getClearColor: (c: THREE.Color) => c.copy(clear),
      getClearAlpha: () => alpha,
      setClearColor: (c: THREE.ColorRepresentation, a: number) => { clear = new THREE.Color(c); alpha = a; },
      render: () => {
        renders++;
        expect(backdrop.visible).toBe(false);
        for (let i = 0; i < w * h; i++) {
          const bg = mask[i];
          px[i * 4] = bg ? clear.r * 255 : 90; px[i * 4 + 1] = bg ? clear.g * 255 : 90; px[i * 4 + 2] = bg ? clear.b * 255 : 90; px[i * 4 + 3] = 255;
        }
      },
    } as unknown as THREE.WebGLRenderer;
    const cam = new THREE.PerspectiveCamera(60, w / h, 0.001, 10);
    cam.position.set(0, 0, 0);
    cam.lookAt(0, 0, -1);
    // a wall 0.5 m in front of the camera: the crack shows background where there is a surface
    const wall = (_x: number, _y: number, z: number) => z + 0.5;
    const r = probeCracks(renderer, new THREE.Scene(), cam, wall, { hide: [backdrop] });
    expect(renders).toBe(2);
    expect(backdrop.visible).toBe(true);
    expect(clear.getHex()).toBe(0x123456);
    expect(alpha).toBe(0.5);
    expect(r.enclosed).toBe(8 + 144);
    expect(r.candidates).toBe(8);
    expect(r.defects).toBe(8);
    // no surface along the rays (a real gap in the anatomy): no defects
    const none = probeCracks(renderer, new THREE.Scene(), cam, () => 10, { hide: [backdrop] });
    expect(none.candidates).toBe(8);
    expect(none.defects).toBe(0);
  });
});
