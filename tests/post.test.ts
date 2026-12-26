/** The finishing passes over the lit picture (render/post.ts) and the particles in the light (render/motes.ts). */
import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import * as POST_MODULE from '../src/render/post';
import { LOOK, POST, PostFx } from '../src/render/post';
import { Motes, MOTES } from '../src/render/motes';
import { LIGHT, Lighting } from '../src/render/lighting';
import { LUMEN_HAZE } from '../src/render/shaderUtil';
import { AppState } from '../src/app/state';

function balanced(src: string): boolean {
  const pairs: Record<string, string> = { ')': '(', ']': '[', '}': '{' };
  const st: string[] = [];
  for (const ch of src.replace(/\/\/.*$/gm, '').replace(/\/\*[\s\S]*?\*\//g, '')) {
    if (ch === '(' || ch === '[' || ch === '{') st.push(ch);
    else if (ch in pairs && st.pop() !== pairs[ch]) return false;
  }
  return st.length === 0;
}

const rendererStub = (floats: boolean) => ({
  extensions: { has: () => floats },
  getDrawingBufferSize: (v: THREE.Vector2) => v.set(1280, 720),
}) as unknown as THREE.WebGLRenderer;

describe('finishing passes', () => {
  it('the shaders are balanced, ASCII-only GLSL', () => {
    const frags = Object.entries(POST_MODULE).filter(([k, v]) => /^POST_.*_FRAG$/.test(k) && typeof v === 'string') as [string, string][];
    expect(frags.length).toBeGreaterThanOrEqual(7);
    for (const [name, code] of frags) {
      expect(/^[\x00-\x7f]*$/.test(code), `${name} must be ASCII`).toBe(true);
      expect(balanced(code), `${name} balanced`).toBe(true);
      expect(code, name).toContain('gl_FragColor');
    }
  });

  it('run only over a lit scene on a GPU with float targets, and can be switched off', () => {
    const ready = LOOK.ready;
    try {
      LOOK.ready = false;
      expect(new PostFx(rendererStub(true), () => {}).active()).toBe(false);
      LOOK.ready = true;
      expect(new PostFx(rendererStub(true), () => {}).active()).toBe(true);
      expect(new PostFx(rendererStub(false), () => {}).active()).toBe(false);
      const off = new PostFx(rendererStub(true), () => {});
      off.on = false;
      expect(off.active()).toBe(false);
    } finally { LOOK.ready = ready; }
  });

  it('Lighting tells them where the key light is and whether the observer is inside', () => {
    const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(60, 1.6, 0.01, 60), state = new AppState();
    scene.add(camera);
    const L = new Lighting(scene);
    camera.position.set(0, 1.2, 3);
    camera.updateMatrixWorld();
    state.insideness = 0;
    for (let i = 0; i < 90; i++) L.update(camera, state, 1 / 30, 0);
    expect(LOOK.ready).toBe(true);
    expect(LOOK.inside).toBeLessThan(0.05);
    expect(LOOK.key.length()).toBeCloseTo(1, 5);
    expect(LOOK.key.y).toBeGreaterThan(0.1);   // (the shadow falls on the floor)
    state.insideness = 1;
    for (let i = 0; i < 120; i++) L.update(camera, state, 1 / 30, 0);
    expect(LOOK.inside).toBeGreaterThan(0.9);
    LOOK.ready = false;
  });

  it('in a blood vessel the walls sink into a brighter red a few radii ahead, the fog hides them only farther on', () => {
    const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(60, 1.6, 1e-5, 60), state = new AppState();
    scene.add(camera);
    const L = new Lighting(scene), was = { ...LOOK };
    camera.position.set(0, 1.2, 0);
    camera.updateMatrixWorld();
    state.insideness = 1;
    state.effectiveScale = 1e-3;
    try {
      Object.assign(LOOK, { blood: 0, vessel: 0, bore: 0 });
      L.update(camera, state, 1 / 30, 0);
      const plain = L.fog.density, red = LOOK.depth.r;
      expect(plain).toBeCloseTo(1 / (1e-3 * LIGHT.fogK), 6);
      expect(LUMEN_HAZE.value).toBe(0);
      // in a blood vessel: a few radii ahead, in a brighter red; in a chamber as far as anywhere
      Object.assign(LOOK, { blood: 1, vessel: 1, bore: 0.003 });
      L.update(camera, state, 1 / 30, 0);
      expect(1 / L.fog.density).toBeCloseTo(LIGHT.fogBore * 0.003, 6);
      expect(1 / LUMEN_HAZE.value).toBeCloseTo(LIGHT.hazeBore * 0.003, 6);
      expect(LIGHT.hazeBore).toBeLessThan(LIGHT.fogBore / 2);
      expect(LOOK.depth.r).toBeGreaterThan(red);
      // the glow is the lamp's light in the blood: none without it
      state.headlamp = false;
      for (let i = 0; i < 120; i++) L.update(camera, state, 1 / 30, 0);
      expect(LUMEN_HAZE.value * LIGHT.hazeBore * 0.003).toBeLessThan(0.01);
      expect(LOOK.depth.r).toBeCloseTo(red, 2);
      state.headlamp = true;
      for (let i = 0; i < 120; i++) L.update(camera, state, 1 / 30, 0);
      LOOK.vessel = 0;
      L.update(camera, state, 1 / 30, 0);
      expect(L.fog.density).toBeCloseTo(plain, 6);
      expect(LUMEN_HAZE.value).toBe(0);
      // a vessel far wider than the observer sees changes nothing
      Object.assign(LOOK, { vessel: 1, bore: 0.05 });
      L.update(camera, state, 1 / 30, 0);
      expect(L.fog.density).toBeCloseTo(plain, 6);
    } finally {
      Object.assign(LOOK, { blood: was.blood, vessel: was.vessel, bore: was.bore, ready: was.ready });
    }
  });

  it('the floor lies under the soles, the shares are shares', () => {
    expect(POST.floorY).toBeLessThanOrEqual(0);
    expect(POST.floorY).toBeGreaterThan(-0.02);
    for (const k of ['shadow', 'floorMirror', 'contact', 'vignette', 'vignetteInside', 'contrast', 'bloomFrom'] as const) {
      expect(POST[k], k).toBeGreaterThanOrEqual(0);
      expect(POST[k], k).toBeLessThanOrEqual(1);
    }
  });
});

describe('particles in the light', () => {
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(60, 1.6, 1e-6, 60);
  const step = (m: Motes, scale: number, amount = 1, n = 1) => {
    camera.updateMatrixWorld();
    for (let i = 0; i < n; i++) m.update(rendererStub(true), camera, scale, 1, 1, amount, 1 / 30);
  };

  it('keep their number at every observer size: two sizes of cube cross-fade, each a power of two', () => {
    const m = new Motes(scene), u = m.points.material.uniforms;
    step(m, 0.02, 1, 90);
    for (let e = -20; e <= 2; e += 0.37) {
      const s = 2 ** e;
      step(m, s);
      const [a, b] = [u.uSide.value.x, u.uSide.value.y], w = u.uWeight.value;
      expect(Number.isInteger(Math.log2(a)) && Number.isInteger(Math.log2(b))).toBe(true);
      expect(Math.max(a, b) / Math.min(a, b)).toBe(2);
      expect(Math.min(a, b)).toBeLessThanOrEqual(s * MOTES.cube * (1 + 1e-9));
      expect(Math.max(a, b)).toBeGreaterThanOrEqual(s * MOTES.cube * (1 - 1e-9));
      expect(w.x + w.y).toBeCloseTo(MOTES.inside, 2);
    }
    m.dispose();
    expect(scene.children).not.toContain(m.points);
  });

  it('growing past a power of two changes nothing abruptly: the level that is swapped has no weight', () => {
    const m = new Motes(scene), u = m.points.material.uniforms;
    step(m, 1, 1, 90);
    const at = (k: number) => { step(m, 2 ** k / MOTES.cube); return { side: u.uSide.value.toArray() as number[], w: u.uWeight.value.toArray() as number[] }; };
    const lo = at(-5 - 1e-4), hi = at(-5 + 1e-4);
    for (const i of [0, 1]) {
      if (lo.side[i] === hi.side[i]) expect(lo.w[i]).toBeCloseTo(hi.w[i], 3);
      else { expect(lo.w[i]).toBeLessThan(1e-3); expect(hi.w[i]).toBeLessThan(1e-3); }
    }
    m.dispose();
  });

  it('fade out inside a solid and are not drawn then', () => {
    const m = new Motes(scene);
    step(m, 0.01, 1, 60);
    expect(m.points.visible).toBe(true);
    step(m, 0.01, 0, 120);
    expect(m.points.visible).toBe(false);
    m.dispose();
  });
});
