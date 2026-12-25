/**
 * Frame output (anti-aliasing path, depth meter), lamp reach, exposure-meter readback and the
 * relief noise's gradient table (render agent, iteration 4: GPU cost per pixel inside the body).
 */
import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import {
  aaForQuality, decodeDepthTexel, DEPTH_GRID_H, DEPTH_GRID_W, DEPTH_LOG_MIN, DEPTH_LOG_RANGE, DEPTH_METER_FRAG,
  FrameOutput, FXAA_FRAG, TAA, TAA_FRAG, TAA_JITTER,
} from '../src/render/output';
import { installOutput } from '../src/render/renderer';
import { depthStats, ExposureMeter, METER, meterPush } from '../src/render/exposureMeter';
import { bindLightUniforms, LIGHT_OPEN, LIGHT_REACH, LIGHT_SOFT, LIGHTS_PARS_SCALE_FREE } from '../src/render/shaderUtil';
import { Lighting, LIGHT } from '../src/render/lighting';
import { bakeNoiseSlice, GRAD_N, gradientTable, noised, NOISE_P, NOISE_SIZE, pcg3d } from '../src/render/precision';
import { TISSUE_FRAG_PARS } from '../src/render/tissueShader';
import { TissueMaterials } from '../src/render/materials';
import { createMicroMaterial } from '../src/micro/microMaterials';
import { TISSUES } from '../src/anatomy/tissues';
import type { Anatomy } from '../src/anatomy/registry';
import { AppState, QUALITY } from '../src/app/state';

type Ev = [string, unknown?];

/** A renderer stand-in that records what the frame output does with it. */
function fakeRenderer(w = 640, h = 480) {
  const ev: Ev[] = [];
  let target: THREE.WebGLRenderTarget | null = null;
  const r = {
    info: { reset: () => ev.push(['reset']) },
    getDrawingBufferSize: (v: THREE.Vector2) => v.set(w, h),
    getRenderTarget: () => target,
    getScissorTest: () => false,
    setRenderTarget: (t: THREE.WebGLRenderTarget | null) => { target = t; ev.push(['target', t]); },
    render: (s: THREE.Object3D) => ev.push(['render:' + (s.name || s.type), target]),
    resetState: () => { target = null; ev.push(['resetState']); },
  };
  return { r: r as unknown as THREE.WebGLRenderer, ev };
}

describe('frame output: anti-aliasing paths', () => {
  it('TAA for «Низкое»/«Среднее», 4× MSAA for «Высокое»/«Ультра»', () => {
    expect(QUALITY.map((q) => aaForQuality(q.id))).toEqual(['taa', 'taa', 'msaa', 'msaa']);
  });

  it('a scene into the canvas: scene target → depth meter → output pass → onOutput (both paths)', () => {
    for (const mode of ['fxaa', 'msaa'] as const) {
      const { r, ev } = fakeRenderer();
      const out = installOutput(r, (render) => new FrameOutput(r, render));
      out.setMode(mode);
      const scene = new THREE.Scene();
      scene.name = 'scene';
      const cam = new THREE.PerspectiveCamera(70, 4 / 3, 1e-4, 60);
      let outputs = 0;
      out.onOutput.add((o) => { outputs++; expect(o).toBe(out); expect(r.getRenderTarget()).toBe(null); });
      r.render(scene, cam);
      const renders = ev.filter((e) => e[0].startsWith('render:'));
      expect(renders.map((e) => e[0])).toEqual(['render:scene', 'render:output:depth-meter', `render:output:${mode === 'fxaa' ? 'fxaa' : 'copy'}`]);
      const t = renders[0][1] as THREE.WebGLRenderTarget;
      expect(t.samples).toBe(mode === 'msaa' ? 4 : 0);
      expect([t.width, t.height]).toEqual([640, 480]);
      // three.js encodes the output itself into the target (bytes equal to the canvas)
      expect((t as unknown as { isXRRenderTarget: boolean }).isXRRenderTarget).toBe(true);
      expect(t.texture.colorSpace).toBe(THREE.SRGBColorSpace);
      expect(t.texture.internalFormat).toBe('RGBA8');
      // float depth (logarithmic per-vertex depth keeps float precision at every scale)
      expect(t.depthTexture?.type).toBe(THREE.FloatType);
      expect((renders[1][1] as THREE.WebGLRenderTarget).width).toBe(DEPTH_GRID_W);
      expect(renders[2][1]).toBe(null);
      expect(outputs).toBe(1);
      expect(ev.filter((e) => e[0] === 'reset').length).toBe(1);
      expect(out.depthGridValid).toBe(true);
      out.dispose();
    }
  });

  it('renders into other targets and of non-scenes pass through; resetState keeps the bound target', () => {
    const { r, ev } = fakeRenderer();
    const out = installOutput(r, (render) => new FrameOutput(r, render));
    out.setMode('fxaa');
    const rt = new THREE.WebGLRenderTarget(8, 8);
    r.setRenderTarget(rt);
    r.render(new THREE.Scene(), new THREE.PerspectiveCamera());
    expect(ev.filter((e) => e[0].startsWith('render:')).length).toBe(1);
    // (occlusion queries reset three's state in the middle of the frame)
    r.resetState();
    expect(r.getRenderTarget()).toBe(rt);
    r.setRenderTarget(null);
    r.render(new THREE.Mesh(), new THREE.PerspectiveCamera());
    expect(ev.filter((e) => e[0].startsWith('render:')).length).toBe(2);
    // force wins over the preset (A/B)
    out.force = 'msaa';
    out.setMode('fxaa');
    expect(out.mode).toBe('msaa');
    out.dispose();
  });

  it('the scene target follows the drawing-buffer size; switching paths releases the other target', () => {
    let w = 300;
    const { r, ev } = fakeRenderer();
    (r as unknown as { getDrawingBufferSize: (v: THREE.Vector2) => THREE.Vector2 }).getDrawingBufferSize = (v) => v.set(w, 200);
    const out = installOutput(r, (render) => new FrameOutput(r, render));
    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera();
    out.setMode('fxaa');
    r.render(scene, cam);
    const first = ev.find((e) => e[0] === 'render:Scene')![1] as THREE.WebGLRenderTarget;
    let disposed = 0;
    first.addEventListener('dispose', () => disposed++);
    w = 400;
    r.render(scene, cam);
    expect(first.width).toBe(400);
    // (three.js re-creates a resized target: setSize disposes its GL resources)
    disposed = 0;
    out.setMode('msaa');
    r.render(scene, cam);
    expect(disposed).toBe(1);
    expect((ev.filter((e) => e[0] === 'render:Scene').pop()![1] as THREE.WebGLRenderTarget).samples).toBe(4);
    out.dispose();
  });

  it('FXAA and depth-meter shaders: balanced GLSL, no derivatives or WebGL1-only built-ins', () => {
    for (const src of [FXAA_FRAG, DEPTH_METER_FRAG]) {
      let depth = 0;
      for (const ch of src.replace(/\/\/.*$/gm, '')) { if (ch === '{' || ch === '(') depth++; if (ch === '}' || ch === ')') depth--; expect(depth).toBeGreaterThanOrEqual(0); }
      expect(depth).toBe(0);
      expect(src).not.toMatch(/dFdx|fwidth|gl_FragDepth/);
      expect(/^[\x00-\x7F]*$/.test(src)).toBe(true);
    }
  });
});

describe('depth meter', () => {
  /** JS emulation of DEPTH_METER_FRAG (float32 window depth, two-byte encoding). */
  function encode(w: number, far: number, ndc: [number, number] = [0, 0], tan: [number, number] = [0.93, 0.7]): [number, number, number] {
    const z = Math.fround(Math.log2(1 + w) / Math.log2(far + 1));
    const wd = Math.pow(2, z * Math.log2(far + 1)) - 1;
    const d = wd * Math.hypot(ndc[0] * tan[0], ndc[1] * tan[1], 1);
    const t = Math.min(Math.max((Math.log2(Math.max(d, 1e-12)) + DEPTH_LOG_MIN) / DEPTH_LOG_RANGE, 0), 1) * 255;
    return [Math.floor(t), Math.round((t - Math.floor(t)) * 255), 0];
  }

  it('decodes the distance from 1 µm to 60 m within 0.5 %', () => {
    for (const w of [1e-6, 1e-5, 2e-4, 3e-3, 0.05, 0.8, 7, 55]) {
      const d = decodeDepthTexel(...encode(w, 60));
      expect(Math.abs(d / w - 1)).toBeLessThan(0.005);
    }
    // radial distance off-axis
    const off = decodeDepthTexel(...encode(0.01, 60, [1, 0]));
    expect(off / (0.01 * Math.hypot(0.93, 1))).toBeCloseTo(1, 2);
    expect(decodeDepthTexel(0, 0, 255)).toBe(Infinity);
  });

  it('statistics: central region, percentiles, share of background', () => {
    const w = DEPTH_GRID_W, h = DEPTH_GRID_H;
    const px = new Uint8Array(w * h * 4 + 16);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const o = 16 + (y * w + x) * 4;
        // left half near (1 mm), right half far (2 cm); one column of background
        const e = x === w - 3 ? [0, 0, 255] : encode(x < w / 2 ? 1e-3 : 2e-2, 60);
        px.set(e, o);
      }
    const s = depthStats(px, 16, w, h, decodeDepthTexel)!;
    expect(s.p10).toBeCloseTo(1e-3, 4);
    expect(s.far).toBeCloseTo(2e-2, 3);
    expect(s.open).toBeGreaterThan(0.02);
    expect(s.open).toBeLessThan(0.05);
    expect(depthStats(new Uint8Array(w * h * 4).fill(255), 0, w, h, decodeDepthTexel)).toBe(null);
  });
});

describe('exposure meter readback (no Chrome "READ-usage buffer … written again" warnings)', () => {
  it('every measurement writes a fresh pixel-pack buffer that is deleted once read; depth grid read with it', () => {
    const live = new Set<object>(), written = new Set<object>();
    let bound: object | null = null, reads = 0, gridReads = 0, rowReads = 0;
    const gl = {
      PIXEL_PACK_BUFFER: 1, STREAM_READ: 2, RGBA: 3, UNSIGNED_BYTE: 4, SYNC_GPU_COMMANDS_COMPLETE: 5, SYNC_STATUS: 6, SIGNALED: 7,
      drawingBufferWidth: 16, drawingBufferHeight: 16,
      isContextLost: () => false,
      createBuffer: () => { const b = {}; live.add(b); return b; },
      deleteBuffer: (b: object) => { live.delete(b); },
      bindBuffer: (_t: number, b: object | null) => { bound = b; },
      bufferData: () => {},
      readPixels: (_x: number, _y: number, w: number, h: number) => {
        // a buffer is only ever written by one measurement
        expect(written.has(bound!) && reads > 0 && rowReads === 0 && gridReads === 0).toBe(false);
        written.add(bound!);
        if (w === DEPTH_GRID_W && h === DEPTH_GRID_H) gridReads++; else rowReads++;
      },
      fenceSync: () => ({}), deleteSync: () => {}, getSyncParameter: () => 7,
      getBufferSubData: (_t: number, _o: number, dst: Uint8Array) => { reads++; rowReads = gridReads = 0; dst.fill(90); },
    } as unknown as WebGL2RenderingContext;
    const m = new ExposureMeter(gl);
    m.decodeDepth = decodeDepthTexel;
    const grid = { bindDepthGrid: () => ({ w: DEPTH_GRID_W, h: DEPTH_GRID_H }), bindCanvas: () => {} };
    let captures = 0;
    for (let i = 0; i < 40; i++) {
      m.update(1 / 60, true, false);
      const before = live.size;
      m.capture(grid);
      if (live.size > before) captures++;
    }
    expect(captures).toBeGreaterThan(5);
    expect(reads).toBeGreaterThanOrEqual(captures - 1);
    // at most the pending measurement's buffer is alive
    expect(live.size).toBeLessThanOrEqual(1);
    expect(m.depth).not.toBe(null);
    // a jump drops the pending measurement with its buffer
    m.update(1 / 60, true, true);
    expect(live.size).toBe(0);
    m.dispose();
  });
});

describe('lamp reach in large cavities', () => {
  /** JS reference of tsReachGain (shaderUtil.ts REACH_PARS). */
  const gainAt = (d: number, u: THREE.Vector3) => (u.z > 1 ? Math.min(Math.pow(Math.max(d / u.x, 1), u.y), u.z) : 1);

  it('the attenuation of the scale-free lights carries the reach gain; materials bind its uniform', () => {
    expect(LIGHTS_PARS_SCALE_FREE).toContain('uniform vec3 uTsReach;');
    expect(LIGHTS_PARS_SCALE_FREE).toContain('* tsReachGain( lightDistance )');
    const u: Record<string, { value: unknown }> = {};
    bindLightUniforms(u);
    expect(u.uTsReach).toBe(LIGHT_REACH);
    expect(u.uTsAhead).toBe(LIGHT_OPEN);
    expect(u.uTsLightSoft).toBe(LIGHT_SOFT);
    const m = createMicroMaterial(false);
    const lib = THREE.ShaderLib.standard;
    const sh = { vertexShader: lib.vertexShader, fragmentShader: lib.fragmentShader, uniforms: THREE.UniformsUtils.clone(lib.uniforms) as Record<string, { value: unknown }> };
    m.onBeforeCompile(sh as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    expect(sh.uniforms.uTsReach).toBe(LIGHT_REACH);
    // unset uniform (0, 0, 0) and gMax <= 1: plain falloff
    expect(gainAt(5, new THREE.Vector3(0, 0, 0))).toBe(1);
  });

  it('near walls keep their light; farther walls fall off as 1/d^(2 − k) up to the cap', () => {
    // d0: where the auto-exposed lamp delivers the reference irradiance (the nearest wall, not closer
    // than exposureMinWall sizes; the reference distance when no wall was measured)
    const s = 1e-4, d0 = Lighting.litDistance(Lighting.exposureFor(1.5 * s, s), s);
    expect(d0).toBeCloseTo(1.5 * s, 9);
    expect(Lighting.litDistance(Lighting.exposureFor(0, s), s)).toBeCloseTo(LIGHT.exposureMinWall * s, 9);
    expect(Lighting.litDistance(Lighting.exposureFor(10, s), s)).toBeCloseTo(LIGHT.lampRef * s, 9);
    const R = 15 * s;
    const g = Lighting.reachGain(R, d0);
    expect(g).toBeCloseTo(Math.min(Math.pow(10, LIGHT.reachK), LIGHT.reachGainMax), 9);
    const u = new THREE.Vector3(d0, LIGHT.reachK, g);
    for (const d of [0.2 * s, d0 * 0.9, d0]) expect(gainAt(d, u)).toBe(1);
    expect(gainAt(5 * d0, u)).toBeCloseTo(Math.min(Math.pow(5, LIGHT.reachK), g), 9);
    expect(gainAt(100 * d0, u)).toBe(g);
    // a narrow lumen (reach ≤ nearest wall): nothing changes
    expect(Lighting.reachGain(d0 * 0.8, d0)).toBe(1);
    // the reach starts where the lamp delivers the reference irradiance: the nearest wall …
    expect(Lighting.litDistance(Lighting.exposureFor(2e-3, 1e-3), 1e-3)).toBeCloseTo(2e-3, 9);
    // … unless the exposure is clamped (a red cell 800 sizes from the aortic wall: the wall stays unlit)
    const far = Lighting.litDistance(Lighting.exposureFor(800 * 1.2e-5, 1.2e-5), 1.2e-5);
    expect(far / 1.2e-5).toBeGreaterThan(5);
    expect(far / 1.2e-5).toBeLessThan(20);
  });

  it('Lighting: range and fog follow the reach (far walls × strength); strength grows only while the meter is range-limited', () => {
    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera(70, 1, 1e-6, 60);
    scene.add(cam);
    const st = new AppState();
    st.effectiveScale = 1e-3;
    st.insideness = 1;
    st.wallDist = 2e-3;
    const L = new Lighting(scene);
    // a meter stand-in whose depth statistics and range-limit signal we set
    const meter = { depth: null as null | { p10: number; p50: number; far: number; open: number }, push: 0 as -1 | 0 | 1, update: () => 1, dispose: () => {} };
    (L as unknown as { meter: unknown }).meter = meter;
    const run = (n: number) => { for (let i = 0; i < n; i++) L.update(cam, st, 1 / 60); };
    run(30);
    const d0 = Lighting.litDistance(Lighting.exposureFor(st.wallDist, 1e-3), 1e-3);
    expect(L.reach).toBeCloseTo(d0, 9);
    expect(L.lamp.distance).toBeCloseTo(1e-3 * LIGHT.rangeK, 9);
    expect(LIGHT_REACH.value.z).toBe(0);
    // far walls measured (snap), but the lamp lights the view well: nothing changes
    meter.depth = { p10: 2e-3, p50: 8e-3, far: 0.015, open: 0 };
    run(60);
    expect(L.reachFar).toBeCloseTo(0.015, 9);
    expect(L.reach).toBeCloseTo(d0, 9);
    // a frame just past the band's edge (a still view hovering there): a weak signal, the strength creeps
    (meter as { push: number }).push = 0.05;
    run(30);
    expect(L.reachStrength).toBeGreaterThan(0);
    expect(L.reachStrength).toBeLessThan(0.03);
    // range-limited (dark frame, near highlights at their limit): the strength grows to 1
    meter.push = 1;
    run(30);
    expect(L.reachStrength).toBeGreaterThan(0.2);
    expect(L.reachStrength).toBeLessThan(0.8);
    run(120);
    expect(L.reachStrength).toBe(1);
    expect(L.reach).toBeCloseTo(0.015, 9);
    expect(L.lamp.distance).toBeCloseTo(Math.max(1e-3 * LIGHT.rangeK, 0.015 * LIGHT.reachRange), 9);
    expect(L.fog.density).toBeCloseTo(1 / Math.max(1e-3 * LIGHT.fogK, 0.015 * LIGHT.reachFog), 6);
    expect(LIGHT_REACH.value.x).toBeCloseTo(d0, 12);
    expect(LIGHT_REACH.value.z).toBeCloseTo(Lighting.reachGain(0.015, d0), 9);
    // the frame got too bright: it shrinks again (and holds at 0)
    meter.push = -1;
    run(200);
    expect(L.reachStrength).toBe(0);
    expect(L.reach).toBeCloseTo(d0, 9);
    // a shorter measurement adapts smoothly
    meter.push = 1;
    run(200);
    meter.depth = { p10: 2e-3, p50: 4e-3, far: 0.006, open: 0 };
    L.update(cam, st, 1 / 60);
    expect(L.reach).toBeLessThan(0.015);
    expect(L.reach).toBeGreaterThan(0.012);
    run(120);
    expect(L.reach).toBeCloseTo(0.006, 4);
    // far walls beyond what the compensated lamp can light: the reach (and the fog) stop there
    meter.depth = { p10: 2e-3, p50: 4e-3, far: 0.5, open: 0 };
    run(300);
    expect(L.reach).toBeCloseTo(d0 * Math.pow(LIGHT.reachGainMax, 1 / LIGHT.reachK), 5);
    expect(LIGHT_REACH.value.z).toBeCloseTo(LIGHT.reachGainMax, 2);
    // mostly background in view: the reach stays at the near wall
    meter.depth = { p10: 2e-3, p50: 4e-3, far: 0.5, open: 0.9 };
    run(300);
    expect(L.reach).toBeCloseTo(d0, 6);
    // a jump: strength back to 0 (the meter drops its measurements too)
    meter.push = 0;
    cam.position.set(0.5, 0, 0);
    cam.updateMatrixWorld();
    L.update(cam, st, 1 / 60);
    expect(L.reachStrength).toBe(0);
    L.dispose();
    LIGHT_REACH.value.set(1, 0, 0);
  });

  it('meter: the reach grows only when the frame is dark although the near highlights are at their limit', () => {
    expect(meterPush({ mean: 40, high: 240, clipped: 0 }, 1)).toBe(1);
    expect(meterPush({ mean: 40, high: 120, clipped: 0 }, 1)).toBe(0); // the lamp can still get brighter
    expect(meterPush({ mean: 40, high: 120, clipped: 0 }, METER.max)).toBe(1); // … unless at its maximum
    expect(meterPush({ mean: 88, high: 240, clipped: 0 }, 1)).toBe(0);
    expect(meterPush({ mean: 120, high: 200, clipped: 0 }, 1)).toBe(-1);
    // just past the band's edge (a still view hovering there): a small signal, the reach moves slowly
    const edge = meterPush({ mean: 79, high: 240, clipped: 0 }, 1);
    expect(edge).toBeGreaterThan(0);
    expect(edge).toBeLessThan(0.2);
  });
});

describe('frame output: temporal anti-aliasing', () => {
  const scene = () => { const s = new THREE.Scene(); s.name = 'scene'; return s; };
  const camera = () => {
    const c = new THREE.PerspectiveCamera(70, 4 / 3, 1e-4, 60);
    c.position.set(0.1, 1.5, 0.4);
    c.updateMatrixWorld();
    return c;
  };

  it('jitter: 8 Halton (2, 3) positions inside the pixel, mean ≈ 0, all distinct', () => {
    expect(TAA_JITTER.length).toBe(8);
    for (const [x, y] of TAA_JITTER) {
      expect(Math.abs(x)).toBeLessThan(0.5);
      expect(Math.abs(y)).toBeLessThan(0.5);
    }
    const mx = TAA_JITTER.reduce((a, j) => a + j[0], 0) / 8, my = TAA_JITTER.reduce((a, j) => a + j[1], 0) / 8;
    expect(Math.abs(mx)).toBeLessThan(0.07);
    expect(Math.abs(my)).toBeLessThan(0.07);
    expect(new Set(TAA_JITTER.map((j) => j.join())).size).toBe(8);
  });

  it('scene (jittered) → depth meter → resolve into the history → copy; the camera keeps its plain projection', () => {
    const { r, ev } = fakeRenderer();
    const out = installOutput(r, (render) => new FrameOutput(r, render));
    out.setMode('taa');
    const cam = camera();
    const plain = cam.projectionMatrix.clone();
    // the scene pass sees a projection shifted by less than a pixel
    const seen: THREE.Matrix4[] = [];
    const orig = (out as unknown as { renderFn: (s: THREE.Object3D, c: THREE.Camera) => void }).renderFn;
    (out as unknown as { renderFn: (s: THREE.Object3D, c: THREE.Camera) => void }).renderFn = (s, c) => {
      if (s.name === 'scene') seen.push((c as THREE.PerspectiveCamera).projectionMatrix.clone());
      orig(s, c);
    };
    for (let i = 0; i < 3; i++) r.render(scene(), cam);
    const renders = ev.filter((e) => e[0].startsWith('render:')).map((e) => e[0]);
    expect(renders.slice(0, 4)).toEqual(['render:scene', 'render:output:depth-meter', 'render:output:taa', 'render:output:copy']);
    expect(cam.projectionMatrix.equals(plain)).toBe(true);
    expect(seen.length).toBe(3);
    for (let i = 0; i < 3; i++) {
      const e = seen[i].elements, p = plain.elements;
      expect(e[8] - p[8]).toBeCloseTo((2 * TAA_JITTER[i][0]) / 640, 12);
      expect(e[9] - p[9]).toBeCloseTo((2 * TAA_JITTER[i][1]) / 480, 12);
      expect(e[0]).toBe(p[0]);
    }
    // ping-pong half-float history targets, the resolve reads one and writes the other
    const taa = ev.filter((e) => e[0] === 'render:output:taa').map((e) => e[1] as THREE.WebGLRenderTarget);
    expect(taa[0]).not.toBe(taa[1]);
    expect(taa[0]).toBe(taa[2]);
    expect(taa[0].texture.type).toBe(THREE.HalfFloatType);
    expect(out.taaFrames).toBe(3);
    out.dispose();
  });

  it('the history restarts on a cut (large turn), after resetHistory and when the size changes', () => {
    let w = 320;
    const { r } = fakeRenderer();
    (r as unknown as { getDrawingBufferSize: (v: THREE.Vector2) => THREE.Vector2 }).getDrawingBufferSize = (v) => v.set(w, 200);
    const out = installOutput(r, (render) => new FrameOutput(r, render));
    out.setMode('taa');
    const cam = camera();
    r.render(scene(), cam);
    r.render(scene(), cam);
    expect(out.taaFrames).toBe(2);
    // a slow turn keeps it
    cam.rotateY(0.05); cam.updateMatrixWorld();
    r.render(scene(), cam);
    expect(out.taaFrames).toBe(3);
    // a cut (teleport-like turn) restarts it
    cam.rotateY(TAA.maxTurn * 1.5); cam.updateMatrixWorld();
    r.render(scene(), cam);
    expect(out.taaFrames).toBe(1);
    out.resetHistory();
    r.render(scene(), cam);
    expect(out.taaFrames).toBe(1);
    r.render(scene(), cam);
    w = 400;
    r.render(scene(), cam);
    expect(out.taaFrames).toBe(1);
    out.dispose();
  });

  it('falls back to FXAA without renderable half-float targets; other paths release the history', () => {
    const { r, ev } = fakeRenderer();
    (r as unknown as { extensions: { has(n: string): boolean } }).extensions = { has: () => false };
    const out = installOutput(r, (render) => new FrameOutput(r, render));
    out.setMode('taa');
    r.render(scene(), camera());
    expect(ev.filter((e) => e[0].startsWith('render:')).map((e) => e[0])).toEqual(['render:scene', 'render:output:depth-meter', 'render:output:fxaa']);
    out.dispose();

    const f2 = fakeRenderer();
    const out2 = installOutput(f2.r, (render) => new FrameOutput(f2.r, render));
    out2.setMode('taa');
    f2.r.render(scene(), camera());
    const hist = f2.ev.find((e) => e[0] === 'render:output:taa')![1] as THREE.WebGLRenderTarget;
    let disposed = 0;
    hist.addEventListener('dispose', () => disposed++);
    out2.setMode('msaa');
    f2.r.render(scene(), camera());
    expect(disposed).toBe(1);
    out2.dispose();
  });

  it('the resolve shader: reprojection from depth, disocclusion test, variance clipping, history depth out', () => {
    expect(TAA_FRAG).toContain('uRel * vec4( vp, 1.0 )');
    expect(TAA_FRAG).toContain('uPrevProj * pv');
    expect(TAA_FRAG).toContain('dPrev >= dExp - uDepthTol - spread');
    expect(TAA_FRAG).toContain('taaYCoCg');
    expect(TAA_FRAG).toContain('gl_FragColor = vec4( taaRgb( res ), dNow );');
    expect(/[^\x00-\x7f]/.test(TAA_FRAG)).toBe(false);
    expect(TAA.alpha).toBeGreaterThan(0.05);
    expect(TAA.alpha).toBeLessThan(0.2);
  });
});

describe('relief noise: gradient table', () => {
  it('holds the PCG3D gradients of one period quantised to 8 bits; the shader fetches it with a mask', () => {
    const t = gradientTable();
    expect(t.length).toBe(GRAD_N ** 3 * 4);
    expect(gradientTable()).toBe(t);
    for (const [x, y, z] of [[0, 0, 0], [5, 17, 63], [63, 63, 63], [31, 2, 40]]) {
      const h = pcg3d(x, y, z);
      const o = ((z * GRAD_N + y) * GRAD_N + x) * 4;
      for (let i = 0; i < 3; i++) {
        const g = (h[i] >>> 8) * (2 / 16777215) - 1;
        expect(Math.abs(t[o + i] / 127.5 - 1 - g)).toBeLessThanOrEqual(1 / 255 + 1e-9);
      }
    }
    // periodic: lattice points GRAD_N apart share their gradient (noise continuous across the wrap)
    const a = noised(GRAD_N - 1, 3, 4, 0.999999, 0.3, 0.6)[0];
    const b = noised(GRAD_N, 3, 4, 1e-6, 0.3, 0.6)[0];
    expect(Math.abs(a - b)).toBeLessThan(1e-4);
    expect(noised(-1, 3, 4, 0.2, 0.3, 0.6)).toEqual(noised(GRAD_N - 1, 3, 4, 0.2, 0.3, 0.6));
  });

  it('the shader samples the baked slice (no per-fragment gradient fetches or hashing)', () => {
    expect(TISSUE_FRAG_PARS).toContain('uniform sampler2D uTsNoise;');
    expect(TISSUE_FRAG_PARS).toContain(`#define TS_NOISE_MASK ${NOISE_P - 1}`);
    expect(TISSUE_FRAG_PARS).toContain('textureLod( uTsNoise');
    // (the only texel fetches: the muscle-fibre record of a fibre fragment, three per fragment)
    expect(TISSUE_FRAG_PARS.match(/texelFetch\( (\w+)/g)).toEqual(Array(3).fill('texelFetch( uTsFib'));
    expect(TISSUE_FRAG_PARS).not.toContain('tsPcg3d');
    expect(TISSUE_FRAG_PARS).not.toContain('tsNoised');
  });

  it('the materials share one mipmapped, tileable 2D texture of the baked slice', () => {
    const tm = new TissueMaterials({ tissues: TISSUES } as unknown as Anatomy);
    const sh = {
      vertexShader: THREE.ShaderLib.physical.vertexShader,
      fragmentShader: THREE.ShaderLib.physical.fragmentShader,
      uniforms: THREE.UniformsUtils.clone(THREE.ShaderLib.physical.uniforms) as Record<string, { value: unknown }>,
    };
    tm.layers.organs.onBeforeCompile(sh as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    const tex = sh.uniforms.uTsNoise.value as THREE.DataTexture;
    expect(tex).toBeInstanceOf(THREE.DataTexture);
    expect([tex.image.width, tex.image.height]).toEqual([NOISE_SIZE, NOISE_SIZE]);
    expect(tex.magFilter).toBe(THREE.LinearFilter);
    expect(tex.minFilter).toBe(THREE.LinearMipmapLinearFilter);
    expect(tex.wrapS).toBe(THREE.RepeatWrapping);
    expect(tex.wrapT).toBe(THREE.RepeatWrapping);
    expect(tex.generateMipmaps).toBe(true);
    expect(tex.image.data).toBe(bakeNoiseSlice());
    expect(sh.uniforms.uTsGrad).toBeUndefined();
    // every layer material shares the same texture
    const sh2 = { ...sh, uniforms: THREE.UniformsUtils.clone(THREE.ShaderLib.physical.uniforms) as Record<string, { value: unknown }> };
    tm.layers.skeleton.onBeforeCompile(sh2 as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    expect(sh2.uniforms.uTsNoise.value).toBe(tex);
    tm.dispose();
  });
});

describe('meter tunables', () => {
  it('the far-wall percentile is high enough to see the far part of a view', () => {
    expect(METER.depthQ).toBeGreaterThanOrEqual(0.8);
    expect(METER.depthQ).toBeLessThan(1);
  });
});
