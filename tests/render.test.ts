import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { TissueMaterials, bandsForQuality } from '../src/render/materials';
import { patchTissueShader } from '../src/render/tissueShader';
import * as TS from '../src/render/tissueShader';
import { LIGHT_PATCH_OK, LIGHTS_PARS_SCALE_FREE, LIGHT_SOFT, ChunkPatcher } from '../src/render/shaderUtil';
import { Lighting, LIGHT } from '../src/render/lighting';
import { bandNoise, bandWeights2, bandWeights3, CAM_HI_GRID, detailLevel, noised, splitCoord } from '../src/render/precision';
import { TISSUES, PATTERNS } from '../src/anatomy/tissues';
import { PATTERN_MAX_FEATURE, TISSUE_FRAG_PARS } from '../src/render/tissueShader';
import type { Anatomy } from '../src/anatomy/registry';
import { AppState, QUALITY } from '../src/app/state';
import { createMicroMaterial } from '../src/micro/microMaterials';
import { CAVITY, CAVITY_UNIFORMS, CAVITY_VERT_MAIN, CAVITY_VERT_PARS, cavityFactor, eyeStrength, hullStrength, updateCavity } from '../src/render/cavity';
import { ExposureMeter, METER, meterStats, meterTarget } from '../src/render/exposureMeter';
import { HEAD } from '../src/anatomy/landmarks';

const fakeAnatomy = { tissues: TISSUES } as unknown as Anatomy;

function physicalShader() {
  const lib = THREE.ShaderLib.physical;
  return {
    vertexShader: lib.vertexShader,
    fragmentShader: lib.fragmentShader,
    uniforms: THREE.UniformsUtils.clone(lib.uniforms) as Record<string, { value: unknown }>,
  };
}

/** Expand #include <x> recursively like three.js does (to check every include exists). */
function resolveIncludes(src: string, depth = 0): string {
  if (depth > 8) throw new Error('include recursion');
  return src.replace(/^[ \t]*#include +<([\w\d./]+)>/gm, (_m, name: string) => {
    const chunk = (THREE.ShaderChunk as Record<string, string>)[name];
    if (chunk === undefined) throw new Error(`missing chunk ${name}`);
    return resolveIncludes(chunk, depth + 1);
  });
}

/** Keep only the first branch of every #if/#ifdef … #else/#elif … #endif (for structural checks). */
function firstBranches(src: string): string {
  const out: string[] = [];
  const skip: boolean[] = [];
  for (const line of src.split('\n')) {
    const t = line.trim();
    if (/^#\s*if/.test(t)) { skip.push(false); continue; }
    if (/^#\s*(else|elif)/.test(t)) { skip[skip.length - 1] = true; continue; }
    if (/^#\s*endif/.test(t)) { skip.pop(); continue; }
    if (!skip.some(Boolean)) out.push(line);
  }
  return out.join('\n');
}

function balanced(src: string): boolean {
  const pairs: Record<string, string> = { ')': '(', ']': '[', '}': '{' };
  const st: string[] = [];
  const code = firstBranches(src.replace(/\/\/.*$/gm, '').replace(/\/\*[\s\S]*?\*\//g, ''));
  for (const ch of code) {
    if (ch === '(' || ch === '[' || ch === '{') st.push(ch);
    else if (ch in pairs) { if (st.pop() !== pairs[ch]) return false; }
  }
  return st.length === 0;
}

describe('tissue shader patch', () => {
  it('finds every injection point in three r187 MeshPhysicalMaterial', () => {
    const sh = physicalShader();
    const missing = patchTissueShader(sh, {});
    expect(missing).toEqual([]);
    expect(LIGHT_PATCH_OK).toBe(true);
    expect(LIGHTS_PARS_SCALE_FREE).toContain('1e-24');
    expect(sh.fragmentShader).toContain('tsBand(');
    expect(sh.fragmentShader).toContain('float roughnessFactor = clamp( tsRough');
    expect(sh.fragmentShader).not.toContain('#include <roughnessmap_fragment>');
    expect(sh.fragmentShader).not.toContain('#include <lights_pars_begin>');
    expect(sh.vertexShader).toContain('vTsRel = ( vec4( mvPosition.xyz, 0.0 ) * viewMatrix ).xyz;');
    // injected code follows its anchors
    const f = sh.fragmentShader;
    expect(f.indexOf('tsWet')).toBeGreaterThan(f.indexOf('#include <color_fragment>'));
    expect(f.indexOf('uTsCamHi;')).toBeGreaterThan(f.indexOf('#include <common>'));
    expect(f.indexOf('material.clearcoat = saturate')).toBeGreaterThan(f.indexOf('#include <lights_physical_fragment>'));
    expect(f.indexOf('TISSUE_XRAY\n{')).toBeLessThan(f.indexOf('#include <opaque_fragment>'));
    expect(f.indexOf('tsGv')).toBeGreaterThan(f.indexOf('#include <normal_fragment_maps>'));
    expect(f.indexOf('tsGv')).toBeLessThan(f.indexOf('#include <lights_physical_fragment>'));
  });

  it('produces fully resolvable, balanced, ASCII-only GLSL', () => {
    const sh = physicalShader();
    patchTissueShader(sh, {});
    for (const src of [sh.vertexShader, sh.fragmentShader]) {
      const full = resolveIncludes(src);
      expect(balanced(full)).toBe(true);
    }
    for (const [name, code] of Object.entries(TS)) {
      if (typeof code !== 'string') continue;
      expect(/^[\x00-\x7f]*$/.test(code), `${name} must be ASCII`).toBe(true);
      expect(balanced(code), `${name} balanced`).toBe(true);
    }
  });

  it('variables used by the injected code are declared by three.js before use', () => {
    const sh = physicalShader();
    patchTissueShader(sh, {});
    const f = resolveIncludes(sh.fragmentShader);
    const declared = (re: RegExp) => f.search(re);
    const use = (s: string) => f.indexOf(s);
    expect(declared(/vec3 geometryViewDir =/)).toBeLessThan(use('dot( nonPerturbedNormal, geometryViewDir )'));
    expect(declared(/vec3 nonPerturbedNormal = normal;/)).toBeLessThan(use('tsGv'));
    expect(declared(/vec3 totalSpecular =/)).toBeLessThan(use('dot( totalSpecular * vTsOcc, vec3( 0.3333 ) )'));
    expect(declared(/vec3 outgoingLight =/)).toBeLessThan(use('outgoingLight *= vTsOcc;'));
    // direct-light cavity occlusion: after the light loop, before the totals are formed
    const dir = use('reflectedLight.directDiffuse *= tsDirOcc;');
    expect(dir).toBeGreaterThan(declared(/RE_Direct\( directLight/));
    expect(dir).toBeLessThan(declared(/vec3 totalDiffuse =/));
    expect(use('outgoingLight *= vTsOcc;')).toBeLessThan(f.indexOf('gl_FragColor = vec4( outgoingLight, diffuseColor.a );'));
    // shading-normal fix: derivatives of the view position, after three's normal is set up
    expect(declared(/vec3 nonPerturbedNormal = normal;/)).toBeLessThan(use('tsFn = cross('));
    expect(use('nonPerturbedNormal = normal;\n}')).toBeLessThan(use('tsGv'));
    expect(declared(/float geometryRoughness =/)).toBeLessThan(use('+ geometryRoughness, 1.0 )'));
    expect(declared(/vec3 clearcoatNormal = nonPerturbedNormal;/)).toBeLessThan(use('clearcoatNormal = normalize( mix'));
  });

  it('micro material patch applies', () => {
    const m = createMicroMaterial(false);
    const sh = physicalShader();
    m.onBeforeCompile(sh as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    expect(sh.fragmentShader).toContain('1e-24');
    expect(sh.fragmentShader).toContain('mcRim');
    expect(balanced(resolveIncludes(sh.fragmentShader))).toBe(true);
  });

  it('ChunkPatcher reports missing include points', () => {
    const p = new ChunkPatcher('void main(){\n#include <a>\n}');
    p.after('a', 'x();').replace('nope', '');
    expect(p.missing).toEqual(['nope']);
    expect(p.src).toContain('#include <a>\nx();');
  });
});

describe('TissueMaterials', () => {
  it('creates one double-sided physical material per layer; glass transparent', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    for (const [id, m] of Object.entries(tm.layers)) {
      expect(m).toBeInstanceOf(THREE.MeshPhysicalMaterial);
      expect(m.side).toBe(THREE.DoubleSide);
      expect((m as THREE.MeshPhysicalMaterial).vertexColors).toBe(true);
      if (id === 'glass') {
        expect(m.transparent).toBe(true);
        expect(m.depthWrite).toBe(false);
        expect((m as THREE.MeshPhysicalMaterial).defines!.TISSUE_GLASS).toBe('');
      } else {
        expect(m.transparent).toBe(false);
      }
    }
    expect((tm.layers.body as THREE.MeshPhysicalMaterial).defines!.TISSUE_XRAY).toBe('');
    // program cache keys distinguish variants
    const keys = new Set(Object.values(tm.layers).map((m) => m.customProgramCacheKey()));
    expect(keys.size).toBe(3);
  });

  it('onBeforeCompile patches and shares uniforms', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    const sh = physicalShader();
    tm.layers.organs.onBeforeCompile(sh as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    expect(tm.missing).toEqual([]);
    expect(sh.uniforms.uTsCamHi).toBeDefined();
    expect(sh.uniforms.uTsXray).toBeUndefined();
    const sb = physicalShader();
    tm.layers.body.onBeforeCompile(sb as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    expect(sb.uniforms.uTsXray).toBeDefined();
    expect(sb.uniforms.uTsCamHi).toBe(sh.uniforms.uTsCamHi);
  });

  it('update splits the camera position exactly and fades X-ray in/out', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    const state = new AppState();
    const cam = new THREE.PerspectiveCamera();
    cam.position.set(0.0123456789, 1.6012345678, 0.1098765432);
    const sh = physicalShader();
    tm.layers.body.onBeforeCompile(sh as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    tm.update(cam, state, 0);
    const hi = sh.uniforms.uTsCamHi.value as THREE.Vector3, lo = sh.uniforms.uTsCamLo.value as THREE.Vector3;
    for (const c of ['x', 'y', 'z'] as const) {
      expect(Math.fround(hi[c])).toBe(hi[c]);
      expect(hi[c] + lo[c]).toBeCloseTo(cam.position[c], 15);
      expect(Math.abs(lo[c])).toBeLessThanOrEqual(CAM_HI_GRID / 2 + 1e-15);
    }
    const body = tm.layers.body;
    const v0 = body.version;
    tm.setXray(true);
    expect(body.transparent).toBe(true);
    expect(body.depthWrite).toBe(false);
    expect(body.version).toBeGreaterThan(v0);
    let t = 0;
    for (let i = 0; i < 30; i++) tm.update(cam, state, (t += 1 / 60));
    expect(tm.xray).toBe(1);
    tm.setXray(false);
    expect(body.transparent).toBe(true); // still fading out
    for (let i = 0; i < 30; i++) tm.update(cam, state, (t += 1 / 60));
    expect(tm.xray).toBe(0);
    expect(body.transparent).toBe(false);
    expect(body.depthWrite).toBe(true);
  });

  it('quality changes the number of bump bands (recompile)', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    const state = new AppState();
    const cam = new THREE.PerspectiveCamera();
    state.quality = QUALITY.find((q) => q.id === 'low')!;
    const v0 = tm.layers.skeleton.version;
    tm.update(cam, state, 0.1);
    expect((tm.layers.skeleton as THREE.MeshPhysicalMaterial).defines!.TS_BANDS).toBe(2);
    expect(tm.layers.skeleton.version).toBeGreaterThan(v0);
    expect(bandsForQuality('ultra')).toBe(3);
  });
});

describe('precision / procedural noise reference', () => {
  it('band weights sum to one and are continuous across level changes', () => {
    for (let fr = 0; fr < 1; fr += 0.05) {
      const w3 = bandWeights3(fr), w2 = bandWeights2(fr);
      expect(w3[0] + w3[1] + w3[2]).toBeCloseTo(1, 10);
      expect(w2[0] + w2[1]).toBeCloseTo(1, 10);
    }
    // fr → 1 equals the next level at fr = 0 shifted by one band
    const a = bandWeights3(0.999999), b = bandWeights3(0);
    expect(a[0]).toBeCloseTo(0, 4);
    expect(a[1]).toBeCloseTo(b[0], 4);
    expect(a[2]).toBeCloseTo(b[1], 4);
    expect(b[2]).toBeCloseTo(0, 6);
    // features ≈ distance / 40 (centre of the window is lvl0 − 0.5)
    expect(Math.pow(2, -(detailLevel(1) - 0.5))).toBeCloseTo(1 / 40, 6);
  });

  it('analytic noise derivatives match finite differences', () => {
    const h = 1e-5;
    for (let s = 0; s < 20; s++) {
      const fx = (s * 0.37) % 1, fy = (s * 0.61) % 1, fz = (s * 0.23) % 1;
      const ix = s * 7 - 30, iy = 1000 + s, iz = -s * 13;
      const n = noised(ix, iy, iz, fx, fy, fz);
      const dx = (noised(ix, iy, iz, fx + h, fy, fz)[0] - noised(ix, iy, iz, fx - h, fy, fz)[0]) / (2 * h);
      const dy = (noised(ix, iy, iz, fx, fy + h, fz)[0] - noised(ix, iy, iz, fx, fy - h, fz)[0]) / (2 * h);
      const dz = (noised(ix, iy, iz, fx, fy, fz + h)[0] - noised(ix, iy, iz, fx, fy, fz - h)[0]) / (2 * h);
      expect(n[1]).toBeCloseTo(dx, 4);
      expect(n[2]).toBeCloseTo(dy, 4);
      expect(n[3]).toBeCloseTo(dz, 4);
      expect(Math.abs(n[0])).toBeLessThan(1.5);
    }
  });

  it('noise is continuous across lattice cells', () => {
    const e = 1e-7;
    const a = noised(3, 4, 5, 1 - e, 0.3, 0.6)[0];
    const b = noised(4, 4, 5, e, 0.3, 0.6)[0];
    expect(a).toBeCloseTo(b, 5);
  });

  it('world-anchored at micrometre frequencies in float32 regardless of the camera position', () => {
    // world point near the face, sampled at level 21 (≈0.5 µm features) from two camera positions 3 mm apart
    const P = [0.0131234567, 1.6087654321, 0.1043219876];
    const cams = [[0.0131, 1.6088, 0.1043], [0.0161, 1.6061, 0.1012]];
    const vals = cams.map((c) => {
      const hl = c.map(splitCoord);
      const hi = hl.map((x) => x[0]);
      const rel = P.map((p, i) => Math.fround(p - c[i])); // what the GPU gets (precise, small)
      const local = rel.map((r, i) => Math.fround(hl[i][1]) + r);
      return bandNoise(21, [0, 0, 0], hi, local, true);
    });
    const ref = bandNoise(21, [0, 0, 0], [0, 0, 0], P, false);
    for (const v of vals) {
      expect(v[0]).toBeCloseTo(ref[0], 2);
      expect(v[1]).toBeCloseTo(ref[1], 1);
    }
    // the naive float32 approach (absolute world coordinates) is wrong at this frequency
    const naive = bandNoise(21, [0, 0, 0], [0, 0, 0], P.map(Math.fround), true);
    const naiveErr = Math.abs(naive[0] - ref[0]) + Math.abs(naive[1] - ref[1]);
    const goodErr = Math.abs(vals[0][0] - ref[0]) + Math.abs(vals[0][1] - ref[1]);
    expect(goodErr).toBeLessThan(naiveErr);
  });

  it('splitCoord gives float32-exact high parts', () => {
    for (const x of [0, 1.6, -0.4321, 1.987654321, 0.000123]) {
      const [hi, lo] = splitCoord(x);
      expect(Math.fround(hi)).toBe(hi);
      expect(hi + lo).toBeCloseTo(x, 15);
      expect(Math.abs(lo)).toBeLessThanOrEqual(CAM_HI_GRID / 2);
    }
  });
});

describe('Lighting', () => {
  function rig() {
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(70, 1.5, 0.001, 50);
    scene.add(camera);
    const state = new AppState();
    const L = new Lighting(scene);
    return { scene, camera, state, L };
  }
  const settle = (L: Lighting, camera: THREE.PerspectiveCamera, state: AppState, n = 200) => {
    for (let i = 0; i < n; i++) L.update(camera, state, 1 / 30);
  };

  it('outside: studio lights on, headlamp and fog off', () => {
    const { scene, camera, state, L } = rig();
    state.insideness = 0;
    settle(L, camera, state);
    expect(L.key.intensity).toBeCloseTo(LIGHT.key, 5);
    expect(L.hemi.intensity).toBeGreaterThan(0);
    expect(L.lamp.intensity).toBe(0);
    expect((scene.fog as THREE.FogExp2).density).toBe(0);
    expect(L.lamp.parent).toBe(camera);
    expect(scene.children).toContain(L.background.mesh);
  });

  it('inside: headlamp scales with the observer (irradiance invariant), fog ∝ 1/scale', () => {
    const { scene, camera, state, L } = rig();
    state.insideness = 1;
    state.headlamp = true;
    const irr: number[] = [];
    for (const s of [0.02, 1e-3, 1e-5]) {
      state.effectiveScale = s;
      settle(L, camera, state);
      expect(L.key.intensity).toBeLessThan(1e-3);
      expect(L.lamp.distance).toBeCloseTo(s * LIGHT.rangeK, 12);
      expect(L.lamp.decay).toBe(2);
      expect((scene.fog as THREE.FogExp2).density).toBeCloseTo(1 / (s * LIGHT.fogK), 6);
      // irradiance at 3 × scale in front of the lamp
      const d = 3 * s;
      irr.push(L.lamp.intensity / (d * d));
      expect(Number.isFinite(L.lamp.intensity)).toBe(true);
    }
    expect(irr[1]).toBeCloseTo(irr[0], 6);
    expect(irr[2]).toBeCloseTo(irr[0], 6);
    expect(irr[0]).toBeGreaterThan(1);
  });

  it('headlamp off → only dim ambient inside; smooth transition', () => {
    const { camera, state, L } = rig();
    state.insideness = 1;
    state.effectiveScale = 0.01;
    settle(L, camera, state);
    const on = L.lamp.intensity;
    state.headlamp = false;
    L.update(camera, state, 1 / 60);
    expect(L.lamp.intensity).toBeGreaterThan(0);
    expect(L.lamp.intensity).toBeLessThan(on);
    settle(L, camera, state);
    expect(L.lamp.intensity).toBeLessThan(on * 1e-6);
    expect(L.ambient.intensity).toBeCloseTo(LIGHT.ambientLampOff, 3);
  });

  it('studio frame follows the camera yaw', () => {
    const { camera, state, L } = rig();
    camera.position.set(0, 1, 3);
    camera.lookAt(0, 1, 0);
    settle(L, camera, state);
    // key light comes from the viewer side (+z) when looking towards -z
    expect(L.key.position.z).toBeGreaterThan(0);
    camera.position.set(3, 1, 0);
    camera.lookAt(0, 1, 0);
    settle(L, camera, state, 400);
    expect(L.key.position.x).toBeGreaterThan(0);
  });

  it('dispose removes everything it added', () => {
    const { scene, camera, state, L } = rig();
    L.update(camera, state, 0.016);
    L.dispose();
    expect(scene.children).toEqual([camera]);
    expect(camera.children).toEqual([]);
    expect(scene.fog).toBeNull();
  });
});

describe('depth / light softening / pattern sizes', () => {
  const VLD = 'gl_Position.z = ( log2( max( 1.0 + gl_Position.w, 1e-6 ) ) * logDepthBufFC - 1.0 ) * gl_Position.w;';

  it('tissue shader writes logarithmic depth per vertex and never gl_FragDepth (early depth test)', () => {
    const sh = physicalShader();
    patchTissueShader(sh, {});
    const vs = resolveIncludes(sh.vertexShader);
    const fs = resolveIncludes(sh.fragmentShader);
    expect(fs).not.toMatch(/gl_FragDepth\s*=/);
    expect(vs).toContain(VLD);
    // declared before use, after three's own log-depth varyings are set
    expect(vs.indexOf('uniform float logDepthBufFC;')).toBeGreaterThan(-1);
    expect(vs.indexOf('uniform float logDepthBufFC;')).toBeLessThan(vs.indexOf(VLD));
    expect(vs.indexOf('vFragDepth = 1.0 + gl_Position.w;')).toBeLessThan(vs.indexOf(VLD));
    expect(vs.indexOf('gl_Position = projectionMatrix * mvPosition;')).toBeLessThan(vs.indexOf(VLD));
    expect(balanced(vs)).toBe(true);
    expect(sh.uniforms.uTsLightSoft).toBe(LIGHT_SOFT);
  });

  it('micro materials use the same depth mapping and light softening', () => {
    for (const open of [false, true]) {
      const m = createMicroMaterial(open);
      const lib = THREE.ShaderLib.standard;
      const sh = { vertexShader: lib.vertexShader, fragmentShader: lib.fragmentShader, uniforms: THREE.UniformsUtils.clone(lib.uniforms) as Record<string, { value: unknown }> };
      m.onBeforeCompile(sh as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
      expect(resolveIncludes(sh.fragmentShader)).not.toMatch(/gl_FragDepth\s*=/);
      expect(resolveIncludes(sh.vertexShader)).toContain(VLD);
      expect(sh.fragmentShader).toContain('uniform float uTsLightSoft;');
      expect(sh.uniforms.uTsLightSoft).toBe(LIGHT_SOFT);
      expect(balanced(resolveIncludes(sh.fragmentShader))).toBe(true);
    }
  });

  it('per-vertex depth equals three.js per-fragment logarithmic depth at the vertices', () => {
    for (const far of [50, 60]) {
      const FC = 2 / Math.log2(far + 1);
      for (const w of [1e-7, 1e-5, 1e-3, 0.05, 0.7, 12, far]) {
        const zClip = (Math.log2(Math.max(1 + w, 1e-6)) * FC - 1) * w;
        const windowDepth = (zClip / w + 1) / 2;
        expect(windowDepth).toBeCloseTo(Math.log2(1 + w) * FC * 0.5, 12);
        expect(windowDepth).toBeGreaterThanOrEqual(0);
        expect(windowDepth).toBeLessThanOrEqual(1 + 1e-12);
      }
    }
  });

  it('every pattern has a natural size, compiled into the shader', () => {
    expect(PATTERN_MAX_FEATURE.length).toBe(Object.keys(PATTERNS).length);
    for (const f of PATTERN_MAX_FEATURE) {
      expect(f).toBeGreaterThan(1e-4);
      expect(f).toBeLessThan(0.05);
    }
    const l = (i: number) => Math.log2(1 / PATTERN_MAX_FEATURE[i]).toFixed(3);
    expect(TISSUE_FRAG_PARS).toContain(`const vec4 TS_LMAX_A = vec4( ${l(PATTERNS.skin)}, ${l(PATTERNS.mucosa)}, ${l(PATTERNS.bone)}, ${l(PATTERNS.fibers)} );`);
    expect(TISSUE_FRAG_PARS).toContain(`const vec4 TS_LMAX_B = vec4( ${l(PATTERNS.brain)}, ${l(PATTERNS.glandular)}, ${l(PATTERNS.papillae)}, ${l(PATTERNS.enamel)} );`);
    expect(TISSUE_FRAG_PARS).toContain(`const float TS_LMAX_SMOOTH = ${l(PATTERNS.smooth)};`);
  });

  it('lamp: softened near field, unchanged irradiance at the reference distance, inside the collision sphere', () => {
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(70, 1.5, 0.001, 50);
    scene.add(camera);
    const state = new AppState();
    const L = new Lighting(scene);
    state.insideness = 1;
    // no wall measured (wallDist 10 m): the reference lamp (× the calibration of the auto-exposure)
    state.wallDist = 10;
    for (const s of [3e-3, 1e-4, 6e-6]) {
      state.effectiveScale = s;
      for (let i = 0; i < 200; i++) L.update(camera, state, 1 / 30);
      const r0 = LIGHT.lampSoft * s;
      expect(LIGHT_SOFT.value).toBeCloseTo(r0 * r0, 20);
      const d = LIGHT.lampRef * s;
      expect(L.exposure).toBeCloseTo(LIGHT.exposureTarget, 9);
      expect(L.lamp.intensity / (d * d + LIGHT_SOFT.value)).toBeCloseTo(LIGHT.lampIrradiance * LIGHT.exposureTarget, 6);
      // a cell touching the lamp is lit ~ (d_ref² + r0²) / r0² ≈ 12x the reference, not infinitely
      expect(L.lamp.intensity / LIGHT_SOFT.value).toBeLessThan(LIGHT.lampIrradiance * 15);
      expect(L.lamp.position.length()).toBeLessThan(0.3 * s);
      expect(L.lampFill.position.length()).toBeLessThan(0.3 * s);
      // beam parallel to the view axis
      const dir = L.lamp.target.position.clone().sub(L.lamp.position).normalize();
      expect(dir.z).toBeCloseTo(-1, 9);
    }
    L.dispose();
  });
});

describe('cavity occlusion seen from outside', () => {
  const C0 = { ...CAVITY, insideFade: [...CAVITY.insideFade] as [number, number] };
  const restore = () => Object.assign(CAVITY, C0, { insideFade: [...C0.insideFade] });
  const far = new THREE.Vector3(0, 1.6, 2); // camera well in front of the face

  function stateWith(p: Partial<{ insideness: number; body: boolean; xray: boolean }> = {}) {
    const st = new AppState();
    st.insideness = p.insideness ?? 0;
    st.layers = { ...st.layers, body: p.body ?? true };
    st.xray = p.xray ?? false;
    return st;
  }

  it('is injected into the tissue and micro shaders with shared uniforms', () => {
    const sh = physicalShader();
    patchTissueShader(sh, {});
    expect(sh.vertexShader).toContain('attribute float aDepth;');
    expect(sh.vertexShader).toContain('varying float vTsOcc;');
    expect(sh.fragmentShader).toContain('varying float vTsOcc;');
    // computed after the vertex is projected (needs `transformed`), applied before the output
    const v = resolveIncludes(sh.vertexShader);
    expect(v.indexOf('vec3 transformed =')).toBeLessThan(v.indexOf('vTsOcc = 1.0;'));
    expect(v.indexOf('vec4 tsWp = vec4( transformed, 1.0 );')).toBeGreaterThan(-1);
    const f = resolveIncludes(sh.fragmentShader);
    expect(f.indexOf('outgoingLight *= vTsOcc;')).toBeLessThan(f.indexOf('gl_FragColor = vec4( outgoingLight'));
    for (const k of Object.keys(CAVITY_UNIFORMS) as (keyof typeof CAVITY_UNIFORMS)[]) {
      expect(sh.uniforms[k]).toBe(CAVITY_UNIFORMS[k]);
    }
    for (const open of [false, true]) {
      const m = createMicroMaterial(open);
      const lib = THREE.ShaderLib.standard;
      const ms = { vertexShader: lib.vertexShader, fragmentShader: lib.fragmentShader, uniforms: THREE.UniformsUtils.clone(lib.uniforms) as Record<string, { value: unknown }> };
      m.onBeforeCompile(ms as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
      expect(ms.vertexShader).toContain('attribute float aDepth;');
      expect(ms.uniforms.uTsCavity).toBe(CAVITY_UNIFORMS.uTsCavity);
      const mv = resolveIncludes(ms.vertexShader);
      // instanced: the world position includes the instance matrix
      expect(mv).toContain('tsWp = instanceMatrix * tsWp;');
      const mf = resolveIncludes(ms.fragmentShader);
      expect(mf.indexOf('outgoingLight *= vTsOcc;')).toBeGreaterThan(mf.indexOf('vec3 outgoingLight ='));
      expect(mf.indexOf('outgoingLight *= vTsOcc;')).toBeLessThan(mf.indexOf('gl_FragColor = vec4( outgoingLight'));
      expect(balanced(mv)).toBe(true);
      expect(balanced(mf)).toBe(true);
    }
    for (const code of [CAVITY_VERT_PARS, CAVITY_VERT_MAIN]) {
      expect(/^[\x00-\x7f]*$/.test(code)).toBe(true);
      expect(balanced(code)).toBe(true);
    }
  });

  it('darkens with depth below the skin: skin and everything outside the hull untouched, near-black deep inside', () => {
    restore();
    const cam = new THREE.PerspectiveCamera();
    cam.position.copy(far);
    updateCavity(cam, stateWith(), 0);
    const p: [number, number, number] = [0, 1.0, 0]; // far from the eyes
    expect(cavityFactor(0, p)).toBe(1); // skin surface
    expect(cavityFactor(0.01, p)).toBe(1); // outside the hull (e.g. cornea / eyeball front)
    expect(cavityFactor(-CAVITY.start, p)).toBeCloseTo(1, 9);
    let prev = 1;
    for (let d = 0.0005; d <= 0.05; d += 0.0005) {
      const f = cavityFactor(-d, p);
      expect(f).toBeLessThanOrEqual(prev + 1e-12); // monotonic, smooth
      expect(prev - f).toBeLessThan(0.12);
      prev = f;
    }
    // the canal / nostril / mouth walls: noticeably shadowed within a few mm, near-black by ~2 cm
    expect(cavityFactor(-0.003, p)).toBeGreaterThan(0.6);
    expect(cavityFactor(-0.006, p)).toBeLessThan(0.45);
    expect(cavityFactor(-0.012, p)).toBeLessThan(0.1);
    expect(cavityFactor(-0.024, p)).toBeCloseTo(CAVITY.residual, 6);
    expect(cavityFactor(-0.05, p)).toBeCloseTo(CAVITY.residual, 6);
  });

  it('only from outside with the skin visible and opaque', () => {
    restore();
    const cam = new THREE.PerspectiveCamera();
    cam.position.copy(far);
    const p: [number, number, number] = [0, 1.0, 0];
    const deep = (st: AppState, xray: number) => { updateCavity(cam, st, xray); return cavityFactor(-0.02, p); };
    expect(deep(stateWith(), 0)).toBeLessThan(0.05);
    expect(hullStrength(stateWith(), 0)).toBe(1);
    // skin hidden or X-ray: inner organs are seen directly
    expect(deep(stateWith({ body: false }), 0)).toBe(1);
    expect(deep(stateWith({ xray: true }), 1)).toBe(1);
    expect(deep(stateWith(), 0.5)).toBeGreaterThan(0.5); // X-ray fading in
    // fades out as the camera enters the body
    expect(deep(stateWith({ insideness: CAVITY.insideFade[1] }), 0)).toBe(1);
    expect(deep(stateWith({ insideness: 1 }), 0)).toBe(1);
    const mid = deep(stateWith({ insideness: (CAVITY.insideFade[0] + CAVITY.insideFade[1]) / 2 }), 0);
    expect(mid).toBeGreaterThan(0.2);
    expect(mid).toBeLessThan(0.8);
  });

  it('eye: the fundus seen through the pupil goes dark, iris / sclera / cornea keep their light', () => {
    restore();
    const cam = new THREE.PerspectiveCamera();
    cam.position.set(HEAD.eyeL[0], HEAD.eyeL[1], HEAD.eyeL[2] + 0.1);
    const st = stateWith();
    st.effectiveScale = 0.006;
    updateCavity(cam, st, 0);
    const c = HEAD.eyeL, R = HEAD.eyeRadius;
    const at = (dx: number, dy: number, dz: number): [number, number, number] => [c[0] + dx, c[1] + dy, c[2] + dz];
    // the eyeball's front lies outside the hull (aDepth > 0): only the eye term acts
    expect(cavityFactor(0.003, at(0, 0, R - 0.0003))).toBeCloseTo(1, 3); // iris / cornea front
    expect(cavityFactor(0.003, at(0, 0, R - 0.003))).toBeGreaterThan(0.85); // lens front
    expect(cavityFactor(0.003, at(0, 0, -R + 0.0012))).toBeLessThan(0.05); // retina at the back
    expect(cavityFactor(0.003, at(0, 0, 0))).toBeLessThan(0.3); // vitreous centre
    // the outside of the sclera (seen from the side / behind with the skin hidden) stays lit
    expect(cavityFactor(0.003, at(R + 0.0003, 0, -0.004))).toBe(1);
    expect(cavityFactor(0.003, at(0, 0, -R - 0.0003))).toBe(1);
    // the other eye works the same
    const d = HEAD.eyeR;
    expect(cavityFactor(0.003, [d[0], d[1], d[2] - R + 0.0012])).toBeLessThan(0.05);
    // camera inside the eyeball: no eye term (the endoscope lights it)
    cam.position.set(c[0], c[1], c[2]);
    updateCavity(cam, st, 0);
    expect(eyeStrength(0, cam.position, st.effectiveScale)).toBe(0);
    expect(cavityFactor(0.003, at(0, 0, -R + 0.0012))).toBe(1);
    // ...and no hull term either (the globe is a closed chamber, partly outside the hull)
    expect(CAVITY_UNIFORMS.uTsCavityS.value.y).toBe(0);
    expect(cavityFactor(-0.02, at(0, 0, -R + 0.0012))).toBe(1);
  });

  it('constants are live-tunable (copied into the uniforms every frame)', () => {
    restore();
    const cam = new THREE.PerspectiveCamera();
    cam.position.copy(far);
    CAVITY.residual = 1;
    updateCavity(cam, stateWith(), 0);
    expect(cavityFactor(-0.03, [0, 1, 0])).toBe(1);
    restore();
    updateCavity(cam, stateWith(), 0);
    expect(CAVITY_UNIFORMS.uTsCavity.value.x).toBe(CAVITY.start);
    expect(CAVITY_UNIFORMS.uTsCavity.value.y).toBe(CAVITY.aperture);
    expect(CAVITY_UNIFORMS.uTsCavityS.value.x).toBe(CAVITY.residual);
  });

  it('TissueMaterials.update drives the gating from state and the X-ray fade', () => {
    restore();
    const tm = new TissueMaterials(fakeAnatomy);
    const cam = new THREE.PerspectiveCamera();
    cam.position.copy(far);
    const st = stateWith();
    tm.update(cam, st, 0);
    expect(CAVITY_UNIFORMS.uTsCavityS.value.y).toBe(1);
    tm.setXray(true);
    let t = 0;
    for (let i = 0; i < 30; i++) tm.update(cam, st, (t += 1 / 60));
    expect(CAVITY_UNIFORMS.uTsCavityS.value.y).toBe(0);
    tm.setXray(false);
    for (let i = 0; i < 30; i++) tm.update(cam, st, (t += 1 / 60));
    expect(CAVITY_UNIFORMS.uTsCavityS.value.y).toBe(1);
    st.layers = { ...st.layers, body: false };
    tm.update(cam, st, (t += 1 / 60));
    expect(CAVITY_UNIFORMS.uTsCavityS.value.y).toBe(0);
  });
});

describe('glass membranes', () => {
  it('a depth-only twin shares the glass program; the glass layer runs the prepass once per frame', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    const g = tm.layers.glass as THREE.MeshPhysicalMaterial, d = tm.glassDepth;
    expect(d.colorWrite).toBe(false);
    expect(d.depthWrite).toBe(true);
    expect(d.transparent).toBe(false);
    expect(g.depthWrite).toBe(false);
    // same program: same key, defines, side, single pass
    expect(d.customProgramCacheKey()).toBe(g.customProgramCacheKey());
    expect(d.defines).toEqual(g.defines);
    expect(d.side).toBe(g.side);
    expect(g.forceSinglePass && d.forceSinglePass).toBe(true);
    expect(typeof g.onBeforeRender).toBe('function');

    // prepass over the transparent list: only glass items, once per frame, matrices set first
    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera();
    cam.position.set(0, 0, 1);
    cam.updateMatrixWorld();
    cam.matrixWorldInverse.copy(cam.matrixWorld).invert();
    const geo = new THREE.BufferGeometry();
    const a = new THREE.Mesh(geo, g), b = new THREE.Mesh(geo, g), o = new THREE.Mesh(geo, tm.layers.organs);
    for (const m of [a, b, o]) m.updateMatrixWorld();
    const drawn: [THREE.Object3D, THREE.Material][] = [];
    let frame = 7;
    const renderer = {
      info: { render: { get frame() { return frame; } } },
      renderLists: { get: () => ({ transparent: [a, o, b].map((m) => ({ object: m, geometry: geo, material: m.material, group: null })) }) },
      renderBufferDirect: (_c: unknown, _s: unknown, _g: unknown, mat: THREE.Material, obj: THREE.Object3D) => {
        drawn.push([obj, mat]);
        expect((obj as THREE.Mesh).modelViewMatrix.elements[14]).toBeCloseTo(-1, 9);
      },
    } as unknown as THREE.WebGLRenderer;
    const call = () => (g.onBeforeRender as unknown as (r: THREE.WebGLRenderer, s: THREE.Scene, c: THREE.Camera) => void)(renderer, scene, cam);
    call();
    call(); // second glass chunk of the same frame: no second prepass
    expect(drawn.map(([obj]) => obj)).toEqual([a, b]);
    expect(drawn.every(([, mat]) => mat === d)).toBe(true);
    expect(tm.prepassCount).toBe(2);
    frame++;
    call();
    expect(drawn.length).toBe(4);
  });

  it('glass shading: viewer-facing normals, faint relief, bounded opacity', () => {
    const sh = physicalShader();
    patchTissueShader(sh, {});
    expect(TS.TISSUE_VERT_MAIN).toContain('if ( dot( vNormal, mvPosition.xyz ) > 0.0 ) vNormal = - vNormal;');
    expect(TS.TISSUE_FRAG_NORMAL_FIX).toContain('if ( dot( normal, vViewPosition ) < 0.0 ) normal = - normal;');
    expect(TS.TISSUE_FRAG_NORMAL).toContain('tsAmp *= 0.08;');
    expect(TS.TISSUE_FRAG_ALPHA).toMatch(/clamp\( tsBase \+ 0\.5 \* tsGf \+ tsSpec, 0\.0, 0\.92 \)/);
    // the vertex-normal flip happens after three computed vNormal
    const v = resolveIncludes(sh.vertexShader);
    expect(v.indexOf('vNormal = normalize( transformedNormal );')).toBeLessThan(v.indexOf('vNormal = - vNormal;'));
  });
});

describe('endoscope auto-exposure', () => {
  const L0 = { ...LIGHT };
  function rig(s = 1e-3) {
    Object.assign(LIGHT, L0);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(70, 1.5, 0.001, 50);
    scene.add(camera);
    const state = new AppState();
    state.insideness = 1;
    state.headlamp = true;
    state.effectiveScale = s;
    const L = new Lighting(scene);
    return { camera, state, L, s };
  }
  /** Irradiance (lux-like) the lamp gives a wall at distance d. */
  const irr = (L: Lighting, d: number) => L.lamp.intensity / (d * d + LIGHT_SOFT.value);

  it('the nearest wall receives a constant irradiance; farther walls still fall off', () => {
    const { camera, state, L, s } = rig();
    const target = LIGHT.lampIrradiance * LIGHT.exposureTarget;
    for (const k of [1, 1.25, 2, 3, 6, 12]) {
      state.wallDist = k * s;
      for (let i = 0; i < 120; i++) L.update(camera, state, 1 / 30);
      expect(irr(L, k * s) / target).toBeCloseTo(1, 3);
      // the far end of a tube (3× farther) stays clearly darker
      expect(irr(L, 3 * k * s)).toBeLessThan(target * 0.2);
    }
    // closer than exposureMinWall (inside tissue: wallDist 0) counts as that close
    state.wallDist = 0;
    for (let i = 0; i < 120; i++) L.update(camera, state, 1 / 30);
    expect(irr(L, LIGHT.exposureMinWall * s) / target).toBeCloseTo(1, 3);
    L.dispose();
  });

  it('exposureFor is monotonic in the wall distance and clamped', () => {
    const s = 1e-4;
    let prev = 0;
    for (let k = 0; k < 40; k += 0.25) {
      const e = Lighting.exposureFor(k * s, s);
      expect(e).toBeGreaterThanOrEqual(prev);
      expect(e).toBeGreaterThanOrEqual(LIGHT.exposureMin);
      expect(e).toBeLessThanOrEqual(LIGHT.exposureMax);
      prev = e;
    }
    expect(Lighting.exposureFor(1e3 * s, s)).toBe(LIGHT.exposureMax);
    // "nothing measured" → the calibrated reference lamp
    expect(Lighting.exposureFor(10, s)).toBeCloseTo(LIGHT.exposureTarget, 12);
  });

  it('adapts smoothly (darkening faster than brightening) and snaps on teleports', () => {
    const { camera, state, L, s } = rig();
    state.wallDist = 3 * s;
    for (let i = 0; i < 120; i++) L.update(camera, state, 1 / 30);
    const e0 = L.exposure;
    // walls come 2× closer: darken within ~0.3 s, no jump in one frame
    state.wallDist = 1.5 * s;
    const eT = Lighting.exposureFor(1.5 * s, s);
    L.update(camera, state, 1 / 60);
    expect(L.exposure).toBeLessThan(e0);
    expect(L.exposure).toBeGreaterThan(eT * 1.5);
    for (let i = 0; i < 18; i++) L.update(camera, state, 1 / 60); // 0.3 s
    expect(Math.log(L.exposure / eT)).toBeLessThan(0.1 * Math.log(e0 / eT));
    // and back: brightening is slower
    state.wallDist = 3 * s;
    for (let i = 0; i < 18; i++) L.update(camera, state, 1 / 60);
    const up = Math.log(L.exposure / eT) / Math.log(e0 / eT);
    expect(up).toBeGreaterThan(0.4);
    expect(up).toBeLessThan(0.97);
    // teleport (jump of many observer sizes): the new exposure at once
    state.wallDist = 10 * s;
    camera.position.x += 100 * s;
    L.update(camera, state, 1 / 60);
    expect(L.exposure).toBeCloseTo(Lighting.exposureFor(10 * s, s), 12);
    // large scale step (auto-scale / scale keys): snaps as well
    state.effectiveScale = s / 10;
    state.wallDist = 2 * s / 10;
    L.update(camera, state, 1 / 60);
    expect(L.exposure).toBeCloseTo(Lighting.exposureFor(2 * s / 10, s / 10), 12);
    L.dispose();
  });

  it('meter statistics and correction', () => {
    const px = (vals: number[][]) => new Uint8Array(vals.flatMap((v) => [v[0], v[1], v[2], 255]));
    const dark = meterStats(px(Array.from({ length: 100 }, () => [20, 10, 10])));
    expect(dark.mean).toBeCloseTo(0.2126 * 20 + 0.7152 * 10 + 0.0722 * 10, 6);
    expect(dark.high).toBe(20);
    expect(dark.clipped).toBe(0);
    const hot = meterStats(px(Array.from({ length: 100 }, (_, i) => (i < 10 ? [255, 200, 200] : [120, 60, 60]))));
    expect(hot.clipped).toBeCloseTo(0.1, 9);
    expect(hot.high).toBe(255);
    // dark frame → brighten (bounded per step and overall); clipped highlights → darken
    expect(meterTarget(dark, 1)).toBeGreaterThan(1);
    expect(meterTarget(dark, 1)).toBeLessThanOrEqual(2);
    expect(meterTarget(dark, METER.max)).toBe(METER.max);
    expect(meterTarget(hot, 1)).toBeLessThan(1);
    expect(meterTarget(hot, METER.min)).toBe(METER.min);
    // on target → unchanged
    const ok = meterStats(px(Array.from({ length: 100 }, () => [METER.target, METER.target, METER.target])));
    expect(meterTarget(ok, 1.3)).toBeCloseTo(1.3, 2);
    // without WebGL2 the meter is neutral
    const m = new ExposureMeter(null);
    expect(m.update(1 / 30, true, false)).toBe(1);
    m.capture();
    expect(m.update(1 / 30, true, true)).toBe(1);
    m.dispose();
  });
});
