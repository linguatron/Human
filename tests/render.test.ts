import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { GLASS_NEAR, GLASS_WALL, TissueMaterials, bandsForQuality, glassNearRange, glassWallShare } from '../src/render/materials';
import { patchTissueShader } from '../src/render/tissueShader';
import * as TS from '../src/render/tissueShader';
import { LIGHT_PATCH_OK, LIGHTS_PARS_SCALE_FREE, LIGHT_SOFT, ChunkPatcher, DEPTH_PULL_REL, DEPTH_PULL_VESSELS, VERTEX_DEPTH_PULL } from '../src/render/shaderUtil';
import { Lighting, LIGHT } from '../src/render/lighting';
import { bakeNoiseSlice, bakeVessels, bandNoise, bandNoiseBaked, bandWeights2, bandWeights3, CAM_HI_GRID, detailLevel, noised, NOISE_G, NOISE_P, NOISE_R, NOISE_SIZE, NOISE_Z, sampleSlice, splitCoord, triplanarWeights, TRI_DROP } from '../src/render/precision';
import { BRAIN_TISSUES } from '../src/anatomy/modules/nervous/brain';
import { TISSUES, PATTERNS } from '../src/anatomy/tissues';
import { lampLobeRoughness, PATTERN_MAX_FEATURE, TISSUE_FRAG_PARS } from '../src/render/tissueShader';
import type { Anatomy } from '../src/anatomy/registry';
import { AppState, QUALITY } from '../src/app/state';
import { createMicroMaterial } from '../src/micro/microMaterials';
import { backLightFactor, CAVITY, CAVITY_UNIFORMS, CAVITY_VERT_MAIN, CAVITY_VERT_PARS, cavityFactor, eyeStrength, headEllipsoid, hullStrength, openTerm, updateCavity } from '../src/render/cavity';
import { LAMP_SPEC, LIGHT_SET, LIGHT_SETS, LIGHTS_BEGIN_SETS, LIGHTS_MAPS_SETS, setLightSet, wrapDirectionalDirect } from '../src/render/shaderUtil';
import { BAND_SKIP, skipWeight } from '../src/render/precision';
import { ExposureMeter, METER, meterStats, meterTarget } from '../src/render/exposureMeter';
import { XRAY_SKIN } from '../src/render/post';
import { HEAD as HEAD_P } from '../src/anatomy/landmarks';
import { landmarksS } from './lib/scan';

// (the head's landmarks in the runtime space: mapped to S in the scan test mode, as the app places the cavity
// lighting's eye centres and head ellipsoid; tests/lib/scan.ts)
const HEAD = landmarksS(HEAD_P, ['nostrilDir']);
/** The head ellipsoid of the back-light occlusion as the app places it (refitted to the mapped landmarks). */
const headEllipsoidS = (): ReturnType<typeof headEllipsoid> => headEllipsoid(HEAD);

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
    expect(declared(/vec3 clearcoatNormal = nonPerturbedNormal;/)).toBeLessThan(use('clearcoatNormal = normalize( nonPerturbedNormal'));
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

  it('glass near fade: ~1 size at rest, farther ahead while the camera flies, a teleport is not motion', () => {
    // «Слух»: the eardrum's cone and the round window flashed as the camera flew through them (materials.ts GLASS_NEAR)
    expect(TS.TISSUE_FRAG_ALPHA).toContain('smoothstep( uTsGlassNear.x, uTsGlassNear.y, length( vViewPosition ) / max( uTsScale, 1e-9 ) )');
    expect(TISSUE_FRAG_PARS).toContain('uniform vec2 uTsGlassNear;');
    expect(glassNearRange(0)).toEqual([GLASS_NEAR.from, GLASS_NEAR.to]);
    expect(glassNearRange(NaN)).toEqual([GLASS_NEAR.from, GLASS_NEAR.to]);
    expect(glassNearRange(-3)).toEqual([GLASS_NEAR.from, GLASS_NEAR.to]);
    const [a2, b2] = glassNearRange(2);
    expect(b2).toBeGreaterThan(3.5);
    expect(a2).toBeGreaterThan(1);
    expect(glassNearRange(50)).toEqual(glassNearRange(GLASS_NEAR.maxSpeed));

    const tm = new TissueMaterials(fakeAnatomy);
    const state = new AppState();
    state.effectiveScale = 0.001;
    const cam = new THREE.PerspectiveCamera();
    const sh = physicalShader();
    tm.layers.glass.onBeforeCompile(sh as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    const near = sh.uniforms.uTsGlassNear.value as THREE.Vector2;
    const dt = 1 / 60;
    let t = 0;
    cam.position.set(0.05, 1.6, 0.01);
    tm.update(cam, state, t);
    expect(near.y).toBeCloseTo(GLASS_NEAR.to, 9);
    // a jump of 30 cm (a teleport) leaves it at rest
    cam.position.x += 0.3; cam.updateMatrixWorld();
    tm.update(cam, state, (t += dt));
    expect(near.y).toBeCloseTo(GLASS_NEAR.to, 9);
    // 2 sizes / s for 2 s: the fade reaches far ahead
    for (let i = 0; i < 120; i++) { cam.position.x -= 2 * 0.001 * dt; cam.updateMatrixWorld(); tm.update(cam, state, (t += dt)); }
    expect(near.y).toBeGreaterThan(glassNearRange(2)[1] - 0.05);
    expect(near.x).toBeGreaterThan(glassNearRange(2)[0] - 0.05);
    // holding still: back to the rest range within ~2 s
    for (let i = 0; i < 120; i++) tm.update(cam, state, (t += dt));
    expect(near.y).toBeLessThan(GLASS_NEAR.to + 0.05);
  });

  it('glass fades while the camera crosses a glass surface (the cornea and the lens in «Глаз»)', () => {
    // «Глаз» 0:38.4 / 1:08.7: through the cornea and between the lens layers a pale veil filled the frame in one frame
    expect(TS.TISSUE_FRAG_ALPHA).toContain('diffuseColor.a *= uTsGlassWall;');
    expect(TISSUE_FRAG_PARS).toContain('uniform float uTsGlassWall;');
    const s = 0.001;
    expect(glassWallShare(Infinity, s)).toBe(1); // no glass layer / far from glass: as before
    expect(glassWallShare(NaN, s)).toBe(1);
    expect(glassWallShare(0, s)).toBe(0); // on the surface: glass is not drawn
    expect(glassWallShare(1e-9, s)).toBeLessThan(1e-5);
    expect(glassWallShare(GLASS_WALL.dist * s, s)).toBe(1);
    expect(glassWallShare(0.75 * s, s)).toBe(1); // the pupil stop, 0.75 sizes deep: as before
    const steps = Array.from({ length: 21 }, (_, i) => glassWallShare((i / 20) * GLASS_WALL.dist * s, s));
    for (let i = 1; i < steps.length; i++) {
      expect(steps[i]).toBeGreaterThanOrEqual(steps[i - 1]);
      expect(steps[i] - steps[i - 1]).toBeLessThan(0.08); // no step: ≤ 8 % per 1/20 of the distance
    }

    const tm = new TissueMaterials(fakeAnatomy);
    const state = new AppState();
    state.effectiveScale = s;
    const cam = new THREE.PerspectiveCamera();
    const sh = physicalShader();
    tm.layers.glass.onBeforeCompile(sh as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    tm.update(cam, state, 0);
    expect(state.glassDist).toBe(Infinity);
    expect(sh.uniforms.uTsGlassWall.value).toBe(1);
    state.glassDist = 0.25 * GLASS_WALL.dist * s;
    tm.update(cam, state, 1 / 60);
    expect(sh.uniforms.uTsGlassWall.value).toBeGreaterThan(0.1);
    expect(sh.uniforms.uTsGlassWall.value).toBeLessThan(0.3);
    state.glassDist = 2 * s;
    tm.update(cam, state, 2 / 60);
    expect(sh.uniforms.uTsGlassWall.value).toBe(1);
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
    expect(body.version).toBeGreaterThan(v0);
    let t = 0;
    const fade = () => { for (let i = 0; i < 30; i++) tm.update(cam, state, (t += 1 / 60)); };
    fade();
    expect(tm.xray).toBe(1);
    tm.setXray(false);
    expect(body.transparent).toBe(true); // still fading out
    expect(body.depthWrite).toBe(false);
    fade();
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

  it('studio frame turns at once with a teleport, smoothly with an ordinary turn', () => {
    const { camera, state, L } = rig();
    camera.position.set(0, 1, 3);
    camera.lookAt(0, 1, 0);
    settle(L, camera, state);
    // an ordinary quarter turn: the lights lag behind
    camera.lookAt(-3, 1, 3);
    L.update(camera, state, 1 / 60);
    expect(Math.abs(L.yaw)).toBeLessThan(0.2);
    settle(L, camera, state);
    expect(L.yaw).toBeCloseTo(Math.PI / 2, 2);
    // a teleport that turns the view: in place on the very first frame
    camera.lookAt(0, 1, 0);
    L.viewJumped();
    L.update(camera, state, 1 / 60);
    expect(L.yaw).toBeCloseTo(0, 6);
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

  it('the vessels lie a few micrometres in front of the heart they share a surface with (aortic root)', () => {
    const tm = new TissueMaterials({ tissues: TISSUES, pois: [{ id: 'cardio_aortic_valve', look: [0, 0, 0] }, { id: 'cardio_tour_aortic_root', pos: [0, 0.03, 0] }] } as unknown as Anatomy);
    const pull = (m: THREE.Material): number => {
      const sh = physicalShader();
      m.onBeforeCompile(sh as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
      const vs = resolveIncludes(sh.vertexShader);
      expect(vs.indexOf('uniform float uTsPull;')).toBeGreaterThan(-1);
      expect(vs.indexOf(VERTEX_DEPTH_PULL)).toBeGreaterThan(vs.indexOf(VLD));
      expect(vs.indexOf('vTsRel = (')).toBeGreaterThan(-1);
      expect(vs.indexOf('vTsRel = (')).toBeLessThan(vs.indexOf(VERTEX_DEPTH_PULL));
      return sh.uniforms.uTsPull.value as number;
    };
    for (const [id, m] of Object.entries(tm.layers)) {
      expect(pull(m), id).toBe(id === 'vessels' ? DEPTH_PULL_VESSELS : 0);
      if (m.userData.fiberTwin) expect(pull(m.userData.fiberTwin), `${id}+fibers`).toBe(id === 'vessels' ? DEPTH_PULL_VESSELS : 0);
    }
    // the pull in metres, read back from the clip depth: the shader's formula, in float32
    const f = Math.fround, FC = 2 / Math.log2(61);
    for (const w of [1e-4, 0.003, 0.008, 0.05, 1]) {
      const z = (Math.log2(1 + w) * FC - 1) * w;
      const p = Math.min(DEPTH_PULL_VESSELS, DEPTH_PULL_REL * w);
      const z2 = z - (p * 1.442695 / (1 + w)) * FC * w;
      const w2 = 2 ** ((z2 / w + 1) / FC) - 1;
      expect((w - w2) / p).toBeCloseTo(1, 1);
      // never more than 0.4 % of the distance, always resolved by the 32-bit float depth buffer
      expect(w - w2).toBeLessThanOrEqual(DEPTH_PULL_REL * w * 1.01);
      expect(f((z2 / w + 1) / 2)).toBeLessThan(f((z / w + 1) / 2));
    }
  });

  it('the pull is tied to the aortic valve of the anatomy; none without its POIs', () => {
    const pois = [{ id: 'cardio_aortic_valve', look: [1, 2, 3] }, { id: 'cardio_tour_aortic_root', pos: [1, 2.03, 3] }];
    const tm = new TissueMaterials({ tissues: TISSUES, pois } as unknown as Anatomy);
    const sh = physicalShader();
    tm.layers.vessels.onBeforeCompile(sh as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    expect((sh.uniforms.uTsRootC.value as THREE.Vector3).toArray()).toEqual([1, 2, 3]);
    expect((sh.uniforms.uTsRootN.value as THREE.Vector3).distanceTo(new THREE.Vector3(0, 1, 0))).toBeLessThan(1e-9);
    const bare = physicalShader();
    new TissueMaterials(fakeAnatomy).layers.vessels.onBeforeCompile(bare as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    expect(bare.uniforms.uTsPull.value).toBe(0);
    expect(bare.uniforms.uTsRootC.value).toBeInstanceOf(THREE.Vector3);
    // GLSL float literals only
    for (const m of VERTEX_DEPTH_PULL.matchAll(/smoothstep\( ([-\d.]+), ([-\d.]+),/g)) for (const x of [m[1], m[2]]) expect(x).toMatch(/^-?\d+\.\d+$/);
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

describe('X-ray fade of the body', () => {
  it('blends only the nearest surface while fading: a depth prepass once per frame, not in the full X-ray or opaque', () => {
    const tm = new TissueMaterials(fakeAnatomy), body = tm.layers.body as THREE.MeshPhysicalMaterial, skin = tm.createSkin();
    const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(), geo = new THREE.BufferGeometry(), state = new AppState();
    const objs = [body, tm.layers.glass, body, skin].map((m) => new THREE.Mesh(geo, m));
    const drawn: [THREE.Object3D, THREE.Side][] = [];
    let frame = 1, t = 0;
    const renderer = {
      info: { render: { get frame() { return frame; } } },
      renderLists: { get: () => ({ transparent: objs.map((m) => ({ object: m, geometry: geo, material: m.material, group: null })) }) },
      renderBufferDirect: (_c: unknown, _s: unknown, _g: unknown, mat: THREE.Material, obj: THREE.Object3D) => {
        expect([mat.colorWrite, mat.depthWrite]).toEqual([false, true]);
        drawn.push([obj, mat.side]);
      },
    } as unknown as THREE.WebGLRenderer;
    const draw = (m: THREE.Material) => {
      drawn.length = 0;
      const f = m.onBeforeRender as unknown as (r: THREE.WebGLRenderer, s: THREE.Scene, c: THREE.Camera) => void;
      for (let i = 0; i < 2; i++) f.call(m, renderer, scene, cam); // (two chunks of the frame)
      frame++;
      return drawn.slice();
    };
    const step = (n: number) => { for (let i = 0; i < n; i++) tm.update(cam, state, (t += 1 / 60)); };
    step(1);
    expect(draw(body)).toEqual([]); // opaque
    tm.setXray(true);
    step(8);
    expect(tm.xray).toBeGreaterThan(0.2);
    const both = [[objs[0], THREE.BackSide], [objs[2], THREE.BackSide], [objs[0], THREE.FrontSide], [objs[2], THREE.FrontSide]];
    expect(draw(body)).toEqual(both);
    expect(draw(skin)).toEqual([[objs[3], THREE.FrontSide]]);
    expect([body.side, body.colorWrite, body.depthWrite, skin.colorWrite, skin.depthWrite]).toEqual([THREE.DoubleSide, true, false, true, false]);
    step(60);
    expect(draw(body)).toEqual([]); // the full X-ray shows every wall
    tm.setXray(false);
    step(1);
    expect(tm.xray).toBeGreaterThan(XRAY_SKIN);
    expect(draw(skin)).toEqual([]); // the finishing passes still see the organs (post.ts XRAY_SKIN)
    expect(draw(body)).toEqual(both); // … and the far walls inside the body do not jump in
    step(10);
    expect(tm.xray).toBeLessThan(XRAY_SKIN);
    expect(draw(body)).toEqual(both);
    step(60);
    expect(draw(body)).toEqual([]);
    tm.dispose();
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
    // a red pixel reads brighter than its luma (METER.vivid), a grey one exactly as bright
    const luma = 0.2126 * 20 + 0.7152 * 10 + 0.0722 * 10;
    expect(dark.mean).toBeCloseTo(luma + METER.vivid * (20 - 1.6 * luma), 6);
    expect(meterStats(px(Array.from({ length: 100 }, () => [90, 90, 90]))).mean).toBeCloseTo(90, 6);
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

describe('openings by orientation (aOpen)', () => {
  const C0 = { ...CAVITY };
  const restore = () => Object.assign(CAVITY, C0);
  const far = new THREE.Vector3(0, 1.6, 2);
  const p: [number, number, number] = [0, 1.0, 0]; // far from the eyes
  function outside(): AppState {
    const st = new AppState();
    st.insideness = 0;
    return st;
  }
  const cam = new THREE.PerspectiveCamera();
  cam.position.copy(far);

  it('decodes the attribute: absent (0) and unknown (exactly 2) have no effect', () => {
    restore();
    updateCavity(cam, outside(), 0);
    const d = 0.004;
    expect(openTerm(0, d)).toBe(1); // attribute missing: WebGL default 0
    expect(openTerm(0.3, d)).toBe(1);
    expect(openTerm(2, d)).toBe(1); // direction unknown (depth at the cap, degenerate gradient)
    expect(openTerm(3, d)).toBe(1); // facing out like the skin
    // facing into the body (the floor of a nostril seen from outside): outside light is cut
    expect(openTerm(1, d)).toBeCloseTo(1 - CAVITY.openStrength, 9);
    // monotonic in n·g, continuous through the "unknown" value
    let prev = 0;
    for (let c = -1; c <= 1.0001; c += 0.05) {
      const f = openTerm(2 + c + (Math.abs(c) < 1e-9 ? 1e-6 : 0), d);
      expect(f).toBeGreaterThanOrEqual(prev - 1e-12);
      prev = f;
    }
    expect(Math.abs(openTerm(2.000001, d) - openTerm(1.999999, d))).toBeLessThan(1e-4);
  });

  it('fades in with the depth: skin and rims untouched, full effect a few mm deep', () => {
    restore();
    updateCavity(cam, outside(), 0);
    expect(openTerm(1, 0)).toBe(1);
    expect(openTerm(1, CAVITY.openDepth[0])).toBe(1);
    expect(openTerm(1, CAVITY.openDepth[1])).toBeCloseTo(1 - CAVITY.openStrength, 9);
    // a nostril floor 2 mm deep facing up into the nose: dark; the same depth facing out: as before
    const floor = cavityFactor(-0.002, p, CAVITY_UNIFORMS, 1.05);
    const roof = cavityFactor(-0.002, p, CAVITY_UNIFORMS, 2.95);
    expect(roof).toBeCloseTo(cavityFactor(-0.002, p), 9);
    expect(floor).toBeLessThan(0.35 * roof);
    // skin (depth 0) facing anywhere is untouched
    expect(cavityFactor(0, p, CAVITY_UNIFORMS, 1)).toBe(1);
  });

  it('is gated like the depth term (outside, skin visible, no X-ray)', () => {
    restore();
    const dark = (st: AppState, xray: number) => { updateCavity(cam, st, xray); return cavityFactor(-0.002, p, CAVITY_UNIFORMS, 1); };
    expect(dark(outside(), 0)).toBeLessThan(0.3);
    const inside = outside(); inside.insideness = 1;
    expect(dark(inside, 0)).toBe(1);
    const noSkin = outside(); noSkin.layers = { ...noSkin.layers, body: false };
    expect(dark(noSkin, 0)).toBe(1);
    expect(dark(outside(), 1)).toBe(1);
  });

  it('the vertex shader decodes it the same way (attribute, unknown value, depth gate)', () => {
    restore();
    const sh = physicalShader();
    patchTissueShader(sh, {});
    expect(sh.vertexShader).toContain('attribute float aOpen;');
    expect(CAVITY_VERT_PARS).toContain('if ( o < 0.5 || o == 2.0 ) return 1.0;');
    expect(CAVITY_VERT_MAIN).toContain('tsCavityTerm( tsD, uTsCavity ) * tsOpenTerm( aOpen, tsD )');
    // only inside the uniform-gated hull term (free inside the body)
    const m = CAVITY_VERT_MAIN;
    expect(m.indexOf('if ( uTsCavityS.y > 0.0 )')).toBeLessThan(m.indexOf('tsOpenTerm'));
    expect(sh.uniforms.uTsOpen).toBe(CAVITY_UNIFORMS.uTsOpen);
    expect(sh.uniforms.uTsOpenK).toBe(CAVITY_UNIFORMS.uTsOpenK);
    // micro instances have no aOpen: WebGL reads 0 → no effect
    const lib = THREE.ShaderLib.standard;
    const ms = { vertexShader: lib.vertexShader, fragmentShader: lib.fragmentShader, uniforms: THREE.UniformsUtils.clone(lib.uniforms) as Record<string, { value: unknown }> };
    createMicroMaterial(true).onBeforeCompile(ms as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    expect(ms.vertexShader).toContain('attribute float aOpen;');
    // constants are live-tunable
    CAVITY.openStrength = 0;
    updateCavity(cam, outside(), 0);
    expect(openTerm(1, 0.01)).toBe(1);
    restore();
    updateCavity(cam, outside(), 0);
    expect(CAVITY_UNIFORMS.uTsOpen.value.toArray()).toEqual([CAVITY.openLo, CAVITY.openHi, CAVITY.openDepth[0], CAVITY.openDepth[1]]);
  });
});

describe('GPU cost: light sets and band skipping', () => {
  it('compiles inactive lights out (TS_LIGHTS) — patterns found in three r187', () => {
    expect(LIGHTS_BEGIN_SETS).not.toBeNull();
    expect(LIGHTS_MAPS_SETS).not.toBeNull();
    const sh = physicalShader();
    const missing = patchTissueShader(sh, {});
    expect(missing).toEqual([]);
    const f = resolveIncludes(sh.fragmentShader);
    expect(f).toContain('#if ( NUM_DIR_LIGHTS > 0 ) && defined( RE_Direct ) && TS_LIGHTS != 2');
    expect(f).toContain('#if ( NUM_HEMI_LIGHTS > 0 ) && TS_LIGHTS != 2');
    expect(f).toContain('#if ( NUM_POINT_LIGHTS > 0 ) && defined( RE_Direct ) && TS_LIGHTS != 1');
    expect(f).toContain('#if ( NUM_SPOT_LIGHTS > 0 ) && defined( RE_Direct ) && TS_LIGHTS != 1');
    expect(f).toContain('#if defined( USE_ENVMAP ) && defined( RE_IndirectSpecular ) && TS_LIGHTS != 2');
    expect(f).toContain('#if defined( USE_ENVMAP ) && defined( ENVMAP_TYPE_PMREM ) && TS_LIGHTS != 2');
    // nothing else of the chunks changed
    const strip = (x: string) => x.replace(/ && TS_LIGHTS != \d/g, '').replace('#ifndef TS_LIGHTS\n#define TS_LIGHTS 0\n#endif\n', '');
    expect(strip(LIGHTS_BEGIN_SETS!)).toBe(THREE.ShaderChunk.lights_fragment_begin);
    expect(strip(LIGHTS_MAPS_SETS!)).toBe(THREE.ShaderChunk.lights_fragment_maps);
    expect(balanced(f)).toBe(true);
  });

  it('Lighting picks the set by the blend; materials follow it (program key, no other change)', () => {
    expect(Lighting.lightSetFor(0, 1)).toBe(LIGHT_SETS.STUDIO);
    expect(Lighting.lightSetFor(1, 1)).toBe(LIGHT_SETS.LAMP);
    expect(Lighting.lightSetFor(1, 0)).toBe(LIGHT_SETS.LAMP); // headlamp off: ambient only
    expect(Lighting.lightSetFor(0.5, 1)).toBe(LIGHT_SETS.ALL);
    expect(Lighting.lightSetFor(1 - LIGHT.setEps * 2, 1)).toBe(LIGHT_SETS.ALL);
    expect(Lighting.lightSetFor(LIGHT.setEps * 2, 1)).toBe(LIGHT_SETS.ALL);
    expect(Lighting.lightSetFor(0.5, 0)).toBe(LIGHT_SETS.STUDIO);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(70, 1.5, 0.001, 50);
    scene.add(camera);
    const state = new AppState();
    const L = new Lighting(scene);
    const tm = new TissueMaterials(fakeAnatomy);
    const frame = () => { tm.update(camera, state, 0); L.update(camera, state, 1 / 30); };
    state.insideness = 0;
    for (let i = 0; i < 60; i++) frame();
    expect(LIGHT_SET.value).toBe(LIGHT_SETS.STUDIO);
    // applied at once (before the frame is drawn), not one frame late
    expect(tm.compiledLightSet).toBe(LIGHT_SETS.STUDIO);
    const m = tm.layers.organs as THREE.MeshPhysicalMaterial;
    expect(m.defines!.TS_LIGHTS).toBe(LIGHT_SETS.STUDIO);
    const keyOut = m.customProgramCacheKey();
    // fly in: all lights during the crossfade, then the lamp set; the studio lights are ≤ setEps then
    state.insideness = 1;
    const seen = new Set<number>();
    for (let i = 0; i < 200; i++) {
      frame();
      seen.add(tm.compiledLightSet);
      if (tm.compiledLightSet === LIGHT_SETS.LAMP) expect(L.key.intensity).toBeLessThanOrEqual(LIGHT.key * LIGHT.setEps * 1.0001);
      if (tm.compiledLightSet === LIGHT_SETS.STUDIO) expect(L.lamp.intensity).toBe(0);
    }
    expect([...seen].sort()).toEqual([LIGHT_SETS.ALL, LIGHT_SETS.LAMP].sort());
    expect(tm.compiledLightSet).toBe(LIGHT_SETS.LAMP);
    expect(m.customProgramCacheKey()).not.toBe(keyOut);
    // the glass depth twin follows (same program as the glass layer)
    expect(tm.glassDepth.defines).toEqual((tm.layers.glass as THREE.MeshPhysicalMaterial).defines);
    expect(tm.glassDepth.customProgramCacheKey()).toBe((tm.layers.glass as THREE.MeshPhysicalMaterial).customProgramCacheKey());
    // the scene's light set never changes (no recompiles of other materials)
    expect(scene.children.filter((o) => (o as THREE.Light).isLight).length).toBe(4);
    L.dispose();
    tm.dispose();
    setLightSet(LIGHT_SETS.ALL);
  });

  it('band skipping: continuous, drops bands with tiny weights, ~40 % of fragments save one band', () => {
    expect(skipWeight(0)).toBe(0);
    expect(skipWeight(BAND_SKIP[0])).toBe(0);
    expect(skipWeight(BAND_SKIP[1])).toBeCloseTo(BAND_SKIP[1], 12);
    expect(skipWeight(0.5)).toBe(0.5);
    let prev = 0;
    for (let w = 0; w <= 0.7; w += 0.001) {
      const x = skipWeight(w);
      expect(x).toBeGreaterThanOrEqual(prev - 1e-12);
      expect(Math.abs(x - prev)).toBeLessThan(0.004);
      prev = x;
    }
    let skipped = 0, n = 0, minSum = 1;
    for (let fr = 0; fr < 1; fr += 0.001, n++) {
      const w = bandWeights3(fr).map(skipWeight);
      if (w.some((x) => x === 0)) skipped++;
      minSum = Math.min(minSum, w[0] + w[1] + w[2]);
    }
    expect(skipped / n).toBeGreaterThan(0.35);
    expect(skipped / n).toBeLessThan(0.5);
    expect(minSum).toBeGreaterThan(0.92); // the relief amplitude dips by < 8 %
    // compiled into the shader
    expect(TISSUE_FRAG_PARS).toContain(`const vec2 TS_WFADE = vec2( ${BAND_SKIP[0].toFixed(3)}, ${BAND_SKIP[1].toFixed(3)} );`);
    expect(TS.TISSUE_FRAG_NORMAL).toContain('tsW *= smoothstep( TS_WFADE.x, TS_WFADE.y, tsW );');
  });

  it('pre-compiling the variants is a no-op without a renderer (tests, lab)', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    const cam = new THREE.PerspectiveCamera();
    const st = new AppState();
    for (let i = 0; i < 5; i++) tm.update(cam, st, i / 30);
    const m = tm.layers.skeleton as THREE.MeshPhysicalMaterial;
    expect(m.defines!.TS_LIGHTS).toBe(tm.compiledLightSet);
    tm.dispose();
  });
});

describe('eye interior lighting and exposure warm-up', () => {
  const L0 = { ...LIGHT };
  const M0 = { ...METER };
  function rig(s = 0.0015) {
    Object.assign(LIGHT, L0);
    Object.assign(METER, M0);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(70, 1.5, 0.001, 50);
    scene.add(camera);
    const state = new AppState();
    state.headlamp = true;
    state.effectiveScale = s;
    const L = new Lighting(scene);
    return { camera, state, L, s };
  }

  it('inside an eyeball the endoscope lamp takes over although insideness is only ~0.3', () => {
    const { camera, state, L, s } = rig();
    const c = HEAD.eyeL;
    camera.position.set(c[0] + 0.0005, c[1] + 0.0006, c[2] - 0.0025); // in the vitreous
    state.insideness = 0.33;
    expect(Lighting.insideFor(0.33, camera.position, s)).toBe(1);
    for (let i = 0; i < 90; i++) L.update(camera, state, 1 / 30);
    expect(L.inside).toBe(1);
    expect(L.key.intensity).toBe(0);
    expect(L.hemi.intensity).toBe(0);
    expect(L.lamp.intensity).toBeGreaterThan(0);
    expect(LIGHT_SET.value).toBe(LIGHT_SETS.LAMP);
    // in front of the face, a few observer sizes off the cornea: insideness as before
    camera.position.set(c[0], c[1], c[2] + HEAD.eyeRadius + 0.0025 + 3 * s);
    expect(Lighting.insideFor(0, camera.position, s)).toBe(0);
    expect(Lighting.insideFor(0.4, camera.position, s)).toBe(0.4);
    // the anterior chamber (in front of the lens) stays lit through the cornea: studio light
    const apex = c[2] + HEAD.eyeRadius + CAVITY.eyeApex;
    expect(Lighting.insideFor(0, new THREE.Vector3(c[0] + 0.001, c[1], apex - 0.0025), s)).toBe(0);
    // behind the lens the lamp takes over, smoothly along the optical axis
    let prev = 0;
    for (let d = 0; d <= 0.012; d += 0.0005) {
      const v = Lighting.insideFor(0, new THREE.Vector3(c[0], c[1], apex - d), s);
      expect(v).toBeGreaterThanOrEqual(prev - 1e-12);
      expect(v - prev).toBeLessThan(0.3);
      prev = v;
    }
    expect(prev).toBe(1);
    // the side of the globe (skin hidden, entering through the sclera): a smooth radial handover
    const side = new THREE.Vector3(c[0] + HEAD.eyeRadius + CAVITY.eyeApex + 0.5 * s, c[1], c[2]);
    const v = Lighting.insideFor(0, side, s);
    expect(v).toBeGreaterThan(0.1);
    expect(v).toBeLessThan(0.9);
    L.dispose();
    setLightSet(LIGHT_SETS.ALL);
  });

  it('after a teleport the studio ↔ lamp blend follows insideness without the extra lag', () => {
    const { camera, state, L, s } = rig();
    state.insideness = 0;
    camera.position.set(0, 1.6, 1);
    for (let i = 0; i < 60; i++) L.update(camera, state, 1 / 30);
    expect(L.inside).toBe(0);
    // jump into the nose; App's insideness itself converges at ~12/s
    camera.position.set(0.008, 1.605, 0.08);
    let ins = 0;
    const trace: number[] = [];
    for (let i = 0; i < 12; i++) {
      ins += (1 - ins) * (1 - Math.exp(-12 / 30));
      state.insideness = ins;
      L.update(camera, state, 1 / 30);
      trace.push(L.inside);
      if (i < 10) camera.position.x += s * 0.01; // hovering, no new jump
    }
    expect(trace[0]).toBeCloseTo(1 - Math.exp(-12 / 30), 6); // no extra smoothing on top
    expect(trace[8]).toBeGreaterThan(0.95); // 0.3 s after the jump (the fade-in lasts 0.25 s)
    // without a jump the blend is smoothed as before (crossing the skin while flying)
    state.insideness = 0;
    for (let i = 0; i < 60; i++) L.update(camera, state, 1 / 30);
    state.insideness = 1;
    L.update(camera, state, 1 / 30);
    expect(L.inside).toBeLessThan(0.3);
    L.dispose();
    setLightSet(LIGHT_SETS.ALL);
  });

  it('meter: large errors and the first measurements after a jump adapt fast', () => {
    // a meter with a fake WebGL2 context whose readback returns a chosen frame brightness
    let level = 88;
    const gl = {
      PIXEL_PACK_BUFFER: 1, STREAM_READ: 2, RGBA: 3, UNSIGNED_BYTE: 4, SYNC_GPU_COMMANDS_COMPLETE: 5, SYNC_STATUS: 6, SIGNALED: 7,
      drawingBufferWidth: 8, drawingBufferHeight: 8,
      isContextLost: () => false, isBuffer: () => true, createBuffer: () => ({}), deleteBuffer: () => {}, bindBuffer: () => {},
      bufferData: () => {}, readPixels: () => {}, fenceSync: () => ({}), deleteSync: () => {}, getSyncParameter: () => 7,
      getBufferSubData: (_t: number, _o: number, dst: Uint8Array) => { for (let i = 0; i < dst.length; i += 4) { dst[i] = dst[i + 1] = dst[i + 2] = Math.min(255, Math.round(level)); dst[i + 3] = 255; } },
    } as unknown as WebGL2RenderingContext;
    Object.assign(METER, M0);
    const m = new ExposureMeter(gl);
    const step = (active: boolean, snap = false) => { const c = m.update(1 / 30, active, snap); m.capture(); return c; };
    // the frame's brightness follows the correction (like a real render)
    const run = (n: number, base: number) => { for (let i = 0; i < n; i++) { level = base * m.correction; step(true); } };
    run(200, 88);
    expect(m.correction).toBeCloseTo(1, 1);
    // the scene got 6× darker at once (coarse LOD replaced by the real walls): recovered within ~1 s
    run(30, 88 / 6);
    expect(m.correction).toBeGreaterThan(2.4);
    run(200, 88);
    // a short swing (a glint sweeping past, one or two measurements): no step of the whole frame in 0.1 s
    const c0 = m.correction;
    let peak = c0;
    for (let i = 0; i < 6; i++) { level = (88 / 3) * m.correction; step(true); peak = Math.max(peak, m.correction); }
    for (let i = 0; i < 30; i++) { level = 88 * m.correction; step(true); peak = Math.max(peak, m.correction); }
    expect(peak / c0).toBeLessThan(1.35);
    // a jump while the lamp is still fading in: the fast window waits for the meter to be active
    step(false, true);
    for (let i = 0; i < 30; i++) step(false);
    expect(m['fast']).toBeCloseTo(METER.fastFor, 9);
    m.dispose();
  });
});

describe('back-light occlusion by the head (rim light on inner contours)', () => {
  const C0 = { ...CAVITY, backView: [...CAVITY.backView], backMacro: [...CAVITY.backMacro], headFade: [...CAVITY.headFade] };
  const restore = () => Object.assign(CAVITY, C0, { backView: [...C0.backView], backMacro: [...C0.backMacro], headFade: [...C0.headFade] });
  const n = (v: [number, number, number]): [number, number, number] => { const l = Math.hypot(...v); return [v[0] / l, v[1] / l, v[2] / l]; };
  // studio directions (environment.ts STUDIO_DIRS) for a camera looking at the face from the front (-Z)
  const RIM = n([0.5, 0.55, -0.85]);
  const KEY = n([-0.55, 0.72, 0.62]);
  const V: [number, number, number] = [0, 0, 1];
  const cam = new THREE.PerspectiveCamera();
  cam.position.set(0, 1.6, 0.6);
  const st = (f: (s: AppState) => void = () => {}) => { const s = new AppState(); s.insideness = 0; f(s); return s; };

  it('cuts a light from behind on the face (inner contours), keeps the silhouette, the key light and the body', () => {
    restore();
    updateCavity(cam, st(), 0);
    const ala: [number, number, number] = [HEAD.nostrilL[0] + 0.011, HEAD.nostrilL[1] + 0.004, HEAD.nostrilL[2] - 0.004];
    expect(backLightFactor(ala, RIM, V)).toBeLessThan(0.1);
    // lips, lid margins, the front of the ear: the head is between them and the rim light
    expect(backLightFactor(HEAD.mouthCornerL, RIM, V)).toBeLessThan(0.1);
    expect(backLightFactor([HEAD.eyeL[0], HEAD.eyeL[1] + 0.01, HEAD.eyeL[2] + 0.01], RIM, V)).toBeLessThan(0.1);
    // the side of the head facing the light (silhouette seen from the front) keeps its rim light
    const E = headEllipsoidS();
    expect(backLightFactor([E.c[0] + E.r[0], E.c[1] + 0.02, E.c[2]], RIM, V)).toBe(1);
    expect(backLightFactor([E.c[0], E.c[1] + E.r[1], E.c[2] - 0.02], RIM, V)).toBe(1);
    // the far side (away from the rim light) loses it: the head is in the way
    expect(backLightFactor([E.c[0] - E.r[0], E.c[1] - 0.02, E.c[2] - 0.02], RIM, V)).toBeLessThan(0.1);
    // lights from the front (key) are never touched; points away from the head neither
    for (const p of [ala, HEAD.mouthCornerL, HEAD.noseTip, HEAD.chin]) expect(backLightFactor(p, KEY, V)).toBe(1);
    expect(backLightFactor([0.18, 1.45, 0.0], RIM, V)).toBe(1); // shoulder
    expect(backLightFactor([0.05, 1.47, -0.04], RIM, V)).toBe(1); // side of the neck (its own silhouette)
    expect(backLightFactor([0, 1.2, 0.12], RIM, V)).toBe(1); // trunk
    // every face feature (nose tip, chin) lies inside the full-strength zone
    for (const p of [HEAD.noseTip, HEAD.chin, HEAD.auricleL]) {
      const e = [(p[0] - E.c[0]) / E.r[0], (p[1] - E.c[1]) / E.r[1], (p[2] - E.c[2]) / E.r[2]];
      expect(Math.hypot(e[0], e[1], e[2])).toBeLessThan(CAVITY.headFade[0]);
    }
  });

  it('is gated like the hull term (outside, skin visible, no X-ray) and live-tunable', () => {
    restore();
    const p = HEAD.mouthCornerL;
    updateCavity(cam, st((s) => { s.insideness = 1; }), 0);
    expect(backLightFactor(p, RIM, V)).toBe(1);
    updateCavity(cam, st((s) => { s.layers = { ...s.layers, body: false }; }), 0);
    expect(backLightFactor(p, RIM, V)).toBe(1);
    updateCavity(cam, st(), 1);
    expect(backLightFactor(p, RIM, V)).toBe(1);
    CAVITY.backStrength = 0;
    updateCavity(cam, st(), 0);
    expect(backLightFactor(p, RIM, V)).toBe(1);
    restore();
    updateCavity(cam, st(), 0);
    expect(backLightFactor(p, RIM, V)).toBeCloseTo(1 - CAVITY.backStrength, 6);
  });

  it('wraps the directional lights only, inside the studio light sets; JS reference matches the GLSL', () => {
    const w = wrapDirectionalDirect(LIGHTS_BEGIN_SETS, '/*B*/', '/*A*/')!;
    expect(w).not.toBeNull();
    expect(w.split('/*B*/').length).toBe(2);
    expect(w.split('/*A*/').length).toBe(2);
    const call = 'RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );';
    expect(w.split(call).length).toBe(LIGHTS_BEGIN_SETS!.split(call).length);
    const dir = w.indexOf('NUM_DIR_LIGHTS > 0 ) && defined( RE_Direct )');
    expect(w.indexOf('/*B*/')).toBeGreaterThan(dir);
    expect(w.indexOf('/*A*/')).toBeLessThan(w.indexOf('#pragma unroll_loop_end', dir));
    expect(wrapDirectionalDirect('no lights here', 'a', 'b')).toBeNull();
    expect(wrapDirectionalDirect(null, 'a', 'b')).toBeNull();

    const sh = physicalShader();
    expect(patchTissueShader(sh, {})).toEqual([]);
    const f = resolveIncludes(sh.fragmentShader);
    expect(f).toContain('float tsB = 1.0 - tsBackK');
    expect(f.indexOf('float tsBackK = 0.0;')).toBeLessThan(f.indexOf('float tsB = 1.0 - tsBackK'));
    expect(balanced(f)).toBe(true);
    // the macro normal is computed only in the studio light sets (compiled out inside the body)
    const prep = TS.TISSUE_FRAG_BACK_PREP;
    expect(prep.indexOf('#if TS_LIGHTS != 2')).toBeLessThan(prep.indexOf('uTsHeadR'));
    for (const k of ['uTsHeadC', 'uTsHeadR', 'uTsBack', 'uTsBackF'] as const) expect(sh.uniforms[k]).toBe(CAVITY_UNIFORMS[k]);
  });
});

describe('baked relief noise (iteration 5: relief cost)', () => {
  it('the baked slice holds the analytic noise at its texel centres (8-bit) and repeats with the period', () => {
    const t = bakeNoiseSlice();
    expect(t.length).toBe(NOISE_SIZE * NOISE_SIZE * 4);
    expect(bakeNoiseSlice()).toBe(t);
    for (const [i, j] of [[0, 0], [5, 17], [NOISE_SIZE - 1, 3], [200, NOISE_SIZE - 1], [311, 97]]) {
      const x = (i + 0.5) / NOISE_R, y = (j + 0.5) / NOISE_R;
      const n = noised(Math.floor(x), Math.floor(y), 0, x % 1, y % 1, NOISE_Z);
      const o = (j * NOISE_SIZE + i) * 4;
      expect(t[o] / 255 * 2 - 1).toBeCloseTo(n[0], 2);
      expect((t[o + 1] / 255 * 2 - 1) * NOISE_G).toBeCloseTo(n[1], 1);
      expect((t[o + 2] / 255 * 2 - 1) * NOISE_G).toBeCloseTo(n[2], 1);
    }
    // bilinear reconstruction between texels: a few % of the noise's rms
    let ev = 0, eg = 0, mv = 0, mg = 0;
    for (let k = 0; k < 4000; k++) {
      const x = ((k * 0.6180339) % 1) * NOISE_P, y = ((k * 0.4142136) % 1) * NOISE_P;
      const n = noised(Math.floor(x), Math.floor(y), 0, x % 1, y % 1, NOISE_Z);
      const s = sampleSlice(x / NOISE_P, y / NOISE_P);
      ev += (s[0] - n[0]) ** 2; mv += n[0] ** 2;
      eg += (s[1] - n[1]) ** 2 + (s[2] - n[2]) ** 2; mg += n[1] ** 2 + n[2] ** 2;
    }
    expect(Math.sqrt(ev / mv)).toBeLessThan(0.05);
    expect(Math.sqrt(eg / mg)).toBeLessThan(0.08);
    // tileable: continuous across the wrap
    const a = sampleSlice(1 - 1e-7, 0.3), b = sampleSlice(1e-7, 0.3);
    expect(a[0]).toBeCloseTo(b[0], 4);
  });

  it('the slice has the statistics of the 3D noise (rms, gradient rms, pore threshold share)', () => {
    let v3 = 0, g3 = 0, p3 = 0, v2 = 0, g2 = 0, p2 = 0;
    const N = 6000;
    for (let k = 0; k < N; k++) {
      const x = ((k * 0.7548777) % 1) * 64, y = ((k * 0.5698403) % 1) * 64, z = ((k * 0.3247179) % 1) * 64;
      const a = noised(Math.floor(x), Math.floor(y), Math.floor(z), x % 1, y % 1, z % 1);
      v3 += a[0] ** 2; g3 += (a[1] ** 2 + a[2] ** 2) / 2; if (1.5 * a[0] > 0.6) p3++;
      const s = sampleSlice(x / NOISE_P, y / NOISE_P);
      v2 += s[0] ** 2; g2 += (s[1] ** 2 + s[2] ** 2) / 2; if (1.5 * s[0] > 0.6) p2++;
    }
    expect(Math.sqrt(v2 / v3)).toBeGreaterThan(0.93);
    expect(Math.sqrt(v2 / v3)).toBeLessThan(1.07);
    expect(Math.sqrt(g2 / g3)).toBeGreaterThan(0.93);
    expect(Math.sqrt(g2 / g3)).toBeLessThan(1.07);
    expect(p2 / N).toBeGreaterThan(0.6 * p3 / N);
    expect(p2 / N).toBeLessThan(1.6 * p3 / N);
  });

  it('triplanar weights: |n|⁴, small ones dropped, Σw² = 1', () => {
    const w = triplanarWeights([0, 0, 1]);
    expect(w).toEqual([0, 0, 1]);
    const d = Math.SQRT1_2;
    const w2 = triplanarWeights([d, 0, d]);
    expect(w2[0]).toBeCloseTo(d, 6);
    expect(w2[2]).toBeCloseTo(d, 6);
    expect(w2[1]).toBe(0);
    const n = [0.3, 0.5, Math.sqrt(1 - 0.34)];
    const w3 = triplanarWeights(n);
    expect(Math.hypot(...w3)).toBeCloseTo(1, 9);
    expect(w3[0]).toBe(0); // 0.3⁴ share < TRI_DROP
    expect(TRI_DROP).toBeGreaterThan(0);
  });

  it('world-anchored at micrometre frequencies in float32 (baked lookup, exact lattice)', () => {
    const P = [0.0131234567, 1.6087654321, 0.1043219876];
    const cams = [[0.0131, 1.6088, 0.1043], [0.0161, 1.6061, 0.1012], [0.0131, 1.6088, 0.1043 - 0.004]];
    const w = triplanarWeights([0.48, 0.6, 0.64]);
    const vals = cams.map((c) => {
      const hl = c.map(splitCoord);
      const hi = hl.map((x) => x[0]);
      const rel = P.map((p, i) => Math.fround(p - c[i]));
      const local = rel.map((r, i) => Math.fround(hl[i][1]) + r);
      return bandNoiseBaked(21, [0, -2, 0], hi, local, w, true);
    });
    const ref = bandNoiseBaked(21, [0, -2, 0], [0, 0, 0], P, w, false);
    for (const v of vals) for (let i = 0; i < 4; i++) expect(v[i]).toBeCloseTo(ref[i], 2);
    // stretched axis: the y derivative is scaled by 2^-2
    const g = bandNoiseBaked(10, [0, -2, 0], [0, 0, 0], [0.1, 0.2, 0.3], [0, 0, 1]);
    const g0 = bandNoiseBaked(10, [0, 0, 0], [0, 0, 0], [0.1, 0.2 * 4, 0.3], [0, 0, 1]);
    expect(g[0]).toBeCloseTo(g0[0], 9);
    expect(g[2]).toBeCloseTo(g0[2] / 4, 9);
    expect(g[3]).toBe(0); // no component along the projection axis
  });

  it('the shader: triplanar weights from the unbumped world normal, one textureLod per projection', () => {
    expect(TISSUE_FRAG_PARS).toContain('vec4 tsBand( float lvl, ivec3 ax, vec3 local, vec3 tw, float lod )');
    // definition + 3 projections in tsBand + 3 in tsBandC (the same in muscle-fibre coordinates)
    expect((TISSUE_FRAG_PARS.match(/tsSlice\(/g) ?? []).length).toBe(7);
    expect(TS.TISSUE_FRAG_NORMAL).toContain('vec3 tsTw = ( vec4( nonPerturbedNormal, 0.0 ) * viewMatrix ).xyz;');
    expect(TS.TISSUE_FRAG_NORMAL).toContain('float tsLod = max( log2( tsPx * exp2( tsLvl ) * TS_NOISE_R ) - 1.0, 0.0 );');
    expect(TS.TISSUE_FRAG_NORMAL).not.toContain('texelFetch');
  });
});

describe('living mucosa: vessels, calm film, bounced light', () => {
  it('the vessel tile: deterministic, thin trees on a pale ground, tileable, in the alpha of the baked slice', () => {
    const v = bakeVessels(), t = bakeNoiseSlice(), N = NOISE_SIZE;
    expect(v.length).toBe(N * N);
    expect(bakeVessels()).toEqual(v);
    let ink = 0, bare = 0, seam = 0, inner = 0;
    for (let i = 0; i < v.length; i++) {
      if (t[i * 4 + 3] !== v[i]) throw new Error(`alpha differs at ${i}`);
      ink += v[i] / 255;
      if (v[i] === 0) bare++;
    }
    expect(ink / v.length).toBeGreaterThan(0.03);
    expect(ink / v.length).toBeLessThan(0.12);
    expect(bare / v.length).toBeGreaterThan(0.6);
    // the step across the seam is no larger than between neighbours inside
    for (let j = 0; j < N; j++) { seam += Math.abs(v[j * N] - v[j * N + N - 1]); inner += Math.abs(v[j * N + 200] - v[j * N + 199]); }
    expect(seam).toBeLessThan(2 * inner + 255);
  });

  it('the shader: vessels tint the colour only, the film has its own calm normal, the walls light each other', () => {
    expect(TISSUE_FRAG_PARS).toContain('float tsVessels( vec3 local, vec3 nw, vec3 tw, float px )');
    expect(TS.TISSUE_FRAG_NORMAL).toContain('tsVessels( tsLocal,');
    // no vessels in the lining of the heart and the vessels: their relief lies at or below the gate
    expect(TS.TISSUE_FRAG_NORMAL).toContain('smoothstep( 0.3, 0.42, vTsMat.z ) * tsVd');
    for (const k of ['endocardium', 'endocardium_venous', 'artery_lumen', 'vein_lumen']) expect(TISSUES.find((x) => x.key === k)!.bump).toBeLessThanOrEqual(0.3);
    expect(TS.TISSUE_FRAG_CLEARCOAT_NORMAL).toContain('tsFilmG');
    // bounced light: from the lamp only, so it fades with the lamp and is compiled out of the studio set
    expect(TS.TISSUE_FRAG_ENV_SPEC).toContain('#if TS_LIGHTS != 1 && NUM_SPOT_LIGHTS > 0 && ! defined( TISSUE_GLASS )');
    const f = resolveIncludes((() => { const sh = physicalShader(); patchTissueShader(sh, {}); return sh.fragmentShader; })());
    expect(f.indexOf('vec3 clearcoatRadiance =')).toBeGreaterThan(-1);
    expect(f.indexOf('vec3 clearcoatRadiance =')).toBeLessThan(f.indexOf('clearcoatRadiance += '));
    expect(f.indexOf('vec3 irradiance = ')).toBeLessThan(f.indexOf('irradiance += TS_BOUNCE'));
  });
});

describe('sulcal clefts (brain base)', () => {
  it('only the matte brain_sulcus cortex qualifies; darkened towards grazing view, before the cavity term', () => {
    const brain = TISSUES.filter((t) => t.pattern === PATTERNS.brain);
    const cleft = [...brain, ...BRAIN_TISSUES].filter((t) => t.rough >= TS.CLEFT_ROUGH);
    expect(cleft.map((t) => t.key)).toEqual(['brain_sulcus']);
    for (const t of TISSUES) if (t.pattern !== PATTERNS.brain) continue; else expect(t.rough < TS.CLEFT_ROUGH - 0.05).toBe(true);
    const sh = physicalShader();
    patchTissueShader(sh, {});
    const f = sh.fragmentShader;
    expect(f).toContain('float tsCleft = vTsPatB.x * smoothstep(');
    expect(f.indexOf('tsCleft')).toBeLessThan(f.indexOf('#include <opaque_fragment>'));
    expect(f.indexOf('tsCleft')).toBeGreaterThan(f.indexOf('#include <lights_fragment_end>'));
  });
});

describe('auto-exposure: floating instances (red cells) in a large lumen', () => {
  it('near distances in view count as the nearest wall only where they are much nearer than the wall', () => {
    const s = 1.2e-5;
    const wall = 0.0097; // the aorta wall, ~800 observer sizes away
    // red cells 2 observer sizes in front of the lens: the lamp exposes for them
    expect(Lighting.exposureDistance(wall, 2 * s, s)).toBeCloseTo(2 * s, 12);
    expect(Lighting.exposureFor(Lighting.exposureDistance(wall, 2 * s, s), s)).toBeLessThan(Lighting.exposureFor(wall, s) / 10);
    // nothing in view nearer than the wall (tissue views: p10 ≥ wall), or not measured: unchanged
    for (const near of [wall, 1.5 * wall, 0.6 * wall, null, undefined, 0]) expect(Lighting.exposureDistance(wall, near, s)).toBe(wall);
    expect(Lighting.exposureDistance(10, 2 * s, s)).toBe(10);
    // continuous blend between the two ratios, never nearer than exposureMinWall
    let prev = 0;
    for (let r = 0.2; r <= 0.55; r += 0.01) {
      const d = Lighting.exposureDistance(wall, r * wall, s);
      expect(d).toBeGreaterThanOrEqual(prev);
      prev = d;
    }
    expect(Lighting.exposureDistance(wall, 0.01 * s, s)).toBeCloseTo(LIGHT.exposureMinWall * s, 12);
  });
});

describe('endoscope highlights: lamp disc, fill share, no studio highlights inside an eyeball', () => {
  const ggxPeak = (rough: number) => 1 / (Math.PI * rough ** 4); // D(n·h = 1) for alpha = rough²

  it('the lamp and its fill widen their lobes by the lamp disc; only the fill is scaled; uniform shared', () => {
    const sh = physicalShader();
    expect(patchTissueShader(sh, {})).toEqual([]);
    expect(sh.uniforms.uTsLampSpec).toBe(LAMP_SPEC);
    const f = resolveIncludes(sh.fragmentShader);
    expect(balanced(f)).toBe(true);
    const spot = f.indexOf('NUM_SPOT_LIGHTS > 0 ) && defined( RE_Direct )');
    const point = f.indexOf('NUM_POINT_LIGHTS > 0 ) && defined( RE_Direct )');
    const spotEnd = f.indexOf('#pragma unroll_loop_end', spot), pointEnd = f.indexOf('#pragma unroll_loop_end', point);
    const lampCall = 'RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, tsLm, reflectedLight );';
    for (const [a, b, pos] of [[spot, spotEnd, 'spotLight.position'], [point, pointEnd, 'pointLight.position']] as const) {
      const body = f.slice(a, b);
      expect(body).toContain(`length( ${pos} - geometryPosition )`);
      expect(body).toContain('PhysicalMaterial tsLm = material;');
      expect(body).toContain(lampCall);
      expect(body).not.toContain(', material, reflectedLight );');
    }
    // only the fill's highlight is scaled
    expect(f.slice(point, pointEnd)).toContain('* uTsLampSpec.y;');
    expect(f.slice(spot, spotEnd)).not.toContain('uTsLampSpec.y');
    // the struct and its fields exist before the light loops
    expect(f.search(/PhysicalMaterial material;/)).toBeLessThan(Math.min(spot, point));
    // studio highlights: directional lights and the environment follow uTsLampSpec.z
    const dir = f.indexOf('NUM_DIR_LIGHTS > 0 ) && defined( RE_Direct )');
    expect(f.slice(dir, f.indexOf('#pragma unroll_loop_end', dir))).toContain('* uTsLampSpec.z;');
    const env = f.indexOf('radiance *= uTsLampSpec.z;');
    expect(env).toBeGreaterThan(f.indexOf('radiance += iblRadiance;'));
    expect(env).toBeLessThan(f.indexOf('RE_IndirectSpecular( radiance, iblIrradiance, clearcoatRadiance'));
    expect(TS.TISSUE_FRAG_ENV_SPEC).toContain('clearcoatRadiance *= uTsLampSpec.z;');
  });

  it('JS reference: the highlight of a wall facing the lens ~1 observer size away is far dimmer, far walls keep their glints', () => {
    const s = 0.002, r = LIGHT.lampSpecSize * s;
    // wet film (clearcoat roughness ≈ 0.12)
    const near = ggxPeak(lampLobeRoughness(0.12, r, 1.25 * s)) / ggxPeak(0.12);
    const far = ggxPeak(lampLobeRoughness(0.12, r, 40 * s)) / ggxPeak(0.12);
    expect(near).toBeLessThan(0.02);
    expect(far).toBeGreaterThan(0.3);
    // monotonic in the distance, scale-free, rough lobes nearly unchanged, never beyond fully rough
    let prev = 0;
    for (let d = 0.2; d < 100; d *= 1.3) {
      const v = lampLobeRoughness(0.12, r, d * s);
      expect(v).toBeCloseTo(lampLobeRoughness(0.12, r * 1000, d * s * 1000), 12);
      expect(v).toBeLessThanOrEqual(1);
      if (prev) expect(v).toBeLessThanOrEqual(prev);
      prev = v;
    }
    expect(lampLobeRoughness(0.8, r, 1.25 * s) / 0.8).toBeLessThan(1.15);
    expect(lampLobeRoughness(0.12, 0, s)).toBeCloseTo(0.12, 12);
    // the peak radiance of the widened highlight is bounded however close the wall: ∝ lamp radiance
    const peak = (d: number) => ggxPeak(lampLobeRoughness(0.045, r, d)) / (d * d + (LIGHT.lampSoft * s) ** 2);
    const atRef = peak(LIGHT.lampRef * s);
    for (const d of [0.3, 0.6, 1, 1.25, 2]) expect(peak(d * s) / atRef).toBeLessThan(3);
  });

  it('Lighting sets the lamp disc ∝ the observer, the fill share, and drops studio highlights inside an eyeball', () => {
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(70, 1.5, 0.001, 50);
    scene.add(camera);
    const state = new AppState();
    state.headlamp = true;
    const L = new Lighting(scene);
    const c = HEAD.eyeL;
    const at = (x: number, y: number, z: number, s: number) => {
      state.effectiveScale = s;
      camera.position.set(x, y, z);
      camera.updateMatrixWorld();
      L.update(camera, state, 1 / 30);
      return LAMP_SPEC.value.clone();
    };
    // at the face (outside the eye): studio highlights on
    let v = at(c[0], c[1], c[2] + 0.05, 0.003);
    expect(v.x).toBeCloseTo(LIGHT.lampSpecSize * 0.003, 12);
    expect(v.y).toBe(LIGHT.fillSpec);
    expect(v.z).toBe(1);
    // inside the globe: anterior chamber and vitreous
    expect(at(c[0], c[1], c[2] + HEAD.eyeRadius - 0.001, 0.0015).z).toBe(0);
    expect(at(c[0] + 0.0005, c[1], c[2] - 0.0025, 0.0015).z).toBe(0);
    // just outside the cornea: a smooth handover within one observer size
    const apex = c[2] + HEAD.eyeRadius + CAVITY.eyeApex;
    let prev = 0;
    for (let k = 0; k <= 12; k++) {
      const z = at(c[0], c[1], apex + (k / 10) * 0.0015, 0.0015).z;
      expect(z).toBeGreaterThanOrEqual(prev - 1e-12);
      prev = z;
    }
    expect(prev).toBe(1);
    // the deep body (bronchus): no eye nearby
    v = at(0, 1.3, 0, 0.001);
    expect(v.z).toBe(1);
    expect(Lighting.studioSpecFor(new THREE.Vector3(c[0], c[1], c[2]), 0.002)).toBe(eyeStrength(0, new THREE.Vector3(c[0], c[1], c[2]), 0.002));
    L.dispose();
    setLightSet(LIGHT_SETS.ALL);
  });
});
