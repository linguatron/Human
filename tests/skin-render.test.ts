/**
 * The textured scan skin renderer (the default scan body; ?skin=procedural turns it off, src/render/skin): its tissue-shader variant, the
 * material inside TissueMaterials (shared uniforms, light sets, X-ray, physio, prewarm), the cluster meshes
 * (local origins, culling pad, draw order), the glTF extraction (in Node: the texture-less path) and the
 * under-skin rule of the LOD while it covers the body.
 */
import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { TissueMaterials, skinPrewarmGeometry } from '../src/render/materials';
import { patchTissueShader, TISSUE_FRAG_PARS, TISSUE_VERT_MAIN, TISSUE_VERT_PARS } from '../src/render/tissueShader';
import { PHYSIO_VERT_BEGIN } from '../src/physio/glsl';
import { SKIN_CLASS_BUMP, SKIN_CLASS_WET, SKIN_FRAG_MATERIAL, SKIN_FRAG_PARS } from '../src/render/skin/skinGlsl';
import {
  clusterFromMesh, extractSkin, maskFromClasses, ScanSkin, scanSkinRequested, scanSkinTier, scanSkinUrl, SKIN_CULL_PAD, SKIN_FADE, SKIN_ORDER_OPAQUE, SKIN_ORDER_XRAY,
  type SkinAsset,
} from '../src/render/skin/scanSkin';
import { CHUNK_RENDER_ORDER } from '../src/meshing/chunkMesh';
import { SCAN_TISSUE_OVERRIDES } from '../src/app/scanSpace';
import { QUERY_RENDER_ORDER } from '../src/meshing/occlusionQuery';
import { LodManager } from '../src/meshing/LodManager';
import { LAYERS } from '../src/anatomy/types';
import { TISSUES } from '../src/anatomy/tissues';
import type { Anatomy } from '../src/anatomy/registry';
import { AppState, QUALITY } from '../src/app/state';
import { anatomy as lodAnatomy, materials as lodMaterials } from './lib/lodScene';

const fakeAnatomy = { tissues: TISSUES } as unknown as Anatomy;
const VLD = 'gl_Position.z = ( log2( max( 1.0 + gl_Position.w, 1e-6 ) ) * logDepthBufFC - 1.0 ) * gl_Position.w;';

function physicalShader() {
  const lib = THREE.ShaderLib.physical;
  return {
    vertexShader: lib.vertexShader,
    fragmentShader: lib.fragmentShader,
    uniforms: THREE.UniformsUtils.clone(lib.uniforms) as Record<string, { value: unknown }>,
  };
}

function resolveIncludes(src: string, depth = 0): string {
  if (depth > 8) throw new Error('include recursion');
  return src.replace(/^[ \t]*#include +<([\w\d./]+)>/gm, (_m, name: string) => {
    const chunk = (THREE.ShaderChunk as Record<string, string>)[name];
    if (chunk === undefined) throw new Error(`missing chunk ${name}`);
    return resolveIncludes(chunk, depth + 1);
  });
}

/** A small GLSL preprocessor for the injected chunks (#ifdef / #ifndef / #if defined / #elif / #else / #endif). */
function preprocess(src: string, defs: string[]): string {
  const D = new Set(defs);
  const cond = (e: string): boolean => {
    // defined( X ) with ! && || only; anything else (numeric tests of TS_BANDS / TS_LIGHTS): its first branch
    const t = e.trim().replace(/defined\s*\(\s*(\w+)\s*\)/g, (_m, n: string) => String(D.has(n)));
    if (!/^[\s!&|()]*((true|false)[\s!&|()]*)+$/.test(t)) return true;
    return Boolean(new Function(`return ${t};`)());
  };
  const out: string[] = [];
  const st: { on: boolean; taken: boolean }[] = [];
  for (const line of src.split('\n')) {
    const t = line.trim();
    let m: RegExpExecArray | null;
    if ((m = /^#\s*ifdef\s+(\w+)/.exec(t))) { const c = D.has(m[1]); st.push({ on: c, taken: c }); continue; }
    if ((m = /^#\s*ifndef\s+(\w+)/.exec(t))) { const c = !D.has(m[1]); st.push({ on: c, taken: c }); continue; }
    if ((m = /^#\s*if\s+(.*)$/.exec(t))) { const c = cond(m[1]); st.push({ on: c, taken: c }); continue; }
    if ((m = /^#\s*elif\s+(.*)$/.exec(t))) { const s = st[st.length - 1]; const c = !s.taken && cond(m[1]); s.on = c; s.taken ||= c; continue; }
    if (/^#\s*else\b/.test(t)) { const s = st[st.length - 1]; s.on = !s.taken; s.taken = true; continue; }
    if (/^#\s*endif\b/.test(t)) { st.pop(); continue; }
    if (st.every((s) => s.on)) out.push(line);
  }
  expect(st.length).toBe(0);
  return out.join('\n');
}

/** Keep only the first branch of every #if/#ifdef … #else/#elif … #endif (as render.test.ts). */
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
  for (const ch of firstBranches(src.replace(/\/\/.*$/gm, '').replace(/\/\*[\s\S]*?\*\//g, ''))) {
    if (ch === '(' || ch === '[' || ch === '{') st.push(ch);
    else if (ch in pairs) { if (st.pop() !== pairs[ch]) return false; }
  }
  return st.length === 0;
}

/** A cluster: one triangle at a local origin. */
function cluster(origin: [number, number, number], name = 'c'): { geometry: THREE.BufferGeometry; origin: THREE.Vector3; name: string } {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 0.1, 0, 0, 0, 0.1, 0], 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1], 2));
  return { geometry: g, origin: new THREE.Vector3(...origin), name };
}

function tex(): THREE.DataTexture {
  const t = new THREE.DataTexture(new Uint8Array(4), 1, 1);
  t.needsUpdate = true;
  return t;
}

describe('skin shader variant', () => {
  it('finds every injection point; skin material chunk instead of the aMat roughness; no gl_FragDepth', () => {
    const sh = physicalShader();
    expect(patchTissueShader(sh, {}, 'skin')).toEqual([]);
    const f = sh.fragmentShader, v = sh.vertexShader;
    expect(f).toContain(SKIN_FRAG_PARS.trim());
    expect(f).toContain('vTsMat = vec4( tsRough, dot( tsClsW, uTsSkinWet ), dot( tsClsW, uTsSkinBump ), 1.0 );');
    expect(f).not.toContain('float tsRough = vTsMat.x > 0.0');
    expect(f).not.toContain('#include <roughnessmap_fragment>');
    // the per-fragment parameters are set before every use (colour, relief, clearcoat, cleft, X-ray)
    const set = f.indexOf('vTsMat = vec4( tsRough');
    expect(set).toBeGreaterThan(f.indexOf('#include <color_fragment>'));
    for (const use of ['saturate( vTsMat.z ) * uTsBump', 'material.clearcoat = saturate( tsWet', 'vTsPatB.x * smoothstep', 'TISSUE_XRAY\n{']) {
      expect(f.indexOf(use), use).toBeGreaterThan(set);
    }
    const vs = resolveIncludes(v), fs = resolveIncludes(f);
    expect(balanced(vs)).toBe(true);
    expect(balanced(fs)).toBe(true);
    expect(/^[\x00-\x7f]*$/.test(SKIN_FRAG_MATERIAL + SKIN_FRAG_PARS)).toBe(true);
    // per-vertex logarithmic depth (render.test: the big skin must keep the early depth test)
    expect(fs).not.toMatch(/gl_FragDepth\s*=/);
    expect(vs).toContain(VLD);
    // the mask is sampled with the albedo's UVs, declared by three before main
    expect(fs.indexOf('varying vec2 vMapUv;')).toBeLessThan(fs.indexOf('texture2D( uTsSkinMask, vMapUv )'));
    expect(fs.indexOf('varying vec2 vRoughnessMapUv;')).toBeLessThan(fs.indexOf('texture2D( roughnessMap, vRoughnessMapUv ).g'));
    // the tissue variant is unchanged by the skin's chunks
    const st = physicalShader();
    patchTissueShader(st, {});
    expect(st.fragmentShader).not.toContain('uTsSkinWet');
    expect(st.fragmentShader).toContain('float roughnessFactor = clamp( tsRough');
  });

  it('TS_SKIN / TS_NO_AMAT: no aMat attribute, per-fragment globals instead of varyings, no chordae test', () => {
    const skin = ['TS_SKIN', 'TS_NO_AMAT', 'PHYSIO', 'TISSUE_XRAY'];
    const vp = preprocess(TISSUE_VERT_PARS, skin), vm = preprocess(TISSUE_VERT_MAIN, skin);
    expect(vp).not.toContain('attribute vec4 aMat;');
    expect(vp).toContain('const vec4 aMat = vec4( 0.0, 0.0, 0.0, 1.0 );');
    expect(vp).not.toMatch(/varying vec4 vTs(Mat|PatA|PatB);/);
    expect(vp).toContain('varying vec3 vTsRel;');
    expect(vm).not.toMatch(/vTs(Mat|PatA|PatB) =/);
    expect(vm).toContain('vTsRel -= tsPhD;');
    const fp = preprocess(TISSUE_FRAG_PARS, skin);
    expect(fp).toMatch(/^vec4 vTsMat;$/m);
    expect(fp).not.toContain('varying vec4 vTsMat;');
    const ph = preprocess(PHYSIO_VERT_BEGIN, skin);
    expect(ph).toContain('tsPhD = physioDisp( tsPhP, false );');
    expect(ph).not.toContain('physioChordae');
    expect(ph).not.toContain('aMat');
    expect(ph).toContain('( modelMatrix[ 3 ].xyz - uPhRef ) + transformed');
    // reserved: the rest position from the vertex (scan-space runtime)
    const pr = preprocess(PHYSIO_VERT_BEGIN, [...skin, 'TS_AREST']);
    expect(pr).toContain('vec3 tsPhP = aRest - uPhRef;');
    expect(pr).not.toContain('modelMatrix');
    expect(preprocess(TISSUE_VERT_PARS, [...skin, 'TS_AREST'])).toContain('attribute vec3 aRest;');
    // the chunk layers keep their attribute, varyings and chordae
    const tissue = ['PHYSIO'];
    expect(preprocess(TISSUE_VERT_PARS, tissue)).toContain('attribute vec4 aMat;');
    expect(preprocess(TISSUE_VERT_PARS, tissue)).toContain('varying vec4 vTsMat;');
    expect(preprocess(TISSUE_FRAG_PARS, tissue)).toContain('varying vec4 vTsMat;');
    expect(preprocess(PHYSIO_VERT_BEGIN, tissue)).toContain('physioChordae( tsPhP )');
    // mask: only with a map (its UVs)
    expect(preprocess(SKIN_FRAG_MATERIAL, ['TS_SKIN', 'TS_SKIN_MASK'])).toContain('vec3 tsCls = vec3( 1.0, 0.0, 0.0 );');
    expect(preprocess(SKIN_FRAG_MATERIAL, ['TS_SKIN', 'TS_SKIN_MASK', 'USE_MAP'])).toContain('texture2D( uTsSkinMask, vMapUv )');
  });

  it('surface classes: matte has no pores, albedo modulation or clearcoat; skin as the chunk skin of the scan mode', () => {
    const skinT = TISSUES.find((t) => t.key === 'skin')!;
    expect(SKIN_CLASS_WET[0]).toBeCloseTo(SCAN_TISSUE_OVERRIDES.skin.wet ?? skinT.wet, 6);
    expect(SKIN_CLASS_BUMP[0]).toBeCloseTo(SCAN_TISSUE_OVERRIDES.skin.bump ?? skinT.bump, 6);
    expect(SKIN_CLASS_WET[3]).toBe(0);
    expect(SKIN_CLASS_BUMP[3]).toBe(0);
    // the relief (and with it the albedo modulation) is skipped for a zero amplitude
    const tm = new TissueMaterials(fakeAnatomy);
    tm.createSkin();
    const sh = physicalShader();
    tm.skin!.onBeforeCompile(sh as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    expect(sh.fragmentShader).toContain('float tsAmp = saturate( vTsMat.z ) * uTsBump');
    expect(sh.fragmentShader).toContain('if ( tsAmp > 1e-4 ) {');
    expect(sh.fragmentShader).toContain('material.clearcoat = saturate( tsWet * uTsCoat );');
    tm.dispose();
  });
});

describe('skin material in TissueMaterials', () => {
  it('own program key, out of the layers (3 keys), FrontSide, X-ray, shared uniforms; texture-less path', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    const m = tm.createSkin();
    expect(tm.skin).toBe(m);
    expect(Object.values(tm.layers)).not.toContain(m);
    expect(new Set(Object.values(tm.layers).map((x) => x.customProgramCacheKey())).size).toBe(3);
    const key = m.customProgramCacheKey();
    expect(key.startsWith('tissue-v5|skin|')).toBe(true);
    expect(Object.values(tm.layers).map((x) => x.customProgramCacheKey())).not.toContain(key);
    expect(m.side).toBe(THREE.FrontSide);
    expect(m.vertexColors).toBe(false);
    expect(m.map).toBeNull();
    for (const d of ['TS_SKIN', 'TS_NO_AMAT', 'TISSUE_XRAY', 'TISSUE_BUMP']) expect(m.defines![d]).toBe('');
    expect(m.defines!.TS_SKIN_MASK).toBeUndefined();
    // patched like the body layer, sharing its uniforms
    const sb = physicalShader(), ss = physicalShader();
    tm.layers.body.onBeforeCompile(sb as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    m.onBeforeCompile(ss as unknown as THREE.WebGLProgramParametersWithUniforms, undefined as unknown as THREE.WebGLRenderer);
    expect(tm.missing).toEqual([]);
    for (const u of ['uTsCamHi', 'uTsXray', 'uTsNoise', 'uTsLightSoft', 'uTsLampSpec', 'uPhRef', 'uTsCavityS']) expect(ss.uniforms[u]).toBe(sb.uniforms[u]);
    expect(ss.uniforms.uTsSkinWet).toBe(tm.skinU.uTsSkinWet);
    expect(ss.fragmentShader).toContain('tsClsW');
    tm.dispose();
  });

  it('maps: mask only with the albedo; the key says so', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    const map = tex(), mask = tex(), nrm = tex(), orm = tex();
    const m = tm.createSkin({ map, normalMap: nrm, normalScale: new THREE.Vector2(1, -1), roughnessMap: orm, mask });
    expect(m.map).toBe(map);
    expect(m.normalMap).toBe(nrm);
    expect(m.normalScale.y).toBe(-1);
    expect(m.roughnessMap).toBe(orm);
    expect(m.defines!.TS_SKIN_MASK).toBe('');
    expect(tm.skinU.uTsSkinMask.value).toBe(mask);
    expect(m.customProgramCacheKey().endsWith('|1')).toBe(true);
    // a mask without an albedo has no UVs to be sampled with
    const m2 = tm.createSkin({ mask });
    expect(m2).toBe(m);
    expect(m.defines!.TS_SKIN_MASK).toBeUndefined();
    expect(tm.skinU.uTsSkinMask.value).toBeNull();
    expect(m.customProgramCacheKey().endsWith('|0')).toBe(true);
    tm.dispose();
  });

  it('follows the light sets, relief bands, physio hook and the X-ray switch of the body', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    const state = new AppState();
    const cam = new THREE.PerspectiveCamera();
    const m = tm.createSkin();
    tm.setPhysio(true);
    expect(m.defines!.PHYSIO).toBe('');
    tm.setPhysio(false);
    expect(m.defines!.PHYSIO).toBeUndefined();
    state.quality = QUALITY.find((q) => q.id === 'low')!;
    tm.update(cam, state, 0.1);
    expect(m.defines!.TS_BANDS).toBe(2);
    expect(m.defines!.TS_LIGHTS).toBe(tm.compiledLightSet);
    // X-ray: transparent in the same frame as the body, opaque again after the fade
    tm.setXray(true);
    expect(m.transparent).toBe(true);
    let t = 0.1;
    for (let i = 0; i < 30; i++) tm.update(cam, state, (t += 1 / 60));
    expect(m.depthWrite).toBe(false);
    tm.setXray(false);
    expect(m.transparent).toBe(true);
    for (let i = 0; i < 30; i++) tm.update(cam, state, (t += 1 / 60));
    expect(tm.xray).toBe(0);
    expect(m.transparent).toBe(false);
    expect(m.depthWrite).toBe(true);
    expect(m.side).toBe(THREE.FrontSide);
    // a skin created during X-ray starts translucent
    const tx = new TissueMaterials(fakeAnatomy);
    tx.setXray(true);
    expect(tx.createSkin().transparent).toBe(true);
    tm.dispose();
    tx.dispose();
  });

  it('prewarm: the skin program is warmed with a skin-cluster geometry (uv, normal, no tangent / aMat)', async () => {
    const tm = new TissueMaterials(fakeAnatomy);
    const before = tm.prewarmMeshes().length;
    tm.createSkin({ map: tex(), mask: tex() });
    const meshes = tm.prewarmMeshes();
    expect(meshes.length).toBe(before + 1);
    const skin = meshes.find((x) => x.material === tm.skin)!;
    expect(Object.keys(skin.geometry.attributes).sort()).toEqual(['normal', 'position', 'uv']);
    const chunk = meshes.find((x) => x.material === tm.layers.body)!;
    expect(chunk.geometry.getAttribute('aMat')).toBeDefined();
    expect(chunk.geometry.getAttribute('color')).toBeDefined();
    expect(Object.keys(skinPrewarmGeometry().attributes).sort()).toEqual(['normal', 'position', 'uv']);
    // without a renderer (Node) the skin warm-up is a no-op that resolves
    await expect(tm.warmSkin(new THREE.PerspectiveCamera())).resolves.toBeUndefined();
    tm.dispose();
  });

  it('setBodyDrawn hides the body layer and its fibre twin, nothing else', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    const m = tm.createSkin();
    tm.setBodyDrawn(false);
    expect(tm.layers.body.visible).toBe(false);
    expect((tm.layers.body.userData.fiberTwin as THREE.Material).visible).toBe(false);
    expect(tm.layers.skeleton.visible).toBe(true);
    expect(m.visible).toBe(true);
    expect(tm.bodyChunksDrawn).toBe(false);
    tm.setBodyDrawn(true);
    expect(tm.layers.body.visible).toBe(true);
    tm.dispose();
  });
});

describe('ScanSkin meshes', () => {
  const asset = (): SkinAsset => ({ clusters: [cluster([0.1, 1.2, 0.05], 'a'), cluster([-0.2, 0.4, -0.1], 'b')], maps: {} });

  it('one mesh per cluster at its local origin (translation only), padded culling sphere, draw order', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    const sk = new ScanSkin(tm);
    sk.build(asset());
    expect(sk.meshes.length).toBe(2);
    expect(sk.group.children.every((o) => (o as THREE.Mesh).isMesh)).toBe(true);
    const m = sk.meshes[0];
    m.updateMatrixWorld(true);
    const e = m.matrixWorld.elements;
    expect([e[0], e[5], e[10], e[15]]).toEqual([1, 1, 1, 1]);
    expect([e[12], e[13], e[14]].map((x) => +x.toFixed(6))).toEqual([0.1, 1.2, 0.05]);
    expect(m.material).toBe(tm.skin);
    const g = m.geometry;
    const r0 = Math.hypot(0.05, 0.05) * Math.SQRT2; // (triangle's circumscribed sphere ≥ this)
    expect(g.boundingSphere!.radius).toBeGreaterThan(SKIN_CULL_PAD + r0 / 2);
    // opaque: with the chunks, before the occlusion queries; X-ray: after the glass and the translucent body
    expect(m.renderOrder).toBe(SKIN_ORDER_OPAQUE);
    expect(SKIN_ORDER_OPAQUE).toBeLessThan(QUERY_RENDER_ORDER);
    expect(SKIN_ORDER_OPAQUE).toBeLessThanOrEqual(CHUNK_RENDER_ORDER);
    tm.setXray(true);
    sk.syncOrder();
    expect(sk.meshes.every((x) => x.renderOrder === SKIN_ORDER_XRAY)).toBe(true);
    expect(SKIN_ORDER_XRAY).toBeGreaterThan(1); // glass chunks (chunkMesh.ts)
    expect(SKIN_ORDER_XRAY).toBeGreaterThan(CHUNK_RENDER_ORDER);
    // three sorts the transparent list by renderOrder first: the skin composites after the others
    const list = [{ o: SKIN_ORDER_XRAY, z: 0.1, id: 'skin' }, { o: 1, z: 3, id: 'glass' }, { o: CHUNK_RENDER_ORDER, z: 2, id: 'body' }];
    list.sort((a, b) => a.o - b.o || b.z - a.z);
    expect(list.map((x) => x.id)).toEqual(['body', 'glass', 'skin']);
    let t = 0;
    const cam = new THREE.PerspectiveCamera(), state = new AppState();
    tm.setXray(false);
    for (let i = 0; i < 40; i++) tm.update(cam, state, (t += 1 / 60));
    sk.syncOrder();
    expect(sk.meshes.every((x) => x.renderOrder === SKIN_ORDER_OPAQUE)).toBe(true);
    sk.dispose();
    tm.dispose();
  });

  it('drawn only when ready, with the body layer and from outside the hull (hysteresis)', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    const sk = new ScanSkin(tm);
    sk.build(asset());
    const v = (hullD: number, body = true) => sk.update({ body, hullD, scale: 0.25 });
    expect(v(0.5)).toBe(false); // still loading
    sk.status = 'ready';
    expect(v(0.5)).toBe(true);
    expect(sk.group.visible).toBe(true);
    expect(v(0.5, false)).toBe(false);
    expect(sk.group.visible).toBe(false);
    // band: 0.05 × 0.25 m, all of it outside: never drawn inside the hull (the body chunks - lumen walls -
    // are drawn there), shown again only beyond the band
    expect(v(0.001)).toBe(true);
    expect(v(-0.001)).toBe(false);
    expect(v(-0.02)).toBe(false);
    expect(v(0.005)).toBe(false);
    expect(v(0.02)).toBe(true);
    expect(v(0.005)).toBe(true);
    expect(v(NaN)).toBe(true);
    sk.status = 'failed';
    expect(v(0.5)).toBe(false);
    sk.dispose();
    tm.dispose();
  });

  it('records a handover for the video dissolve (SKIN_FADE): in flight only, the previous state fading out', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    const sk = new ScanSkin(tm);
    sk.build(asset());
    const dt = 1 / 60;
    const v = (hullD: number, d: number | undefined = dt) => sk.update({ body: true, hullD, scale: 0.25, dt: d });
    v(0.5);
    sk.status = 'ready';
    expect(v(0.5)).toBe(true); // the load is no handover
    expect(sk.dissolve).toBeNull();
    // crossing in: hidden at once, the skin's image fades out over SKIN_FADE
    expect(v(-0.001)).toBe(false);
    expect(sk.group.visible).toBe(false);
    expect(sk.dissolve).toEqual({ prev: true, w: 1 });
    v(-0.001);
    expect(sk.dissolve!.w).toBeCloseTo(1 - dt / SKIN_FADE, 9);
    for (let i = 0; i < Math.ceil(SKIN_FADE / dt); i++) v(-0.001);
    expect(sk.dissolve).toBeNull();
    // a jump (no dt) is no handover
    expect(v(0.5, NaN)).toBe(true);
    expect(sk.dissolve).toBeNull();
    sk.dispose();
    tm.dispose();
  });

  it('class mask of the manifest sets: 32 × class → r skin, g lips, b eye, matte none', () => {
    // skin, lips, hair, briefs, nails, eye, brows (one RGBA texel each, grey in r)
    const grey = new Uint8Array([0, 32, 64, 96, 128, 160, 192].flatMap((v) => [v, v, v, 255]));
    const t = maskFromClasses(grey, 7, 1, 4, 0);
    const d = t.image.data as Uint8Array;
    const px = (i: number) => [d[4 * i], d[4 * i + 1], d[4 * i + 2]];
    expect(px(0)).toEqual([255, 0, 0]);
    expect(px(1)).toEqual([0, 255, 0]);
    for (const i of [2, 3, 4, 6]) expect(px(i)).toEqual([0, 0, 0]);
    expect(px(5)).toEqual([0, 0, 255]);
    expect(t.magFilter).toBe(THREE.LinearFilter);
    expect(t.flipY).toBe(false);
  });

  it('class mask feather: smooth vermilion border inside the lips, no lip weight on the skin', () => {
    // 8 skin texels, then 8 lip texels
    const grey = new Uint8Array(Array.from({ length: 16 }, (_, i) => (i < 8 ? 0 : 32)).flatMap((v) => [v, v, v, 255]));
    const d = maskFromClasses(grey, 16, 1).image.data as Uint8Array;
    const g = (i: number) => d[4 * i + 1];
    for (let i = 0; i < 8; i++) {
      expect(g(i)).toBe(0);
      expect(d[4 * i]).toBe(255);
    }
    expect(g(15)).toBe(255);
    expect(g(8)).toBeGreaterThan(0);
    expect(g(8)).toBeLessThan(255);
    for (let i = 8; i < 15; i++) expect(g(i + 1)).toBeGreaterThanOrEqual(g(i));
    for (let i = 0; i < 16; i++) expect(d[4 * i] + g(i)).toBe(255);
  });

  it('URL flag and asset path', () => {
    expect(scanSkinRequested('')).toBe(true);
    expect(scanSkinRequested('?skin=sdf')).toBe(true);
    expect(scanSkinRequested('?a=1&skin=procedural')).toBe(false);
    expect(scanSkinUrl('?skin=scan', '/')).toBe('/skin/v2/manifest.json');
    expect(scanSkinUrl('?skin=scan&skinAsset=skin_300k.glb', '/Human/')).toBe('/Human/skin/skin_300k.glb');
    expect(scanSkinUrl('?skin=scan&skinAsset=../x.glb', '/')).toBe('/skin/v2/manifest.json');
    expect(scanSkinUrl('?skin=scan&skinSet=v2_approved', '/')).toBe('/skin/v2_approved/manifest.json');
    expect(scanSkinUrl('?skin=scan&skinSet=../v1', '/')).toBe('/skin/v2/manifest.json');
    expect(scanSkinTier('?skin=scan')).toBe('hi');
    expect(scanSkinTier('?skin=scan&skinTier=mobile')).toBe('mobile');
    expect(scanSkinTier('?skinTier=bogus')).toBe('hi');
  });
});

/** A GLB (JSON + BIN chunks). */
function glb(json: object, bin: Uint8Array): ArrayBuffer {
  const enc = new TextEncoder();
  let j = enc.encode(JSON.stringify(json));
  const pad = (n: number) => (n + 3) & ~3;
  const jp = new Uint8Array(pad(j.length)).fill(0x20); jp.set(j); j = jp;
  const bp = new Uint8Array(pad(bin.length)); bp.set(bin);
  const out = new Uint8Array(12 + 8 + j.length + 8 + bp.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true); dv.setUint32(4, 2, true); dv.setUint32(8, out.length, true);
  dv.setUint32(12, j.length, true); dv.setUint32(16, 0x4e4f534a, true); out.set(j, 20);
  const o = 20 + j.length;
  dv.setUint32(o, bp.length, true); dv.setUint32(o + 4, 0x004e4942, true); out.set(bp, o + 8);
  return out.buffer;
}

describe('glTF extraction (Node: texture-less)', () => {
  it('keeps translation-only nodes, bakes other transforms (tangents too), drops lights', async () => {
    const pos = new Float32Array([0, 0, 0, 0.1, 0, 0, 0, 0.1, 0]);
    const nrm = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
    const uv = new Float32Array([0, 0, 1, 0, 0, 1]);
    const tan = new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]);
    const idx = new Uint16Array([0, 1, 2, 0]);
    const parts = [pos, nrm, uv, tan, idx];
    const bin = new Uint8Array(parts.reduce((s, p) => s + p.byteLength, 0));
    const views: object[] = [];
    let off = 0;
    for (const p of parts) {
      bin.set(new Uint8Array(p.buffer), off);
      views.push({ buffer: 0, byteOffset: off, byteLength: p === idx ? 6 : p.byteLength });
      off += p.byteLength;
    }
    const q = [0, Math.SQRT1_2, 0, Math.SQRT1_2]; // 90° about y
    const json = {
      asset: { version: '2.0' },
      extensionsUsed: ['KHR_lights_punctual'],
      extensions: { KHR_lights_punctual: { lights: [{ type: 'point', intensity: 5 }] } },
      buffers: [{ byteLength: bin.length }],
      bufferViews: views,
      accessors: [
        { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [0.1, 0.1, 0] },
        { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3' },
        { bufferView: 2, componentType: 5126, count: 3, type: 'VEC2' },
        { bufferView: 3, componentType: 5126, count: 3, type: 'VEC4' },
        { bufferView: 4, componentType: 5123, count: 3, type: 'SCALAR' },
      ],
      materials: [{ pbrMetallicRoughness: { metallicFactor: 0 } }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2, TANGENT: 3 }, indices: 4, material: 0 }] }],
      nodes: [
        { name: 'a', mesh: 0, translation: [0.1, 1.2, 0.05] },
        { name: 'b', mesh: 0, translation: [0.3, 1.0, 0], rotation: q, scale: [2, 2, 2] },
        { name: 'lamp', extensions: { KHR_lights_punctual: { light: 0 } } },
      ],
      scenes: [{ nodes: [0, 1, 2] }],
      scene: 0,
    };
    const gltf = await new GLTFLoader().parseAsync(glb(json, bin), '');
    let lights = 0;
    gltf.scene.traverse((o) => { if ((o as THREE.Light).isLight) lights++; });
    expect(lights).toBe(1);
    const a = await extractSkin(gltf);
    expect(a.clusters.length).toBe(2);
    expect(a.maps.map ?? null).toBeNull();
    expect(a.maps.mask ?? null).toBeNull();
    const [ca, cb] = a.clusters;
    expect(ca.origin.toArray().map((x) => +x.toFixed(6))).toEqual([0.1, 1.2, 0.05]);
    expect(Object.keys(ca.geometry.attributes).sort()).toEqual(['normal', 'position', 'tangent', 'uv']);
    expect(a.maps.tangents).toBe(true);
    expect(Array.from(ca.geometry.getAttribute('position').array)).toEqual(Array.from(pos));
    // b: rotated and scaled → baked into the vertices, re-centred on its min corner; world positions kept
    const world = (c: typeof cb, i: number) => new THREE.Vector3().fromBufferAttribute(c.geometry.getAttribute('position') as THREE.BufferAttribute, i).add(c.origin);
    const R = new THREE.Matrix4().compose(new THREE.Vector3(0.3, 1.0, 0), new THREE.Quaternion(...q), new THREE.Vector3(2, 2, 2));
    for (let i = 0; i < 3; i++) {
      const want = new THREE.Vector3(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]).applyMatrix4(R);
      expect(world(cb, i).distanceTo(want)).toBeLessThan(1e-6);
    }
    const n0 = new THREE.Vector3().fromBufferAttribute(cb.geometry.getAttribute('normal') as THREE.BufferAttribute, 0);
    expect(n0.distanceTo(new THREE.Vector3(1, 0, 0))).toBeLessThan(1e-6);
    // the tangent turns with the node (+x → −z), its handedness stays
    const t0 = cb.geometry.getAttribute('tangent');
    expect(new THREE.Vector3(t0.getX(0), t0.getY(0), t0.getZ(0)).distanceTo(new THREE.Vector3(0, 0, -1))).toBeLessThan(1e-6);
    expect(t0.getW(0)).toBe(1);
    // the shared geometry of node a was not moved by b's bake
    expect(Array.from(ca.geometry.getAttribute('position').array)).toEqual(Array.from(pos));
    // the meshes carry no lights into the scene
    const tm = new TissueMaterials(fakeAnatomy);
    const sk = new ScanSkin(tm);
    sk.build(a);
    let inGroup = 0;
    sk.group.traverse((o) => { if ((o as THREE.Light).isLight) inGroup++; });
    expect(inGroup).toBe(0);
    expect(sk.meshes.length).toBe(2);
    sk.dispose();
    tm.dispose();
  });

  /** A one-triangle GLB: float or KHR_mesh_quantization positions (int16 normalized), optional tangents and an image. */
  function triGlb(o: { quantized?: boolean; tangent?: boolean; image?: boolean; node: object }): ArrayBuffer {
    const pos = o.quantized ? new Int16Array([0, 0, 0, 16383, 0, 0, 0, 16383, 0]) : new Float32Array([0, 0, 0, 0.5, 0, 0, 0, 0.5, 0]);
    const parts: ArrayBufferView[] = [pos, new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), new Float32Array([0, 0, 1, 0, 0, 1])];
    if (o.tangent) parts.push(new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]));
    if (o.image) parts.push(new Uint8Array([0x89, 0x50, 0x4e, 0x47, 1, 2, 3, 4])); // (not a decodable PNG)
    const bin = new Uint8Array(parts.reduce((s, p) => s + ((p.byteLength + 3) & ~3), 0));
    const views: object[] = [];
    let off = 0;
    for (const p of parts) {
      bin.set(new Uint8Array(p.buffer, p.byteOffset, p.byteLength), off);
      views.push({ buffer: 0, byteOffset: off, byteLength: p.byteLength });
      off += (p.byteLength + 3) & ~3;
    }
    const attributes: Record<string, number> = { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 };
    if (o.tangent) attributes.TANGENT = 3;
    const accessors: object[] = [
      o.quantized
        ? { bufferView: 0, componentType: 5122, normalized: true, count: 3, type: 'VEC3', min: [0, 0, 0], max: [16383, 16383, 0] }
        : { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [0.5, 0.5, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: 3, type: 'VEC2' },
    ];
    if (o.tangent) accessors.push({ bufferView: 3, componentType: 5126, count: 3, type: 'VEC4' });
    const json: Record<string, unknown> = {
      asset: { version: '2.0' },
      buffers: [{ byteLength: bin.length }],
      bufferViews: views,
      accessors,
      materials: [{ pbrMetallicRoughness: { metallicFactor: 0 }, ...(o.image ? { extras: { tsSurfaceMask: { index: 0 } } } : {}) }],
      meshes: [{ primitives: [{ attributes, material: 0 }] }],
      nodes: [{ name: 'n', mesh: 0, ...o.node }],
      scenes: [{ nodes: [0] }],
      scene: 0,
    };
    if (o.quantized) { json.extensionsUsed = ['KHR_mesh_quantization']; json.extensionsRequired = ['KHR_mesh_quantization']; }
    if (o.image) {
      json.images = [{ bufferView: views.length - 1, mimeType: 'image/png' }];
      json.textures = [{ source: 0 }];
    }
    return glb(json, bin);
  }

  it('bakes a non-translation node into quantized (normalized int16) positions in float, not clamped', async () => {
    const q = [0, Math.SQRT1_2, 0, Math.SQRT1_2];
    const node = { translation: [0.3, 1.0, 0], rotation: q, scale: [0.4, 0.4, 0.4] };
    const gltf = await new GLTFLoader().parseAsync(triGlb({ quantized: true, node }), '');
    const [c] = (await extractSkin(gltf)).clusters;
    const p = c.geometry.getAttribute('position');
    expect(p.array).toBeInstanceOf(Float32Array);
    const R = new THREE.Matrix4().compose(new THREE.Vector3(0.3, 1.0, 0), new THREE.Quaternion(...q), new THREE.Vector3(0.4, 0.4, 0.4));
    const raw = [[0, 0, 0], [16383 / 32767, 0, 0], [0, 16383 / 32767, 0]];
    for (let i = 0; i < 3; i++) {
      const want = new THREE.Vector3(...(raw[i] as [number, number, number])).applyMatrix4(R);
      expect(new THREE.Vector3().fromBufferAttribute(p as THREE.BufferAttribute, i).add(c.origin).distanceTo(want)).toBeLessThan(1e-6);
    }
  });

  it('normal map: decoded with the asset tangents (as baked), the derivative frame (green flipped) without them', async () => {
    for (const tangent of [false, true]) {
      const gltf = await new GLTFLoader().parseAsync(triGlb({ tangent, node: { translation: [0, 1, 0] } }), '');
      const a = await extractSkin(gltf);
      expect(!!a.clusters[0].geometry.getAttribute('tangent'), `tangent ${tangent}`).toBe(tangent);
      expect(a.maps.tangents).toBe(tangent);
      expect(a.maps.normalScale!.y, `tangent ${tangent}`).toBe(tangent ? 1 : -1);
    }
  });

  it('prewarm: with tangents the skin program is warmed with a tangent attribute', () => {
    const tm = new TissueMaterials(fakeAnatomy);
    tm.createSkin({ map: tex(), mask: tex(), tangents: true });
    const skin = tm.prewarmMeshes().find((x) => x.material === tm.skin)!;
    expect(Object.keys(skin.geometry.attributes).sort()).toEqual(['normal', 'position', 'tangent', 'uv']);
    expect(Object.keys(skinPrewarmGeometry(true).attributes).sort()).toEqual(['normal', 'position', 'tangent', 'uv']);
    tm.dispose();
  });

  it('an undecodable mask image leaves the skin without classes instead of failing', async () => {
    const g = globalThis as { self?: unknown };
    const hadSelf = 'self' in g;
    if (!hadSelf) g.self = globalThis; // (GLTFLoader reads self.URL for embedded images)
    const err = console.error;
    console.error = () => {};
    try {
      const gltf = await new GLTFLoader().parseAsync(triGlb({ image: true, node: { translation: [0, 1, 0] } }), '');
      const a = await extractSkin(gltf);
      expect(a.clusters.length).toBe(1);
      expect(a.maps.mask ?? null).toBeNull();
    } finally {
      console.error = err;
      if (!hadSelf) delete g.self;
    }
  });

  it('clusterFromMesh computes missing normals', () => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
    const mesh = new THREE.Mesh(g);
    mesh.position.set(1, 2, 3);
    mesh.updateMatrixWorld(true);
    const c = clusterFromMesh(mesh);
    expect(c.geometry.getAttribute('normal')).toBeDefined();
    expect(c.origin.toArray()).toEqual([1, 2, 3]);
  });
});

describe('LOD under-skin rule with the scan skin', () => {
  it('muscles stay hidden from outside while the skin covers the body, whatever occluder is off', () => {
    const scene = new THREE.Scene();
    const lod = new LodManager({ scene, anatomy: lodAnatomy(), materials: lodMaterials(), quality: QUALITY.find((q) => q.id === 'low')!, workers: 1 });
    type P = { qcam: THREE.Vector3; usHide: boolean; usKey: string; syncUnderSkin(s: AppState): void };
    const p = lod as unknown as P;
    const state = new AppState();
    const sync = () => { p.usKey = '?'; p.syncUnderSkin(state); return p.usHide; };
    p.qcam.set(0, 1, 1); // outside the capsule hull
    expect(sync()).toBe(true); // every occluder shown, outside: hidden (as before)
    lod.setLayerVisible('skeleton', false);
    expect(sync()).toBe(false); // an occluder off: the procedural rule shows them
    lod.skinCover = true;
    expect(sync()).toBe(true); // the scan skin alone hides them from outside
    state.xray = true;
    expect(sync()).toBe(false); // X-ray: a layer like any other
    state.xray = false;
    p.qcam.set(0, 1, 0); // inside the hull (the skin is not drawn there anyway)
    expect(sync()).toBe(false);
    lod.dispose();
    expect(LAYERS).toContain('muscles');
  });

  it('the skin taking over from the body chunks (or giving way) forgets the occlusion-query results', () => {
    const scene = new THREE.Scene();
    const lod = new LodManager({ scene, anatomy: lodAnatomy(), materials: lodMaterials(), quality: QUALITY.find((q) => q.id === 'low')!, workers: 1 });
    const culler = (lod as unknown as { culler: { forget(): void } }).culler;
    let n = 0;
    const forget = culler.forget.bind(culler);
    culler.forget = () => { n++; forget(); };
    const state = new AppState();
    const cam = new THREE.PerspectiveCamera(70, 1, 0.0005, 50);
    cam.position.set(0, 1, 3);
    cam.lookAt(0, 1, 0);
    cam.updateMatrixWorld();
    const step = (x = 0) => { cam.position.x = x; cam.updateMatrixWorld(); lod.update(cam, state); };
    step(0); step(1e-3);
    const n0 = n;
    lod.skinCover = true;
    step(2e-3);
    expect(n).toBe(n0 + 1);
    step(3e-3);
    expect(n).toBe(n0 + 1);
    lod.skinCover = false; // the camera entered the body: the closed scan no longer hides anything
    step(4e-3);
    expect(n).toBe(n0 + 2);
    lod.dispose();
  });
});
