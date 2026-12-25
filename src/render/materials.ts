/**
 * Tissue materials for LOD chunk meshes. OWNER: render agent (docs/ARCHITECTURE.md §5.4).
 *
 * Chunk geometry attributes (contract with meshing/):
 *   position (vec3, LOCAL to the mesh; mesh.position = chunk origin), normal (vec3),
 *   color (vec3, LINEAR rgb), aMat (vec4: roughness, wetness, bump, patternId),
 *   aDepth (float, optional: signed distance to the body hull, m; cavity occlusion, see cavity.ts)
 *
 * One MeshPhysicalMaterial per layer, extended in onBeforeCompile (see tissueShader.ts):
 *  - albedo from vertex colours, roughness from aMat.x, wetness → lower roughness + clearcoat film,
 *  - distance-adaptive procedural relief by pattern id (pores, mucosal folds, bone pits, fibres, …),
 *  - backfaces flipped and tinted like cut flesh,
 *  - body layer: X-ray (transparent, Fresnel rim; the gut layer only seen from inside it), glass layer: transparent with Fresnel/specular,
 *  - cavity occlusion seen from outside (deep surfaces behind openings go dark; cavity.ts),
 *  - logarithmic depth written per vertex (keeps the GPU early depth test; see shaderUtil.ts).
 *
 * Glass is order-independent: right before the first glass chunk is drawn in a frame, every glass
 * chunk of the frame's transparent list is drawn into the depth buffer only (same program, so the
 * depths are bit-identical); the colour pass then keeps exactly the NEAREST glass surface per pixel.
 * Per-chunk back-to-front sorting cannot order interleaved membranes (cornea / pupil / lens, the two
 * faces of a thin membrane, overlapping LOD levels), which showed as light seams along chunk
 * borders and a crumpled, double-layered look; with the prepass blending order no longer matters.
 * The materials are shared by every chunk mesh of a layer and are mutated in place (never swapped),
 * so the LodManager can keep references.
 */
import * as THREE from 'three';
import type { Anatomy } from '../anatomy/registry';
import type { LayerId } from '../anatomy/types';
import { LAYERS } from '../anatomy/types';
import { hexToLinear } from '../anatomy/tissues';
import type { AppState } from '../app/state';
import { bakeNoiseSlice, NOISE_SIZE, splitCoord } from './precision';
import { patchTissueShader } from './tissueShader';
import { XRAY_SKIN } from './post';
import { DEPTH_PULL_MUSCLES, DEPTH_PULL_VESSELS, LIGHT_SET, LIGHT_SETS, type LightSet, warnMissing } from './shaderUtil';
import { CAVITY, updateCavity } from './cavity';
import { getActiveRenderer } from './renderer';
import { createFiberTable, syncFiberTable } from './fiberTable';
import { SKIN_CLASS_BUMP, SKIN_CLASS_WET, SKIN_ROUGH } from './skin/skinGlsl';

type U<T> = { value: T };

/**
 * Near fade of the glass layer (TISSUE_FRAG_ALPHA): a membrane closer than `from` observer sizes is not drawn,
 * from there to `to` it fades in. At rest 0.3–1.1: a stop 1 size from a membrane (the round window, 0.5 mm
 * at a 0.44 mm observer) still shows it. While the camera moves both ends grow with its speed (per size / s,
 * up to `maxSpeed`): only one (the nearest) glass surface is drawn per pixel, so in «Слух» the eardrum's cone
 * and the round window flashed — a pale veil filled the frame as the camera neared the membrane, and right after
 * it went through the first sheet the next one (the cone's apex, 1–2 sizes ahead) took over at full opacity
 * in one frame (2026-12-20: mean Y 47 → 91 at 1:16.7, 56 → 105 at 2:01.2). Flying at ≈ 2 sizes / s the
 * membrane now dissolves from ≈ 4 sizes ahead. `tau` smooths the speed (s): stopping in front of a membrane
 * brings it back over about a second.
 */
export const GLASS_NEAR = { from: 0.3, to: 1.1, fromPerSpeed: 0.5, toPerSpeed: 1.5, maxSpeed: 2, tau: 0.4, jump: 20 };

/** The glass near fade [from, to] (observer sizes) at a camera speed (observer sizes / s). */
export function glassNearRange(speed: number): [number, number] {
  const v = Math.min(Math.max(Number.isFinite(speed) ? speed : 0, 0), GLASS_NEAR.maxSpeed);
  return [GLASS_NEAR.from + GLASS_NEAR.fromPerSpeed * v, GLASS_NEAR.to + GLASS_NEAR.toPerSpeed * v];
}

/**
 * Glass near a glass surface: opacity × smoothstep(0, `dist` observer sizes, the camera's distance to the nearest
 * glass surface, inside or outside). Seen from outside, a membrane's front face is the nearest glass surface and
 * hides its far side (depth prepass); once the camera passed the front face the far side took over at full opacity
 * in one frame — «Глаз» 2026-12-20, 0:38.4: flying through the cornea into the aqueous humour (one glass volume,
 * cornea + anterior chamber) a pale veil filled the frame (mean Y 42 → 62 in one frame), and 1:08.7 inside the lens
 * (nested thin glass layers). Now it fades in over the first half size away from the surface:
 *  - every glass fragment fades, not only back faces: the far side's ragged folds at coarse detail face the camera
 *    and stood out as dark shards in the pupil while the rest was still faint;
 *  - on both sides of the surface: fading only inside left a 6-frame flash in the lens, where the camera passes
 *    thin gaps between its layers (outside → full opacity for a moment).
 * The surface the camera is near is near-faded anyway (GLASS_NEAR). The stops are ≥ 0.75 size from glass (anterior
 * chamber 0.9, pupil 0.75 sizes deep, the round window 1 size in front): unchanged.
 */
export const GLASS_WALL = { dist: 0.5 };

/** Opacity share of glass for a camera `dist` m from the nearest glass surface at observer size `scale` (GLASS_WALL). */
export function glassWallShare(dist: number, scale: number): number {
  if (!(dist >= 0)) return 1;
  const x = Math.min(dist / Math.max(GLASS_WALL.dist * scale, 1e-12), 1);
  return x * x * (3 - 2 * x);
}

/** Shared uniforms (same objects in every layer material). */
interface SharedUniforms {
  uTsCamHi: U<THREE.Vector3>;
  uTsCamLo: U<THREE.Vector3>;
  uTsDetail: U<number>;
  uTsBump: U<number>;
  uTsCoat: U<number>;
  /** Light scattered under a wet surface (tissueShader.ts tsScatter), colour patches of living tissue. */
  uTsScatter: U<number>;
  uTsMottle: U<number>;
  uTsTime: U<number>;
  uTsScale: U<number>;
  /** Glass near fade, from x to y observer sizes (glassNearRange). */
  uTsGlassNear: U<THREE.Vector2>;
  /** Opacity share of glass while the camera is near a glass surface (glassWallShare). */
  uTsGlassWall: U<number>;
  uTsBackTint: U<THREE.Color>;
  /**
   * Weights of the skin relief's two parts (TISSUE_FRAG_NORMAL): x the furrow network, y the pores. 1, 1 in
   * the atlas; the scan mode keeps mostly the pores (setSkinRelief: its skin has the scan's own normal map).
   */
  uTsSkinPat: U<THREE.Vector2>;
  /** Baked relief noise (precision.ts bakeNoiseSlice). */
  uTsNoise: U<THREE.DataTexture>;
  /** Muscle-fibre table (fiberTable.ts; aFiber ids → fibre fields). */
  uTsFib: U<THREE.DataTexture>;
}

/**
 * The baked relief noise (precision.ts bakeNoiseSlice) as a 2D texture: REPEAT (tileable), bilinear,
 * mipmapped (the shader picks the level from the band's texels per pixel).
 */
export function createNoiseTexture(): THREE.DataTexture {
  const t = new THREE.DataTexture(bakeNoiseSlice(), NOISE_SIZE, NOISE_SIZE, THREE.RGBAFormat, THREE.UnsignedByteType);
  t.colorSpace = THREE.NoColorSpace;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.magFilter = THREE.LinearFilter;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.generateMipmaps = true;
  t.flipY = false;
  t.unpackAlignment = 4;
  t.name = 'tissue:noise';
  t.needsUpdate = true;
  return t;
}

/** Seconds for the X-ray fade. */
const XRAY_FADE = 0.35;

/** Bump octave bands per quality preset (2 = cheaper on integrated GPUs). */
export function bandsForQuality(id: string): number {
  return id === 'low' ? 2 : 3;
}

/**
 * Maps of the textured scan skin (render/skin/scanSkin.ts). All optional: without them (Node tests, a
 * GLB without images) the skin is drawn with the skin tissue's flat values.
 */
export interface SkinMaps {
  /** Albedo (sRGB). */
  map?: THREE.Texture | null;
  /** Tangent-space normal map (decoded with the clusters' tangents, or the derivative frame without them). */
  normalMap?: THREE.Texture | null;
  /** The clusters carry vertex tangents (the program key and the prewarm geometry depend on it). */
  tangents?: boolean;
  normalScale?: THREE.Vector2 | null;
  /** ORM: roughness in the green channel. */
  roughnessMap?: THREE.Texture | null;
  /** Surface classes (skinGlsl.ts: r skin, g lips, b eye; matte = the rest), same UV layout as map. */
  mask?: THREE.Texture | null;
}

/** Prewarm geometry of the tissue chunk programs: one triangle with every chunk attribute. */
export function chunkPrewarmGeometry(): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 1e-3, 0, 0, 0, 1e-3, 0], 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute([1, 1, 1, 1, 1, 1, 1, 1, 1], 3));
  g.setAttribute('aMat', new THREE.Float32BufferAttribute(new Array(12).fill(0.5), 4));
  g.setAttribute('aDepth', new THREE.Float32BufferAttribute([0, 0, 0], 1));
  g.setAttribute('aOpen', new THREE.Float32BufferAttribute([2, 2, 2], 1));
  g.setAttribute('aFiber', new THREE.BufferAttribute(new Uint8Array(12), 4));
  return g;
}

/**
 * Prewarm geometry of the skin program: the attributes of a skin cluster (position, normal, uv, and the
 * tangent when the clusters have one: three's program key depends on it with a normal map).
 */
export function skinPrewarmGeometry(tangents = false): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 1e-3, 0, 0, 0, 1e-3, 0], 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1], 2));
  if (tangents) g.setAttribute('tangent', new THREE.Float32BufferAttribute([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1], 4));
  return g;
}

/**
 * Centre of the aortic valve and the unit axis of the outflow, from two POIs of the cardio module: the valve's own
 * look point and the view on that axis 3 cm above it. null without them (synthetic anatomies).
 */
export function aorticRoot(anatomy: Pick<Anatomy, 'pois'>): { c: THREE.Vector3; n: THREE.Vector3 } | null {
  const valve = anatomy.pois?.find((p) => p.id === 'cardio_aortic_valve')?.look;
  const above = anatomy.pois?.find((p) => p.id === 'cardio_tour_aortic_root')?.pos;
  if (!valve || !above) return null;
  const c = new THREE.Vector3(...valve);
  return { c, n: new THREE.Vector3(...above).sub(c).normalize() };
}

export class TissueMaterials {
  readonly layers: Record<LayerId, THREE.Material>;

  private readonly shared: SharedUniforms;
  private readonly xrayU = {
    uTsXray: { value: 0 },
    uTsXrayRim: { value: new THREE.Color(0.22, 0.5, 0.95).multiplyScalar(0.55) },
    // the body layer's underlay under the scan skin (setBodyUnderlay; 0 = off)
    uTsUnderlay: { value: 0 },
  };
  /** The gut layer's own X-ray blend: solid from outside like the other organs, translucent around an observer in it. */
  private readonly gutXrayU = { ...this.xrayU, uTsXray: { value: 0 }, uTsUnderlay: { value: 0 } };
  private xrayTarget = 0;
  private gutTarget = 0;
  private bodyTransparent = false;
  private bands = 3;
  /** Light set compiled into the programs (TS_LIGHTS, see shaderUtil.ts LIGHT_SETS). */
  private lightSet: LightSet = LIGHT_SETS.ALL;
  /** Program state whose light-set variants were pre-compiled (see prewarm). */
  private warmKey = '';
  private frames = 0;
  private dummy: THREE.Scene | null = null;
  private qualityId = '';
  private lastTime = 0;
  private camPos = new THREE.Vector3();
  /** Camera position of the previous update and the camera's smoothed speed (observer sizes / s; glassNearRange). */
  private readonly prevCam = new THREE.Vector3(NaN, NaN, NaN);
  private camSpeed = 0;
  /** Depth-only twin of the glass material (prepass, see the class comment). */
  readonly glassDepth: THREE.MeshPhysicalMaterial;
  /**
   * Muscle-fibre twins of the layer materials (TS_FIBERS: the fibre-field relief; layer material
   * userData.fiberTwin): chunks with fibre records draw with them (fiberTable.ts useFiberTwin).
   */
  private readonly fiberTwins: THREE.MeshPhysicalMaterial[] = [];
  private prepassFrame = -1;
  private readonly bodyPrepassFrame = new WeakMap<THREE.Material, number>();
  /** Glass chunks drawn by the last depth prepass (diagnostics). */
  prepassCount = 0;
  /** Include points that could not be patched (empty on a supported three.js version). */
  missing: string[] = [];
  /** Cavity occlusion constants (live tuning from the console: app.materials.cavity.openStrength = 0). */
  readonly cavity = CAVITY;
  /**
   * The textured scan skin (render/skin/scanSkin.ts; null until createSkin): outside the layers (one
   * program key per layer variant stays 3), but it shares the uniforms, the light sets, the relief bands,
   * the X-ray (transparency switch and fade), the physio hook and the prewarm of the tissue programs.
   */
  skin: THREE.MeshPhysicalMaterial | null = null;
  /** Per-class skin values (skinGlsl.ts; live-tunable from the console). */
  readonly skinU = {
    uTsSkinWet: { value: new THREE.Vector4(...SKIN_CLASS_WET) },
    uTsSkinBump: { value: new THREE.Vector4(...SKIN_CLASS_BUMP) },
    uTsSkinRough: { value: SKIN_ROUGH },
    uTsSkinMask: { value: null as THREE.Texture | null },
  };
  private bodyDrawn = true;
  /** The skin clusters carry tangents (SkinMaps.tangents: the prewarm geometry). */
  private skinTangents = false;

  /** Aortic valve frame of the vessel layer's depth pull (shaderUtil.ts DEPTH_PULL_ROOT). */
  private readonly root: { c: THREE.Vector3; n: THREE.Vector3 } | null;

  constructor(anatomy: Anatomy) {
    this.root = aorticRoot(anatomy);
    const back = anatomy.tissues.find((t) => t.key === 'subcutis');
    const bc = hexToLinear(back?.color ?? '#e6c46e');
    this.shared = {
      uTsCamHi: { value: new THREE.Vector3() },
      uTsCamLo: { value: new THREE.Vector3() },
      uTsDetail: { value: 40 },
      uTsBump: { value: 0.55 },
      uTsCoat: { value: 0.9 },
      uTsScatter: { value: 1 },
      uTsMottle: { value: 1 },
      uTsTime: { value: 0 },
      uTsScale: { value: 0.25 },
      uTsGlassNear: { value: new THREE.Vector2(GLASS_NEAR.from, GLASS_NEAR.to) },
      uTsGlassWall: { value: 1 },
      // a darker, redder variant of the subcutis colour for the inside of cut tissue
      uTsBackTint: { value: new THREE.Color(bc[0] * 0.55, bc[1] * 0.22, bc[2] * 0.18) },
      uTsSkinPat: { value: new THREE.Vector2(1, 1) },
      uTsNoise: { value: createNoiseTexture() },
      uTsFib: { value: createFiberTable() },
    };

    const layers = {} as Record<LayerId, THREE.Material>;
    for (const id of LAYERS) layers[id] = this.make(id);
    for (const id of LAYERS) {
      if (id === 'glass') continue; // (membranes have no fibre tissues)
      const t = this.make(id, false, true);
      layers[id].userData.fiberTwin = t;
      this.fiberTwins.push(t);
    }
    this.layers = layers;
    this.glassDepth = this.make('glass', true);
    layers.glass.onBeforeRender = (renderer, scene, camera) => this.glassPrepass(renderer, scene, camera);
    for (const id of ['body', 'gut'] as const) layers[id].onBeforeRender = (renderer, scene, camera) => this.bodyPrepass(renderer, scene, camera, layers[id]);
    this.applyLightSet(LIGHT_SET.value);
    LIGHT_SET.listeners.add(this.onLightSet);
  }

  /** Light set chosen by Lighting (this frame, before drawing): inactive lights compiled out. */
  private readonly onLightSet = (s: LightSet): void => this.applyLightSet(s);

  private applyLightSet(s: LightSet): void {
    if (s === this.lightSet) return;
    this.lightSet = s;
    this.setDefine('TS_LIGHTS', s);
  }

  /**
   * Depth prepass of all glass chunks of the current frame (runs once, before the first of them is
   * drawn: the transparent list is complete and sorted by then).
   */
  private glassPrepass(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.Camera): void {
    const frame = renderer.info.render.frame;
    if (frame === this.prepassFrame) return;
    this.prepassFrame = frame;
    this.prepassCount = this.drawDepth(renderer, scene, camera, this.layers.glass, this.glassDepth);
  }

  /**
   * Depth prepass of the translucent body (or skin) while the X-ray fades in or out: only its nearest surface is
   * blended, everywhere. Its chunks are drawn back to front by their centres, so a far wall can come after a near
   * one; near the opaque end of the fade the far wall then stood on the near one as brown holes (the oesophagus
   * after the left atrium, «Путь пищи»). At the full X-ray every wall
   * shows (a few % opacity each). The skin of the scan has no walls inside the body: its prepass ends at XRAY_SKIN
   * already, so that the finishing passes see the organs behind it (for the body layer that early end was a jump: seen
   * from inside the stomach, the far walls came in at 45 % opacity).
   */
  private bodyPrepass(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.Camera, m: THREE.Material): void {
    const u = (m === this.layers.gut ? this.gutXrayU : this.xrayU).uTsXray.value, frame = renderer.info.render.frame;
    if (!m.transparent || u <= 0 || u >= (m === this.skin ? XRAY_SKIN : 1) || this.bodyPrepassFrame.get(m) === frame) return;
    this.bodyPrepassFrame.set(m, frame);
    // the material itself, colour off, its sides one after the other as three.js draws a translucent two-sided
    // material: the same programs, so the colour pass meets bit-identical depths
    const side = m.side;
    m.colorWrite = false;
    m.depthWrite = true;
    for (const sd of side === THREE.DoubleSide && !m.forceSinglePass ? [THREE.BackSide, THREE.FrontSide] : [side]) {
      if (m.side !== sd) { m.side = sd; m.needsUpdate = true; }
      this.drawDepth(renderer, scene, camera, m, m);
    }
    if (m.side !== side) { m.side = side; m.needsUpdate = true; }
    m.colorWrite = true;
    m.depthWrite = false;
  }

  /** Draw the chunks of material `of` in the frame's transparent list with `depth` (a prepass); their number. */
  private drawDepth(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.Camera, of: THREE.Material, depth: THREE.Material): number {
    const list = renderer.renderLists?.get(scene, 0)?.transparent;
    let n = 0;
    if (list) {
      for (const item of list) {
        if (item.material !== of || !item.geometry) continue;
        const o = item.object;
        // (three.js sets these right before each draw; the prepass draws ahead of that)
        o.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse, o.matrixWorld);
        o.normalMatrix.getNormalMatrix(o.modelViewMatrix);
        // (item.group is null for our chunks: three's typings call it a GeometryGroup)
        renderer.renderBufferDirect(camera, scene, item.geometry, depth, o, item.group as unknown as THREE.GeometryGroup);
        n++;
      }
    }
    return n;
  }

  private make(id: LayerId, depthOnly = false, fibers = false): THREE.MeshPhysicalMaterial {
    const glass = id === 'glass';
    const xray = id === 'body' || id === 'gut';
    const m = new THREE.MeshPhysicalMaterial({
      name: `tissue:${id}`,
      vertexColors: true,
      side: THREE.DoubleSide,
      color: 0xffffff,
      roughness: 1,
      metalness: 0,
      // water / mucus film
      ior: 1.38,
      specularIntensity: 1,
      clearcoat: glass ? 0 : 1,
      clearcoatRoughness: 0.1,
      envMapIntensity: 1,
      transparent: glass && !depthOnly,
      depthWrite: !glass || depthOnly,
      opacity: 1,
    });
    if (glass) {
      // one draw with both faces (the prepass leaves only the nearest surface anyway); the depth
      // twin must use the same program: same side, not 'opaque' (no OPAQUE define), same key
      m.forceSinglePass = true;
      if (depthOnly) {
        m.name = 'tissue:glass-depth';
        m.colorWrite = false;
        m.blending = THREE.NoBlending;
      }
    }
    m.defines = { TISSUE_BUMP: '', TS_BANDS: this.bands, TS_LIGHTS: this.lightSet };
    if (glass) m.defines.TISSUE_GLASS = '';
    if (xray) m.defines.TISSUE_XRAY = '';
    if (fibers) { m.defines.TS_FIBERS = ''; m.name += '+fibers'; }
    const uniforms: Record<string, { value: unknown }> = { ...this.shared };
    if (xray) Object.assign(uniforms, id === 'gut' ? this.gutXrayU : this.xrayU);
    // per material (the program is shared): the vessels lie in front of the heart they share a surface with
    uniforms.uTsPull = { value: id === 'vessels' && this.root ? DEPTH_PULL_VESSELS : 0 };
    uniforms.uTsPullAll = { value: id === 'muscles' ? DEPTH_PULL_MUSCLES : 0 };
    if (this.root) { uniforms.uTsRootC = { value: this.root.c }; uniforms.uTsRootN = { value: this.root.n }; }
    m.onBeforeCompile = (shader) => {
      const missing = patchTissueShader(shader, uniforms);
      if (missing.length) {
        this.missing = missing;
        warnMissing(`tissue:${id}`, missing);
      }
    };
    const variant = glass ? 'glass' : xray ? 'body' : 'solid';
    m.customProgramCacheKey = () => `tissue-v5|${variant}|${m.defines?.TS_BANDS}|${m.defines?.TS_LIGHTS}`;
    return m;
  }

  /**
   * The textured scan skin's material (render/skin): a MeshPhysicalMaterial patched by the tissue shader
   * (variant 'skin', skinGlsl.ts) - FrontSide, no vertex colours, X-ray like the body layer. Created once;
   * a second call replaces its maps.
   */
  createSkin(maps: SkinMaps = {}): THREE.MeshPhysicalMaterial {
    const m = this.skin ?? new THREE.MeshPhysicalMaterial({
      name: 'tissue:skin-scan',
      vertexColors: false,
      side: THREE.FrontSide,
      color: 0xffffff,
      roughness: 1,
      metalness: 0,
      ior: 1.38,
      specularIntensity: 1,
      clearcoat: 1,
      clearcoatRoughness: 0.1,
      // a soft, warm retro-reflective sheen (the vellus hair and the stratum corneum's scatter): at grazing angles
      // the scanned skin reads as skin, not as a lacquered surface
      sheen: 0.35,
      sheenRoughness: 0.5,
      sheenColor: new THREE.Color(0.55, 0.38, 0.3),
      envMapIntensity: 1,
      transparent: this.bodyTransparent,
      depthWrite: !this.bodyTransparent,
      opacity: 1,
    });
    m.map = maps.map ?? null;
    m.normalMap = maps.normalMap ?? null;
    if (maps.normalScale) m.normalScale.copy(maps.normalScale);
    m.roughnessMap = maps.roughnessMap ?? null;
    if (this.skinTangents !== !!maps.tangents) {
      this.skinTangents = !!maps.tangents;
      this.disposeDummy();
    }
    // the class mask is sampled with the albedo's UVs (vMapUv)
    const mask = !!(maps.mask && maps.map);
    this.skinU.uTsSkinMask.value = mask ? maps.mask! : null;
    m.defines = {
      TISSUE_BUMP: '', TS_BANDS: this.bands, TS_LIGHTS: this.lightSet, TISSUE_XRAY: '', TS_SKIN: '', TS_NO_AMAT: '',
    };
    if (mask) m.defines.TS_SKIN_MASK = '';
    if (this.physio) m.defines.PHYSIO = '';
    if (!this.skin) {
      const uniforms: Record<string, { value: unknown }> = { ...this.shared, ...this.xrayU, ...this.skinU };
      m.onBeforeCompile = (shader) => {
        const missing = patchTissueShader(shader, uniforms, 'skin');
        if (missing.length) {
          this.missing = missing;
          warnMissing('tissue:skin-scan', missing);
        }
      };
      m.customProgramCacheKey = () =>
        `tissue-v5|skin|${m.defines?.TS_BANDS}|${m.defines?.TS_LIGHTS}|${m.defines?.TS_SKIN_MASK === undefined ? 0 : 1}`;
      this.skin = m;
    }
    m.needsUpdate = true;
    // the light-set variants of the new program are pre-compiled with the others (prewarm)
    this.warmKey = '';
    m.onBeforeRender = (renderer, scene, camera) => this.bodyPrepass(renderer, scene, camera, m);
    return m;
  }

  /**
   * Whether the body layer's chunks are drawn (material visibility; the meshing and its occlusion model
   * are unchanged). Off while the textured skin stands in for the outer surface (render/skin).
   */
  setBodyDrawn(on: boolean): void {
    if (this.bodyDrawn === on) return;
    this.bodyDrawn = on;
    const b = this.layers.body;
    b.visible = on;
    const twin = b.userData.fiberTwin as THREE.Material | undefined;
    if (twin) twin.visible = on;
  }

  /**
   * Weights of the skin relief's furrow network and pores (uTsSkinPat), for every program that draws skin:
   * the chunks and the textured scan skin alike, so the handover at the openings keeps the look.
   */
  setSkinRelief(furrows: number, pores: number): void {
    this.shared.uTsSkinPat.value.set(furrows, pores);
  }

  /**
   * The body layer as an underlay of the scan skin (tissueShader.ts TISSUE_FRAG_UNDERLAY): its chunks draw
   * only what lies deeper than `depth` (m) inside the hull — the walls of the openings beyond the scan's
   * collars; 0 = the whole layer (default). LodManager.skinWindows limits them to the openings.
   */
  setBodyUnderlay(depth: number): void {
    this.xrayU.uTsUnderlay.value = Math.max(depth, 0);
  }

  /** Whether the body layer's chunks are drawn (setBodyDrawn). */
  get bodyChunksDrawn(): boolean {
    return this.bodyDrawn;
  }

  /**
   * Pre-compile the textured skin's programs: opaque and X-ray, every light set, so neither the first
   * frame with the skin nor an X-ray switch or a skin crossing compiles in flight. Resolves when the
   * variant in use is linked (KHR_parallel_shader_compile; at once without a renderer - tests).
   */
  async warmSkin(camera: THREE.Camera): Promise<void> {
    const r = getActiveRenderer(), m = this.skin;
    let scene: THREE.Object3D = camera;
    while (scene.parent) scene = scene.parent;
    if (!r || !m || !(scene as THREE.Scene).isScene) return;
    const g = skinPrewarmGeometry(this.skinTangents);
    const d = new THREE.Scene();
    d.add(new THREE.Mesh(g, m));
    try {
      for (const tr of [false, true]) {
        for (const ls of Object.values(LIGHT_SETS)) {
          m.transparent = tr;
          m.depthWrite = !tr;
          m.defines!.TS_LIGHTS = ls;
          m.needsUpdate = true;
          r.compile(d, camera, scene as THREE.Scene);
        }
      }
    } catch (e) {
      console.warn('[render] skin program prewarm failed', e);
    } finally {
      m.transparent = this.bodyTransparent;
      m.depthWrite = !this.bodyTransparent;
      m.defines!.TS_LIGHTS = this.lightSet;
      m.needsUpdate = true;
    }
    try {
      await r.compileAsync(d, camera, scene as THREE.Scene);
    } catch (e) {
      console.warn('[render] skin program link failed', e);
    }
    g.dispose();
  }

  /** X-ray: make the body (skin) layer semi-transparent (smooth fade). */
  setXray(on: boolean): void {
    this.xrayTarget = on ? 1 : 0;
    if (on) this.setBodyTransparent(true);
  }

  /** The observer looks at the gut layer through X-ray from inside the stomach or the bowels (same fade as the body). */
  setGutXray(on: boolean): void {
    this.gutTarget = on ? 1 : 0;
  }

  /** Current X-ray blend (0…1); exposed for tests/UI. */
  get xray(): number {
    return this.xrayU.uTsXray.value;
  }

  private setBodyTransparent(t: boolean): void {
    if (this.bodyTransparent === t) return;
    this.bodyTransparent = t;
    // (the textured skin switches in the same frame: it is the body's outer surface)
    for (const m of this.skin ? [this.layers.body, this.skin] : [this.layers.body]) {
      m.transparent = t;
      m.depthWrite = !t;
      m.needsUpdate = true;
    }
  }

  /** Per-frame uniforms (camera distance–dependent bump frequency, time, observer scale). */
  update(camera: THREE.Camera, state: AppState, time: number): void {
    const dt = Math.min(Math.max(time - this.lastTime, 0), 0.1);
    this.lastTime = time;

    camera.getWorldPosition(this.camPos);
    const [hx, lx] = splitCoord(this.camPos.x);
    const [hy, ly] = splitCoord(this.camPos.y);
    const [hz, lz] = splitCoord(this.camPos.z);
    this.shared.uTsCamHi.value.set(hx, hy, hz);
    this.shared.uTsCamLo.value.set(lx, ly, lz);
    this.shared.uTsTime.value = time;
    this.shared.uTsScale.value = state.effectiveScale;
    this.updateGlassNear(dt, state.effectiveScale);
    this.shared.uTsGlassWall.value = glassWallShare(state.glassDist, state.effectiveScale);
    syncFiberTable(this.shared.uTsFib);

    if (state.quality.id !== this.qualityId) {
      this.qualityId = state.quality.id;
      const b = bandsForQuality(state.quality.id);
      if (b !== this.bands) {
        this.bands = b;
        this.setDefine('TS_BANDS', b);
      }
    }
    // (normally applied by the listener as soon as Lighting changes it)
    this.applyLightSet(LIGHT_SET.value);

    // X-ray fade
    const u = this.xrayU.uTsXray, g = this.gutXrayU.uTsXray;
    const step = dt / XRAY_FADE;
    const fade = (v: number, to: number) => (v < to ? Math.min(to, v + step) : Math.max(to, v - step));
    u.value = fade(u.value, this.xrayTarget);
    g.value = fade(g.value, this.gutTarget);
    if (this.xrayTarget === 0 && u.value <= 0) this.setBodyTransparent(false);
    const gut = this.layers.gut, t = this.gutTarget > 0 || g.value > 0;
    if (gut.transparent !== t) { gut.transparent = t; gut.depthWrite = !t; gut.needsUpdate = true; }

    // cavity occlusion seen from outside (gated by insideness, skin layer, X-ray blend)
    updateCavity(camera, state, u.value);

    if (++this.frames >= 3) this.prewarm(camera);
  }

  /**
   * The glass near fade from the camera's speed (glassNearRange). A jump of more than GLASS_NEAR.jump sizes in
   * one update (a teleport, a reload of the view) is not motion: the speed keeps its value.
   */
  private updateGlassNear(dt: number, scale: number): void {
    const s = Math.max(scale, 1e-9);
    if (dt > 0 && Number.isFinite(this.prevCam.x)) {
      const d = this.camPos.distanceTo(this.prevCam) / s;
      if (d < GLASS_NEAR.jump) this.camSpeed += (d / dt - this.camSpeed) * (1 - Math.exp(-dt / GLASS_NEAR.tau));
    }
    this.prevCam.copy(this.camPos);
    const [a, b] = glassNearRange(this.camSpeed);
    this.shared.uTsGlassNear.value.set(a, b);
  }

  /** Every tissue program material (layers + the glass depth twin). */
  private all(): THREE.MeshPhysicalMaterial[] {
    const all = [...Object.values(this.layers), this.glassDepth, ...this.fiberTwins] as THREE.MeshPhysicalMaterial[];
    if (this.skin) all.push(this.skin);
    return all;
  }

  private setDefine(key: string, value: number): void {
    for (const m of this.all()) {
      if (m.defines![key] === value) continue;
      m.defines![key] = value;
      m.needsUpdate = true;
    }
  }

  /**
   * Physiology animation (src/physio): the vertex displacement hook is compiled in (define PHYSIO)
   * only while the animation is drawn — switched off, the programs are exactly those without it.
   */
  setPhysio(on: boolean): void {
    if (this.physio === on) return;
    this.physio = on;
    for (const m of this.all()) {
      if (on) m.defines!.PHYSIO = '';
      else delete m.defines!.PHYSIO;
      m.needsUpdate = true;
    }
  }
  private physio = false;

  /** Light set currently compiled into the programs (diagnostics / tests). */
  get compiledLightSet(): LightSet {
    return this.lightSet;
  }

  /**
   * Pre-compile the other light-set variants of every tissue program (once per bands / X-ray state),
   * so crossing the skin never stalls on a shader compile: three.js keeps every program a material
   * used, and with KHR_parallel_shader_compile the driver compiles them in the background. Needs the
   * renderer and the scene (the camera is part of it: lights, environment and fog define the program).
   */
  private prewarm(camera: THREE.Camera): void {
    const key = `${this.bands}|${this.bodyTransparent}|${this.physio}`;
    if (key === this.warmKey) return;
    const r = getActiveRenderer();
    let scene: THREE.Object3D = camera;
    while (scene.parent) scene = scene.parent;
    if (!r || !(scene as THREE.Scene).isScene) return;
    this.warmKey = key;
    const mats = this.all();
    const dummy = this.prewarmScene(mats);
    try {
      for (const ls of Object.values(LIGHT_SETS)) {
        if (ls === this.lightSet) continue;
        for (const m of mats) { m.defines!.TS_LIGHTS = ls; m.needsUpdate = true; }
        r.compile(dummy, camera, scene as THREE.Scene);
      }
    } catch (e) {
      console.warn('[render] tissue program prewarm failed', e);
    } finally {
      for (const m of mats) { m.defines!.TS_LIGHTS = this.lightSet; m.needsUpdate = true; }
    }
  }

  /**
   * The prewarm scene: one tiny mesh per material, with the attributes of its geometry (they select
   * program features) - chunk attributes for the layers, skin cluster attributes for the skin (see
   * chunkPrewarmGeometry / skinPrewarmGeometry). Rebuilt when the set of materials changes.
   */
  private prewarmScene(mats: THREE.Material[]): THREE.Scene {
    const d = this.dummy;
    if (d && d.children.length === mats.length && d.children.every((c, i) => (c as THREE.Mesh).material === mats[i])) return d;
    this.disposeDummy();
    const g = chunkPrewarmGeometry();
    let gs: THREE.BufferGeometry | null = null;
    const s = new THREE.Scene();
    for (const m of mats) s.add(new THREE.Mesh(m === this.skin ? (gs ??= skinPrewarmGeometry(this.skinTangents)) : g, m));
    this.dummy = s;
    return s;
  }

  /** The prewarm meshes (diagnostics / tests): material and geometry of each. */
  prewarmMeshes(): readonly THREE.Mesh[] {
    return this.prewarmScene(this.all()).children as THREE.Mesh[];
  }

  private disposeDummy(): void {
    const gs = new Set((this.dummy?.children ?? []).map((c) => (c as THREE.Mesh).geometry));
    for (const g of gs) g.dispose();
    this.dummy = null;
  }

  dispose(): void {
    LIGHT_SET.listeners.delete(this.onLightSet);
    for (const m of Object.values(this.layers)) m.dispose();
    this.glassDepth.dispose();
    for (const m of this.fiberTwins) m.dispose();
    this.skin?.dispose();
    this.shared.uTsNoise.value.dispose();
    this.shared.uTsFib.value.dispose();
    this.disposeDummy();
  }
}
