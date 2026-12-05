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
 *  - body layer: X-ray (transparent, Fresnel rim), glass layer: transparent with Fresnel/specular,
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
import { LIGHT_SET, LIGHT_SETS, type LightSet, warnMissing } from './shaderUtil';
import { CAVITY, updateCavity } from './cavity';
import { getActiveRenderer } from './renderer';
import { createFiberTable, syncFiberTable } from './fiberTable';

type U<T> = { value: T };

/** Shared uniforms (same objects in every layer material). */
interface SharedUniforms {
  uTsCamHi: U<THREE.Vector3>;
  uTsCamLo: U<THREE.Vector3>;
  uTsDetail: U<number>;
  uTsBump: U<number>;
  uTsCoat: U<number>;
  uTsTime: U<number>;
  uTsScale: U<number>;
  uTsBackTint: U<THREE.Color>;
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

export class TissueMaterials {
  readonly layers: Record<LayerId, THREE.Material>;

  private readonly shared: SharedUniforms;
  private readonly xrayU = { uTsXray: { value: 0 }, uTsXrayRim: { value: new THREE.Color(0.22, 0.5, 0.95).multiplyScalar(0.55) } };
  private xrayTarget = 0;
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
  /** Depth-only twin of the glass material (prepass, see the class comment). */
  readonly glassDepth: THREE.MeshPhysicalMaterial;
  /**
   * Muscle-fibre twins of the layer materials (TS_FIBERS: the fibre-field relief; layer material
   * userData.fiberTwin): chunks with fibre records draw with them (fiberTable.ts useFiberTwin).
   */
  private readonly fiberTwins: THREE.MeshPhysicalMaterial[] = [];
  private prepassFrame = -1;
  /** Glass chunks drawn by the last depth prepass (diagnostics). */
  prepassCount = 0;
  /** Include points that could not be patched (empty on a supported three.js version). */
  missing: string[] = [];
  /** Cavity occlusion constants (live tuning from the console: app.materials.cavity.openStrength = 0). */
  readonly cavity = CAVITY;

  constructor(anatomy: Anatomy) {
    const back = anatomy.tissues.find((t) => t.key === 'subcutis');
    const bc = hexToLinear(back?.color ?? '#e6c46e');
    this.shared = {
      uTsCamHi: { value: new THREE.Vector3() },
      uTsCamLo: { value: new THREE.Vector3() },
      uTsDetail: { value: 40 },
      uTsBump: { value: 0.55 },
      uTsCoat: { value: 0.9 },
      uTsTime: { value: 0 },
      uTsScale: { value: 0.25 },
      // a darker, redder variant of the subcutis colour for the inside of cut tissue
      uTsBackTint: { value: new THREE.Color(bc[0] * 0.55, bc[1] * 0.22, bc[2] * 0.18) },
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
    const glass = this.layers.glass;
    const list = renderer.renderLists?.get(scene, 0)?.transparent;
    let n = 0;
    if (list) {
      for (const item of list) {
        if (item.material !== glass || !item.geometry) continue;
        const o = item.object;
        // (three.js sets these right before each draw; the prepass draws ahead of that)
        o.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse, o.matrixWorld);
        o.normalMatrix.getNormalMatrix(o.modelViewMatrix);
        // (item.group is null for our chunks: three's typings call it a GeometryGroup)
        renderer.renderBufferDirect(camera, scene, item.geometry, this.glassDepth, o, item.group as unknown as THREE.GeometryGroup);
        n++;
      }
    }
    this.prepassCount = n;
  }

  private make(id: LayerId, depthOnly = false, fibers = false): THREE.MeshPhysicalMaterial {
    const glass = id === 'glass';
    const xray = id === 'body';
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
    if (xray) Object.assign(uniforms, this.xrayU);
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

  /** X-ray: make the body (skin) layer semi-transparent (smooth fade). */
  setXray(on: boolean): void {
    this.xrayTarget = on ? 1 : 0;
    if (on) this.setBodyTransparent(true);
  }

  /** Current X-ray blend (0…1); exposed for tests/UI. */
  get xray(): number {
    return this.xrayU.uTsXray.value;
  }

  private setBodyTransparent(t: boolean): void {
    if (this.bodyTransparent === t) return;
    this.bodyTransparent = t;
    const m = this.layers.body;
    m.transparent = t;
    m.depthWrite = !t;
    m.needsUpdate = true;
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
    const u = this.xrayU.uTsXray;
    const step = dt / XRAY_FADE;
    if (u.value < this.xrayTarget) u.value = Math.min(this.xrayTarget, u.value + step);
    else if (u.value > this.xrayTarget) u.value = Math.max(this.xrayTarget, u.value - step);
    if (this.xrayTarget === 0 && u.value <= 0) this.setBodyTransparent(false);

    // cavity occlusion seen from outside (gated by insideness, skin layer, X-ray blend)
    updateCavity(camera, state, u.value);

    if (++this.frames >= 3) this.prewarm(camera);
  }

  /** Every tissue program material (layers + the glass depth twin). */
  private all(): THREE.MeshPhysicalMaterial[] {
    return [...Object.values(this.layers), this.glassDepth, ...this.fiberTwins] as THREE.MeshPhysicalMaterial[];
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
    if (!this.dummy) {
      // one tiny mesh per material, with every chunk attribute (they select program features)
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 1e-3, 0, 0, 0, 1e-3, 0], 3));
      g.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
      g.setAttribute('color', new THREE.Float32BufferAttribute([1, 1, 1, 1, 1, 1, 1, 1, 1], 3));
      g.setAttribute('aMat', new THREE.Float32BufferAttribute(new Array(12).fill(0.5), 4));
      g.setAttribute('aDepth', new THREE.Float32BufferAttribute([0, 0, 0], 1));
      g.setAttribute('aOpen', new THREE.Float32BufferAttribute([2, 2, 2], 1));
      g.setAttribute('aFiber', new THREE.BufferAttribute(new Uint8Array(12), 4));
      this.dummy = new THREE.Scene();
      for (const m of mats) this.dummy.add(new THREE.Mesh(g, m));
    }
    try {
      for (const ls of Object.values(LIGHT_SETS)) {
        if (ls === this.lightSet) continue;
        for (const m of mats) { m.defines!.TS_LIGHTS = ls; m.needsUpdate = true; }
        r.compile(this.dummy, camera, scene as THREE.Scene);
      }
    } catch (e) {
      console.warn('[render] tissue program prewarm failed', e);
    } finally {
      for (const m of mats) { m.defines!.TS_LIGHTS = this.lightSet; m.needsUpdate = true; }
    }
  }

  dispose(): void {
    LIGHT_SET.listeners.delete(this.onLightSet);
    for (const m of Object.values(this.layers)) m.dispose();
    this.glassDepth.dispose();
    for (const m of this.fiberTwins) m.dispose();
    this.shared.uTsNoise.value.dispose();
    this.shared.uTsFib.value.dispose();
    const d = this.dummy?.children[0] as THREE.Mesh | undefined;
    d?.geometry.dispose();
    this.dummy = null;
  }
}
