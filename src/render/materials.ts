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
import { splitCoord } from './precision';
import { patchTissueShader } from './tissueShader';
import { warnMissing } from './shaderUtil';
import { updateCavity } from './cavity';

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
  private qualityId = '';
  private lastTime = 0;
  private camPos = new THREE.Vector3();
  /** Depth-only twin of the glass material (prepass, see the class comment). */
  readonly glassDepth: THREE.MeshPhysicalMaterial;
  private prepassFrame = -1;
  /** Glass chunks drawn by the last depth prepass (diagnostics). */
  prepassCount = 0;
  /** Include points that could not be patched (empty on a supported three.js version). */
  missing: string[] = [];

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
    };

    const layers = {} as Record<LayerId, THREE.Material>;
    for (const id of LAYERS) layers[id] = this.make(id);
    this.layers = layers;
    this.glassDepth = this.make('glass', true);
    layers.glass.onBeforeRender = (renderer, scene, camera) => this.glassPrepass(renderer, scene, camera);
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

  private make(id: LayerId, depthOnly = false): THREE.MeshPhysicalMaterial {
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
    m.defines = { TISSUE_BUMP: '', TS_BANDS: this.bands };
    if (glass) m.defines.TISSUE_GLASS = '';
    if (xray) m.defines.TISSUE_XRAY = '';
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
    m.customProgramCacheKey = () => `tissue-v3|${variant}|${m.defines?.TS_BANDS}`;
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

    if (state.quality.id !== this.qualityId) {
      this.qualityId = state.quality.id;
      const b = bandsForQuality(state.quality.id);
      if (b !== this.bands) {
        this.bands = b;
        for (const m of [...Object.values(this.layers), this.glassDepth]) {
          (m as THREE.MeshPhysicalMaterial).defines!.TS_BANDS = b;
          m.needsUpdate = true;
        }
      }
    }

    // X-ray fade
    const u = this.xrayU.uTsXray;
    const step = dt / XRAY_FADE;
    if (u.value < this.xrayTarget) u.value = Math.min(this.xrayTarget, u.value + step);
    else if (u.value > this.xrayTarget) u.value = Math.max(this.xrayTarget, u.value - step);
    if (this.xrayTarget === 0 && u.value <= 0) this.setBodyTransparent(false);

    // cavity occlusion seen from outside (gated by insideness, skin layer, X-ray blend)
    updateCavity(camera, state, u.value);
  }

  dispose(): void {
    for (const m of Object.values(this.layers)) m.dispose();
    this.glassDepth.dispose();
  }
}
