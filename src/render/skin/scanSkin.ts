/**
 * The textured scan skin (the default body; `?skin=procedural` turns it off; plan: out/tripo/design/plan.md, phase P3).
 *
 * A decimated, textured scan of the body surface drawn instead of the procedural body layer's outer
 * surface while the camera is outside the body. Default (no flag): nothing here runs, the app is unchanged.
 *
 * Asset contract (GLB; dev asset: public/skin/skin.glb, not committed):
 *  - positions in S-space metres = the atlas frame (x = the person's left, y up, z forward);
 *  - one node per cluster (~20 cm), translation-only node matrices, positions local to the node (the
 *    physio vertex hook needs a translation-only model matrix: physio/glsl.ts PHYSIO_VERT_BEGIN); other
 *    node transforms are baked into the vertices here (and the cluster re-centred);
 *  - attributes POSITION, NORMAL, TEXCOORD_0 and TANGENT (anything else is dropped). The normal map is
 *    decoded with the vertex tangents it was baked against (skin_assets README §2: per-vertex frames,
 *    bitangent = cross(n, t)·w, three.js's convention); a mesh without tangents falls back to the
 *    derivative tangent frame, which differs per triangle from the baked one — the map then shows the
 *    triangles as facets; EXT_meshopt_compression / KHR_mesh_quantization allowed (MeshoptDecoder); an
 *    optional _AREST (rest position, reserved for the scan-space runtime) is kept;
 *  - one material: baseColorTexture (sRGB), normalTexture, metallicRoughnessTexture (ORM: roughness in
 *    green), and extras.tsSurfaceMask = { index } → the surface-class mask texture (skinGlsl.ts);
 *  - lights, cameras and everything but the mesh geometry are ignored.
 *
 * Loading never reaches App.start: the GLTFLoader and the decoder are imported on demand, and any error
 * leaves status 'failed' with the procedural skin in place. The first frame is not delayed; tools that
 * capture images wait for App.skinReady (tools/views, tools/video/plate.js).
 *
 * Drawing (App.frame → update / syncOrder): shown with the body layer while the camera is outside the
 * hull (with a hysteresis band), never inside the body. While it is shown the procedural body layer is
 * not drawn (TissueMaterials.setBodyDrawn: a stand-in for the future OUTER chunk class) and the muscles
 * stay hidden from outside (LodManager.skinCover). Render order −1 when opaque (with the chunks, before
 * the occlusion queries at −0.5), 2 in X-ray (after the glass at 1 and the translucent body chunks).
 */
import * as THREE from 'three';
import type { GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { SkinMaps, TissueMaterials } from '../materials';
import { getActiveRenderer } from '../renderer';
import { createEyeballs, type Eyeballs } from './eyeballs';
import { EYE_LOOK_UNIFORMS } from '../eyeLook';
import { createFur, headSurface, type FurSurface } from './fur';
import { hairField, hairFieldTexture, sewHairField, type HairField } from './hairField';

export type SkinStatus = 'off' | 'loading' | 'ready' | 'failed';

/** Render order of the opaque skin (CHUNK_RENDER_ORDER: before the occlusion queries at −0.5). */
export const SKIN_ORDER_OPAQUE = -1;
/** Render order of the X-ray skin: after the glass (1) and the translucent body chunks (−1). */
export const SKIN_ORDER_XRAY = 2;
/**
 * Pad of each cluster's culling sphere (m): the physio displacement of the skin (breathing moves the
 * chest and abdominal wall by several mm) stays inside it.
 */
export const SKIN_CULL_PAD = 0.02;
/**
 * Hysteresis of the outside test, all of it outside the hull: the skin hides as soon as the camera is inside
 * (the body chunks - lumen walls included - are drawn wherever the camera can be inside), and shows again
 * once the hull distance exceeds this many observer sizes (at least SKIN_HYST_MIN m).
 */
export const SKIN_HYST = 0.05;
/**
 * Duration (s) of the dissolve the video recorder draws over a handover of the skin to the body chunks (and
 * back): at an opening the scan's narrow nostril gives way to the atlas's wider vestibule in one frame, which
 * reads as a cut. The app itself swaps at once; tools/video/plate.js renders the previous state again for this
 * long and blends it out (ScanSkin.dissolve, App.renderSkinState).
 */
export const SKIN_FADE = 0.5;
export const SKIN_HYST_MIN = 2e-4;
/** Attributes kept from the asset (aRest: _AREST, reserved). */
const KEEP = new Set(['position', 'normal', 'tangent', 'uv', 'aRest']);

/** A cluster of the skin: geometry local to `origin` (the mesh position). */
export interface SkinCluster {
  geometry: THREE.BufferGeometry;
  origin: THREE.Vector3;
  name: string;
}

export interface SkinAsset {
  clusters: SkinCluster[];
  maps: SkinMaps;
  /** Which way the painted hair runs (manifest sets). */
  hair?: HairField | null;
}

/** The scan skin is the default body; `?skin=procedural` shows the old procedural body instead. */
export function scanSkinRequested(search: string): boolean {
  return new URLSearchParams(search).get('skin') !== 'procedural';
}

/**
 * Asset URL: the manifest of the scan skin set `<base>skin/v2/manifest.json` (loadSkinManifest), or
 * `?skinAsset=<file>.glb` from `<base>skin/` (a self-contained GLB with its maps: loadSkinGlb).
 * `?skinSet=<folder>` picks another manifest set beside v2 (e.g. `v2_approved`, the owner-approved files kept
 * when a set is replaced: an A/B of the change).
 */
export function scanSkinUrl(search: string, base: string): string {
  const q = new URLSearchParams(search);
  const a = q.get('skinAsset');
  const dir = `${base.endsWith('/') ? base : `${base}/`}skin/`;
  if (a && /^[\w.-]+\.glb$/.test(a)) return dir + a;
  const set = q.get('skinSet');
  return `${dir}${set && /^\w[\w-]*$/.test(set) ? set : 'v2'}/manifest.json`;
}

/** Tiers of a skin manifest. */
export type SkinTier = 'hi' | 'mobile' | 'first';

/** The tier: `?skinTier=hi|mobile|first` (default hi). */
export function scanSkinTier(search: string): SkinTier {
  const t = new URLSearchParams(search).get('skinTier');
  return t === 'mobile' || t === 'first' ? t : 'hi';
}

/** A tier of the skin manifest (skin_assets/glb_v2/manifest.json): the GLB and its texture files. */
interface ManifestTier {
  files: { glb: string; color: string; normal: string; orm?: string; mask?: string };
}

/**
 * Feather of the class mask (texels of the mask, Gaussian sigma; maskFromClasses). The mask is a per-texel class
 * map (2K over the whole body: a texel is ~0.3-0.5 mm on the face); sampled NEAREST, the lips' gloss and the
 * eye / matte borders followed the texel grid as visible steps along the vermilion border. Each class's
 * indicator is blurred and remapped by smoothstep(0.5, 1, ·): the transition lies inside the class's own texels
 * (its weight is 0 on every texel of the neighbouring class - no lip wetness on the skin), and the result is
 * sampled with linear filtering and mipmaps.
 */
export const MASK_FEATHER = 1.25;

/** Lets the page draw and answer between two pieces of work (the skin is prepared on the main thread while it loads). */
const breathe = (): Promise<void> => new Promise((r) => setTimeout(r));

/** Separable Gaussian (sigma in texels, clamped edges) of a w × h float field, in place; worked out only where the field changes. */
function blurField(a: Float32Array, w: number, h: number, sigma: number): void {
  const r = Math.ceil(3 * sigma);
  const k = new Float32Array(2 * r + 1);
  let sum = 0;
  for (let i = -r; i <= r; i++) sum += k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma));
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  const line = new Float32Array(Math.max(w, h));
  for (const [lines, n, step, next] of [[h, w, 1, w], [w, h, w, 1]] as const) for (let l = 0; l < lines; l++) {
    const o = l * next;
    for (let i = 0; i < n; i++) line[i] = a[o + i * step];
    // `same`: how many equal values end at i + r (a mask is flat but for the borders of its classes)
    let same = r + 1;
    for (let i = 1; i < r; i++) same = line[i] === line[i - 1] ? same + 1 : 1;
    for (let i = 0; i < n; i++) {
      const e = i + r;
      same = e >= n || line[e] === line[e - 1] ? same + 1 : 1;
      if (same > 2 * r) continue;
      let acc = 0;
      for (let q = -r; q <= r; q++) acc += k[q + r] * line[Math.min(n - 1, Math.max(0, i + q))];
      a[o + i * step] = acc;
    }
  }
}

/**
 * The class mask of the manifest sets (R8 grey, value = 32 × class: 0 skin, 1 lips, 2 hair, 3 briefs,
 * 4 nails, 5 eye, 6 brows) as the material's mask (skinGlsl.ts: r skin, g lips, b eye, matte = none of them;
 * a: hair and brows among the matte ones, drawn as strands), feathered inside each class (MASK_FEATHER; 0: the
 * hard per-texel classes) and linearly filtered.
 */
export function maskFromClasses(grey: Uint8ClampedArray | Uint8Array, w: number, h: number, stride = 4, feather = MASK_FEATHER): THREE.DataTexture {
  const n = w * h;
  // lips, eye, matte (hair, briefs, nails, brows), of it hair and brows; skin = the rest
  const ind = [new Float32Array(n), new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  for (let i = 0; i < n; i++) {
    const c = Math.round(grey[i * stride] / 32);
    if (c === 1) ind[0][i] = 1;
    else if (c === 5) ind[1][i] = 1;
    else if (c !== 0) ind[2][i] = 1;
    if (c === 2 || c === 6) ind[3][i] = 1;
  }
  if (feather > 0) {
    for (const a of ind) {
      blurField(a, w, h, feather);
      for (let i = 0; i < n; i++) {
        const t = Math.min(Math.max((a[i] - 0.5) * 2, 0), 1);
        a[i] = t * t * (3 - 2 * t);
      }
    }
  }
  const out = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    const l = Math.round(ind[0][i] * 255), e = Math.round(ind[1][i] * 255), m = Math.round(ind[2][i] * 255);
    out[i * 4] = Math.max(0, 255 - l - e - m);
    out[i * 4 + 1] = l;
    out[i * 4 + 2] = e;
    out[i * 4 + 3] = Math.round(ind[3][i] * 255);
  }
  const t = new THREE.DataTexture(out, w, h, THREE.RGBAFormat);
  t.colorSpace = THREE.NoColorSpace;
  t.magFilter = THREE.LinearFilter;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.generateMipmaps = true;
  t.flipY = false;
  t.needsUpdate = true;
  return t;
}

async function fetchBitmap(url: string): Promise<ImageBitmap> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  // (glTF UV convention: v down, no flip; colour management by three.js, not the decoder)
  return createImageBitmap(await r.blob(), { imageOrientation: 'none', colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
}

async function texture(url: string, srgb: boolean): Promise<THREE.Texture> {
  const t = new THREE.Texture(await fetchBitmap(url));
  t.flipY = false;
  t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
  t.generateMipmaps = true;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.needsUpdate = true;
  return t;
}

async function maskTexture(url: string): Promise<THREE.DataTexture> {
  const b = await fetchBitmap(url);
  const c = new OffscreenCanvas(b.width, b.height);
  const g = c.getContext('2d', { willReadFrequently: true })!;
  g.drawImage(b, 0, 0);
  return maskFromClasses(g.getImageData(0, 0, b.width, b.height).data, b.width, b.height);
}

/** The direction field of the painted hair (null: no hair class, or no canvas to read the colours with). */
function hairOf(map: THREE.Texture, mask: THREE.DataTexture | null): HairField | null {
  try {
    const m = mask?.image as { data: Uint8Array; width: number; height: number } | undefined;
    if (!m?.data) return null;
    const W = 1024, c = new OffscreenCanvas(W, W), g = c.getContext('2d', { willReadFrequently: true })!;
    g.drawImage(map.image as ImageBitmap, 0, 0, W, W);
    const at = (i: number) => Math.floor((((i % W) + 0.5) * m.width) / W) + m.width * Math.floor(((Math.floor(i / W) + 0.5) * m.height) / W);
    return hairField(g.getImageData(0, 0, W, W).data, W, (i) => m.data[4 * at(i) + 3] / 255);
  } catch (e) {
    console.warn('[skin] no direction field for the hair:', e);
    return null;
  }
}

/**
 * Load a tier of a skin manifest set (skin_assets/glb_v2: meshopt GLBs without images, the maps as files
 * beside them): the GLB's clusters and the tier's colour / normal / ORM / class-mask textures.
 */
export async function loadSkinManifest(url: string, tier: SkinTier): Promise<SkinAsset> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const man = (await r.json()) as { tiers: Record<string, ManifestTier> };
  const T = man.tiers[tier];
  if (!T) throw new Error(`skin manifest: no tier '${tier}'`);
  const dir = url.slice(0, url.lastIndexOf('/') + 1);
  const f = T.files;
  const [asset, map, normalMap, roughnessMap, mask] = await Promise.all([
    loadSkinGlb(dir + f.glb),
    texture(dir + f.color, true),
    texture(dir + f.normal, false),
    f.orm ? texture(dir + f.orm, false) : Promise.resolve(null),
    f.mask ? maskTexture(dir + f.mask) : Promise.resolve(null),
  ]);
  // (the normal maps are baked against the GLB's vertex tangents and decoded with them; without tangents
  // the derivative frame of the same UVs, whose bitangent is flipped for glTF's v-down UVs: see extractSkin)
  const tangents = asset.clusters.every((c) => !!c.geometry.getAttribute('tangent'));
  await breathe();
  const hair = hairOf(map, mask);
  await breathe();
  if (hair) sewHairField(hair, asset.clusters);
  await breathe();
  return { clusters: asset.clusters, maps: { map, normalMap, normalScale: new THREE.Vector2(1, tangents ? 1 : -1), tangents, roughnessMap, mask }, hair };
}

function translationOnly(m: THREE.Matrix4): boolean {
  const e = m.elements;
  const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
  for (let i = 0; i < 12; i++) if (Math.abs(e[i] - I[i]) > 1e-9) return false;
  return e[15] === 1;
}

/** A plain float32 copy of an attribute (decodes normalized / quantized integers). */
function float32(a: THREE.BufferAttribute | THREE.InterleavedBufferAttribute): THREE.BufferAttribute {
  const n = a.count, k = a.itemSize, out = new Float32Array(n * k);
  for (let i = 0; i < n; i++) for (let j = 0; j < k; j++) out[i * k + j] = a.getComponent(i, j);
  return new THREE.BufferAttribute(out, k);
}

/**
 * One cluster from a mesh of the asset (its world matrix must be up to date): the geometry keeps
 * position / normal / uv (and _AREST as aRest); a translation-only matrix becomes the origin, any other
 * matrix is baked into the vertices, which are then re-centred on their min corner (1 mm grid).
 */
export function clusterFromMesh(mesh: THREE.Mesh): SkinCluster {
  const plain = translationOnly(mesh.matrixWorld);
  // (GLTFLoader shares one geometry between the nodes of a mesh: a baked copy must not move the others)
  const g = plain ? mesh.geometry : mesh.geometry.clone();
  const rest = g.getAttribute('_arest');
  if (rest) g.setAttribute('aRest', rest);
  for (const k of Object.keys(g.attributes)) if (!KEEP.has(k)) g.deleteAttribute(k);
  g.morphAttributes = {};
  const origin = new THREE.Vector3();
  if (plain) {
    origin.setFromMatrixPosition(mesh.matrixWorld);
  } else {
    // (quantized glTF data - KHR_mesh_quantization's normalized integers, dequantized by this very node
    // matrix - would be clamped to [-1, 1] by the bake: decode to float32 first)
    for (const k of ['position', 'normal', 'tangent']) {
      const a = g.getAttribute(k);
      if (a && (a.normalized || !(a.array instanceof Float32Array))) g.setAttribute(k, float32(a));
    }
    g.applyMatrix4(mesh.matrixWorld);
    // (a mirroring node flips the bitangent: the tangent's handedness w with it)
    const t = g.getAttribute('tangent');
    if (t && mesh.matrixWorld.determinant() < 0) for (let i = 0; i < t.count; i++) t.setW(i, -t.getW(i));
    g.computeBoundingBox();
    const mn = g.boundingBox!.min;
    origin.set(Math.floor(mn.x * 1000) / 1000, Math.floor(mn.y * 1000) / 1000, Math.floor(mn.z * 1000) / 1000);
    g.translate(-origin.x, -origin.y, -origin.z);
  }
  if (!g.getAttribute('normal')) g.computeVertexNormals();
  // (tangents are used only all or none: a cluster without them would need another program)
  if (g.getAttribute('tangent') && !g.getAttribute('uv')) g.deleteAttribute('tangent');
  g.boundingBox = null;
  g.boundingSphere = null;
  return { geometry: g, origin, name: mesh.name };
}

/** Clusters and maps of a parsed glTF (GLTFLoader result). */
export async function extractSkin(gltf: GLTF): Promise<SkinAsset> {
  gltf.scene.updateMatrixWorld(true);
  const clusters: SkinCluster[] = [];
  let mat: THREE.MeshStandardMaterial | null = null;

  gltf.scene.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh || (o as THREE.SkinnedMesh).isSkinnedMesh || (o as THREE.InstancedMesh).isInstancedMesh) return;
    if (!mesh.geometry.getAttribute('position')) return;
    const m = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    if (!mat && (m as THREE.MeshStandardMaterial)?.isMeshStandardMaterial) mat = m as THREE.MeshStandardMaterial;
    clusters.push(clusterFromMesh(mesh));
  });
  const maps: SkinMaps = {};
  const m = mat as THREE.MeshStandardMaterial | null;
  if (m) {
    maps.map = m.map;
    maps.normalMap = m.normalMap;
    // (GLTFLoader flips y for meshes without tangents - the derivative frame of glTF's UV convention - and
    // keeps it for meshes with tangents, which the skin draws with; mixed sets lose their tangents below)
    maps.normalScale = m.normalScale?.clone() ?? null;
    maps.roughnessMap = m.roughnessMap;
    const idx = (m.userData?.tsSurfaceMask as { index?: number } | undefined)?.index;
    if (typeof idx === 'number') {
      // (GLTFLoader resolves a texture whose image fails to decode as null, like the other maps: the
      // skin then draws without classes instead of failing as a whole)
      const mask = (await gltf.parser.getDependency('texture', idx)) as THREE.Texture | null;
      if (mask) {
        mask.colorSpace = THREE.NoColorSpace;
        maps.mask = mask;
      }
    }
  }
  // (one program for all clusters: tangents only if every cluster has them; the derivative frame then
  // needs GLTFLoader's flip, which it applied only to the materials of meshes without tangents)
  if (clusters.some((c) => !c.geometry.getAttribute('tangent')) && clusters.some((c) => c.geometry.getAttribute('tangent'))) {
    for (const c of clusters) c.geometry.deleteAttribute('tangent');
    if (maps.normalScale) maps.normalScale.y = -Math.abs(maps.normalScale.y);
  }
  maps.tangents = clusters.length > 0 && clusters.every((c) => !!c.geometry.getAttribute('tangent'));
  return { clusters, maps };
}

/** Load the skin GLB (GLTFLoader and MeshoptDecoder imported on demand). */
export async function loadSkinGlb(url: string): Promise<SkinAsset> {
  const [{ GLTFLoader }, { MeshoptDecoder }] = await Promise.all([
    import('three/examples/jsm/loaders/GLTFLoader.js'),
    import('three/examples/jsm/libs/meshopt_decoder.module.js'),
  ]);
  await MeshoptDecoder.ready;
  const loader = new GLTFLoader();
  loader.setMeshoptDecoder(MeshoptDecoder);
  return extractSkin(await loader.loadAsync(url));
}

export class ScanSkin {
  /** The cluster meshes (added to the scene by the app; hidden until ready and outside). */
  readonly group = new THREE.Group();
  readonly meshes: THREE.Mesh[] = [];
  status: SkinStatus = 'loading';
  error = '';
  /** Drawn this frame (update). */
  drawn = false;
  /**
   * The last handover within SKIN_FADE (a flight, not a jump or the first frame): the state before it and its
   * weight in the dissolve (1 → 0), null otherwise. Read by the video recorder.
   */
  get dissolve(): { prev: boolean; w: number } | null {
    return this.swapAge < SKIN_FADE ? { prev: !this.drawn, w: 1 - this.swapAge / SKIN_FADE } : null;
  }
  /** Resolves when loading ends: true ready, false failed (the procedural skin stays). */
  readonly ready: Promise<boolean>;
  private settle!: (ok: boolean) => void;
  private outside: boolean | null = null;
  /** Time (s) since the last handover (dissolve); Infinity: none to dissolve. */
  private swapAge = Infinity;
  /** Last frame's skin could be drawn (ready, body layer shown): a swap from there is a handover. */
  private couldDraw = false;
  private order = SKIN_ORDER_OPAQUE;
  /** Lashes, brows and loose strands of hair (fur.ts); not in X-ray. */
  private fur: THREE.Mesh | null = null;
  /** The eyeballs behind the lid fissures (eyeballs.ts); not in X-ray. */
  private eyes: Eyeballs | null = null;
  /** Stands in for the mouth behind the parted lips (plugMouth); not in X-ray. */
  private plug: THREE.Mesh | null = null;

  constructor(private readonly materials: TissueMaterials) {
    this.group.name = 'scan-skin';
    this.group.visible = false;
    this.ready = new Promise((r) => (this.settle = r));
  }

  /** Meshes for decoded clusters (one shared material: TissueMaterials.createSkin), the hairs and the eyes. */
  build(asset: SkinAsset): void {
    for (const step of this.steps(asset)) step();
  }

  /** The pieces of build(): load() lets the page breathe between them. */
  private steps(asset: SkinAsset): (() => void)[] {
    let head: FurSurface | null = null;
    return [
      () => this.buildClusters(asset),
      () => { head = headSurface(asset.clusters, asset.maps.mask, asset.hair); },
      () => {
        if (asset.hair) EYE_LOOK_UNIFORMS.uTsHairDir.value = hairFieldTexture(asset.hair);
        this.fur = createFur(head!);
        if (this.fur) this.group.add(this.fur);
      },
      () => {
        this.eyes = createEyeballs(head!, this.materials.skin!);
        if (this.eyes) this.group.add(...this.eyes.meshes);
      },
    ];
  }

  private buildClusters(asset: SkinAsset): void {
    const m = this.materials.createSkin(asset.maps);
    m.sheen = 0; // (the skin's own light response has the down on it: skinGlsl.ts tsSkinDirect)
    for (const c of asset.clusters) {
      const g = c.geometry;
      g.computeBoundingSphere();
      g.boundingSphere!.radius += SKIN_CULL_PAD;
      const mesh = new THREE.Mesh(g, m);
      mesh.name = `scan-skin:${c.name}`;
      mesh.position.copy(c.origin);
      mesh.matrixAutoUpdate = false;
      mesh.updateMatrix();
      mesh.renderOrder = this.order;
      this.group.add(mesh);
      this.meshes.push(mesh);
    }
  }

  /**
   * A dark body behind the parted lips (`at`: their middle) until `built`: before the walls of the mouth are there,
   * the studio behind the head showed between the lips as a blue slit.
   */
  plugMouth(at: readonly [number, number, number], built: Promise<unknown>): void {
    const m = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), new THREE.MeshBasicMaterial({ name: 'scan-skin:mouth', color: 0x160706 }));
    m.scale.set(0.03, 0.014, 0.02);
    m.position.set(at[0], at[1], at[2] - 0.03);
    this.group.add((this.plug = m));
    void built.then(() => {
      m.removeFromParent();
      m.geometry.dispose();
      m.material.dispose();
      this.plug = null;
    });
  }

  /** Load the asset, upload its textures and compile its programs (never throws). */
  async load(url: string, camera: THREE.Camera, tier: SkinTier = 'hi'): Promise<boolean> {
    try {
      const asset = url.endsWith('.json') ? await loadSkinManifest(url, tier) : await loadSkinGlb(url);
      if (!asset.clusters.length) throw new Error('no meshes in the skin asset');
      const r = getActiveRenderer();
      if (r) {
        const aniso = Math.min(8, r.capabilities.getMaxAnisotropy());
        for (const t of [asset.maps.map, asset.maps.normalMap, asset.maps.roughnessMap, asset.maps.mask]) {
          if (!t) continue;
          t.anisotropy = aniso;
          r.initTexture(t);
        }
      }
      for (const step of this.steps(asset)) { step(); await breathe(); }
      await this.materials.warmSkin(camera);
      this.status = 'ready';
    } catch (e) {
      this.fail(e);
    }
    this.settle(this.status === 'ready');
    return this.status === 'ready';
  }

  private fail(e: unknown): void {
    this.status = 'failed';
    this.error = String((e as Error)?.message ?? e);
    console.warn('[skin] the scan skin is unavailable, the procedural skin stays:', e);
    for (const m of this.meshes) m.geometry.dispose();
    this.dropFur();
    this.group.clear();
    this.meshes.length = 0;
  }

  /**
   * Per frame: whether the skin is drawn — loaded, the body layer shown and the camera outside the hull
   * (`hullD`: the hull's signed distance at the camera's rest point, m; hidden below 0, shown again above
   * SKIN_HYST × `scale`). Never inside: while it is drawn the body chunks are not, and inside the hull the
   * camera is in a lumen or opening whose walls are body chunks.
   */
  update(v: { body: boolean; hullD: number; scale: number; dt?: number }): boolean {
    const band = Math.max(SKIN_HYST * v.scale, SKIN_HYST_MIN);
    if (Number.isFinite(v.hullD)) {
      if (this.outside === null) this.outside = v.hullD > 0;
      else if (this.outside && v.hullD < 0) this.outside = false;
      else if (!this.outside && v.hullD > band) this.outside = true;
    }
    const was = this.drawn, could = this.couldDraw;
    this.couldDraw = this.status === 'ready' && v.body;
    this.drawn = this.couldDraw && this.outside !== false;
    this.group.visible = this.drawn;
    // a handover in flight (not a load, the body layer switched, a frame without dt) starts a dissolve
    const dt = v.dt !== undefined && Number.isFinite(v.dt) ? Math.max(v.dt, 0) : Infinity;
    if (this.drawn !== was && could && this.couldDraw && dt < Infinity) this.swapAge = 0;
    else this.swapAge += dt;
    return this.drawn;
  }

  /** Render order for the material's current transparency (call right before rendering). */
  syncOrder(): void {
    const o = this.materials.skin?.transparent ? SKIN_ORDER_XRAY : SKIN_ORDER_OPAQUE;
    // the hairs and the eyeballs dissolve with the skin (without them the sockets showed dark pink for a moment)
    const x = this.materials.xray;
    if (this.plug) this.plug.visible = x === 0;
    // (translucent, they are drawn with the skin or after it: before it, the skin's depth prepass would hide the glass)
    if (this.fur) { this.fur.visible = x < 1; this.fur.renderOrder = Math.max(1.5, o + 0.2); (this.fur.material as THREE.ShaderMaterial).uniforms.uFade.value = 1 - x; }
    this.eyes?.setVisible(x < 1, o);
    if (o === this.order) return;
    this.order = o;
    for (const m of this.meshes) m.renderOrder = o;
  }

  private dropFur(): void {
    this.fur?.geometry.dispose();
    (this.fur?.material as THREE.Material | undefined)?.dispose();
    this.fur = null;
    this.eyes?.dispose();
    this.eyes = null;
    EYE_LOOK_UNIFORMS.uTsHairDir.value?.dispose();
    EYE_LOOK_UNIFORMS.uTsHairDir.value = null;
  }

  dispose(): void {
    for (const m of this.meshes) m.geometry.dispose();
    this.dropFur();
    const s = this.materials.skin;
    for (const t of [s?.map, s?.normalMap, s?.roughnessMap, this.materials.skinU.uTsSkinMask.value]) t?.dispose();
    this.group.removeFromParent();
    this.group.clear();
    this.meshes.length = 0;
  }
}
