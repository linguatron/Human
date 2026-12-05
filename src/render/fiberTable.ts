/**
 * The muscle-fibre table of the tissue shader (uTsFib): every fibre record compiled on the main thread
 * (sdf/fiber.ts fiberRegistry; chunk vertices carry the record's id in aFiber) as three RGBA32F texels
 * — (kind, origin), (axis, scale), (extra) — at x = id mod FIB_TABLE_W, y = 3·⌊id / FIB_TABLE_W⌋ + row.
 * Id 0 (no fibres) is an empty record.
 */
import * as THREE from 'three';
import { fiberRegistry, FIBER_LEN } from '../sdf/fiber';
import { FIB_TABLE_W } from './tissueShader';
import { getActiveRenderer } from './renderer';

/** Texel data of the records (Float32, RGBA, FIB_TABLE_W × 3·rows). */
export function fiberTableData(records = fiberRegistry()): { data: Float32Array; width: number; height: number } {
  const n = records.length + 1;
  const rows = Math.ceil(n / FIB_TABLE_W);
  const width = FIB_TABLE_W, height = 3 * rows;
  const data = new Float32Array(width * height * 4);
  for (const f of records) {
    const id = f[1];
    if (!(id > 0) || f.length < FIBER_LEN) continue;
    const x = id % FIB_TABLE_W, y = 3 * Math.floor(id / FIB_TABLE_W);
    const put = (row: number, a: number, b: number, c: number, d: number) => {
      const o = ((y + row) * width + x) * 4;
      data[o] = a; data[o + 1] = b; data[o + 2] = c; data[o + 3] = d;
    };
    put(0, f[0], f[2], f[3], f[4]);
    put(1, f[5], f[6], f[7], f[8]);
    put(2, f[9], f[10], f[11], f[12]);
  }
  return { data, width, height };
}

function makeTexture(): THREE.DataTexture {
  const { data, width, height } = fiberTableData();
  const t = new THREE.DataTexture(data, width, height, THREE.RGBAFormat, THREE.FloatType);
  t.colorSpace = THREE.NoColorSpace;
  t.minFilter = THREE.NearestFilter;
  t.magFilter = THREE.NearestFilter;
  t.generateMipmaps = false;
  t.flipY = false;
  t.name = 'tissue:fibers';
  t.userData.records = fiberRegistry().length;
  t.needsUpdate = true;
  return t;
}

/** The fibre table texture for the uniform (call once; then syncFiberTable every frame). */
export function createFiberTable(): THREE.DataTexture {
  nativeProvokingVertex(getActiveRenderer());
  return makeTexture();
}

/**
 * Draw `mesh` — a chunk with muscle-fibre records — with the fibre twin of whatever tissue material it
 * is assigned (material.userData.fiberTwin, materials.ts: the same material compiled with TS_FIBERS,
 * the fibre-field relief). Chunks without records keep the program without it (no flat varying, no
 * fibre code, no aFiber upload: views without fibres cost exactly what they did before). The mesh
 * keeps its assigned layer material (LodManager compares and assigns it every frame); reading
 * `mesh.material` (three.js' render lists) returns the twin, synced with the state other code
 * changes on the layer material (backface culling: side; X-ray: transparency, depth writes).
 */
export function useFiberTwin(mesh: THREE.Mesh): void {
  let base = mesh.material as THREE.Material;
  Object.defineProperty(mesh, 'material', {
    configurable: true,
    enumerable: true,
    get: () => fiberTwinOf(base),
    set: (m: THREE.Material) => { base = m; },
  });
}

/** The fibre twin of a tissue material, its render state synced (the material itself without one). */
export function fiberTwinOf(m: THREE.Material): THREE.Material {
  const t = m?.userData?.fiberTwin as THREE.Material | undefined;
  if (!t) return m;
  if (t.side !== m.side || t.transparent !== m.transparent || t.depthWrite !== m.depthWrite) {
    t.side = m.side;
    t.transparent = m.transparent;
    t.depthWrite = m.depthWrite;
    t.needsUpdate = true;
  }
  t.visible = m.visible;
  t.opacity = m.opacity;
  return t;
}

/** Whether a chunk's aFiber data has any record (id lo ≠ 0). */
export function hasFiberRecords(fiber: Uint8Array, vertexCount: number): boolean {
  for (let v = 0; v < vertexCount; v++) if (fiber[4 * v] | fiber[4 * v + 1]) return true;
  return false;
}

interface ProvokingVertexExt {
  FIRST_VERTEX_CONVENTION_WEBGL: number;
  provokingVertexWEBGL(mode: number): void;
}
const PV_DONE = new WeakSet<object>();

/**
 * The tissue shader's fibre record id is a flat varying (vTsFibId). WebGL's provoking vertex is the
 * LAST vertex of a triangle; ANGLE on Metal / Vulkan / D3D emulates that convention for programs with
 * flat varyings by rewriting the index buffer of every draw (measured on ANGLE Metal: +0.4 ms GPU per
 * frame at 1024×768, in every view). Any vertex of a triangle serves for the record (the mesher gives a
 * triangle's vertices the same record except along boundaries, where the crossfade weight hides which
 * one wins), so the context switches to the native FIRST convention where WEBGL_provoking_vertex
 * exists — no other program of the app has flat varyings. Re-applied after a context restore.
 * Returns whether the FIRST convention is active.
 */
export function nativeProvokingVertex(r: THREE.WebGLRenderer | null): boolean {
  if (!r) return false;
  const gl = r.getContext() as WebGL2RenderingContext;
  const apply = (): boolean => {
    const ext = gl.getExtension('WEBGL_provoking_vertex') as ProvokingVertexExt | null;
    if (!ext) return false;
    ext.provokingVertexWEBGL(ext.FIRST_VERTEX_CONVENTION_WEBGL);
    return true;
  };
  const ok = apply();
  if (!PV_DONE.has(gl)) {
    PV_DONE.add(gl);
    const c = gl.canvas as HTMLCanvasElement | OffscreenCanvas;
    if (typeof (c as EventTarget).addEventListener === 'function') (c as EventTarget).addEventListener('webglcontextrestored', () => apply());
  }
  return ok;
}

/**
 * Keep the uniform's table up to date with the registry (records compiled later, e.g. by a module
 * rebuilt at run time): a new texture when it grew. O(1) when unchanged.
 */
export function syncFiberTable(u: { value: THREE.DataTexture }): void {
  if (u.value.userData.records === fiberRegistry().length) return;
  const old = u.value;
  u.value = makeTexture();
  old.dispose();
}
