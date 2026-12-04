/**
 * LOD crack probe (diagnostics; see LodManager "2:1 balance" and LodManager.cracks): background that
 * shows through the meshes where the anatomy has a surface.
 *
 * The frame is drawn twice over two solid clear colours (the studio backdrop hidden): the pixels that
 * change with the clear colour show the background. Of those, the ones enclosed by geometry (not
 * connected to the image border) and lying in a thin gap — geometry within `gap` px on both sides,
 * horizontally or vertically — are crack candidates: a legitimate view of the background (between the
 * legs, out of a nostril) is a wide region whose rim has geometry on one side only. A candidate is a
 * defect when the ray through it hits the exact SDF (sphere tracing of `free`, the distance to the
 * visible solids): a seam between chunks, not a gap in the anatomy.
 */
import * as THREE from 'three';

/** Pixels whose green channel differs by more than 128 between the two renders (pure background;
 *  edge pixels mixed with geometry differ less). RGBA rows as read by readPixels. */
export function backgroundMask(a: Uint8Array, b: Uint8Array, w: number, h: number): Uint8Array {
  const m = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) if (Math.abs(a[i * 4 + 1] - b[i * 4 + 1]) > 128) m[i] = 1;
  return m;
}

/**
 * Crack candidates of a background mask: background pixels not connected to the image border
 * (4-neighbourhood) with geometry within `gap` px on both sides along x or along y.
 */
export function crackCandidates(mask: Uint8Array, w: number, h: number, gap = 4): { background: number; enclosed: number; candidates: number[] } {
  const out = new Uint8Array(w * h), st: number[] = [];
  const push = (i: number): void => {
    if (mask[i] && !out[i]) { out[i] = 1; st.push(i); }
  };
  for (let x = 0; x < w; x++) { push(x); push((h - 1) * w + x); }
  for (let y = 0; y < h; y++) { push(y * w); push(y * w + w - 1); }
  while (st.length) {
    const i = st.pop()!, x = i % w, y = (i / w) | 0;
    if (x > 0) push(i - 1);
    if (x < w - 1) push(i + 1);
    if (y > 0) push(i - w);
    if (y < h - 1) push(i + w);
  }
  const geo = (x: number, y: number): boolean => x >= 0 && y >= 0 && x < w && y < h && !mask[y * w + x];
  let background = 0, enclosed = 0;
  const candidates: number[] = [];
  for (let i = 0; i < w * h; i++) {
    if (!mask[i]) continue;
    background++;
    if (out[i]) continue;
    enclosed++;
    const x = i % w, y = (i / w) | 0;
    let l = false, r = false, u = false, d = false;
    for (let k = 1; k <= gap; k++) {
      l ||= geo(x - k, y); r ||= geo(x + k, y); u ||= geo(x, y - k); d ||= geo(x, y + k);
    }
    if ((l && r) || (u && d)) candidates.push(i);
  }
  return { background, enclosed, candidates };
}

/** Sphere tracing of a distance function along a unit ray: true when it reaches a surface before maxT. */
export function rayHits(
  free: (x: number, y: number, z: number) => number, o: THREE.Vector3, d: THREE.Vector3, t0: number, maxT: number, steps = 400,
): boolean {
  let t = t0;
  for (let s = 0; s < steps && t < maxT; s++) {
    const v = free(o.x + d.x * t, o.y + d.y * t, o.z + d.z * t);
    if (v < Math.max(5e-6, 1e-3 * t)) return true;
    t += Math.max(v * 0.9, 1e-6);
  }
  return false;
}

export interface CrackReport {
  /** Background pixels, those enclosed by geometry, the thin-gap candidates among them. */
  background: number;
  enclosed: number;
  candidates: number;
  /** Candidates whose ray was traced (a strided sample of at most maxRays) and the defects among all
   *  candidates (hits × stride). */
  tested: number;
  defects: number;
  /** Defect pixel indices (readPixels order: row 0 at the bottom), at most 4096. */
  pixels: number[];
  width: number;
  height: number;
}

export interface CrackOptions {
  gap?: number;
  maxRays?: number;
  maxT?: number;
  /** Objects hidden for the two renders (the studio backdrop). */
  hide?: THREE.Object3D[];
}

/**
 * Probe the current frame: renders scene/camera twice (clear colours green and magenta), restores
 * the clear colour and the hidden objects. `free` is the distance to the visible solids.
 */
export function probeCracks(
  renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.PerspectiveCamera,
  free: (x: number, y: number, z: number) => number, opts: CrackOptions = {},
): CrackReport {
  const { gap = 4, maxRays = 300, maxT = 1.5, hide = [] } = opts;
  const gl = renderer.getContext();
  const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
  const read = (): Uint8Array => {
    const px = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return px;
  };
  const vis = hide.map((o) => o.visible);
  for (const o of hide) o.visible = false;
  const cc = new THREE.Color();
  renderer.getClearColor(cc);
  const ca = renderer.getClearAlpha();
  let a: Uint8Array, b: Uint8Array;
  try {
    renderer.setClearColor(0x00ff00, 1);
    renderer.render(scene, camera);
    a = read();
    renderer.setClearColor(0xff00ff, 1);
    renderer.render(scene, camera);
    b = read();
  } finally {
    renderer.setClearColor(cc, ca);
    hide.forEach((o, i) => { o.visible = vis[i]; });
  }
  const mask = backgroundMask(a, b, w, h);
  const { background, enclosed, candidates } = crackCandidates(mask, w, h, gap);
  const stride = Math.max(1, Math.ceil(candidates.length / maxRays));
  camera.updateMatrixWorld();
  const o = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld), q = new THREE.Vector3();
  let tested = 0, hit = 0;
  const pixels: number[] = [];
  for (let k = 0; k < candidates.length; k += stride) {
    const i = candidates[k], x = i % w, y = (i / w) | 0;
    q.set(((x + 0.5) / w) * 2 - 1, ((y + 0.5) / h) * 2 - 1, 0.5).unproject(camera).sub(o).normalize();
    tested++;
    if (rayHits(free, o, q, camera.near, maxT)) {
      hit++;
      if (pixels.length < 4096) pixels.push(i);
    }
  }
  return { background, enclosed, candidates: candidates.length, tested, defects: hit * stride, pixels, width: w, height: h };
}
