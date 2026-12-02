/**
 * Main-thread spatial queries against the compiled anatomy: collision distance, region lookup,
 * surface projection. Cheap enough to call a few dozen times per frame.
 */
import type { CNode, V3 } from '../sdf/types';
import { evalD, evalInfo, type Info } from '../sdf/evalScalar';
import type { Anatomy } from './registry';
import type { LayerId } from './types';
import { LAYERS } from './types';
import type { AppState, Region } from '../app/state';

export interface FreeInfo { d: number; layer: LayerId | null; lid: number; tid: number }

export class AnatomyRuntime {
  private info: Info = { d: 0, tid: 0, lid: 0 };
  private solidCache: { id: LayerId; root: CNode }[] = [];
  private solidKey: Record<LayerId, boolean> | null = null;

  constructor(public readonly anatomy: Anatomy, private readonly state: AppState) {}

  /** Solid layers that currently collide (visible solid layers). Cached until state.layers changes. */
  private solidRoots(): { id: LayerId; root: CNode }[] {
    // AppState.setLayer replaces the layers object, so identity is a valid cache key
    if (this.solidKey === this.state.layers) return this.solidCache;
    const out: { id: LayerId; root: CNode }[] = [];
    for (const id of LAYERS) {
      const L = this.anatomy.layers[id];
      if (L.solid && L.root && this.state.layers[id]) out.push({ id, root: L.root });
    }
    this.solidCache = out;
    this.solidKey = this.state.layers;
    return out;
  }

  /** Distance to the nearest visible solid surface (positive = free space). */
  free(x: number, y: number, z: number): number {
    let best = Infinity;
    for (const L of this.solidRoots()) {
      const d = evalD(L.root, x, y, z);
      if (d < best) best = d;
    }
    return best;
  }

  freeInfo(x: number, y: number, z: number): FreeInfo {
    const r: FreeInfo = { d: Infinity, layer: null, lid: 0, tid: 0 };
    for (const L of this.solidRoots()) {
      evalInfo(L.root, x, y, z, this.info);
      if (this.info.d < r.d) { r.d = this.info.d; r.layer = L.id; r.lid = this.info.lid; r.tid = this.info.tid; }
    }
    return r;
  }

  /**
   * Normalised gradient of free() (points away from the nearest surface). Central differences:
   * the tetrahedral stencil invents a sideways component along creases of min()/max().
   */
  freeGradient(x: number, y: number, z: number, eps: number): V3 {
    const gx = this.free(x + eps, y, z) - this.free(x - eps, y, z);
    const gy = this.free(x, y + eps, z) - this.free(x, y - eps, z);
    const gz = this.free(x, y, z + eps) - this.free(x, y, z - eps);
    const l = Math.hypot(gx, gy, gz) || 1;
    return [gx / l, gy / l, gz / l];
  }

  /** Signed distance to the outer body shape (negative inside the body). */
  hullD(x: number, y: number, z: number): number {
    return this.anatomy.hull ? evalD(this.anatomy.hull, x, y, z) : 1;
  }

  /** Signed distance to all cavities (negative inside a lumen). */
  lumenD(x: number, y: number, z: number): number {
    return this.anatomy.lumens ? evalD(this.anatomy.lumens, x, y, z) : 1;
  }

  /** Distance + tissue + label of a specific layer at a point. */
  layerInfo(layer: LayerId, x: number, y: number, z: number): Info | null {
    const root = this.anatomy.layers[layer].root;
    if (!root) return null;
    return evalInfo(root, x, y, z, { d: 0, tid: 0, lid: 0 });
  }

  /** What structure is the observer in / near. */
  region(x: number, y: number, z: number): Region {
    const A = this.anatomy;
    const lab = (lid: number) => (lid > 0 ? A.labels[lid] ?? null : null);
    // inside a solid (noclip)? keepInside: name the solid, not a cavity carved next to it
    for (const id of LAYERS) {
      const L = A.layers[id];
      if (!L.solid || !L.root || !this.state.layers[id]) continue;
      evalInfo(L.root, x, y, z, this.info, true);
      if (this.info.d < 0) return { lid: this.info.lid, label: lab(this.info.lid), where: 'solid', layer: id };
    }
    // inside a cavity: name the cavity itself, not the nearest structure protruding into it
    if (A.lumens) {
      evalInfo(A.lumens, x, y, z, this.info, true);
      if (this.info.d < 0) return { lid: this.info.lid, label: lab(this.info.lid), where: 'lumen' };
    }
    // otherwise: the nearest visible surface — read its label ON the surface (far from a surface the
    // dominant leaf of an approximate field is not necessarily the nearest one)
    let best = Infinity, bestRoot: CNode | null = null;
    const consider = (root: CNode | null) => {
      if (!root) return;
      const d = evalD(root, x, y, z);
      if (d < best) { best = d; bestRoot = root; }
    };
    const inside = this.hullD(x, y, z) < 0;
    if (!inside && A.hull && this.state.layers.body) consider(A.hull);
    else for (const id of (inside ? ['organs', 'vessels', 'nervous', 'skeleton'] : ['organs', 'skeleton', 'vessels', 'nervous']) as LayerId[]) {
      if (this.state.layers[id]) consider(A.layers[id].root);
    }
    if (!bestRoot) return { lid: 0, label: null, where: inside ? 'cavity' : 'outside' };
    const lid = this.surfaceLid(bestRoot, x, y, z, best);
    return { lid, label: lab(lid), where: inside ? 'cavity' : 'outside' };
  }

  /** Label of the surface point of `root` nearest to (x,y,z): a few Newton steps, then evalInfo. */
  private surfaceLid(root: CNode, x: number, y: number, z: number, d0: number): number {
    let d = d0;
    for (let i = 0; i < 5 && Math.abs(d) > 2e-5; i++) {
      const e = Math.max(Math.abs(d) * 0.01, 1e-6);
      const gx = evalD(root, x + e, y, z) - evalD(root, x - e, y, z);
      const gy = evalD(root, x, y + e, z) - evalD(root, x, y - e, z);
      const gz = evalD(root, x, y, z + e) - evalD(root, x, y, z - e);
      const l = Math.hypot(gx, gy, gz) / (2 * e);
      if (!(l > 1e-6)) break;
      const s = d / (l * l * 2 * e);
      x -= gx * s; y -= gy * s; z -= gz * s;
      d = evalD(root, x, y, z);
    }
    // read the label just inside the surface so the owning structure (not empty space) answers
    evalInfo(root, x, y, z, this.info, true);
    return this.info.lid;
  }

  /**
   * Project a point onto the nearest visible solid surface (few Newton steps).
   * Returns null if no surface within maxDist.
   */
  projectToSurface(p: V3, maxDist: number): { p: V3; n: V3; tid: number; layer: LayerId } | null {
    let x = p[0], y = p[1], z = p[2];
    for (let i = 0; i < 6; i++) {
      const d = this.free(x, y, z);
      if (Math.abs(d) > maxDist) return null;
      const g = this.freeGradient(x, y, z, Math.max(Math.abs(d) * 0.05, 1e-7));
      x -= g[0] * d; y -= g[1] * d; z -= g[2] * d;
      if (Math.abs(d) < maxDist * 1e-3) break;
    }
    const fi = this.freeInfo(x, y, z);
    if (!fi.layer || Math.abs(fi.d) > maxDist * 0.05) return null;
    const n = this.freeGradient(x, y, z, maxDist * 0.01 + 1e-7);
    return { p: [x, y, z], n, tid: fi.tid, layer: fi.layer };
  }
}
