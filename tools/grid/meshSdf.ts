/**
 * Exact signed distance to a closed triangle mesh (offline: the scan hull baker tools/grid/bakeScan.ts).
 *
 *  - unsigned distance: a median-split AABB tree over the triangles (≤ 4 per leaf), nearest-first traversal,
 *    exact point–triangle distance (Ericson's region test) in double precision;
 *  - sign (signMode): ray parity by default — the crossing count mod 2 along any ray is the winding number mod 2,
 *    so the sign changes only on the surface even where the mesh intersects itself (the scan hull does: opening
 *    collars cut the lid surface at the inner eye corners, where the pseudonormal sign flips off the surface);
 *    optionally the angle-weighted pseudonormal of the closest feature (Bærentzen & Aanæs 2005), exact only for a
 *    closed, consistently oriented, intersection-free 2-manifold. Either way a blind tube rolled into the surface
 *    (the scan's openings: eye fissures, nostrils, ear canals, the mouth slit) is air by construction;
 *  - insideByRays: ray-parity inside test (several directions, majority) for cross-checks.
 *
 * Vertices are float64 (x, y, z per vertex), faces int32 (CCW seen from outside).
 */

export interface MeshSdfStats {
  faces: number;
  vertices: number;
  nodes: number;
  /** Half-edges without an opposite one (0 for a closed mesh). */
  open: number;
  ms: number;
}

const LEAF = 4;

/** The built arrays (shareable with worker threads: every array may live in a SharedArrayBuffer). */
export interface MeshSdfArrays {
  V: Float64Array; F: Int32Array; fn: Float64Array; vn: Float64Array; nbr: Int32Array;
  bmin: Float32Array; bmax: Float32Array; child: Int32Array; cnt: Int32Array; perm: Int32Array;
  stats: MeshSdfStats;
}

/** A typed array of `n` elements, in a SharedArrayBuffer when `shared`. */
function alloc<T extends Float64Array | Float32Array | Int32Array>(C: { new (b: ArrayBufferLike): T; BYTES_PER_ELEMENT: number }, n: number, shared: boolean): T {
  return new C(shared ? new SharedArrayBuffer(n * C.BYTES_PER_ELEMENT) : new ArrayBuffer(n * C.BYTES_PER_ELEMENT));
}
function shareCopy<T extends Float64Array | Float32Array | Int32Array>(C: { new (b: ArrayBufferLike): T; BYTES_PER_ELEMENT: number }, a: T, shared: boolean): T {
  const o = alloc(C, a.length, shared);
  o.set(a);
  return o;
}

export class MeshSdf {
  readonly V: Float64Array;
  readonly F: Int32Array;
  readonly nf: number;
  /** Unit face normals (3 per face). */
  readonly fn: Float64Array;
  /** Angle-weighted vertex pseudonormals (3 per vertex, not normalised). */
  readonly vn: Float64Array;
  /** Opposite face across edge e of face f (edge e = (v_e, v_{e+1 mod 3})), −1 if none. */
  readonly nbr: Int32Array;
  // tree: node boxes (6 floats), first child (internal) or first triangle slot (leaf), triangle count (0 internal)
  private readonly bmin: Float32Array;
  private readonly bmax: Float32Array;
  private readonly child: Int32Array;
  private readonly cnt: Int32Array;
  /** Triangle ids in leaf order. */
  private readonly perm: Int32Array;
  readonly stats: MeshSdfStats;
  private readonly stack = new Int32Array(256);
  private readonly stackD = new Float64Array(256);

  // results of the last query
  /** Closest face of the last query. */
  face = -1;
  /** Closest point of the last query. */
  cx = 0; cy = 0; cz = 0;
  /** Unsigned distance of the last query. */
  dist = 0;
  /** Query point of the last query (callers reuse the result for the same point). */
  qx = NaN; qy = NaN; qz = NaN;
  /** Number of distance queries. */
  queries = 0;

  /**
   * Build from vertices / faces (`shared`: put every array in SharedArrayBuffers, for worker threads), or adopt
   * prebuilt arrays (MeshSdf.arrays() of another instance, e.g. in a worker).
   */
  constructor(V: Float64Array | MeshSdfArrays, F?: Int32Array, shared = false) {
    if (!(V instanceof Float64Array)) {
      const A = V;
      this.V = A.V; this.F = A.F; this.fn = A.fn; this.vn = A.vn; this.nbr = A.nbr;
      this.bmin = A.bmin; this.bmax = A.bmax; this.child = A.child; this.cnt = A.cnt; this.perm = A.perm;
      this.nf = A.F.length / 3;
      this.stats = A.stats;
      return;
    }
    if (!F) throw new Error('MeshSdf: faces missing');
    const t0 = performance.now();
    V = shareCopy(Float64Array, V, shared);
    F = shareCopy(Int32Array, F, shared);
    this.V = V;
    this.F = F;
    const nf = (this.nf = F.length / 3);
    const nv = V.length / 3;
    // face normals and angle-weighted vertex normals
    const fn = (this.fn = alloc(Float64Array, nf * 3, shared));
    const vn = (this.vn = alloc(Float64Array, nv * 3, shared));
    for (let f = 0; f < nf; f++) {
      const a = F[3 * f], b = F[3 * f + 1], c = F[3 * f + 2];
      const ax = V[3 * a], ay = V[3 * a + 1], az = V[3 * a + 2];
      const bx = V[3 * b], by = V[3 * b + 1], bz = V[3 * b + 2];
      const cx = V[3 * c], cy = V[3 * c + 1], cz = V[3 * c + 2];
      const ux = bx - ax, uy = by - ay, uz = bz - az, vx = cx - ax, vy = cy - ay, vz = cz - az;
      let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const l = Math.hypot(nx, ny, nz);
      if (l > 0) { nx /= l; ny /= l; nz /= l; }
      fn[3 * f] = nx; fn[3 * f + 1] = ny; fn[3 * f + 2] = nz;
      // interior angles
      const ang = (px: number, py: number, pz: number, qx: number, qy: number, qz: number): number => {
        const d = px * qx + py * qy + pz * qz, cr = Math.hypot(py * qz - pz * qy, pz * qx - px * qz, px * qy - py * qx);
        return Math.atan2(cr, d);
      };
      const wx = cx - bx, wy = cy - by, wz = cz - bz;
      const A = ang(ux, uy, uz, vx, vy, vz), B = ang(-ux, -uy, -uz, wx, wy, wz), C = Math.PI - A - B;
      vn[3 * a] += A * nx; vn[3 * a + 1] += A * ny; vn[3 * a + 2] += A * nz;
      vn[3 * b] += B * nx; vn[3 * b + 1] += B * ny; vn[3 * b + 2] += B * nz;
      vn[3 * c] += C * nx; vn[3 * c + 1] += C * ny; vn[3 * c + 2] += C * nz;
    }
    // edge neighbours: half-edges bucketed by their smaller vertex
    const head = new Int32Array(nv + 1);
    for (let h = 0; h < 3 * nf; h++) {
      const a = F[h], b = F[h - (h % 3) + ((h % 3) + 1) % 3];
      head[Math.min(a, b) + 1]++;
    }
    for (let v = 0; v < nv; v++) head[v + 1] += head[v];
    const fill = head.slice(0, nv);
    const list = new Int32Array(3 * nf);
    for (let h = 0; h < 3 * nf; h++) {
      const a = F[h], b = F[h - (h % 3) + ((h % 3) + 1) % 3];
      list[fill[Math.min(a, b)]++] = h;
    }
    const nbr = (this.nbr = alloc(Int32Array, 3 * nf, shared).fill(-1));
    let open = 0;
    for (let h = 0; h < 3 * nf; h++) {
      const a = F[h], b = F[h - (h % 3) + ((h % 3) + 1) % 3];
      const lo = Math.min(a, b), hi = Math.max(a, b);
      for (let s = head[lo]; s < head[lo + 1]; s++) {
        const g = list[s];
        if (g === h) continue;
        const c = F[g], d = F[g - (g % 3) + ((g % 3) + 1) % 3];
        if (Math.max(c, d) === hi && Math.min(c, d) === lo && ((g / 3) | 0) !== ((h / 3) | 0)) { nbr[h] = (g / 3) | 0; break; }
      }
      if (nbr[h] < 0) open++;
    }
    // tree
    const cen = new Float32Array(nf * 3);
    const tmin = new Float32Array(nf * 3), tmax = new Float32Array(nf * 3);
    for (let f = 0; f < nf; f++) {
      for (let k = 0; k < 3; k++) {
        const p = V[3 * F[3 * f] + k], q = V[3 * F[3 * f + 1] + k], r = V[3 * F[3 * f + 2] + k];
        cen[3 * f + k] = (p + q + r) / 3;
        tmin[3 * f + k] = Math.min(p, q, r);
        tmax[3 * f + k] = Math.max(p, q, r);
      }
    }
    const perm = (this.perm = alloc(Int32Array, nf, shared));
    for (let f = 0; f < nf; f++) perm[f] = f;
    const maxNodes = Math.max(1, 2 * Math.ceil(nf / LEAF) * 2);
    const bmin = new Float32Array(maxNodes * 3), bmax = new Float32Array(maxNodes * 3);
    const child = new Int32Array(maxNodes), cnt = new Int32Array(maxNodes);
    let nodes = 1;
    const work: number[] = [0, 0, nf];
    const PAD = 1e-6;
    while (work.length) {
      const e = work.pop()!, s = work.pop()!, node = work.pop()!;
      let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
      let cx0 = Infinity, cy0 = Infinity, cz0 = Infinity, cx1 = -Infinity, cy1 = -Infinity, cz1 = -Infinity;
      for (let i = s; i < e; i++) {
        const f = perm[i];
        x0 = Math.min(x0, tmin[3 * f]); y0 = Math.min(y0, tmin[3 * f + 1]); z0 = Math.min(z0, tmin[3 * f + 2]);
        x1 = Math.max(x1, tmax[3 * f]); y1 = Math.max(y1, tmax[3 * f + 1]); z1 = Math.max(z1, tmax[3 * f + 2]);
        const a = cen[3 * f], b = cen[3 * f + 1], c = cen[3 * f + 2];
        cx0 = Math.min(cx0, a); cy0 = Math.min(cy0, b); cz0 = Math.min(cz0, c);
        cx1 = Math.max(cx1, a); cy1 = Math.max(cy1, b); cz1 = Math.max(cz1, c);
      }
      // float32 boxes padded outward (the pruning distances stay lower bounds)
      bmin[3 * node] = x0 - PAD; bmin[3 * node + 1] = y0 - PAD; bmin[3 * node + 2] = z0 - PAD;
      bmax[3 * node] = x1 + PAD; bmax[3 * node + 1] = y1 + PAD; bmax[3 * node + 2] = z1 + PAD;
      if (e - s <= LEAF) { child[node] = s; cnt[node] = e - s; continue; }
      const ex = cx1 - cx0, ey = cy1 - cy0, ez = cz1 - cz0;
      const ax = ex >= ey && ex >= ez ? 0 : ey >= ez ? 1 : 2;
      const m = (s + e) >> 1;
      quickselect(perm, cen, ax, s, e - 1, m);
      const l = nodes;
      nodes += 2;
      child[node] = l;
      cnt[node] = 0;
      work.push(l, s, m, l + 1, m, e);
    }
    this.bmin = shareCopy(Float32Array, bmin.subarray(0, nodes * 3), shared);
    this.bmax = shareCopy(Float32Array, bmax.subarray(0, nodes * 3), shared);
    this.child = shareCopy(Int32Array, child.subarray(0, nodes), shared);
    this.cnt = shareCopy(Int32Array, cnt.subarray(0, nodes), shared);
    this.stats = { faces: nf, vertices: nv, nodes, open, ms: performance.now() - t0 };
  }

  /** The arrays (to rebuild the instance elsewhere: new MeshSdf(arrays)). */
  arrays(): MeshSdfArrays {
    return {
      V: this.V, F: this.F, fn: this.fn, vn: this.vn, nbr: this.nbr, bmin: this.bmin, bmax: this.bmax,
      child: this.child, cnt: this.cnt, perm: this.perm, stats: this.stats,
    };
  }

  private boxD2(n: number, x: number, y: number, z: number): number {
    const b0 = this.bmin, b1 = this.bmax, o = 3 * n;
    const dx = Math.max(b0[o] - x, 0, x - b1[o]);
    const dy = Math.max(b0[o + 1] - y, 0, y - b1[o + 1]);
    const dz = Math.max(b0[o + 2] - z, 0, z - b1[o + 2]);
    return dx * dx + dy * dy + dz * dz;
  }

  /**
   * Unsigned distance; sets face / closest point / feature of the last query. `maxD`: give up beyond (returns
   * maxD, face −1) — the caller then knows only that the distance is ≥ maxD.
   */
  unsigned(x: number, y: number, z: number, maxD = Infinity): number {
    this.queries++;
    const V = this.V, F = this.F, perm = this.perm, child = this.child, cnt = this.cnt;
    const st = this.stack, sd = this.stackD;
    let best = maxD * maxD, bf = -1, feat = 0;
    let bx = 0, by = 0, bz = 0;
    // warm start: the previous query's closest face (lattice queries are coherent)
    if (this.face >= 0) {
      const f = this.face, a = 3 * F[3 * f], b = 3 * F[3 * f + 1], cc = 3 * F[3 * f + 2];
      const r = closestOnTri(x, y, z, V[a], V[a + 1], V[a + 2], V[b], V[b + 1], V[b + 2], V[cc], V[cc + 1], V[cc + 2]);
      if (r < best) { best = r; bf = f; feat = TRI.feat; bx = TRI.x; by = TRI.y; bz = TRI.z; }
    }
    let sp = 0;
    st[sp] = 0; sd[sp++] = this.boxD2(0, x, y, z);
    while (sp > 0) {
      const n = st[--sp];
      if (sd[sp] >= best) continue;
      const c = cnt[n];
      if (c > 0) {
        const s0 = child[n];
        for (let i = s0; i < s0 + c; i++) {
          const f = perm[i];
          const a = 3 * F[3 * f], b = 3 * F[3 * f + 1], cc = 3 * F[3 * f + 2];
          const r = closestOnTri(x, y, z, V[a], V[a + 1], V[a + 2], V[b], V[b + 1], V[b + 2], V[cc], V[cc + 1], V[cc + 2]);
          if (r < best) { best = r; bf = f; feat = TRI.feat; bx = TRI.x; by = TRI.y; bz = TRI.z; }
        }
      } else {
        const l = child[n];
        const dl = this.boxD2(l, x, y, z), dr = this.boxD2(l + 1, x, y, z);
        if (dl < dr) {
          if (dr < best) { st[sp] = l + 1; sd[sp++] = dr; }
          if (dl < best) { st[sp] = l; sd[sp++] = dl; }
        } else {
          if (dl < best) { st[sp] = l; sd[sp++] = dl; }
          if (dr < best) { st[sp] = l + 1; sd[sp++] = dr; }
        }
      }
    }
    this.qx = x; this.qy = y; this.qz = z;
    this.face = bf;
    this.feature = feat;
    this.cx = bx; this.cy = by; this.cz = bz;
    this.dist = bf < 0 ? maxD : Math.sqrt(best);
    return this.dist;
  }

  /** Closest feature of the last query: 0 face interior, 1…3 vertex a/b/c, 4…6 edge ab/bc/ca. */
  feature = 0;

  /** Pseudonormal sign of the last query's closest feature at the query point: +1 outside, −1 inside. */
  private lastSign(): number {
    const f = this.face, F = this.F, fn = this.fn, vn = this.vn;
    let nx: number, ny: number, nz: number;
    const ft = this.feature;
    if (ft === 0) { nx = fn[3 * f]; ny = fn[3 * f + 1]; nz = fn[3 * f + 2]; }
    else if (ft <= 3) {
      const v = F[3 * f + ft - 1];
      nx = vn[3 * v]; ny = vn[3 * v + 1]; nz = vn[3 * v + 2];
    } else {
      const e = ft - 4, g = this.nbr[3 * f + e];
      nx = fn[3 * f]; ny = fn[3 * f + 1]; nz = fn[3 * f + 2];
      if (g >= 0) { nx += fn[3 * g]; ny += fn[3 * g + 1]; nz += fn[3 * g + 2]; }
    }
    const d = (this.qx - this.cx) * nx + (this.qy - this.cy) * ny + (this.qz - this.cz) * nz;
    return d >= 0 ? 1 : -1;
  }

  /**
   * Sign mode: 'parity' (default) — ray parity, majority of up to 3 directions: the crossing count mod 2 is the
   * winding number mod 2 for every ray, so the sign only changes on the surface even where the mesh intersects
   * itself (the scan hull does: opening collars cut the lid surface at the inner eye corners); 'pseudonormal' —
   * the closest feature's angle-weighted normal (exact and cheaper, but only for an intersection-free mesh).
   */
  signMode: 'parity' | 'pseudonormal' = 'parity';

  /** Signed distance (negative inside). */
  signed(x: number, y: number, z: number): number {
    const d = this.unsigned(x, y, z);
    if (d === 0) return 0;
    if (this.signMode === 'pseudonormal') return d * this.lastSign();
    const a = this.rayCrossings(x, y, z, RAY_DIRS[0][0], RAY_DIRS[0][1], RAY_DIRS[0][2]) & 1;
    const b = this.rayCrossings(x, y, z, RAY_DIRS[1][0], RAY_DIRS[1][1], RAY_DIRS[1][2]) & 1;
    const inside = a === b ? a : this.rayCrossings(x, y, z, RAY_DIRS[2][0], RAY_DIRS[2][1], RAY_DIRS[2][2]) & 1;
    return inside ? -d : d;
  }

  /** Pseudonormal sign of the closest feature at (x, y, z): +1 outside, −1 inside (diagnostics). */
  pseudonormalSign(x: number, y: number, z: number): number {
    this.unsigned(x, y, z);
    return this.lastSign();
  }

  /** Number of crossings of the ray p + t·dir (t > 0) with the mesh. */
  rayCrossings(x: number, y: number, z: number, dx: number, dy: number, dz: number): number {
    const V = this.V, F = this.F, perm = this.perm, child = this.child, cnt = this.cnt, b0 = this.bmin, b1 = this.bmax;
    const ix = 1 / dx, iy = 1 / dy, iz = 1 / dz;
    const st = this.stack;
    let sp = 0, hits = 0;
    st[sp++] = 0;
    while (sp > 0) {
      const n = st[--sp], o = 3 * n;
      // slab test
      let t0 = (b0[o] - x) * ix, t1 = (b1[o] - x) * ix;
      let tmin = Math.min(t0, t1), tmax = Math.max(t0, t1);
      t0 = (b0[o + 1] - y) * iy; t1 = (b1[o + 1] - y) * iy;
      tmin = Math.max(tmin, Math.min(t0, t1)); tmax = Math.min(tmax, Math.max(t0, t1));
      t0 = (b0[o + 2] - z) * iz; t1 = (b1[o + 2] - z) * iz;
      tmin = Math.max(tmin, Math.min(t0, t1)); tmax = Math.min(tmax, Math.max(t0, t1));
      if (!(tmax >= Math.max(tmin, 0))) continue;
      const c = cnt[n];
      if (c > 0) {
        for (let i = child[n]; i < child[n] + c; i++) {
          const f = perm[i];
          const a = 3 * F[3 * f], b = 3 * F[3 * f + 1], cc = 3 * F[3 * f + 2];
          // Möller–Trumbore
          const e1x = V[b] - V[a], e1y = V[b + 1] - V[a + 1], e1z = V[b + 2] - V[a + 2];
          const e2x = V[cc] - V[a], e2y = V[cc + 1] - V[a + 1], e2z = V[cc + 2] - V[a + 2];
          const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
          const det = e1x * px + e1y * py + e1z * pz;
          if (det === 0) continue;
          const inv = 1 / det;
          const sx = x - V[a], sy = y - V[a + 1], sz = z - V[a + 2];
          const u = (sx * px + sy * py + sz * pz) * inv;
          if (u < 0 || u > 1) continue;
          const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
          const v = (dx * qx + dy * qy + dz * qz) * inv;
          if (v < 0 || u + v > 1) continue;
          const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
          if (t > 0) hits++;
        }
      } else {
        st[sp++] = child[n];
        st[sp++] = child[n] + 1;
      }
    }
    return hits;
  }

  /** Ray-parity inside test: majority of 3 irrational directions. */
  insideByRays(x: number, y: number, z: number): boolean {
    let ins = 0;
    for (const d of RAY_DIRS) if (this.rayCrossings(x, y, z, d[0], d[1], d[2]) & 1) ins++;
    return ins >= 2;
  }
}

const RAY_DIRS: [number, number, number][] = [
  [0.5773502691896258 + 0.0123, 0.5773502691896258 - 0.0311, 0.5773502691896258 + 0.0071],
  [-0.2672612419124244 + 0.0057, 0.8017837257372732 - 0.0093, -0.5345224838248488 + 0.0113],
  [0.8728715609439696 - 0.0047, -0.2182178902359924 + 0.0131, 0.4364357804719848 - 0.0029],
];

/** In-place quickselect of perm[s..e] by key[3·perm + ax] so that perm[m] is the median. */
function quickselect(perm: Int32Array, key: Float32Array, ax: number, s: number, e: number, m: number): void {
  while (e > s) {
    const pv = key[3 * perm[(s + e) >> 1] + ax];
    let i = s, j = e;
    while (i <= j) {
      while (key[3 * perm[i] + ax] < pv) i++;
      while (key[3 * perm[j] + ax] > pv) j--;
      if (i <= j) { const t = perm[i]; perm[i] = perm[j]; perm[j] = t; i++; j--; }
    }
    if (m <= j) e = j;
    else if (m >= i) s = i;
    else return;
  }
}

/** Closest point result of closestOnTri (module scratch). */
const TRI = { x: 0, y: 0, z: 0, feat: 0 };

/**
 * Squared distance from p to triangle abc (Ericson, Real-Time Collision Detection 5.1.5); the closest point and
 * its feature (0 interior, 1…3 vertex a/b/c, 4 edge ab, 5 edge bc, 6 edge ca) go to TRI.
 */
function closestOnTri(
  px: number, py: number, pz: number,
  ax: number, ay: number, az: number, bx: number, by: number, bz: number, cx: number, cy: number, cz: number,
): number {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;
  const d1 = abx * apx + aby * apy + abz * apz, d2 = acx * apx + acy * apy + acz * apz;
  let qx: number, qy: number, qz: number;
  if (d1 <= 0 && d2 <= 0) { TRI.feat = 1; qx = ax; qy = ay; qz = az; }
  else {
    const bpx = px - bx, bpy = py - by, bpz = pz - bz;
    const d3 = abx * bpx + aby * bpy + abz * bpz, d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0 && d4 <= d3) { TRI.feat = 2; qx = bx; qy = by; qz = bz; }
    else {
      const vc = d1 * d4 - d3 * d2;
      if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        const v = d1 / (d1 - d3);
        TRI.feat = 4; qx = ax + v * abx; qy = ay + v * aby; qz = az + v * abz;
      } else {
        const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
        const d5 = abx * cpx + aby * cpy + abz * cpz, d6 = acx * cpx + acy * cpy + acz * cpz;
        if (d6 >= 0 && d5 <= d6) { TRI.feat = 3; qx = cx; qy = cy; qz = cz; }
        else {
          const vb = d5 * d2 - d1 * d6;
          if (vb <= 0 && d2 >= 0 && d6 <= 0) {
            const w = d2 / (d2 - d6);
            TRI.feat = 6; qx = ax + w * acx; qy = ay + w * acy; qz = az + w * acz;
          } else {
            const va = d3 * d6 - d5 * d4;
            if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
              const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
              TRI.feat = 5; qx = bx + w * (cx - bx); qy = by + w * (cy - by); qz = bz + w * (cz - bz);
            } else {
              const den = 1 / (va + vb + vc), v = vb * den, w = vc * den;
              TRI.feat = 0; qx = ax + abx * v + acx * w; qy = ay + aby * v + acy * w; qz = az + abz * v + acz * w;
            }
          }
        }
      }
    }
  }
  TRI.x = qx; TRI.y = qy; TRI.z = qz;
  const dx = px - qx, dy = py - qy, dz = pz - qz;
  return dx * dx + dy * dy + dz * dz;
}

// ── .npz / .npy reading (NumPy archives: stored or deflated entries) ──

export interface NpyArray { dtype: string; shape: number[]; data: Float64Array | Float32Array | Int32Array | Int8Array | Uint8Array | Int16Array | Uint32Array | string[] }

/** Parse one .npy file (little-endian numeric dtypes, C order; '<U' strings). */
export function parseNpy(buf: Uint8Array): NpyArray {
  if (buf[0] !== 0x93 || String.fromCharCode(...buf.subarray(1, 6)) !== 'NUMPY') throw new Error('not a .npy file');
  const major = buf[6];
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const hlen = major === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true);
  const hoff = major === 1 ? 10 : 12;
  const header = new TextDecoder().decode(buf.subarray(hoff, hoff + hlen));
  const descr = /'descr':\s*'([^']+)'/.exec(header)![1];
  if (/'fortran_order':\s*True/.test(header)) throw new Error('fortran order .npy not supported');
  const shape = /'shape':\s*\(([^)]*)\)/.exec(header)![1].split(',').map((s) => s.trim()).filter(Boolean).map(Number);
  const off = hoff + hlen;
  const n = shape.reduce((a, b) => a * b, 1);
  const raw = buf.slice(off); // own, aligned copy
  const ab = raw.buffer;
  let data: NpyArray['data'];
  switch (descr) {
    case '<f8': data = new Float64Array(ab, 0, n); break;
    case '<f4': data = new Float32Array(ab, 0, n); break;
    case '<i4': data = new Int32Array(ab, 0, n); break;
    case '<u4': data = new Uint32Array(ab, 0, n); break;
    case '<i2': data = new Int16Array(ab, 0, n); break;
    case '|i1': data = new Int8Array(ab, 0, n); break;
    case '|u1': case '|b1': data = new Uint8Array(ab, 0, n); break;
    default: {
      const m = /^<U(\d+)$/.exec(descr);
      if (!m) throw new Error(`unsupported dtype ${descr}`);
      const w = Number(m[1]), u = new DataView(ab), out: string[] = [];
      for (let i = 0; i < n; i++) {
        let s = '';
        for (let k = 0; k < w; k++) { const c = u.getUint32((i * w + k) * 4, true); if (!c) break; s += String.fromCodePoint(c); }
        out.push(s);
      }
      data = out;
    }
  }
  return { dtype: descr, shape, data };
}

/** Read every array of a .npz archive (zip: stored or deflated entries). */
export function parseNpz(buf: Uint8Array, inflateRaw: (b: Uint8Array) => Uint8Array): Record<string, NpyArray> {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  // end of central directory (search back from the end), with zip64 support for big archives
  let eocd = -1;
  for (let i = buf.length - 22; i >= Math.max(0, buf.length - 65557); i--) if (dv.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
  if (eocd < 0) throw new Error('npz: no end of central directory');
  let count = dv.getUint16(eocd + 10, true);
  let cd = dv.getUint32(eocd + 16, true);
  if (cd === 0xffffffff || count === 0xffff) {
    const loc = eocd - 20;
    if (dv.getUint32(loc, true) !== 0x07064b50) throw new Error('npz: zip64 locator missing');
    const z = Number(dv.getBigUint64(loc + 8, true));
    count = Number(dv.getBigUint64(z + 32, true));
    cd = Number(dv.getBigUint64(z + 48, true));
  }
  const out: Record<string, NpyArray> = {};
  let p = cd;
  for (let e = 0; e < count; e++) {
    if (dv.getUint32(p, true) !== 0x02014b50) throw new Error('npz: bad central directory');
    const method = dv.getUint16(p + 10, true);
    let csize = dv.getUint32(p + 20, true);
    const nlen = dv.getUint16(p + 28, true), xlen = dv.getUint16(p + 30, true), clen = dv.getUint16(p + 32, true);
    let lho = dv.getUint32(p + 42, true);
    const name = new TextDecoder().decode(buf.subarray(p + 46, p + 46 + nlen));
    // zip64 extra field
    let usize = dv.getUint32(p + 24, true);
    for (let x = p + 46 + nlen; x < p + 46 + nlen + xlen;) {
      const id = dv.getUint16(x, true), sz = dv.getUint16(x + 2, true);
      if (id === 1) {
        let q = x + 4;
        if (usize === 0xffffffff) { usize = Number(dv.getBigUint64(q, true)); q += 8; }
        if (csize === 0xffffffff) { csize = Number(dv.getBigUint64(q, true)); q += 8; }
        if (lho === 0xffffffff) { lho = Number(dv.getBigUint64(q, true)); q += 8; }
      }
      x += 4 + sz;
    }
    const lnl = dv.getUint16(lho + 26, true), lxl = dv.getUint16(lho + 28, true);
    const d0 = lho + 30 + lnl + lxl;
    const comp = buf.subarray(d0, d0 + csize);
    const raw = method === 0 ? comp : method === 8 ? inflateRaw(comp) : (() => { throw new Error(`npz: method ${method}`); })();
    out[name.replace(/\.npy$/, '')] = parseNpy(raw);
    p += 46 + nlen + xlen + clen;
  }
  return out;
}
