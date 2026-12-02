/**
 * Naive Surface Nets on a sampled signed-distance grid. Pure TypeScript (no DOM / three.js),
 * shared by the mesher Web Workers and the Node tests.
 *
 * Grid layout: N samples per axis, sample index g = (z·N + y)·N + x.
 * Cells: M = N − 1 per axis, cell index c = (z·M + y)·M + x; cell (x,y,z) spans samples x…x+1 etc.
 *
 * One quad is emitted for every grid edge whose end samples differ in sign (inside = d < 0) and
 * whose integer coordinates all lie in [lo, hi]. The quad joins the vertices of the 4 cells that
 * share the edge, wound counter-clockwise when seen from the OUTSIDE (front face = direction of
 * increasing distance). Each quad gets a 3-bit class: bit a is set when the edge's coordinate on
 * axis a equals `hi` — used by the chunk mesher to tell "core" faces from the "+axis skirts"
 * (faces that overlap the neighbouring chunk; see chunkMesher.ts).
 */

/** Growable Int32 list. */
export class IntList {
  data: Int32Array;
  length = 0;
  constructor(cap = 1024) {
    this.data = new Int32Array(cap);
  }
  push(v: number): void {
    if (this.length === this.data.length) this.grow(this.length + 1);
    this.data[this.length++] = v;
  }
  /** Ensure capacity for `n` elements (keeps content). */
  grow(n: number): void {
    if (n <= this.data.length) return;
    let cap = this.data.length * 2;
    while (cap < n) cap *= 2;
    const d = new Int32Array(cap);
    d.set(this.data.subarray(0, this.length));
    this.data = d;
  }
}

/** Quads (4 vertex indices each) with a class byte per quad. */
export class QuadList {
  v: Int32Array;
  cls: Uint8Array;
  count = 0;
  constructor(cap = 4096) {
    this.v = new Int32Array(cap * 4);
    this.cls = new Uint8Array(cap);
  }
  push(a: number, b: number, c: number, d: number, k: number): void {
    if (this.count === this.cls.length) {
      const nv = new Int32Array(this.v.length * 2);
      nv.set(this.v);
      this.v = nv;
      const nc = new Uint8Array(this.cls.length * 2);
      nc.set(this.cls);
      this.cls = nc;
    }
    const o = this.count * 4;
    this.v[o] = a; this.v[o + 1] = b; this.v[o + 2] = c; this.v[o + 3] = d;
    this.cls[this.count++] = k;
  }
}

/**
 * Collect quads for sign-changing edges in [lo, hi]³ and allocate one vertex per used cell.
 *
 * @param cellVert  scratch, length ≥ (N−1)³, every entry −1 on input; on output holds the vertex
 *                  index of each used cell (reset it with `resetCellVerts`).
 * @param vertCells receives the cell index of every allocated vertex (vertex i ↔ vertCells[i]).
 */
export function extractQuads(
  grid: Float32Array, N: number, lo: number, hi: number,
  cellVert: Int32Array, vertCells: IntList, quads: QuadList,
): void {
  const N2 = N * N, M = N - 1, M2 = M * M;
  if (lo < 1 || hi > N - 2) throw new Error(`extractQuads: range [${lo}, ${hi}] outside grid of ${N}`);
  const vert = (c: number): number => {
    let v = cellVert[c];
    if (v < 0) {
      v = vertCells.length;
      cellVert[c] = v;
      vertCells.push(c);
    }
    return v;
  };
  for (let z = lo; z <= hi; z++) {
    const bz = z === hi ? 4 : 0;
    for (let y = lo; y <= hi; y++) {
      const byz = bz | (y === hi ? 2 : 0);
      let g = (z * N + y) * N + lo;
      for (let x = lo; x <= hi; x++, g++) {
        const in0 = grid[g] < 0;
        const in1 = grid[g + 1] < 0;
        const in2 = grid[g + N] < 0;
        const in3 = grid[g + N2] < 0;
        if (in1 === in0 && in2 === in0 && in3 === in0) continue;
        const k = byz | (x === hi ? 1 : 0);
        if (in1 !== in0) {
          // x-edge: cells (x, y-1..y, z-1..z); CCW seen from +x in the (y, z) plane
          const c00 = ((z - 1) * M + (y - 1)) * M + x;
          const a = vert(c00), b = vert(c00 + M), c = vert(c00 + M + M2), d = vert(c00 + M2);
          if (in0) quads.push(a, b, c, d, k); else quads.push(a, d, c, b, k);
        }
        if (in2 !== in0) {
          // y-edge: cells (x-1..x, y, z-1..z); CCW seen from +y in the (z, x) plane
          const c00 = ((z - 1) * M + y) * M + (x - 1);
          const a = vert(c00), b = vert(c00 + M2), c = vert(c00 + M2 + 1), d = vert(c00 + 1);
          if (in0) quads.push(a, b, c, d, k); else quads.push(a, d, c, b, k);
        }
        if (in3 !== in0) {
          // z-edge: cells (x-1..x, y-1..y, z); CCW seen from +z in the (x, y) plane
          const c00 = (z * M + (y - 1)) * M + (x - 1);
          const a = vert(c00), b = vert(c00 + 1), c = vert(c00 + 1 + M), d = vert(c00 + M);
          if (in0) quads.push(a, b, c, d, k); else quads.push(a, d, c, b, k);
        }
      }
    }
  }
}

/** Reset the entries of `cellVert` touched by `extractQuads` back to −1. */
export function resetCellVerts(cellVert: Int32Array, vertCells: IntList): void {
  const d = vertCells.data;
  for (let i = 0; i < vertCells.length; i++) cellVert[d[i]] = -1;
}

// 12 cell edges as pairs of corner ids (corner bit0 = +x, bit1 = +y, bit2 = +z)
const EDGES = new Uint8Array([
  0, 1, 2, 3, 4, 5, 6, 7, // along x
  0, 2, 1, 3, 4, 6, 5, 7, // along y
  0, 4, 1, 5, 2, 6, 3, 7, // along z
]);

/**
 * Naive Surface Nets vertex: the mean of the edge/surface intersection points of each cell
 * (linear interpolation along the 12 cell edges). Output in SAMPLE-index coordinates
 * (x = cell.x + fraction), 3 floats per vertex.
 */
export function massPoints(grid: Float32Array, N: number, vertCells: IntList, out: Float64Array): void {
  const N2 = N * N, M = N - 1, M2 = M * M;
  const v = new Float64Array(8);
  const cells = vertCells.data;
  for (let i = 0; i < vertCells.length; i++) {
    const c = cells[i];
    const cz = (c / M2) | 0, rem = c - cz * M2, cy = (rem / M) | 0, cx = rem - cy * M;
    const g = (cz * N + cy) * N + cx;
    v[0] = grid[g]; v[1] = grid[g + 1]; v[2] = grid[g + N]; v[3] = grid[g + N + 1];
    v[4] = grid[g + N2]; v[5] = grid[g + N2 + 1]; v[6] = grid[g + N2 + N]; v[7] = grid[g + N2 + N + 1];
    let sx = 0, sy = 0, sz = 0, n = 0;
    for (let e = 0; e < 24; e += 2) {
      const a = EDGES[e], b = EDGES[e + 1];
      const va = v[a], vb = v[b];
      if ((va < 0) === (vb < 0)) continue;
      const t = va / (va - vb);
      // corner coordinates
      const ax = a & 1, ay = (a >> 1) & 1, az = (a >> 2) & 1;
      const bx = b & 1, by = (b >> 1) & 1, bz = (b >> 2) & 1;
      sx += ax + (bx - ax) * t;
      sy += ay + (by - ay) * t;
      sz += az + (bz - az) * t;
      n++;
    }
    const o = i * 3;
    if (n > 0) {
      out[o] = cx + sx / n; out[o + 1] = cy + sy / n; out[o + 2] = cz + sz / n;
    } else {
      // cannot happen for cells referenced by a quad; keep the cell centre as a safe fallback
      out[o] = cx + 0.5; out[o + 1] = cy + 0.5; out[o + 2] = cz + 0.5;
    }
  }
}
