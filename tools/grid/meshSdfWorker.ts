/**
 * Worker thread of tools/grid/scanField.ts: evaluates the exact signed distance of a shared MeshSdf
 * (tools/grid/meshSdf.ts) on brick lattices and cell sub-points, writing float32 values rounded DOWN (the baked
 * field stays a lower bound) and, for lattice samples, the closest face (labels).
 */
import { parentPort, workerData } from 'node:worker_threads';
import { MeshSdf, type MeshSdfArrays } from './meshSdf';
import { SUBS, f32Down, type FieldJob } from './scanFieldShared';

const mesh = new MeshSdf(workerData.mesh as MeshSdfArrays);

parentPort!.on('message', (job: FieldJob) => {
  const { lo, h, bricks, out, off, faces } = job;
  const o = new Float32Array(out);
  const fc = faces ? new Int32Array(faces) : null;
  let w = off;
  if (job.kind === 'points') {
    const P = new Float64Array(job.pts!);
    for (let i = job.p0!; i < job.p1!; i++) o[i] = f32Down(mesh.signed(P[3 * i], P[3 * i + 1], P[3 * i + 2]));
    parentPort!.postMessage(job.id);
    return;
  }
  for (let b = 0; b < bricks!.length; b += 3) {
    const bi = bricks![b], bj = bricks![b + 1], bk = bricks![b + 2];
    if (job.kind === 'lattice') {
      for (let c = 0; c < 9; c++) for (let bb = 0; bb < 9; bb++) for (let a = 0; a < 9; a++, w++) {
        // the same expression as tools/grid/bake.ts (lo + I·h)
        const x = lo[0] + (bi * 8 + a) * h, y = lo[1] + (bj * 8 + bb) * h, z = lo[2] + (bk * 8 + c) * h;
        o[w] = f32Down(mesh.signed(x, y, z));
        if (fc) fc[w] = mesh.face;
      }
    } else {
      // sub-points of every cell, cell-major (a + 8(b + 8c)), then fz, fy, fx (bake.ts overOf order)
      for (let c = 0; c < 8; c++) for (let bb = 0; bb < 8; bb++) for (let a = 0; a < 8; a++) {
        const x0 = lo[0] + (bi * 8 + a) * h, y0 = lo[1] + (bj * 8 + bb) * h, z0 = lo[2] + (bk * 8 + c) * h;
        for (const fz of SUBS) for (const fy of SUBS) for (const fx of SUBS) {
          o[w++] = f32Down(mesh.signed(x0 + fx * h, y0 + fy * h, z0 + fz * h));
        }
      }
    }
  }
  parentPort!.postMessage(job.id);
});
