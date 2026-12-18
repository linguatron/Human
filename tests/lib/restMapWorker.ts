/**
 * worker_threads helper of tests/sdf-restmap-fitted.test.ts: a thread that imports only the SDF modules (like the
 * mesher / probe / survey workers), registers the rest maps of its init message and evaluates warped trees and maps.
 */
import { parentPort } from 'node:worker_threads';
import { registerRestMapSpecs, getRestMap, restForward, type RestMapSpec } from '../../src/sdf/restMap';
import { evalD } from '../../src/sdf/evalScalar';
import type { CNode } from '../../src/sdf/types';

interface Job { maps?: RestMapSpec[]; id: string; tree?: CNode; pts: number[] }

parentPort!.on('message', (m: Job) => {
  try {
    if (m.maps) registerRestMapSpecs(m.maps);
    const map = getRestMap(m.id);
    const out: number[] = [], d: number[] = [], w: number[] = [];
    const o = [0, 0, 0], f = [0, 0, 0];
    for (let i = 0; i < m.pts.length; i += 3) {
      map.apply(m.pts[i], m.pts[i + 1], m.pts[i + 2], o, 0);
      out.push(o[0], o[1], o[2]);
      if (m.tree) d.push(evalD(m.tree, m.pts[i], m.pts[i + 1], m.pts[i + 2]));
      restForward(map, [m.pts[i], m.pts[i + 1], m.pts[i + 2]], f);
      w.push(f[0], f[1], f[2]);
    }
    parentPort!.postMessage({ ok: true, type: map.constructor.name, M: out, d, W: w, L: map.L });
  } catch (e) {
    parentPort!.postMessage({ ok: false, error: String((e as Error).message ?? e) });
  }
});
