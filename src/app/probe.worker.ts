/**
 * Probe Web Worker (see probe.ts): answers «где я» / «в прицеле» queries off the main thread.
 * It receives the compiled layer trees once (like the mesher workers) and keeps no anatomy code of
 * its own. Created by Probe with
 *   new Worker(new URL('./probe.worker.ts', import.meta.url), { type: 'module' })
 */
import type { Anatomy } from '../anatomy/registry';
import { AnatomyRuntime } from '../anatomy/runtime';
import type { LabelDef, LayerId } from '../anatomy/types';
import { AppState } from './state';
import { probeNow, type FromProbe, type ToProbe } from './probe';
import { registerGridBuffers } from '../sdf/grid';
import { registerRestMapSpecs } from '../sdf/restMap';

interface WorkerScope {
  postMessage(msg: FromProbe): void;
  onmessage: ((e: MessageEvent<ToProbe>) => void) | null;
}
const scope = self as unknown as WorkerScope;

let rt: AnatomyRuntime | null = null;
const state = new AppState();

scope.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') {
    const t0 = performance.now();
    // the sampled SDF grids and rest maps the trees reference by id (sdf/grid.ts, sdf/restMap.ts)
    registerGridBuffers(m.grids);
    registerRestMapSpecs(m.maps);
    // labels: only the keys travel (answers carry label ids, the main thread owns the texts)
    const labels = m.labelKeys.map((key): LabelDef => ({ key, name: key, system: 'general', desc: '' }));
    const anatomy = { ...m.anatomy, labels } as unknown as Anatomy;
    rt = new AnatomyRuntime(anatomy, state);
    scope.postMessage({ type: 'ready', ms: performance.now() - t0 });
    return;
  }
  if (m.type !== 'q' || !rt) return;
  try {
    const q = m.q;
    // the runtime caches per layers-object identity: replace it only when a layer really changed
    const L = state.layers;
    if ((Object.keys(q.layers) as LayerId[]).some((k) => L[k] !== q.layers[k])) state.layers = { ...L, ...q.layers };
    state.xray = q.xray;
    state.effectiveScale = q.scale;
    scope.postMessage({ type: 'a', id: m.id, a: probeNow(rt, q) });
  } catch (err) {
    scope.postMessage({ type: 'error', id: m.id, message: String((err as Error)?.message ?? err) });
  }
};
