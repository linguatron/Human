/**
 * Message handler shared by the real Web Worker (mesher.worker.ts) and the in-thread fallback.
 * Requests are queued and processed one per scheduled task, so `cancel` messages that arrive while
 * a chunk is being meshed can still drop queued work. Every request is answered exactly once.
 */
import type { CNode } from '../sdf/types';
import type { LayerId } from '../anatomy/types';
import { ChunkMesher } from './chunkMesher';
import { INNER_GROW_CLIP, SKELETON_LUMEN_INSET } from './thicken';
import type { FromWorker, LayerResult, MeshRequest, ToWorker } from './protocol';
import { transferables } from './protocol';
import { registerGridBuffers } from '../sdf/grid';
import { registerRestMapSpecs } from '../sdf/restMap';

export type Post = (msg: FromWorker, transfer: Transferable[]) => void;
export type Schedule = (task: () => void) => void;

export function createMesherCore(post: Post, schedule: Schedule): (msg: ToWorker) => void {
  let mesher: ChunkMesher | null = null;
  let layers: Partial<Record<LayerId, CNode | null>> = {};
  const queue: MeshRequest[] = [];
  let scheduled = false;

  const kick = (): void => {
    if (scheduled || !queue.length) return;
    scheduled = true;
    schedule(pump);
  };

  const pump = (): void => {
    scheduled = false;
    const req = queue.shift();
    if (req) run(req);
    kick();
  };

  const run = (req: MeshRequest): void => {
    const t0 = performance.now();
    if (!mesher) {
      post({ type: 'result', id: req.id, res: req.res, results: [], ms: 0, error: 'mesher not initialised' }, []);
      return;
    }
    try {
      const results: LayerResult[] = [];
      for (const layer of req.layers) {
        // the skin layer may thicken up to its own surface; the layers under it stay below the skin
        const clip = layer === 'body' || layer === 'glass' ? 0 : INNER_GROW_CLIP;
        // the bones stay under the airway mucosa (another layer's lumen wall) at coarse levels
        const inset = layer === 'skeleton' ? SKELETON_LUMEN_INSET : 0;
        const r = mesher.meshLayer(layers[layer] ?? null, req.min, req.size, req.res, undefined, clip, inset);
        results.push({ layer, empty: r.empty, mesh: r.mesh });
      }
      const msg: FromWorker = { type: 'result', id: req.id, res: req.res, results, ms: performance.now() - t0 };
      post(msg, transferables(msg));
    } catch (e) {
      post({
        type: 'result', id: req.id, res: req.res, results: [], ms: performance.now() - t0,
        error: e instanceof Error ? `${e.message}\n${e.stack ?? ''}` : String(e),
      }, []);
    }
  };

  return (msg: ToWorker): void => {
    switch (msg.type) {
      case 'init':
        // grids first: the trees reference them by id (idempotent in the in-thread fallback)
        registerGridBuffers(msg.grids);
        registerRestMapSpecs(msg.maps);
        mesher = new ChunkMesher(
          msg.tissueChannels, msg.tissuePatterns, msg.minThickness ?? 0, msg.hull ?? null, msg.inflateCells ?? 0, msg.occFields ?? [],
          msg.exposure ?? false,
        );
        mesher.vary = msg.tissueVary ?? null;
        layers = msg.layers;
        return;
      case 'mesh':
        queue.push(msg);
        kick();
        return;
      case 'cancel':
        for (const id of msg.ids) {
          const i = queue.findIndex((q) => q.id === id);
          if (i < 0) continue;
          const [q] = queue.splice(i, 1);
          post({ type: 'result', id: q.id, res: q.res, results: [], ms: 0, canceled: true }, []);
        }
        return;
    }
  };
}
