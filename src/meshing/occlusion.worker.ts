/**
 * Occlusion Web Worker entry (see occlusionCore.ts). Created by OcclusionService with
 *   new Worker(new URL('./occlusion.worker.ts', import.meta.url), { type: 'module' })
 */
import { createOcclusionCore, type FromOcc, type ToOcc } from './occlusionCore';

interface WorkerScope {
  postMessage(msg: FromOcc, transfer: Transferable[]): void;
  onmessage: ((e: MessageEvent<ToOcc>) => void) | null;
}
const scope = self as unknown as WorkerScope;
const handle = createOcclusionCore((m, t) => scope.postMessage(m, t));
scope.onmessage = (e) => handle(e.data);
