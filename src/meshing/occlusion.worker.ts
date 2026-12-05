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
// yields between work slices: a MessageChannel task runs right after the pending messages
const ch = new MessageChannel();
const tasks: (() => void)[] = [];
ch.port1.onmessage = () => tasks.shift()?.();
const handle = createOcclusionCore((m, t) => scope.postMessage(m, t), (task) => {
  tasks.push(task);
  ch.port2.postMessage(0);
});
scope.onmessage = (e) => handle(e.data);
