/**
 * Mesher Web Worker entry. Created by WorkerPool with
 *   new Worker(new URL('./mesher.worker.ts', import.meta.url), { type: 'module' })
 * Protocol: see protocol.ts.
 */
import { createMesherCore } from './mesherCore';
import type { FromWorker, ToWorker } from './protocol';

interface WorkerScope {
  postMessage(msg: FromWorker, transfer: Transferable[]): void;
  onmessage: ((e: MessageEvent<ToWorker>) => void) | null;
}
const scope = self as unknown as WorkerScope;

// A MessageChannel task (not setTimeout, which gets clamped to 4 ms when nested) lets incoming
// `cancel` messages run between two queued chunks.
const channel = new MessageChannel();
let task: (() => void) | null = null;
channel.port1.onmessage = () => {
  const t = task;
  task = null;
  t?.();
};

const handle = createMesherCore(
  (msg, transfer) => scope.postMessage(msg, transfer),
  (t) => {
    task = t;
    channel.port2.postMessage(0);
  },
);

scope.onmessage = (e) => handle(e.data);
