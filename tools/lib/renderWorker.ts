/**
 * Render worker of tools/render.ts: receives the scene once (v8-serialised into a shared buffer by
 * the main thread, which builds the anatomy once), then renders the tiles it is handed one by one.
 */
import { parentPort, workerData } from 'node:worker_threads';
import { deserialize } from 'node:v8';
import { TileRenderer, type Opts, type SceneData } from './renderCore';
import { registerGridBuffers } from '../../src/sdf/grid';
import { registerRestMapSpecs } from '../../src/sdf/restMap';

const port = parentPort!;
let R: TileRenderer | null = null;
const { o } = workerData as { o: Opts };

port.on('message', (msg: { scene?: SharedArrayBuffer; tile?: [number, number, number, number]; done?: boolean }) => {
  if (msg.scene) {
    const S = deserialize(Buffer.from(msg.scene)) as SceneData;
    registerGridBuffers(S.grids);
    registerRestMapSpecs(S.maps);
    R = new TileRenderer(o, S);
    port.postMessage({ ready: true });
    return;
  }
  if (msg.tile && R) {
    const [x0, y0, x1, y1] = msg.tile;
    const data = R.renderTile(x0, y0, x1, y1);
    port.postMessage({ tile: msg.tile, data }, [data.buffer as ArrayBuffer]);
    return;
  }
  if (msg.done) port.postMessage({ stats: R?.stats ?? null });
});

