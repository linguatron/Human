/**
 * DEV TOOL: fill field.ts's cache grid over the infracolic region in parallel (child processes),
 * so growSI.ts / space.ts run on array lookups instead of exact evaluations.
 *
 *   npx tsx src/anatomy/modules/digestive/dev/fieldGrid.ts [--procs 8] [--cache out/digestive/field-si.bin]
 *
 * Delete the cache file whenever a neighbouring module, the colon frame or SI.wall changes.
 */
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, mkdirSync, unlinkSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { buildField, GRID } from './field';

const args = process.argv.slice(2);
const arg = (k: string, d: string) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : d; };
const { H, X0, Y0, Z0, NX, NY, NZ } = GRID;
/** Region of interest (grid index ranges, end exclusive). */
const ix = (x: number) => Math.round((x - X0) / H), iy = (y: number) => Math.round((y - Y0) / H), iz = (z: number) => Math.round((z - Z0) / H);
const I0 = ix(-0.12), I1 = ix(0.12) + 1, J0 = iy(0.84), J1 = iy(1.06) + 1, K0 = iz(-0.06), K1 = iz(0.11) + 1;
const NI = I1 - I0, NJ = J1 - J0;

if (args.includes('--child')) {
  const k0 = Number(arg('k0', '0')), k1 = Number(arg('k1', '0'));
  const F = await buildField({ colon: true });
  const out = new Float32Array((k1 - k0) * NJ * NI);
  let n = 0;
  for (let k = k0; k < k1; k++) for (let j = J0; j < J1; j++) for (let i = I0; i < I1; i++) {
    out[n++] = F.exact([X0 + i * H, Y0 + j * H, Z0 + k * H]);
  }
  writeFileSync(arg('out', ''), Buffer.from(out.buffer));
  process.exit(0);
}

const cache = arg('cache', 'out/digestive/field-si.bin');
const procs = Number(arg('procs', '8'));
mkdirSync('out/digestive', { recursive: true });
const t0 = performance.now();
const self = fileURLToPath(import.meta.url);
const jobs: Promise<{ k0: number; k1: number; file: string }>[] = [];
for (let p = 0; p < procs; p++) {
  const k0 = K0 + Math.floor(((K1 - K0) * p) / procs), k1 = K0 + Math.floor(((K1 - K0) * (p + 1)) / procs);
  const file = `out/digestive/.grid-part-${p}.bin`;
  jobs.push(new Promise((res, rej) => {
    const c = spawn('npx', ['tsx', self, '--child', '--k0', String(k0), '--k1', String(k1), '--out', file], { stdio: 'inherit' });
    c.on('exit', (code) => (code === 0 ? res({ k0, k1, file }) : rej(new Error(`part ${p} failed`))));
  }));
}
const parts = await Promise.all(jobs);
const grid = new Float32Array(NX * NY * NZ).fill(NaN);
if (existsSync(cache)) {
  const buf = readFileSync(cache);
  if (buf.byteLength === grid.byteLength) grid.set(new Float32Array(new Uint8Array(buf).buffer));
}
for (const { k0, k1, file } of parts) {
  const v = new Float32Array(new Uint8Array(readFileSync(file)).buffer);
  let n = 0;
  for (let k = k0; k < k1; k++) for (let j = J0; j < J1; j++) for (let i = I0; i < I1; i++) grid[(k * NY + j) * NX + i] = v[n++];
  unlinkSync(file);
}
writeFileSync(cache, Buffer.from(grid.buffer));
console.log(`filled ${NI}×${NJ}×${K1 - K0} cells in ${((performance.now() - t0) / 1000).toFixed(1)} s → ${cache}`);
void buildField;
