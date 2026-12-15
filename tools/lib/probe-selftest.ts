/**
 * Self-test of the probe kit (tools/lib/probe.ts) against the slow way (plain evalD on the whole
 * trees) on real anatomy: signs, values, marches, gaps, grids, thresholds. Prints timings; exit 1 on
 * any difference.   npx tsx tools/lib/probe-selftest.ts
 */
import * as K from './probe';
import { evalD } from '../../src/sdf/evalScalar';
import { buildVessels } from '../../src/anatomy/modules/cardio/vessels';
import { vesselSamples } from '../../src/anatomy/modules/cardio/geom';
type V3 = [number, number, number];
let seed = 12345; const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const A = await K.anatomy(['respiratory', 'skeleton', 'cardio', 'nervous', 'digestive']);
const vb = buildVessels();
const ao = vb.vessels.filter((v) => v.id.startsWith('ao_'));
const st: K.Station[] = [];
for (const v of ao) { const s = vesselSamples(v); st.push(...K.stations(s.p, s.r, 0.001)); }
console.log('aorta stations', st.length);
let fails = 0;
const check = (name: string, ok: boolean, extra = '') => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${name} ${extra}`); if (!ok) fails++; };
for (const id of ['respiratory', 'skeleton', 'nervous', 'digestive']) {
  const P = A.footprint(id), f = P.field, g = P.geo;
  // 1. points around the aorta wall (dense, near other structures) + random points in the chest
  const pts: V3[] = [];
  for (const s of st) for (const u of K.ringDirs(s.t, 12)) pts.push(K.at(s.p, u, s.r + 0.002 + rnd() * 0.01));
  for (let i = 0; i < 30000; i++) pts.push([(rnd() - 0.5) * 0.3, 1.0 + rnd() * 0.5, (rnd() - 0.5) * 0.25]);
  let t0 = performance.now(); const slow = pts.map((p) => evalD(g, p[0], p[1], p[2])); const tSlow = performance.now() - t0;
  t0 = performance.now(); const fast = pts.map((p) => f.inside(p)); const tFast = performance.now() - t0;
  const vals = pts.map((p) => f.value(p));
  let signBad = 0, valBad = 0, maxDv = 0, inM = 0;
  pts.forEach((p, i) => {
    if ((slow[i] < 0) !== fast[i]) signBad++;
    if (Math.abs(slow[i]) <= f.margin) { inM++; const dv = Math.abs(vals[i] - slow[i]); maxDv = Math.max(maxDv, dv); if (dv > 1e-15) valBad++; }
    else if (!(Math.abs(vals[i]) > f.margin - 1e-12 && Math.sign(vals[i]) === Math.sign(slow[i]))) valBad++;
  });
  check(`${id}: inside() on ${pts.length} points`, signBad === 0, `(${signBad} sign differences; slow ${(tSlow / 1000).toFixed(2)} s, fast ${(tFast / 1000).toFixed(2)} s, ×${(tSlow / tFast).toFixed(1)})`);
  check(`${id}: value() within ±${f.margin * 1000} mm`, valBad === 0, `(${inM} points within the margin, max |Δ| ${maxDv.toExponential(2)} m)`);
  // 2. radial marches from the aorta outer wall: firstInside vs a plain loop
  let mBad = 0, nRays = 0; let tS = 0, tF = 0;
  for (let si = 0; si < st.length; si += 3) {
    const s = st[si];
    for (const u of K.ringDirs(s.t, 16)) {
      nRays++;
      const t0r = s.r + 0.002 - 0.002, step = 0.00025, Kmax = 40;
      let a = performance.now(); let kSlow = -1;
      for (let k = 0; k <= Kmax; k++) { const t = t0r + k * step; if (evalD(g, s.p[0] + u[0] * t, s.p[1] + u[1] * t, s.p[2] + u[2] * t) < 0) { kSlow = k; break; } }
      tS += performance.now() - a; a = performance.now();
      const kFast = K.firstInsideK(f, s.p, u, t0r, step, Kmax);
      tF += performance.now() - a;
      if (kSlow !== kFast) mBad++;
    }
  }
  check(`${id}: firstInsideK on ${nRays} radial rays`, mBad === 0, `(${mBad} differ; slow ${(tS / 1000).toFixed(2)} s, fast ${(tF / 1000).toFixed(2)} s)`);
  // 3. radialGap vs the naive "smallest k over directions"
  let gBad = 0, nG = 0;
  for (let si = 0; si < st.length; si += 15) {
    const s = st[si]; nG++;
    const o = { n: 24, from: -0.001, to: 0.006, step: 0.00025, wall: 0.002 };
    const r = K.radialGap(f, s, o);
    let kb = Infinity, ub: V3 | null = null; const Km = Math.floor((o.to - o.from) / o.step + 1e-9), t0g = s.r + o.wall + o.from;
    for (const u of K.ringDirs(s.t, o.n)) for (let k = 0; k <= Km && k < kb; k++) { const t = t0g + k * o.step; if (evalD(g, s.p[0] + u[0] * t, s.p[1] + u[1] * t, s.p[2] + u[2] * t) < 0) { kb = k; ub = u; break; } }
    const same = (!r && !ub) || (!!r && !!ub && r.dir === r.dir && Math.abs(r.g - (o.from + kb * o.step)) < 1e-15 && r.dir.every((x, i) => x === ub![i]));
    if (!same) gBad++;
  }
  check(`${id}: radialGap at ${nG} stations`, gBad === 0, `(${gBad} differ)`);
}
// 4. grid
{
  const P = A.footprint('skeleton');
  const box: [number, number, number, number, number, number] = [-0.06, 1.22, 0.03, 0.06, 1.26, 0.10];
  const h = 0.001;
  let t0 = performance.now(); const G = K.gridInside(P.field, box, h); const tF = performance.now() - t0;
  t0 = performance.now(); let bad = 0, n = 0;
  for (let i = 0; i < G.nx; i++) for (let j = 0; j < G.ny; j++) for (let k = 0; k < G.nz; k++) { const p = G.p(i, j, k); n++; if ((evalD(P.geo, p[0], p[1], p[2]) < 0 ? 1 : 0) !== G.v[G.idx(i, j, k)]) bad++; }
  const tS = performance.now() - t0;
  check(`gridInside skeleton ${n} voxels`, bad === 0, `(${bad} differ; slow ${(tS / 1000).toFixed(2)} s, fast ${(tF / 1000).toFixed(2)} s)`);
}
// 5. settle thresholds
{
  const P = A.footprint('nervous'); const f = K.field(P.geo, { margin: 0.006 });
  let bad = 0, n = 0; const T = [0.004, 0.0015, 0, -0.001];
  for (const s of st) for (const u of K.ringDirs(s.t, 8)) { const p = K.at(s.p, u, s.r + rnd() * 0.012); const v = f.settle(p, T), w = evalD(P.geo, p[0], p[1], p[2]); n++;
    for (const t of T) if ((v < t) !== (w < t) || (v > t) !== (w > t) || (v <= t) !== (w <= t)) { bad++; break; } }
  check(`settle() on ${n} points × ${T.length} thresholds`, bad === 0, `(${bad} differ)`);
  // a threshold beyond the margin cannot be settled: it must throw, not answer
  const p0 = K.at(st[0].p, K.ringDirs(st[0].t, 8)[0], st[0].r + 0.003);
  let threw = 0;
  for (const t of [0.006, -0.006, 0.0075]) try { f.settle(p0, [0, t]); } catch { threw++; }
  try { P.field.settle(p0, [0.004]); } catch { threw++; } // default margin 0.5 mm
  check('settle() throws on thresholds beyond the margin', threw === 4, `(${threw} of 4 threw)`);
}
console.log(fails ? `${fails} FAILED` : 'all identical');
process.exit(fails ? 1 : 0);
