/**
 * Self-check for the body hull:  npx tsx src/anatomy/modules/body/check.ts [--verbose]
 *
 *  1. build time / leaf counts
 *  2. surface landmarks that other modules carve through (nostrils, ear canals, mouth, anus …)
 *  3. eye openings (eyeball clear of the skin, fissure size) and the mouth slit
 *  4. internal margins: everything other modules put inside the body keeps ≥ 8 mm of skin
 *     (brain envelope, corridors, spine, lungs, heart, abdominal organs, limb / digit bones)
 *  5. trunk sections vs TORSO.sections, overall and face proportions (soft-tissue midline profile)
 *  6. body POIs are in free space
 * Exit code 1 if a hard requirement fails.
 *
 * The dense scans (4b, 5) only compare the field with thresholds: they use the hull pruned per 8 mm
 * cell (tools/lib/cells.ts CellTree.settle), which compares exactly as the whole hull does.
 */
import { buildAnatomy } from '../../registry';
import { bodyModule } from '../body';
import { evalD } from '../../../sdf/evalScalar';
import { compile, countLeaves } from '../../../sdf/compile';
import type { CNode, V3 } from '../../../sdf/types';
import {
  HEAD, AIRWAY, LUNGS, DIGESTIVE, URINARY, HEART, VESSELS, VERTEBRAE, SACRUM, TORSO, LIMBS, CORRIDORS,
  brainEnvelope, handLayout, footLayout, samplePolyline, mx,
} from '../../landmarks';
import { POCKET_BACK, UPPER_LIP_Y, LOWER_LIP_Y } from './head';
import { CellTree } from '../../../../tools/lib/cells';

const verbose = process.argv.includes('--verbose');
let hard = 0, soft = 0;
const fmt = (p: V3) => `(${p.map((v) => v.toFixed(4)).join(', ')})`;
const mm = (v: number) => `${(v * 1000).toFixed(1)}mm`;
const fail = (m: string) => { hard++; console.log('  ✗ ' + m); };
const warn = (m: string) => { soft++; console.log('  ! ' + m); };
const ok = (m: string) => { if (verbose) console.log('  ✓ ' + m); };

// ── 1. build ──
const t0 = performance.now();
bodyModule.build();
const tBuild = performance.now() - t0;
const A = buildAnatomy([bodyModule]);
const hull = A.hull as CNode;
const D = (p: V3) => evalD(hull, p[0], p[1], p[2]);
/** D for sign tests only (compares with 0 exactly as D does). */
const signHull = new CellTree(hull, { cell: 0.032, margin: 1e-4 });
const S0 = [0];
const Ds = (p: V3) => signHull.settle(p[0], p[1], p[2], S0);
console.log('── build ──');
for (const w of A.warnings) fail('build warning: ' + w);
const hullLeaves = countLeaves(hull);
console.log(`  build() ${tBuild.toFixed(1)} ms, hull leaves ${hullLeaves}, body layer leaves ${A.layers.body.leaves}`);
if (hullLeaves > 700) fail(`hull has ${hullLeaves} leaves (> 700)`);
if (tBuild > 50) warn(`build() took ${tBuild.toFixed(1)} ms (> 50 ms)`);

// ── 2. surface landmarks ──
console.log('── surface landmarks ──');
const onSurface = (name: string, p: V3, tol: number) => {
  const d = D(p);
  if (Math.abs(d) > tol) fail(`${name} ${fmt(p)}: |d| = ${mm(Math.abs(d))} > ${mm(tol)} (d=${mm(d)})`);
  else ok(`${name}: d=${mm(d)}`);
};
onSurface('nostril L', HEAD.nostrilL, 0.0015);
onSurface('nostril R', HEAD.nostrilR, 0.0015);
onSurface('ear canal entry L', HEAD.earCanalEntryL, 0.0015);
onSurface('ear canal entry R', HEAD.earCanalEntryR, 0.0015);
onSurface('anus', DIGESTIVE.anus, 0.002);
onSurface('nose tip', HEAD.noseTip, 0.002);
onSurface('chin', HEAD.chin, 0.002);
onSurface('glabella', HEAD.glabella, 0.0025);
onSurface('nasion', HEAD.nasion, 0.0025);
onSurface('subnasale', HEAD.subnasale, 0.0015);
onSurface('navel (pit)', TORSO.navel, 0.002);
// mouth corners: the lips meet there (inside the slit or on the skin, within 2.5 mm)
for (const [n, p] of [['mouth corner L', HEAD.mouthCornerL], ['mouth corner R', HEAD.mouthCornerR]] as [string, V3][]) {
  const d = D(p);
  if (Math.abs(d) > 0.0025) fail(`${n} ${fmt(p)}: d=${mm(d)}`); else ok(`${n}: d=${mm(d)}`);
}
// soles on the floor
for (const s of [1, -1]) {
  const F = footLayout();
  for (const z of [F.heel[2], F.ballZ - 0.005]) {
    const p: V3 = [s * F.heel[0], 0.0, z];
    let y = 0.03;
    while (y > -0.01 && D([p[0], y, p[2]]) < 0) y -= 0.0002;
    if (Math.abs(y) > 0.0015) fail(`sole at ${fmt(p)} bottom y=${mm(y)} (want ≈ 0)`);
  }
}
// ear-canal entry must be reachable from outside: free laterally
for (const e of [HEAD.earCanalEntryL, HEAD.earCanalEntryR]) {
  const out: V3 = [e[0] + Math.sign(e[0]) * 0.004, e[1], e[2]];
  if (D(out) < 0.002) fail(`no free space lateral to the ear canal entry ${fmt(e)} (d=${mm(D(out))})`);
}
// nostrils open down/forward: free space in front of them
for (const n of [HEAD.nostrilL, HEAD.nostrilR]) {
  const out: V3 = [n[0] + HEAD.nostrilDir[0] * 0.004, n[1] + HEAD.nostrilDir[1] * 0.004, n[2] + HEAD.nostrilDir[2] * 0.004];
  if (D(out) < 0.0015) fail(`nostril ${fmt(n)} is covered (d at 4 mm outside = ${mm(D(out))})`);
}

// ── 3. eyes & mouth ──
console.log('── eyes & mouth ──');
for (const E of [HEAD.eyeL, HEAD.eyeR]) {
  const side = Math.sign(E[0]);
  // eyeball must not touch the skin: its front part sits in the pocket (free space), its back part
  // lies deeper than the 4 mm skin shell (the transition ring at the pocket's back plane is skipped)
  let worst = Infinity, wp: V3 = E, worstBack = -Infinity, wbp: V3 = E;
  const zCut = E[2] - POCKET_BACK;
  for (let i = 0; i < 600; i++) {
    const u = (i + 0.5) / 600, phi = i * 2.399963;
    const z = 1 - 2 * u, r = Math.sqrt(1 - z * z);
    const p: V3 = [E[0] + HEAD.eyeRadius * r * Math.cos(phi), E[1] + HEAD.eyeRadius * r * Math.sin(phi), E[2] + HEAD.eyeRadius * z];
    const d = D(p);
    if (p[2] > zCut + 0.0005) { if (d < worst) { worst = d; wp = p; } }
    else if (p[2] < zCut - 0.0045) { if (d > worstBack) { worstBack = d; wbp = p; } }
  }
  if (worst < 0.0003) fail(`eye ${side > 0 ? 'L' : 'R'}: front of the eyeball touches the skin (d=${mm(worst)} at ${fmt(wp)})`);
  if (worstBack > -0.0042) fail(`eye ${side > 0 ? 'L' : 'R'}: back of the eyeball inside the skin shell (d=${mm(worstBack)} at ${fmt(wbp)})`);
  // cornea apex exposed
  const apex: V3 = [E[0], E[1], E[2] + HEAD.eyeRadius + 0.0025];
  if (D(apex) < 0.001) fail(`cornea apex covered (d=${mm(D(apex))})`);
  // fissure size measured on the eyeball surface (+1 mm)
  const exposed = (u: number, v: number) => {
    const R = HEAD.eyeRadius + 0.001;
    const zz = R * R - u * u - v * v;
    if (zz <= 0) return false;
    return D([E[0] + u, E[1] + v, E[2] + Math.sqrt(zz)]) > 0;
  };
  let wMin = 0, wMax = 0, hMin = 0, hMax = 0;
  for (let u = 0; u < 0.016; u += 0.0002) { if (exposed(side * u, 0.0007)) wMax = u; else break; }
  for (let u = 0; u < 0.016; u += 0.0002) { if (exposed(-side * u, 0.0007)) wMin = u; else break; }
  for (let v = 0; v < 0.01; v += 0.0002) { if (exposed(0, v)) hMax = v; else break; }
  for (let v = 0; v < 0.01; v += 0.0002) { if (exposed(0, -v)) hMin = v; else break; }
  // projected width: lateral → medial extent of the exposed eyeball (front view)
  const W = wMax + wMin, H = hMax + hMin;
  // skin opening (palpebral fissure) measured just in front of the eyeball's equator plane
  const zf = E[2] + 0.006;
  let fl = 0, fm = 0;
  for (let u = 0; u < 0.02; u += 0.0002) { if (D([E[0] + side * u, E[1] + 0.07 * u, zf]) > 0) fl = u; else break; }
  for (let u = 0; u < 0.02; u += 0.0002) { if (D([E[0] - side * u, E[1] - 0.07 * u, zf]) > 0) fm = u; else break; }
  console.log(`  eye ${side > 0 ? 'L' : 'R'}: fissure ${mm(fl + fm)} wide, exposed eyeball ${mm(W)} × ${mm(H)} (front projection), front clearance ${mm(worst)}, back depth ${mm(-worstBack)}`);
  if (W < 0.020 || H < 0.0075 || fl + fm < 0.025) fail('palpebral fissure too small');
  // lids hug the eyeball: skin ~1–4 mm in front of the eyeball just outside the opening
  for (const [u, v] of [[0, hMax + 0.0025], [0, -hMin - 0.0025]] as [number, number][]) {
    const R = HEAD.eyeRadius;
    const p: V3 = [E[0] + u, E[1] + v, E[2] + Math.sqrt(R * R - v * v)];
    let t = 0; // distance from eyeball surface to skin outer surface along +z
    while (t < 0.01 && D([p[0], p[1], p[2] + t]) > 0) t += 0.0001;  // skip the gap
    let s = t;
    while (s < 0.012 && D([p[0], p[1], p[2] + s]) < 0) s += 0.0001; // through the lid
    if (s > 0.0055) warn(`lid ${v > 0 ? 'upper' : 'lower'} skin ${mm(s)} in front of the eyeball (want ≈ 1–4 mm)`);
    else ok(`lid ${v > 0 ? 'upper' : 'lower'} ${mm(s)}`);
  }
}
{
  const m = HEAD.mouthCenter;
  for (const x of [0, 0.01, -0.01, 0.017, -0.017]) {
    const p: V3 = [x, (HEAD.upperLipY + HEAD.lowerLipY) / 2, m[2] + 0.003 - 0.25 * Math.abs(x)];
    if (D(p) < 0.0005) fail(`mouth slit closed at ${fmt(p)} (d=${mm(D(p))})`);
  }
  // lip edges
  let yU = (HEAD.upperLipY + HEAD.lowerLipY) / 2, yL = yU;
  while (yU < m[1] + 0.02 && D([0, yU, m[2] - 0.002]) > 0) yU += 0.0001;
  while (yL > m[1] - 0.02 && D([0, yL, m[2] - 0.002]) > 0) yL -= 0.0001;
  console.log(`  mouth: upper lip edge y=${yU.toFixed(4)} (want ${UPPER_LIP_Y.toFixed(4)}), lower lip edge y=${yL.toFixed(4)} (want ${LOWER_LIP_Y.toFixed(4)}); gap ${mm(yU - yL)}; landmarks ${HEAD.upperLipY} / ${HEAD.lowerLipY}`);
  // the lips may sit up to 1.5 mm closer together than the landmarks (relaxed mouth, thin gap)
  if (Math.abs(yU - UPPER_LIP_Y) > 0.0008 || Math.abs(yL - LOWER_LIP_Y) > 0.0008) fail('lip edges off');
  if (Math.abs(yU - HEAD.upperLipY) > 0.0015 || Math.abs(yL - HEAD.lowerLipY) > 0.0015) fail('lip edges too far from the HEAD landmarks');
  if (yU - yL < 0.0045) fail('mouth gap < 4.5 mm (not flyable)');
}

// ── 4. internal margins ──
console.log('── internal margins (skin ≥ 8 mm outside internal anatomy) ──');
const M = 0.008;
type Req = { name: string; pts: V3[]; need: (i: number) => number; soft?: boolean };
const reqs: Req[] = [];
const line = (pts: V3[], step = 0.003) => samplePolyline(pts, step);
const ellSurf = (c: V3, r: V3, n = 300): V3[] => {
  const out: V3[] = [];
  for (let i = 0; i < n; i++) {
    const u = (i + 0.5) / n, phi = i * 2.399963;
    const z = 1 - 2 * u, s = Math.sqrt(1 - z * z);
    out.push([c[0] + r[0] * s * Math.cos(phi), c[1] + r[1] * s * Math.sin(phi), c[2] + r[2] * z]);
  }
  return out;
};
// brain envelope + 14 mm (scalp) : sample the envelope surface region by a grid
{
  const env = compile(brainEnvelope(), { tissue: () => 0, label: () => 0 });
  const pts: V3[] = [], orbitPts: V3[] = [];
  for (let x = -0.08; x <= 0.08; x += 0.004)
    for (let y = 1.56; y <= 1.75; y += 0.004)
      for (let z = -0.11; z <= 0.10; z += 0.004) {
        const e = evalD(env, x, y, z);
        const nearEye = [HEAD.eyeL, HEAD.eyeR].some((E) => Math.hypot(x - E[0], y - E[1], z - E[2]) < 0.030);
        if (e <= 0 && e > -0.004) (nearEye ? orbitPts : pts).push([x, y, z]);
      }
  reqs.push({ name: 'brain envelope', pts, need: () => 0.0135 });
  // Orbital zone (within 30 mm of an eye centre): brainEnvelope()'s frontal ellipsoid reaches the
  // eyeballs (landmark conflict, reported to the integrator) — informational only.
  let minOrbit = Infinity;
  for (const p of orbitPts) minOrbit = Math.min(minOrbit, -D(p));
  const eEye = evalD(env, HEAD.eyeL[0], HEAD.eyeL[1], HEAD.eyeL[2]);
  console.log(`  i brain envelope near the orbits: skin ≥ ${mm(minOrbit)} away (eye centre is only ${mm(eEye)} outside the envelope → eyeball overlaps it by ${mm(HEAD.eyeRadius - eEye)})`);
}
for (const c of CORRIDORS) {
  const pts = line(c.pts, 0.002);
  reqs.push({ name: `corridor ${c.name}`, pts, need: () => c.r + M });
}
VERTEBRAE.forEach((v, i) => {
  reqs.push({ name: `vertebra ${v.name}`, pts: [v.c], need: () => Math.max(v.rx, v.rz) + M });
  const back = i === 0 ? 0.024 : i < 6 ? 0.030 : i === 6 ? 0.036 : 0.040;
  reqs.push({ name: `spinous process ${v.name}`, pts: [[v.c[0], v.c[1], v.c[2] - back]], need: () => 0.004 + M });
});
reqs.push({ name: 'sacrum', pts: line([SACRUM.top, SACRUM.tip], 0.004), need: (i) => (i < 20 ? 0.016 : 0.006) + M });
reqs.push({ name: 'coccyx tip', pts: [SACRUM.tip], need: () => 0.004 + M });
reqs.push({ name: 'pubic symphysis', pts: [TORSO.pubicSymphysis], need: () => 0.006 + M });
reqs.push({ name: 'sternum (front ≈ 8 mm under skin)', pts: line([TORSO.sternumTop, TORSO.sternumBottom], 0.005), need: () => 0.006, soft: true });
for (const L of [LUNGS.right, LUNGS.left]) {
  reqs.push({ name: 'lung + ribs', pts: ellSurf(L.center, [L.radii[0] + 0.015, L.radii[1] + 0.015, L.radii[2] + 0.015]), need: () => M });
}
reqs.push({ name: 'heart apex', pts: [HEART.apex], need: () => M });
reqs.push({ name: 'heart', pts: ellSurf(HEART.center, [0.045, 0.050, 0.035]), need: () => M });
reqs.push({ name: 'heart chambers', pts: [HEART.RV, HEART.LV, HEART.RA, HEART.LA], need: () => 0.018 + M });
reqs.push({ name: 'liver', pts: ellSurf(DIGESTIVE.liver.center, DIGESTIVE.liver.radii), need: () => M });
reqs.push({
  name: 'stomach', pts: [DIGESTIVE.fundus, DIGESTIVE.stomachBody, DIGESTIVE.greaterCurvatureLow, DIGESTIVE.antrum, DIGESTIVE.pylorus],
  need: () => 0.032 + M, soft: true,
});
reqs.push({ name: 'spleen', pts: [DIGESTIVE.spleen], need: () => 0.025 + M, soft: true });
reqs.push({ name: 'kidney R', pts: ellSurf(URINARY.kidneyR.center, URINARY.kidneyR.radii), need: () => M });
reqs.push({ name: 'kidney L', pts: ellSurf(URINARY.kidneyL.center, URINARY.kidneyL.radii), need: () => M });
reqs.push({ name: 'bladder', pts: ellSurf(URINARY.bladder.center, [0.03, 0.03, 0.03]), need: () => M });
reqs.push({ name: 'duodenum', pts: line(DIGESTIVE.duodenum), need: () => 0.015 + M, soft: true });
reqs.push({ name: 'colon (r 20 mm + wall)', pts: line(DIGESTIVE.colon.slice(0, 12)), need: () => 0.023 + M, soft: true });
reqs.push({ name: 'rectum', pts: line(DIGESTIVE.colon.slice(11, 14)), need: () => 0.018 + M, soft: true });
{
  const b = DIGESTIVE.smallIntestineBox;
  const pts: V3[] = [];
  for (const x of [b.min[0], b.max[0]]) for (const y of [b.min[1], b.max[1]]) for (const z of [b.min[2], b.max[2]]) pts.push([x, y, z]);
  reqs.push({ name: 'small intestine box', pts, need: () => M, soft: true });
}
reqs.push({ name: 'carotid L', pts: line(VESSELS.carotidL), need: () => 0.004 + M });
reqs.push({ name: 'carotid R', pts: line(VESSELS.carotidL.map(mx)), need: () => 0.004 + M });
reqs.push({ name: 'jugular L', pts: line(VESSELS.jugularL), need: () => 0.007 + M });
reqs.push({ name: 'jugular R', pts: line(VESSELS.jugularL.map(mx)), need: () => 0.007 + M });
// larynx: lumen (≈ 9 mm) + thyroid cartilage (≈ 3 mm) + subcutaneous tissue (≈ 3 mm); the laryngeal
// prominence itself is subcutaneous
reqs.push({ name: 'larynx', pts: [AIRWAY.larynx], need: () => 0.015, soft: true });
// limb bones (bone radius tapering towards the joints' ends) + 10 mm of soft tissue
const boneR = (r0: number, r1: number) => (t: number) => r0 + (r1 - r0) * t;
const limb = (name: string, a: V3, b: V3, rf: (t: number) => number, margin = 0.010, soft = false) => {
  for (const s of [1, -1]) {
    const A2: V3 = [a[0] * s, a[1], a[2]], B2: V3 = [b[0] * s, b[1], b[2]];
    const pts = line([A2, B2], 0.004);
    reqs.push({ name: `${name} ${s > 0 ? 'L' : 'R'}`, pts, need: (i) => rf(i / Math.max(1, pts.length - 1)) + margin, soft });
  }
};
limb('humerus', LIMBS.shoulder, LIMBS.elbow, boneR(0.016, 0.016));
limb('radius/ulna', LIMBS.elbow, LIMBS.wrist, boneR(0.014, 0.010));
limb('femur', LIMBS.hip, LIMBS.knee, boneR(0.016, 0.016));
limb('tibia', LIMBS.knee, LIMBS.ankle, boneR(0.016, 0.012));
// fibula (estimated line; the lateral malleolus at its lower end is subcutaneous in reality)
limb('fibula', [LIMBS.knee[0] + 0.030, LIMBS.knee[1] - 0.030, LIMBS.knee[2] - 0.010], [LIMBS.ankle[0] + 0.022, LIMBS.ankle[1] - 0.005, LIMBS.ankle[2] - 0.006], boneR(0.008, 0.007), 0.002, true);
limb('calcaneus', LIMBS.ankle, [LIMBS.heel[0], LIMBS.heel[1] + 0.008, LIMBS.heel[2] + 0.010], boneR(0.012, 0.010), 0.008);
{
  const H = handLayout();
  for (const d of H.digits) {
    const n = d.joints.length;
    const tipDir = [0, 1, 2].map((k) => d.joints[n - 1][k] - d.joints[n - 2][k]) as V3;
    const L = Math.hypot(...tipDir);
    const end: V3 = [0, 1, 2].map((k) => d.joints[n - 1][k] - (tipDir[k] / L) * (0.45 * d.radius + 0.003)) as V3;
    const chain = [...d.joints.slice(0, n - 1), end];
    if (d.name !== 'thumb') chain.unshift([0, 1, 2].map((k) => H.wrist[k] + (d.joints[0][k] - H.wrist[k]) * 0.25) as V3);
    for (const s of [1, -1]) {
      const pts = line(chain.map((p) => [p[0] * s, p[1], p[2]] as V3), 0.002);
      reqs.push({ name: `hand ${d.name} ${s > 0 ? 'L' : 'R'}`, pts, need: () => 0.45 * d.radius + 0.0025 });
    }
  }
  const F = footLayout();
  for (const t of F.toes) {
    const n = t.joints.length;
    const td = [0, 1, 2].map((k) => t.joints[n - 1][k] - t.joints[n - 2][k]) as V3;
    const tl = Math.hypot(...td);
    const tipEnd = [0, 1, 2].map((k) => t.joints[n - 1][k] - (td[k] / tl) * (0.45 * t.radius + 0.003)) as V3;
    const chain = [[t.joints[0][0], 0.03, LIMBS.ankle[2] + 0.03] as V3, ...t.joints.slice(0, n - 1), tipEnd];
    for (const s of [1, -1]) {
      const pts = line(chain.map((p) => [p[0] * s, p[1], p[2]] as V3), 0.002);
      reqs.push({ name: `foot ${t.name} ${s > 0 ? 'L' : 'R'}`, pts, need: () => 0.45 * t.radius + 0.0025 });
    }
  }
}
for (const r of reqs) {
  let worst = Infinity, wp: V3 = [0, 0, 0], wi = 0;
  r.pts.forEach((p, i) => {
    const slack = -D(p) - r.need(i);
    if (slack < worst) { worst = slack; wp = p; wi = i; }
  });
  const msg = `${r.name}: worst margin deficit ${mm(-worst)} at ${fmt(wp)} (needs skin ≥ ${mm(r.need(wi))} away, has ${mm(-D(wp))})`;
  if (worst < -0.0005) (r.soft ? warn : fail)(msg);
  else ok(`${r.name}: min slack ${mm(worst)}`);
}

// ── 4b. spurious interior skin: points the field puts within the 4 mm skin shell although the true
// distance to the surface is > 5.5 mm (shallow interior field between primitives) ──
{
  console.log('── interior field (spurious skin inside the body) ──');
  const dirs: V3[] = [];
  for (const a of [-1, 0, 1]) for (const b of [-1, 0, 1]) for (const c of [-1, 0, 1]) {
    if (!a && !b && !c) continue;
    const l = Math.hypot(a, b, c); dirs.push([a / l, b / l, c / l]);
  }
  const bad: V3[] = [];
  const st = 0.006;
  // D for the band test only (compares with −0.6 / −4 mm exactly as D does)
  const bandHull = new CellTree(hull, { cell: 0.024, margin: 0.005 });
  const SB = [-0.0006, -0.0040];
  const Db = (p: V3) => bandHull.settle(p[0], p[1], p[2], SB);
  for (let x = 0; x <= 0.40; x += st)
    for (let y = 0.0; y <= 1.76; y += st)
      for (let z = -0.15; z <= 0.13; z += st) {
        const d = Db([x, y, z]);
        if (!(d < -0.0006 && d > -0.0040)) continue;
        if (!dirs.every((u) => Ds([x + u[0] * 0.012, y + u[1] * 0.012, z + u[2] * 0.012]) < 0)) continue;
        // candidate: estimate the true distance to the surface by marching along 120 directions
        let near = Infinity;
        for (let i = 0; i < 120 && near > 0.0055; i++) {
          const w = 1 - (2 * (i + 0.5)) / 120, rr = Math.sqrt(1 - w * w), ph = i * 2.399963;
          const u: V3 = [rr * Math.cos(ph), rr * Math.sin(ph), w];
          for (let t = 0.0005; t < near && t <= 0.012; t += 0.0005)
            if (Ds([x + u[0] * t, y + u[1] * t, z + u[2] * t]) > 0) { near = t; break; }
        }
        if (near > 0.0055) bad.push([x, y, z]);
      }
  if (bad.length) {
    const show = bad.slice(0, 8).map(fmt).join(' ');
    fail(`${bad.length} interior grid points would get skin inside the body (shallow field), e.g. ${show}`);
  } else ok('no shallow interior field');
}

// ── 5. sections & proportions ──
console.log('── trunk sections (actual vs TORSO.sections) ──');
const march = (o: V3, dir: V3, max = 0.4) => {
  let t = 0;
  if (Ds(o) > 0) return NaN;
  while (t < max && Ds([o[0] + dir[0] * t, o[1] + dir[1] * t, o[2] + dir[2] * t]) < 0) t += 0.0005;
  return t;
};
for (const s of TORSO.sections) {
  const zc = (s.front + s.back) / 2;
  const hw = march([0, s.y, zc], [1, 0, 0]);
  const fr = zc + march([0, s.y, zc], [0, 0, 1]);
  const bk = zc - march([0, s.y, zc], [0, 0, -1]);
  let bkMax = 0;
  for (let x = 0; x < s.hw * 0.7; x += 0.005) bkMax = Math.min(bkMax, zc - march([x, s.y, zc], [0, 0, -1]));
  console.log(`  y=${s.y.toFixed(2)}  hw ${mm(hw)} (${mm(s.hw)})  front ${mm(fr)} (${mm(s.front)})  back mid ${mm(bk)} / max ${mm(bkMax)} (${mm(s.back)})`);
}
{
  let top = 1.8;
  while (top > 1.6 && Ds([0, top, HEAD.vertex[2]]) > 0) top -= 0.0005;
  let shoulder = 0;
  for (let y = 1.30; y <= 1.47; y += 0.01) for (let z = -0.06; z <= 0.04; z += 0.01) { const m = march([0.12, y, z], [1, 0, 0]); if (m === m) shoulder = Math.max(shoulder, m + 0.12); }
  let chinY = HEAD.chin[1];
  while (chinY > 1.45 && Ds([0, chinY, HEAD.chin[2] - 0.012]) < 0) chinY -= 0.0005;
  const headH = top - chinY;
  console.log(`  height ${top.toFixed(3)} m, head (vertex→menton) ${mm(headH)} → ${(top / headH).toFixed(2)} heads; bideltoid width ${mm(2 * shoulder)} = ${(2 * shoulder / headH).toFixed(2)} head heights`);

  // face proportions on the midline soft-tissue profile (adult ranges, soft warnings)
  const zF = (y: number) => { for (let z = 0.135; z > 0; z -= 0.00025) if (Ds([0, y, z]) < 0) return z; return NaN; };
  let nasY = 0, nasZ = 1;
  for (let y = HEAD.eyeL[1] + 0.002; y < HEAD.eyeL[1] + 0.025; y += 0.00025) { const z = zF(y); if (z < nasZ) { nasZ = z; nasY = y; } }
  const sn = HEAD.subnasale, stomion = (HEAD.upperLipY + HEAD.lowerLipY) / 2;
  // columella underside (lowest skin point at depth z) fitted over 1.5–5.5 mm in front of the subnasale
  const cz: number[] = [], cy: number[] = [];
  for (let z = sn[2] + 0.0015; z <= sn[2] + 0.0055; z += 0.00025) {
    for (let y = sn[1] - 0.004; y < sn[1] + 0.012; y += 0.00005) if (Ds([0, y, z]) < 0) { cz.push(z); cy.push(y); break; }
  }
  const mz = cz.reduce((a, b) => a + b, 0) / cz.length, my = cy.reduce((a, b) => a + b, 0) / cy.length;
  const slope = cz.reduce((a, z, i) => a + (z - mz) * (cy[i] - my), 0) / cz.reduce((a, z) => a + (z - mz) ** 2, 0);
  // labrale superius: most prominent point of the upper lip
  let lsY = HEAD.upperLipY, lsZ = 0;
  for (let y = HEAD.upperLipY; y < HEAD.upperLipY + 0.008; y += 0.00025) { const z = zF(y); if (z > lsZ) { lsZ = z; lsY = y; } }
  const lip = [lsZ - sn[2], lsY - sn[1]];
  const nasolabial = (Math.acos((lip[0] + slope * lip[1]) / Math.hypot(1, slope) / Math.hypot(lip[0], lip[1])) * 180) / Math.PI;
  const rows: [string, number, number, number][] = [
    ['vertex→nasion', top - nasY, 0.100, 0.115],
    ['nasion−eye centre', nasY - HEAD.eyeL[1], 0.007, 0.013],
    ['nasion→subnasale', nasY - sn[1], 0.050, 0.060],
    ['subnasale→stomion', sn[1] - stomion, 0.018, 0.025],
    ['stomion→menton', stomion - chinY, 0.042, 0.050],
    ['nasion→menton', nasY - chinY, 0.118, 0.132],
    ['head (vertex→menton)', headH, 0.222, 0.238],
  ];
  for (const [n, v, lo, hi] of rows) {
    if (v < lo || v > hi) warn(`face: ${n} ${mm(v)} outside ${mm(lo)}–${mm(hi)}`);
    else ok(`face: ${n} ${mm(v)}`);
  }
  if (nasolabial < 90 || nasolabial > 115) warn(`face: columella–lip angle ${nasolabial.toFixed(1)}° outside 90–115°`);
  else ok(`face: columella–lip angle ${nasolabial.toFixed(1)}° (columella ${(Math.atan(slope) * 180 / Math.PI).toFixed(1)}° above the horizontal)`);
}

// ── 6. POIs ──
console.log('── POIs ──');
for (const p of bodyModule.build().pois ?? []) {
  const d = D(p.pos);
  if (d < p.scale * 0.3 + 0.003) fail(`POI ${p.id}: only ${mm(d)} from the skin`);
  else ok(`POI ${p.id}: ${mm(d)} from the skin`);
}

console.log(`\n${hard ? '✗' : '✓'} ${hard} hard failure(s), ${soft} soft warning(s)`);
process.exit(hard ? 1 : 0);
