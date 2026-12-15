/**
 * Bronchial tree: hand-placed main / intermediate / lobar bronchi, then a deterministic
 * volume-filling tree inside every lobe (after Tawhai et al. 2000): the seed points of a lobe are
 * recursively split by a plane through their centre of mass; each child grows from the parent's
 * end towards the centre of mass of its half (40 % of the distance, branch angle ≤ 60°) until a
 * single seed is left → terminal bronchiole ending in an alveolar sac.
 *
 * Radii follow Murray's law r = r_tip · n_tips^(1/3) (ratio ≈ 0.79 per symmetric generation).
 * Branches are joined with smooth unions (k ≈ 0.3 × child radius).
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { AIRWAY } from '../../landmarks';
import { TRACHEA } from './trachea';
import { lungShape, LOBES, CHEST, lobeCut, type LobeId } from './thorax';
import { add, sub, mul, norm, len, dot, mulberry32, probe, at, rotate, angleBetween, cross, rv, perp } from './util';
import { hilarKeepOut, segmentClear } from './hilum';

export interface Branch {
  a: V3;
  b: V3;
  /** Radius at a (b gets 0.94 of it). */
  r: number;
  kids: Branch[];
  gen: number;
  tips: number;
  label: string;
  lobe?: LobeId;
  /** Terminal bronchiole (ends in an alveolar sac). */
  terminal?: boolean;
  /** Hand-placed (not generated). */
  fixed?: boolean;
  /** Segmental bronchus: its segment (B1 … B10, left B1+2, B7+8). */
  seg?: string;
}

/** Terminal bronchiole radius (Murray scaling base). */
const R_TIP = 0.00107;
const WALL = 0.002;
/** Seed grid spacing (≈ one terminal unit per (SPACING)³). */
const SPACING = 0.019;
const SEED = 0x5eed1e;
/** Minimum generation of a terminal bronchiole (main bronchus = 1). */
const MIN_TIP_GEN = 8;

export interface TreeResult {
  right: Branch;
  left: Branch;
  /** Number of terminal branches per lobe. */
  tipsPerLobe: Record<LobeId, number>;
  /** Number of seed points per lobe (terminal units the lobe should have). */
  seedsPerLobe: Record<LobeId, number>;
  maxGen: number;
  minTipGen: number;
}

function newBranch(a: V3, b: V3, gen: number, label: string, lobe?: LobeId): Branch {
  return { a, b, r: 0, kids: [], gen, tips: 0, label, lobe };
}

/** Principal axis (largest variance) of points projected perpendicular to `d`. */
function principalPerp(pts: V3[], com: V3, d: V3): V3 {
  // covariance of projected points, power iteration
  const C = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (const p of pts) {
    let q = sub(p, com);
    q = sub(q, mul(d, dot(q, d)));
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C[i * 3 + j] += q[i] * q[j];
  }
  let v: V3 = norm(cross(d, Math.abs(d[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
  for (let it = 0; it < 12; it++) {
    const w: V3 = [
      C[0] * v[0] + C[1] * v[1] + C[2] * v[2],
      C[3] * v[0] + C[4] * v[1] + C[5] * v[2],
      C[6] * v[0] + C[7] * v[1] + C[8] * v[2],
    ];
    const l = len(w);
    if (l < 1e-14) break;
    v = mul(w, 1 / l);
  }
  return v;
}

const mean = (pts: V3[]): V3 => {
  const c: V3 = [0, 0, 0];
  for (const p of pts) { c[0] += p[0]; c[1] += p[1]; c[2] += p[2]; }
  return mul(c, 1 / pts.length);
};

/**
 * Seed points of all lobes of one lung on a jittered grid (deterministic). The lung SDF is probed
 * once per grid point (cheap ellipsoid pre-test first); lobe membership comes from the fissure planes.
 */
function lungSeeds(side: 1 | -1, lung: (p: V3) => number, bb: [V3, V3], inset: number, rnd: () => number,
  out: Record<LobeId, V3[]>) {
  const h = SPACING;
  const lobes = LOBES.filter((l) => l.side === side);
  const [cx, cy, cz] = CHEST.c, [rx, ry, rz] = CHEST.r;
  for (let x = bb[0][0] + h / 2; x < bb[1][0]; x += h)
    for (let y = bb[0][1] + h / 2; y < bb[1][1]; y += h)
      for (let z = bb[0][2] + h / 2; z < bb[1][2]; z += h) {
        const p: V3 = [x + (rnd() - 0.5) * h * 0.7, y + (rnd() - 0.5) * h * 0.7, z + (rnd() - 0.5) * h * 0.7];
        // the lungs lie inside the chest ellipsoid: skip points clearly outside it
        const q = ((p[0] - cx) / rx) ** 2 + ((p[1] - cy) / ry) ** 2 + ((p[2] - cz) / rz) ** 2;
        if (q > 0.97) continue;
        if (lung(p) >= -inset) continue;
        for (const l of lobes) {
          if (lobeCut(l, p) < -inset) {
            if (hilarKeepOut(p) > R_TIP * 1.8 + 0.001) out[l.id].push(p);
            break;
          }
        }
      }
}

/** Lobar bronchi 8–10 mm wide, segmental 5–6 mm (Murray's law from the modelled terminal units alone
 *  would make the smaller lobes' bronchi too narrow). */
const LOBAR_R: [number, number] = [0.0040, 0.0050];
const SEG_R: [number, number] = [0.0025, 0.0030];
const clampR = (r: number, [lo, hi]: [number, number]) => Math.min(Math.max(r, lo), hi);
const segR = (tips: number) => clampR(R_TIP * Math.cbrt(tips), SEG_R);

/** Murray radii + tip counts, bottom-up. */
function assignRadii(b: Branch): number {
  if (!b.kids.length) { b.tips = 1; b.r = R_TIP; return 1; }
  let n = 0;
  for (const k of b.kids) n += assignRadii(k);
  b.tips = n;
  b.r = R_TIP * Math.cbrt(n);
  return n;
}

function labelBySize(b: Branch, depthBelowLobar: number) {
  if (b.fixed) return;
  if (b.terminal) b.label = 'resp_bronchiole_terminal';
  else if (depthBelowLobar === 1) b.label = 'resp_bronchus_segmental';
  else if (b.r >= 0.00165) b.label = 'resp_bronchus_small';
  else b.label = 'resp_bronchiole';
}


/**
 * Find a growth direction close to `want` (unit) for a branch of radius r and length L starting at
 * `from`, so that the segment avoids the hilar vessels and `inside(end, mid)` holds. Tries the wanted
 * direction first, then directions on cones of increasing angle around it, then shorter lengths.
 */
function findGrowth(
  from: V3, want: V3, L: number, r: number, maxFromParent: number, parentDir: V3 | null,
  inside: (end: V3, mid: V3, len: number) => boolean, minLen: number,
): { dir: V3; len: number } | null {
  const e1 = perp(want), e2 = cross(want, e1);
  for (let len = L; len >= minLen; len *= 0.75) {
    for (const ang of [0, 0.17, 0.35, 0.52, 0.75]) {
      const nAz = ang === 0 ? 1 : 10;
      for (let k = 0; k < nAz; k++) {
        const az = (k / nAz) * Math.PI * 2;
        const side = add(mul(e1, Math.cos(az)), mul(e2, Math.sin(az)));
        const dir = norm(add(mul(want, Math.cos(ang)), mul(side, Math.sin(ang))));
        if (parentDir && angleBetween(parentDir, dir) > maxFromParent) continue;
        const end = add(from, mul(dir, len));
        if (segmentClear(from, end, r) < 0) continue;
        if (!inside(end, add(from, mul(dir, len * 0.5)), len)) continue;
        return { dir, len };
      }
    }
  }
  return null;
}

/**
 * Hand-placed proximal bronchi (the tracheal axis TRACHEA_DIR points down and slightly back; the
 * carina lies at the T4–T5 disc, the lung roots at T5–T7). Lengths as in an adult:
 *  - right main bronchus ≈ 2.3 cm, 25° from the tracheal axis (nearly continuing the trachea); the
 *    upper lobe bronchus (≈ 1.1 cm, laterally, a little up and back) is the highest element of the
 *    right root (eparterial: above the right pulmonary artery) and divides into B1–B3;
 *  - bronchus intermedius ≈ 2.1 cm, down and a little back behind the right pulmonary artery;
 *  - middle lobe bronchus ≈ 1.6 cm from the front of its end (forwards, laterally and down, behind the
 *    superior pulmonary vein) → B4, B5;
 *  - lower lobe bronchus: B6 leaves its posterior wall 5 mm below the division (opposite the middle
 *    lobe bronchus), then the basal trunk (≈ 1.3 cm) → B7–B10;
 *  - left main bronchus ≈ 4.9 cm, 43°, under the arch of the aorta, in front of the oesophagus and the
 *    descending aorta, dividing under the arching left pulmonary artery: the upper lobe bronchus
 *    (≈ 1.3 cm, laterally and forwards) → the upper division (B1+2, B3) and the lingular bronchus (B4,
 *    B5); the lower lobe bronchus (down, laterally, back; in front of the left vagus, medial to the
 *    descending artery) gives B6 backwards at once, then the basal trunk → B7+8, B9, B10.
 * The main bronchi and the intermedius follow the landmarks (AIRWAY.rightMainEnd / intermediusEnd /
 * leftMainEnd, the corridors bronchusR / bronchusL). The lobar bronchi lie against the pulmonary
 * arteries and veins at the hila without a vessel wall cutting into a bronchial wall
 * (cardio/vessels.ts PULM), clear of the aorta, the oesophagus and the vagus nerves.
 */
export const PROXIMAL = {
  rightMainEnd: AIRWAY.rightMainEnd,
  rightMainR: 0.0070,
  leftMainEnd: AIRWAY.leftMainEnd,
  leftMainR: 0.0056,
  intermediusEnd: AIRWAY.intermediusEnd,
  rulEnd: [-0.0285, 1.3460, 0.0040] as V3,
  rmlEnd: [-0.0320, 1.3135, 0.0080] as V3,
  rllB6: [-0.0270, 1.3210, -0.0060] as V3,
  rllBasalEnd: [-0.0320, 1.3090, -0.0100] as V3,
  lulEnd: [0.0430, 1.3280, 0.0075] as V3,
  lulUpperEnd: [0.0565, 1.3310, 0.0150] as V3,
  lingulaEnd: [0.0540, 1.3180, 0.0100] as V3,
  lllB6: [0.0385, 1.3240, -0.0035] as V3,
  lllBasalEnd: [0.0440, 1.3130, -0.0085] as V3,
};

/** Hand-placed divisions the segmental bronchi leave from. */
type Division = 'rul' | 'rml' | 'rllB6' | 'rllBasal' | 'lulUpper' | 'lingula' | 'lllB6' | 'lllBasal';
interface SegDef { id: string; from: Division; anchor: V3; len: number; dir?: V3 }
/**
 * Bronchopulmonary segments: each lobe's seed points go to the segment with the nearest anchor (≈ the
 * segment's centre); its segmental bronchus (5–6 mm wide) runs `len` from its division towards the
 * centre of its seeds before the tree divides further.
 */
export const SEGMENTS: Record<LobeId, SegDef[]> = {
  ru: [
    { id: 'B1', from: 'rul', anchor: [-0.055, 1.405, -0.010], len: 0.012 },
    { id: 'B2', from: 'rul', anchor: [-0.075, 1.365, -0.055], len: 0.012 },
    { id: 'B3', from: 'rul', anchor: [-0.080, 1.350, 0.040], len: 0.012 },
  ],
  rm: [
    { id: 'B4', from: 'rml', anchor: [-0.095, 1.280, 0.035], len: 0.012, dir: [-0.8, -0.2, 0.45] },
    { id: 'B5', from: 'rml', anchor: [-0.045, 1.265, 0.060], len: 0.012 },
  ],
  rl: [
    { id: 'B6', from: 'rllB6', anchor: [-0.060, 1.330, -0.060], len: 0.010 },
    { id: 'B7', from: 'rllBasal', anchor: [-0.035, 1.235, 0.000], len: 0.012 },
    { id: 'B8', from: 'rllBasal', anchor: [-0.085, 1.230, 0.020], len: 0.012 },
    { id: 'B9', from: 'rllBasal', anchor: [-0.105, 1.220, -0.035], len: 0.012 },
    { id: 'B10', from: 'rllBasal', anchor: [-0.055, 1.215, -0.070], len: 0.012 },
  ],
  lu: [
    { id: 'B1+2', from: 'lulUpper', anchor: [0.060, 1.395, -0.030], len: 0.012, dir: [0.15, 1, 0.05] },
    { id: 'B3', from: 'lulUpper', anchor: [0.080, 1.350, 0.040], len: 0.012 },
    { id: 'B4', from: 'lingula', anchor: [0.095, 1.300, 0.005], len: 0.012 },
    { id: 'B5', from: 'lingula', anchor: [0.075, 1.265, 0.030], len: 0.012 },
  ],
  ll: [
    { id: 'B6', from: 'lllB6', anchor: [0.065, 1.325, -0.060], len: 0.010, dir: [0.75, -0.05, -0.66] },
    { id: 'B7+8', from: 'lllBasal', anchor: [0.075, 1.240, -0.010], len: 0.012 },
    { id: 'B9', from: 'lllBasal', anchor: [0.110, 1.230, -0.045], len: 0.012 },
    { id: 'B10', from: 'lllBasal', anchor: [0.060, 1.215, -0.080], len: 0.012 },
  ],
};

/** Seed points of the lobes (exported for checks). */
export function lobeSeeds(): Record<LobeId, V3[]> {
  const rnd = mulberry32(SEED);
  const lungF = { [-1]: probe(lungShape(-1)), [1]: probe(lungShape(1)) } as Record<1 | -1, (p: V3) => number>;
  const R: [V3, V3] = [[-0.145, 1.10, -0.115], [-0.020, 1.44, 0.095]];
  const L: [V3, V3] = [[0.020, 1.09, -0.115], [0.145, 1.44, 0.095]];
  const seeds: Record<LobeId, V3[]> = { ru: [], rm: [], rl: [], lu: [], ll: [] };
  // keep the tips' alveolar sac + wall inside the lobe surface
  const inset = R_TIP * 1.8 + WALL + 0.0025;
  lungSeeds(-1, lungF[-1], R, inset, rnd, seeds);
  lungSeeds(1, lungF[1], L, inset, rnd, seeds);
  return seeds;
}

export function buildTree(): TreeResult {
  const lungF = { [-1]: probe(lungShape(-1)), [1]: probe(lungShape(1)) } as Record<1 | -1, (p: V3) => number>;
  const lobeF = new Map<LobeId, (p: V3) => number>();
  for (const l of LOBES) {
    const lung = lungF[l.side];
    lobeF.set(l.id, (p: V3) => Math.max(lobeCut(l, p), lung(p)));
  }
  /** a segment runs inside the lung only within lobe `id` (it may start in the root, outside the lung) */
  const ownLobe = (a: V3, b: V3, id: LobeId) => {
    const side = LOBES.find((l) => l.id === id)!.side;
    for (let i = 1; i <= 12; i++) {
      const p = at(a, b, i / 12);
      if (lungF[side](p) < 0.0005 && lobeF.get(id)!(p) > -0.0003) return false;
    }
    return true;
  };
  const seeds = lobeSeeds();

  // ── hand-placed proximal airways ──
  const O = TRACHEA.bifurcation;
  const P = PROXIMAL;
  const fixed = (a: V3, b: V3, gen: number, label: string, lobe?: LobeId) => {
    const br = newBranch(a, b, gen, label, lobe);
    br.fixed = true;
    return br;
  };
  const rmb = fixed(O, P.rightMainEnd, 1, 'resp_bronchus_main_r');
  const lmb = fixed(O, P.leftMainEnd, 1, 'resp_bronchus_main_l');
  // right: upper lobe bronchus + bronchus intermedius → middle and lower lobe bronchi
  const rul = fixed(P.rightMainEnd, P.rulEnd, 2, 'resp_bronchus_lobar', 'ru');
  const bi = fixed(P.rightMainEnd, P.intermediusEnd, 2, 'resp_bronchus_intermedius');
  const rml = fixed(P.intermediusEnd, P.rmlEnd, 3, 'resp_bronchus_lobar', 'rm');
  const rll = fixed(P.intermediusEnd, P.rllB6, 3, 'resp_bronchus_lobar', 'rl');
  const rllBasal = fixed(P.rllB6, P.rllBasalEnd, 4, 'resp_bronchus_lobar', 'rl');
  rll.kids.push(rllBasal);
  bi.kids.push(rml, rll);
  rmb.kids.push(rul, bi);
  // left: upper lobe bronchus (upper division + lingular bronchus) and lower lobe bronchus
  const lul = fixed(P.leftMainEnd, P.lulEnd, 2, 'resp_bronchus_lobar', 'lu');
  const lulUpper = fixed(P.lulEnd, P.lulUpperEnd, 3, 'resp_bronchus_lobar', 'lu');
  const lingula = fixed(P.lulEnd, P.lingulaEnd, 3, 'resp_bronchus_lobar', 'lu');
  lul.kids.push(lulUpper, lingula);
  const lll = fixed(P.leftMainEnd, P.lllB6, 2, 'resp_bronchus_lobar', 'll');
  const lllBasal = fixed(P.lllB6, P.lllBasalEnd, 3, 'resp_bronchus_lobar', 'll');
  lll.kids.push(lllBasal);
  lmb.kids.push(lul, lll);
  const division: Record<Division, Branch> = { rul, rml, rllB6: rll, rllBasal, lulUpper, lingula, lllB6: lll, lllBasal };

  // ── volume-filling growth inside each lobe ──
  const MAX_ANGLE = (60 * Math.PI) / 180;
  const grow = (parent: Branch, pts: V3[], f: (p: V3) => number) => {
    if (pts.length === 0) return;
    const d = norm(sub(parent.b, parent.a));
    const com = mean(pts);
    let groups: V3[][];
    if (pts.length === 1) groups = [pts];
    else {
      const n = principalPerp(pts, com, d);
      const A: V3[] = [], B: V3[] = [];
      for (const p of pts) (dot(sub(p, com), n) >= 0 ? A : B).push(p);
      groups = [A, B].filter((g) => g.length);
      if (groups.length === 1) {
        // all on one side (numerically degenerate): split by order along n
        const s = pts.slice().sort((p, q) => dot(p, n) - dot(q, n));
        groups = [s.slice(0, s.length >> 1), s.slice(s.length >> 1)];
      }
    }
    for (const g of groups) {
      const c = mean(g);
      let dir = sub(c, parent.b);
      const dist = len(dir);
      if (dist < 1e-6) continue;
      dir = mul(dir, 1 / dist);
      const ang = angleBetween(d, dir);
      if (ang > MAX_ANGLE) {
        const axis = norm(cross(d, dir));
        dir = rotate(d, axis, MAX_ANGLE);
      }
      const terminal = g.length === 1;
      // expected radius of this child (Murray) to size length/margins
      const rc = R_TIP * Math.cbrt(g.length);
      const Lc = terminal ? Math.min(Math.max(dist * 0.75, 0.003), 0.010) : Math.max(dist * 0.4, rc * 2.2, 0.0025);
      const need = (terminal ? SAC_R : rc) + WALL + 0.0006;
      const found = findGrowth(parent.b, dir, Lc, rc, MAX_ANGLE + 0.2, d,
        (end, mid, len) => f(end) < -need && f(mid) < -(rc + WALL * 0.5) &&
          (!terminal || hilarKeepOut(add(end, mul(norm(sub(end, parent.b)), R_TIP * 0.6))) > SAC_R) && len > 0,
        0.0018);
      if (!found) continue; // the seeds of this group stay unserved
      const child = newBranch(parent.b, add(parent.b, mul(found.dir, found.len)), parent.gen + 1, '', parent.lobe);
      parent.kids.push(child);
      if (terminal) child.terminal = true;
      else grow(child, g, f);
    }
    if (!parent.kids.length && !parent.fixed) {
      // every child was blocked: this branch ends here; give it a sac only if there is room
      const sc = add(parent.b, mul(norm(sub(parent.b, parent.a)), R_TIP * 0.6));
      parent.terminal = f(sc) < -(SAC_R + WALL + 0.0004) && hilarKeepOut(sc) > SAC_R;
    }
  };

  // ── segmental bronchi: each lobe's seeds split by segment, one bronchus per segment ──
  const segmentals: Branch[] = [];
  for (const { id } of LOBES) {
    const defs = SEGMENTS[id];
    const f = lobeF.get(id)!;
    const groups = defs.map(() => [] as V3[]);
    for (const p of seeds[id]) {
      let best = 0, bd = Infinity;
      defs.forEach((d, k) => { const v = len(sub(p, d.anchor)); if (v < bd) { bd = v; best = k; } });
      groups[best].push(p);
    }
    defs.forEach((def, k) => {
      const pts = groups[k];
      if (!pts.length) return;
      const parent = division[def.from];
      const rc = segR(pts.length);
      const want = norm(def.dir ?? sub(mean(pts), parent.b));
      const need = rc + WALL + 0.0006;
      // long enough to reach well into its lobe (the division may lie in the root, outside the lung)
      let entry = 0;
      while (entry < 0.02 && f(add(parent.b, mul(want, entry))) > -need) entry += 0.0005;
      const L = Math.min(Math.max(def.len, entry + 0.003), 0.022);
      // the wall of a segmental bronchus may touch the wall of a hilar vessel but not cut into it
      const g = findGrowth(parent.b, want, L, rc + WALL * 0.75, Math.PI * 0.62, norm(sub(parent.b, parent.a)),
        (end) => f(end) < -need && ownLobe(parent.b, end, id), L * 0.5);
      const end = add(parent.b, mul(g ? g.dir : want, g ? g.len : L));
      const b = fixed(parent.b, end, parent.gen + 1, 'resp_bronchus_segmental', id);
      b.seg = def.id;
      parent.kids.push(b);
      segmentals.push(b);
      grow(b, pts, f);
    });
  }

  // A few terminal units in narrow corners of a lobe end early; split them dichotomously so every
  // path has at least MIN_TIP_GEN generations (main bronchus = generation 1).
  const deepen = (b: Branch, f: (p: V3) => number) => {
    for (const k of b.kids.slice()) deepen(k, f);
    if (b.kids.length || !b.terminal || b.gen >= MIN_TIP_GEN) return;
    const d = norm(sub(b.b, b.a));
    const e1 = perp(d);
    const need = SAC_R + WALL + 0.0004;
    for (const sgn of [1, -1]) {
      const g = findGrowth(b.b, rotate(d, e1, sgn * 0.5), 0.0032, R_TIP, MAX_ANGLE + 0.2, d,
        (end) => f(end) < -need && hilarKeepOut(add(end, mul(norm(sub(end, b.b)), R_TIP * 0.6))) > SAC_R, 0.0018);
      if (!g) continue;
      const kid = newBranch(b.b, add(b.b, mul(g.dir, g.len)), b.gen + 1, '', b.lobe);
      kid.terminal = true;
      b.kids.push(kid);
    }
    if (b.kids.length) {
      b.terminal = false;
      for (const k of b.kids) deepen(k, f);
    }
  };
  for (const sb of segmentals) deepen(sb, lobeF.get(sb.lobe!)!);

  // (radii first: the tour sac keeps clear of the branches' walls)
  assignRadii(rmb);
  keepTourAcinus(rmb, lobeF.get('rl')!);

  assignRadii(rmb);
  assignRadii(lmb);
  // main bronchi: the right one wider than the left (Murray's law from the finite number of modelled
  // terminal units would make both too narrow)
  rmb.r = P.rightMainR;
  lmb.r = P.leftMainR;
  const clampFixed = (b: Branch) => {
    if (b.label === 'resp_bronchus_lobar') b.r = clampR(b.r, LOBAR_R);
    else if (b.label === 'resp_bronchus_segmental') b.r = clampR(b.r, SEG_R);
    if (b.fixed) for (const k of b.kids) clampFixed(k);
  };
  clampFixed(rmb);
  clampFixed(lmb);

  const tipsPerLobe = { ru: 0, rm: 0, rl: 0, lu: 0, ll: 0 } as Record<LobeId, number>;
  let maxGen = 0, minTipGen = 99;
  const walk = (b: Branch, depthBelowLobar: number) => {
    labelBySize(b, depthBelowLobar);
    if (!b.kids.length && b.lobe) {
      tipsPerLobe[b.lobe]++;
      maxGen = Math.max(maxGen, b.gen);
      minTipGen = Math.min(minTipGen, b.gen);
    }
    const isLobar = b.label === 'resp_bronchus_lobar';
    for (const k of b.kids) walk(k, isLobar ? 1 : depthBelowLobar > 0 ? depthBelowLobar + 1 : 0);
  };
  walk(rmb, 0);
  walk(lmb, 0);
  const seedsPerLobe = { ru: seeds.ru.length, rm: seeds.rm.length, rl: seeds.rl.length, lu: seeds.lu.length, ll: seeds.ll.length };
  return { right: rmb, left: lmb, tipsPerLobe, seedsPerLobe, maxGen, minTipGen };
}

/**
 * Centre of the alveolar sac that the built-in micro point «Альвеолы» (src/data/pois.ts micro_alveoli,
 * the last stop of the «Дыхание» tour) looks into: the observer sits 1.5 mm from it, facing the far
 * wall, with the terminal bronchiole entering behind. The sacs depend on the whole layout (seeds,
 * fissures, proximal bronchi, hilar vessels), so the terminal unit whose sac lies nearest is steered
 * to end exactly here, or, when none ends near enough, a new terminal bronchiole branches off a nearby
 * bronchiole towards it (the sac's noise pockets are fixed in space, so the view stays the same).
 */
export const TOUR_SAC: V3 = [-0.0473904, 1.2731340, -0.0323543];

/**
 * Direction the tour sac's terminal bronchiole comes from (as when the view was set up): when a new
 * bronchiole has to be added, the one entering closest to it keeps the duct opening where the view
 * expects it.
 */
const TOUR_ENTRY: V3 = norm([0.458, 0.517, -0.723]);

function keepTourAcinus(root: Branch, f: (p: V3) => number) {
  if (f(TOUR_SAC) > -(SAC_R + WALL)) return;
  const all: Branch[] = [];
  forEachBranch(root, (b) => { all.push(b); });
  const segDist = (p: V3, a: V3, b: V3) => {
    const ab = sub(b, a), t = Math.max(0, Math.min(1, dot(sub(p, a), ab) / Math.max(dot(ab, ab), 1e-18)));
    return len(sub(p, add(a, mul(ab, t))));
  };
  /** a bronchiole from `a` to `end` and the tour sac keep clear of the hilar vessels and of every other
   *  branch and sac (`skip`: its parent; branches starting at `a` diverge from the common point) */
  const clear = (a: V3, end: V3, skip: (o: Branch) => boolean) => {
    if (segmentClear(a, end, R_TIP) < 0) return false;
    for (const o of all) {
      if (skip(o)) continue;
      const tip = o.terminal && !o.kids.length;
      const shared = len(sub(o.a, a)) < 1e-9;
      for (let i = 0; i <= 8; i++) {
        const p = add(a, mul(sub(end, a), i / 8));
        if (!(shared && len(sub(p, a)) < 0.004) && segDist(p, o.a, o.b) < o.r + R_TIP + 0.0004) return false;
        if (tip && len(sub(p, sacCentre(o))) < SAC_R + R_TIP + 0.0004) return false;
      }
      if (segDist(TOUR_SAC, o.a, o.b) < o.r + SAC_R + 0.0004) return false;
    }
    return true;
  };
  const toSac = (a: V3) => sub(TOUR_SAC, mul(norm(sub(TOUR_SAC, a)), R_TIP * 0.6));
  // the terminal unit whose sac lies nearest is steered there
  const cands = all.filter((b) => b.terminal && !b.kids.length && b.lobe === 'rl')
    .map((b) => ({ b, d: len(sub(sacCentre(b), TOUR_SAC)) }))
    .sort((p, q) => p.d - q.d);
  for (const { b } of cands.slice(0, 12)) {
    const l = len(sub(TOUR_SAC, b.a));
    if (l < 0.003 || l > 0.016) continue;
    const end = toSac(b.a);
    if (!clear(b.a, end, (o) => o === b || o.kids.includes(b))) continue;
    b.b = end;
    return;
  }
  // no terminal unit ends near enough (the sac lies in a gap between the branches): a new terminal
  // bronchiole leaves a nearby branch of the lower lobe (at its end, or along it — the branch is then
  // split there) at ≤ 75° to it, entering the sac from as close to TOUR_ENTRY as possible
  let best: { o: Branch; t: number; m: V3; score: number } | null = null;
  for (const o of all) {
    if (o.fixed || o.lobe !== 'rl' || !o.kids.length) continue;
    const dir = norm(sub(o.b, o.a));
    for (const t of [1, 0.85, 0.7, 0.55, 0.4]) {
      const m = add(o.a, mul(sub(o.b, o.a), t));
      const l = len(sub(TOUR_SAC, m));
      if (l < 0.003 || l > 0.016 || angleBetween(dir, sub(TOUR_SAC, m)) > (75 * Math.PI) / 180) continue;
      const score = dot(norm(sub(m, TOUR_SAC)), TOUR_ENTRY);
      if (best && score <= best.score) continue;
      if (clear(m, toSac(m), (x) => x === o)) best = { o, t, m, score };
    }
  }
  if (!best) return;
  const { o, t, m } = best;
  const tip = newBranch(m, toSac(m), o.gen + 1, '', 'rl');
  tip.terminal = true;
  if (t < 1) {
    const tail = newBranch(m, o.b, o.gen + 1, '', o.lobe);
    tail.kids = o.kids;
    forEachBranch(tail, (k) => { if (k !== tail) k.gen++; });
    o.b = m;
    o.kids = [tail, tip];
  } else o.kids.push(tip);
}

/** Alveolar sac (acinus) at the end of a terminal bronchiole. */
export function sacCentre(b: Branch): V3 {
  return add(b.b, mul(norm(sub(b.b, b.a)), R_TIP * 0.6));
}
export const SAC_R = R_TIP * 1.75;
/**
 * Alveolar pockets on the sac: the sphere smooth-unioned with a copy displaced outwards by fbm noise
 * (pockets where the noise is positive, the plain sphere elsewhere; the blend rounds their rims).
 * Pockets ≈ 0.4–0.7 mm across, up to 0.27 mm deep (p90 0.13 mm); with amp·freq = 0.42 and the rounded
 * rims their walls stay gentle (p90 23°, p99 37°, rarely up to ≈ 65°) and the field close to
 * Lipschitz (|∇| p99 1.6). The former disp 'bumps' (max(0, fbm), amp 0.35 mm, freq 1700, amp·freq ≈ 0.6)
 * had creased rims and walls up to 85° (p90 36°, p99 59°, |∇| up to 2.7): from up close a creased
 * rim meshed as a crack beside a raised shelf of plain sphere (micro_alveoli: iteration 4 moved the
 * sacs by ≈ 0.07 mm — new pulmonary vessels in the mediastinum reshaped the lungs that seed the tree,
 * while the noise stays fixed in space — and brought such a rim in front of that view).
 */
const SAC_POCKETS = { amp: 0.0003, freq: 1400, rim: 0.00012, seed: 7 };

/**
 * Cartilage of the larger bronchi, seen from inside as low ring ridges of the mucosa (like the tracheal
 * rings, S.tube ringAmp): C-shaped rings in the main bronchi, irregular plates — here weaker, denser
 * rings — in the lobar and segmental bronchi; the bronchioles have no cartilage (smooth tubes).
 */
const CARTILAGE: Record<string, { amp: number; period: number }> = {
  resp_bronchus_main_r: { amp: -0.070, period: 0.0042 },
  resp_bronchus_main_l: { amp: -0.070, period: 0.0040 },
  resp_bronchus_intermedius: { amp: -0.060, period: 0.0036 },
  resp_bronchus_lobar: { amp: -0.060, period: 0.0032 },
  resp_bronchus_segmental: { amp: -0.035, period: 0.0026 },
};

/** SDF of a branch and all its descendants (nested smooth unions). */
export function branchNode(b: Branch): SdfNode {
  const T = { t: 'airway_mucosa', l: b.label };
  const ring = CARTILAGE[b.label];
  const cone = ring
    ? S.tube([rv(b.a), rv(b.b)], [b.r, b.r * 0.94], { ...T, ringAmp: ring.amp, ringPeriod: ring.period })
    : S.cone(rv(b.a), rv(b.b), b.r, b.r * 0.94, T);
  if (!b.kids.length) {
    if (!b.terminal) return cone;
    // alveolar sac: a sphere with small outward pockets (a hint of the alveoli around the acinus)
    const P = SAC_POCKETS;
    const ball = () => S.sphere(rv(sacCentre(b)), SAC_R, { t: 'alveolar', l: 'resp_alveoli' });
    const sac = S.smooth(P.rim, ball(), S.disp(ball(), 'noise', P.amp, P.freq, { seed: P.seed }));
    return S.smooth(0.3 * b.r, cone, sac);
  }
  let kmin = Infinity;
  for (const k of b.kids) kmin = Math.min(kmin, k.r);
  return S.smooth(0.3 * kmin, cone, ...b.kids.map(branchNode));
}

/** Iterate all branches. */
export function forEachBranch(b: Branch, fn: (b: Branch) => void) {
  fn(b);
  for (const k of b.kids) forEachBranch(k, fn);
}

/** Path from `root` to the terminal tip reached by always following `pick` (returns branches). */
export function routeTo(root: Branch, pick: (kids: Branch[]) => Branch): Branch[] {
  const out: Branch[] = [root];
  let b = root;
  while (b.kids.length) { b = pick(b.kids); out.push(b); }
  return out;
}
