/**
 * Hollow GI tract below the mouth: oesophagus (longitudinal folds), stomach (fundus, body, antrum,
 * pylorus, rugae), duodenum (C-loop, circular folds, major papilla), large intestine (cecum,
 * appendix, colon with haustra between semilunar folds and three taeniae, rectum with transverse
 * folds, anal canal with anal columns and sphincters). The jejunum/ileum coil lives in intestine.ts;
 * the lips of the ileocecal valve are carved here from the cecum.
 *
 * Mucosal folds that must not show on the outer surface are SUBTRACTED from the lumen as thin
 * ridges lying on the lumen surface (the wall = offset of the lumen stays almost smooth outside).
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, norm, dot, cross, len, catmullRom, catmullRomRadii, frame, frameY } from '../../../sdf/math';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';
import { arcLengths, pointAt, profile, resample, transportFrames, prng } from './util';
import {
  ESOPHAGUS, ESOPHAGUS_R, STOMACH, FUNDUS_GAP, DUODENUM, PAPILLA, COLON, ANAL_CANAL, APPENDIX, APPENDIX_R, CECUM_POUCH,
  ILEAL_PAPILLA,
} from './layout';
import { domeBody, crura } from '../respiratory/thorax';

const RES = { tissue: () => 0, label: () => 0 };

/**
 * First exit of the ray c + t·dir (t ∈ (0, maxR]) from a compiled solid that contains `c`, marched in
 * 0.5 mm steps and refined by bisection. null when `c` is outside or the ray does not leave the solid
 * within maxR: a ridge placed there would hang free in the lumen.
 */
export function surfacePoint(root: ReturnType<typeof compile>, c: V3, dir: V3, maxR: number): V3 | null {
  const f = (t: number) => evalD(root, c[0] + dir[0] * t, c[1] + dir[1] * t, c[2] + dir[2] * t);
  if (f(0) >= 0) return null;
  const step = 0.0005;
  let lo = 0, hi = -1;
  for (let t = step; t <= maxR + 1e-9; t += step) {
    if (f(t) >= 0) { hi = t; break; }
    lo = t;
  }
  if (hi < 0) return null;
  for (let i = 0; i < 14; i++) {
    const m = (lo + hi) / 2;
    if (f(m) < 0) lo = m; else hi = m;
  }
  return add(c, mul(dir, lo));
}

/** Nearest surface point of a compiled solid (Newton steps along the gradient) and the outward normal there. */
function projectToSurface(root: ReturnType<typeof compile>, p0: V3): { p: V3; n: V3 } | null {
  const h = 1e-4;
  let p = p0;
  for (let i = 0; i < 8; i++) {
    const d = evalD(root, p[0], p[1], p[2]);
    const g = norm([
      evalD(root, p[0] + h, p[1], p[2]) - evalD(root, p[0] - h, p[1], p[2]),
      evalD(root, p[0], p[1] + h, p[2]) - evalD(root, p[0], p[1] - h, p[2]),
      evalD(root, p[0], p[1], p[2] + h) - evalD(root, p[0], p[1], p[2] - h),
    ]);
    p = sub(p, mul(g, d));
    if (Math.abs(d) < 2e-5) return { p, n: g };
  }
  return null;
}

/**
 * Longitudinal mucosal ridges lying on the inner surface of `lumen` around a centreline.
 * Returns tubes (to be subtracted from the lumen). A ridge is broken where its ray finds no wall
 * (surfacePoint null) or jumps to another wall (neighbouring points > 3·step apart); runs shorter than
 * 3 points are dropped. Every end (ridge ends and breaks) tapers and sinks into the wall.
 * `sink` > 0 lifts a ridge off the wall, < 0 sets it into it. `relax`: that many passes even out the
 * course of a ridge (its rays, one by one, jog over a wall that turns away from them) before the points go
 * back to the wall, and the tube runs through them as a curve. `swell`: the radius varies along it by this share.
 */
function surfaceRidges(
  lumen: SdfNode, centre: V3[], opts: {
    count: number; s0: number; s1: number; step: number; r: (u: number) => number; wobble: number;
    wobbleFreq: number; seed: number; sink: number; tags: { t: string; l: string } | ((u: number) => { t: string; l: string });
    pieces?: number; maxR?: number; phase?: number; relax?: number; swell?: number;
  },
): SdfNode[] {
  const C = compile(lumen, RES);
  const pts = resample(centre, 0.002);
  const fr = transportFrames(pts, [0, 0, 1]);
  const cum = arcLengths(pts);
  const L = cum[cum.length - 1];
  const rnd = prng(opts.seed);
  const out: SdfNode[] = [];
  const pieces = opts.pieces ?? 1;
  const smooth01 = (x: number) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };
  for (let k = 0; k < opts.count; k++) {
    const base = (2 * Math.PI * k) / opts.count + (opts.phase ?? 0) + (rnd() - 0.5) * 0.3;
    const ph1 = rnd() * 6.28, ph2 = rnd() * 6.28;
    const s0 = opts.s0 + (rnd() - 0.5) * 0.01, s1 = opts.s1 + (rnd() - 0.5) * 0.01;
    const n = Math.max(2, Math.round(((s1 - s0) * L) / opts.step));
    const P: (V3 | null)[] = [], D: V3[] = [], U: number[] = [];
    for (let i = 0; i <= n; i++) {
      const u = s0 + ((s1 - s0) * i) / n;
      const s = u * L;
      let j = 0;
      while (j < cum.length - 2 && cum[j + 1] < s) j++;
      const c = pointAt(pts, cum, s);
      const ang = base + opts.wobble * (Math.sin(s * opts.wobbleFreq + ph1) + 0.5 * Math.sin(s * opts.wobbleFreq * 2.3 + ph2));
      const dir = norm(add(mul(fr.n[j], Math.cos(ang)), mul(fr.b[j], Math.sin(ang))));
      P.push(surfacePoint(C, c, dir, opts.maxR ?? 0.06));
      D.push(dir);
      U.push(u);
    }
    // run starts: after a missing point or a jump to another wall
    const start: boolean[] = P.map((p, i) => !!p && (i === 0 || !P[i - 1] || len(sub(p, P[i - 1] as V3)) > 3 * opts.step));
    // distance (in points) to the nearest end of the run
    const toEnd: number[] = new Array(n + 1).fill(0);
    let run = 0;
    for (let i = 0; i <= n; i++) { run = !P[i] ? 0 : start[i] ? 0 : run + 1; toEnd[i] = run; }
    run = 0;
    for (let i = n; i >= 0; i--) {
      run = !P[i] ? 0 : i === n || start[i + 1] || !P[i + 1] ? 0 : run + 1;
      toEnd[i] = Math.min(toEnd[i], run);
    }
    for (let q = 0; q < (opts.relax ?? 0); q++) {
      const Q = P.slice();
      for (let i = 1; i < n; i++) {
        const a = Q[i - 1], b = Q[i], c = Q[i + 1];
        if (!a || !b || !c || start[i] || start[i + 1]) continue;
        const w = projectToSurface(C, add(mul(b, 0.5), mul(add(a, c), 0.25)));
        if (w && len(sub(w.p, b)) < opts.step) { P[i] = w.p; D[i] = w.n; }
      }
    }
    // the ends thin out over ≈ 10 mm (at most a fifth of the ridge, at least 3 points)
    const taper = Math.max(3, Math.min(Math.round(0.010 / opts.step), Math.round(n / 5)));
    const ridge = (i: number): { p: V3; r: number } => {
      const r0 = opts.r(U[i]) * (1 + (opts.swell ?? 0) * Math.sin(U[i] * L * 70 + 3 * ph2));
      const e = smooth01(Math.min(1, i / taper, (n - i) / taper, toEnd[i] / 3));
      // the ends get thinner and sink into the wall (no knobs, no blunt caps)
      const p = add(P[i] as V3, mul(D[i], (1 - e) * 0.6 * r0 - e * opts.sink));
      return { p, r: Math.max(0.0002, r0 * (0.25 + 0.75 * e)) };
    };
    for (let p = 0; p < pieces; p++) {
      const i0 = Math.floor((n * p) / pieces), i1 = Math.floor((n * (p + 1)) / pieces);
      const tg = typeof opts.tags === 'function' ? opts.tags(s0 + ((s1 - s0) * (i0 + i1)) / (2 * n)) : opts.tags;
      let cur: number[] = [];
      const flush = () => {
        if (cur.length >= 3) {
          if (opts.relax) {
            // one point more at either side: the curves of neighbouring pieces meet without a kink
            const a = cur[0], b = cur[cur.length - 1];
            const lead = a > 0 && P[a - 1] && !start[a] ? 1 : 0, tail = b < n && P[b + 1] && !start[b + 1] ? 1 : 0;
            const q = [...(lead ? [a - 1] : []), ...cur, ...(tail ? [b + 1] : [])].map(ridge);
            const cut = <T>(x: T[]) => x.slice(2 * lead, x.length - 2 * tail);
            out.push(S.tube(cut(catmullRom(q.map((x) => x.p), 2)), cut(catmullRomRadii(q.map((x) => x.r), 2)), tg));
          } else {
            const q = cur.map(ridge);
            out.push(S.tube(q.map((x) => x.p), q.map((x) => x.r), tg));
          }
        }
        cur = [];
      };
      for (let i = i0; i <= i1; i++) {
        if (!P[i] || (start[i] && i > i0)) flush();
        if (P[i]) cur.push(i);
      }
      flush();
    }
  }
  return out;
}

/**
 * A crescent shelf (semilunar fold) to subtract from a tubular lumen: in the cross-section plane
 * through the axis point `c` (tangent `t`), the part of the lumen disk (radius r) on the side `e`
 * that lies outside a larger disk shifted to the opposite side — depth `h` at its middle, tapering
 * to nothing `alpha` radians to either side; thickness 2·rho, free edge rounded by `kc`. The shelf goes on
 * `root` into the wall: 1.5 mm by default, for at a tight flexure it must not cut the neighbouring limb.
 */
function crescentFold(
  c: V3, t: V3, e: V3, r: number, h: number, alpha: number, rho: number, kc: number,
  tags: { t: string; l: string }, root = 0.0015,
): SdfNode {
  const d = ((r - h) ** 2 - r * r) / (2 * (r * Math.cos(alpha) - (r - h)));
  const Rf = r - h + d;
  const o = add(c, mul(e, -d));
  // the disk is long along the axis so that its caps never bound the distance (exact field near the axis)
  const reach = rho + 0.03;
  const slab = S.cylinder(add(c, mul(t, -rho)), add(c, mul(t, rho)), r + root);
  const disk = S.cylinder(add(o, mul(t, -reach)), add(o, mul(t, reach)), Rf);
  return S.tag(S.subtract(slab, disk, kc), tags.t, tags.l);
}

// ───────────────────────────── oesophagus ─────────────────────────────

export interface Tract { lumen: SdfNode; centre: V3[] }

export interface EsophagusOut extends Tract {
  /**
   * The abdominal end (last ≈ 15 mm, same radius profile) with its folds: the stomach lumen merges it
   * smoothly, so the oesophagus opens into the cardia without a rim (stomach()).
   */
  tail: SdfNode;
  tailFolds: SdfNode[];
}

/** Length of the oesophageal end merged into the stomach lumen. */
const ESO_TAIL = 0.015;

export function esophagus(): EsophagusOut {
  const centre = resample(catmullRom(ESOPHAGUS, 5), 0.004);
  const cum = arcLengths(centre);
  const L = cum[cum.length - 1];
  const r = centre.map((_, i) => {
    const u = cum[i] / L;
    // upper sphincter slightly narrower, lower sphincter narrower, flares into the cardia
    return ESOPHAGUS_R * profile([0, 0.04, 0.12, 0.85, 0.93, 0.975, 1], [0.95, 0.85, 1, 1, 0.88, 1.05, 1.3], u);
  });
  const T = { t: 'esophagus_mucosa', l: 'dig_esophagus' };
  const tube = S.tube(centre, r, T);
  const iT = cum.findIndex((s) => s >= L - ESO_TAIL - 0.004);
  const tail = S.tube(centre.slice(iT), r.slice(iT), T);
  // six longitudinal folds from below the upper sphincter down to the cardia, where they converge
  // (a rosette); they lie on the joint surface of the oesophagus and the stomach, so near the cardia
  // they end where the wall opens into the stomach, and their ends taper into the wall
  const joint = S.smooth(0.005, tube, stomachEnvelope());
  const folds = surfaceRidges(joint, centre, {
    count: 6, s0: 0.10, s1: 0.985, step: 0.006, r: () => 0.0013, wobble: 0.12, wobbleFreq: 40,
    seed: 11, sink: 0.0002, tags: T, pieces: 3, maxR: 0.012,
  });
  // the folds of the abdominal end are carved from the stomach lumen as well (its merged tail)
  const tailFolds = folds;
  return { lumen: S.subtract(tube, S.union(...folds), 0.0008), centre, tail, tailFolds };
}

// ───────────────────────────── stomach ─────────────────────────────

export interface StomachOut extends Tract {
  /** Smooth lumen envelope without folds (for neighbour impressions). */
  envelope: SdfNode;
  sphincter: SdfNode;
  /** Pyloric ring (round muscular ridge seen from inside), carved from the duodenum lumen too. */
  pyloricRing: SdfNode;
}

/** Stomach lumen without folds: fundus dome + labelled tube segments along the curvatures. */
function stomachEnvelope(): SdfNode {
  const path = catmullRom(STOMACH.path, 5);
  const radii = catmullRomRadii(STOMACH.radii, 5);
  const n = path.length;
  const seg = (a: number, b: number, l: string) =>
    S.tube(path.slice(a, b + 1), radii.slice(a, b + 1), { t: 'stomach_mucosa', l });
  const k = (i: number) => Math.round((i / (STOMACH.path.length - 1)) * (n - 1));
  // the fundus fills the left dome of the diaphragm: its top is moulded to the dome, its back
  // stays in front of the left crus
  const fundus = S.tag(S.subtract(S.smoothInter(0.006,
    S.ellipsoid(STOMACH.fundus.c, STOMACH.fundus.r),
    S.offset(domeBody(), -FUNDUS_GAP),
  ), S.offset(crura(), FUNDUS_GAP), 0.004), 'stomach_mucosa', 'dig_fundus');
  // pyloric canal: the narrow end continues 1.5 mm past the pylorus at its radius (the duodenal bulb
  // starts inside it), so the two lumens overlap instead of meeting at a seam
  const pe = STOMACH.path.length - 1;
  const pdir = norm(sub(STOMACH.path[pe], STOMACH.path[pe - 1]));
  const canal = S.tube([add(STOMACH.pylorus, mul(pdir, -0.004)), add(STOMACH.pylorus, mul(pdir, 0.0015))],
    STOMACH.radii[pe], { t: 'stomach_mucosa', l: 'dig_pylorus' });
  return S.smooth(0.010,
    fundus,
    seg(0, k(1), 'dig_cardia'),
    seg(k(1), k(5), 'dig_stomach_body'),
    seg(k(5), k(8), 'dig_antrum'),
    S.union(seg(k(8), n - 1, 'dig_pylorus'), canal),
  );
}

/** Pyloric sphincter seen from inside: a rounded ring narrowing the canal (≈ 1.4 mm high). */
function pyloricRing(): SdfNode {
  const pe = STOMACH.path.length - 1;
  const pdir = norm(sub(STOMACH.path[pe], STOMACH.path[pe - 1]));
  return S.torus(add(STOMACH.pylorus, mul(pdir, 0.0003)), STOMACH.radii[pe] + 0.0004, 0.0018,
    { m: frameY(pdir), t: 'stomach_mucosa', l: 'dig_pylorus' });
}

export function stomach(eso?: EsophagusOut): StomachOut {
  const path = catmullRom(STOMACH.path, 5);
  const envelope = stomachEnvelope();
  // rugae: tortuous longitudinal folds; region label follows the position along the stomach
  const regionTag = (u: number) => ({
    t: 'stomach_mucosa',
    l: u < 0.12 ? 'dig_cardia' : u < 0.62 ? 'dig_stomach_body' : 'dig_antrum',
  });
  const rugae = surfaceRidges(envelope, path, {
    // full rounded folds half sunk in the wall, lower towards the antrum
    count: 16, s0: 0.10, s1: 0.86, step: 0.0045, r: (u) => (u < 0.45 ? 0.0029 : Math.max(0.0018, 0.0029 - 0.0034 * (u - 0.45))), wobble: 0.20,
    wobbleFreq: 75, seed: 7, sink: -0.0004, tags: regionTag, pieces: 4, maxR: 0.05, relax: 8, swell: 0.12,
  });
  // a few folds radiating into the fundus from the cardia region
  const fc = STOMACH.fundus.c;
  const fundusFolds = surfaceRidges(envelope, [add(STOMACH.path[1], [0, -0.004, 0]), add(fc, [0.004, 0.006, -0.002])], {
    count: 8, s0: 0.15, s1: 0.95, step: 0.004, r: () => 0.0025, wobble: 0.3, wobbleFreq: 90,
    seed: 5, sink: -0.0004, tags: { t: 'stomach_mucosa', l: 'dig_fundus' }, maxR: 0.04, relax: 8, swell: 0.12,
  });
  // the abdominal end of the oesophagus merges smoothly into the cardia (no rim where the two lumens meet)
  const body = eso ? S.smooth(0.005, envelope, eso.tail) : envelope;
  const ring = pyloricRing();
  const lumen = S.subtract(
    S.subtract(S.subtract(body, S.union(...rugae, ...fundusFolds), 0.0018), S.union(...(eso?.tailFolds ?? [])), 0.0009),
    ring, 0.0008);

  // pyloric sphincter: thick muscular ring around the pyloric canal
  const pe = STOMACH.path.length - 1;
  const pdir = norm(sub(STOMACH.path[pe], STOMACH.path[pe - 1]));
  const pc = add(STOMACH.pylorus, mul(pdir, -0.0015));
  const sphincter = S.torus(pc, STOMACH.radii[pe] + STOMACH.wall + 0.0006, 0.0030,
    { m: frameY(pdir), t: 'stomach_wall', l: 'dig_pylorus' });
  return { lumen, centre: path, envelope, sphincter, pyloricRing: ring };
}

// ───────────────────────────── duodenum ─────────────────────────────

export function duodenum(pyloricRing?: SdfNode): Tract {
  const ctrl = DUODENUM.map((d) => d.p);
  const pts = catmullRom(ctrl, 5);
  const r = catmullRomRadii(DUODENUM.map((d) => d.r), 5);
  const T = { t: 'intestine_mucosa', l: 'dig_duodenum' };
  const iBulb = 2 * 5; // first two control segments: pyloric canal + smooth duodenal bulb
  // the duodenal lumen starts 3 mm inside the pyloric canal, a little narrower than the canal (whose
  // lining stays gastric up to the pyloric ring) — the lumens overlap instead of meeting at a seam — and
  // runs straight through the ring; the wide bulb begins just past the ring (its base is cut square to
  // the canal), so the ring is embedded in the wall all round instead of hanging in the bulb
  const pe = STOMACH.path.length - 1;
  const pdir = norm(sub(STOMACH.path[pe], STOMACH.path[pe - 1]));
  const P0 = pts[0];
  const neck = S.tube([add(P0, mul(pdir, -0.003)), P0, add(P0, mul(pdir, 0.003))],
    [0.0040, STOMACH.radii[pe] - 0.0004, STOMACH.radii[pe] + 0.0004], T);
  const base = S.plane(mul(pdir, -1), -dot(pdir, add(P0, mul(pdir, 0.0012))));
  const bulb = S.union(neck, S.smoothInter(0.002, S.tube(pts.slice(0, iBulb + 1), r.slice(0, iBulb + 1), T), base));
  const rest = S.tube(pts.slice(iBulb), r.slice(iBulb), { ...T, ringAmp: -0.11, ringPeriod: 0.0065 });
  const tube = S.union(bulb, rest);

  // major papilla on the medial wall of the descending part: a mound with the orifice of the
  // hepatopancreatic ampulla on its top and the longitudinal fold running down from it
  const P = { t: 'intestine_mucosa', l: 'dig_papilla' };
  const cum = arcLengths(pts);
  let jp = 0;
  pts.forEach((q, j) => { if (len(sub(q, PAPILLA)) < len(sub(pts[jp], PAPILLA))) jp = j; });
  const toAxis = norm(sub(pts[jp], PAPILLA));
  const papilla = S.ellipsoid(PAPILLA, [0.0026, 0.0034, 0.0026], P);
  const apex = add(PAPILLA, mul(toAxis, 0.0024));
  const orifice = S.capsule(add(apex, mul(toAxis, 0.0006)), add(apex, mul(toAxis, -0.0020)), 0.0007, P);
  const C = compile(tube, RES);
  const sp: V3[] = [];
  for (let k = 0; k <= 8; k++) {
    const sk = cum[jp] + 0.0015 + k * 0.0010;
    const t = norm(sub(pointAt(pts, cum, sk + 0.001), pointAt(pts, cum, sk - 0.001)));
    const q = surfacePoint(C, pointAt(pts, cum, sk), norm(sub(mul(t, dot(toAxis, t)), toAxis)), 0.016);
    if (!q || (sp.length && len(sub(q, sp[sp.length - 1])) > 0.003)) break;
    sp.push(q);
  }
  // thickest under the papilla, tapering and sinking into the wall at its lower end
  const e = (k: number) => Math.min(1, (sp.length - 1 - k) / 3);
  const longFold = sp.length >= 3
    ? [S.tube(sp.map((q, k) => add(q, mul(toAxis, 0.0002 * e(k) - 0.0005 * (1 - e(k))))), sp.map((_, k) => 0.0004 + 0.0005 * e(k)), T)]
    : [];
  let lumen: SdfNode = S.smooth(0.0004, S.subtract(tube, S.union(papilla, ...longFold), 0.0012), orifice);
  if (pyloricRing) lumen = S.subtract(lumen, pyloricRing, 0.0008);
  return { lumen, centre: pts };
}

// ───────────────────────────── large intestine ─────────────────────────────

export interface ColonOut extends Tract {
  /** Lumen centreline + radius per point (for taeniae, checks). */
  radii: number[];
  taeniae: SdfNode;
  /** Internal (smooth muscle) and external (skeletal muscle) anal sphincters around the canal. */
  sphincters: SdfNode;
}

/** Haustra: spacing of the semilunar folds along each of the three sectors between the taeniae. */
const HAUSTRUM = 0.024;
/** Haustra: depth of the constrictions (at the folds and along the taeniae) below the full radius. */
const HAUSTRA_IN = 0.0022;
/** Angle of taenia k (0..2) in the transport frames of the colon centreline. */
const taeniaAngle = (k: number) => (2 * Math.PI * k) / 3 + 0.4;
const deg = (a: number) => (a * Math.PI) / 180;

export function colon(): ColonOut {
  const ctrl = COLON.map((c) => c.p);
  const per = 5;
  const pts = catmullRom(ctrl, per);
  const radii = catmullRomRadii(COLON.map((c) => c.r), per);
  const labelAt = (i: number) => COLON[Math.min(COLON.length - 1, Math.round(i / per))].l;

  // frames along the colon from the cecum to the end of the sigmoid, shared by the taeniae (outside),
  // their flat inner bands, the haustra and the semilunar folds between them
  const iEnd = pts.findIndex((_, i) => labelAt(i) === 'dig_rectum');
  const tp = pts.slice(0, iEnd > 0 ? iEnd + 1 : pts.length);
  const fr = transportFrames(tp, [0, 0, 1]);
  const cum = arcLengths(tp);
  const radial = (i: number, ang: number): V3 => add(mul(fr.n[i], Math.cos(ang)), mul(fr.b[i], Math.sin(ang)));
  const nearest = (s: number) => { let i = 0; while (i < cum.length - 1 && cum[i + 1] < s) i++; return s - cum[i] > cum[i + 1] - s ? i + 1 : i; };
  // haustra from the ascending colon (above the ileocecal junction) to the end of the sigmoid: the tube
  // is drawn in by HAUSTRA_IN (the constrictions at the folds and the lines of the taeniae) and bulges
  // out again to its full radius in every haustrum
  const sA = cum[2 * per] + 0.010, sB = cum[cum.length - 1] - 0.010;
  const ramp = (s: number) => {
    const t = Math.min(1, Math.max(0, (s - sA + 0.014) / 0.012), Math.max(0, (sB + 0.014 - s) / 0.012));
    return t * t * (3 - 2 * t);
  };
  const rIn = radii.map((r, i) => (i < tp.length ? r - HAUSTRA_IN * ramp(cum[i]) : r));

  // split into labelled segments (control point i covers samples [i*per - per/2, i*per + per/2])
  const parts: SdfNode[] = [];
  let start = 0;
  for (let i = 1; i <= pts.length; i++) {
    if (i === pts.length || labelAt(i) !== labelAt(start)) {
      const end = Math.min(i, pts.length - 1);
      parts.push(S.tube(pts.slice(start, end + 1), rIn.slice(start, end + 1), { t: 'colon_mucosa', l: labelAt(start) }));
      start = end;
    }
  }
  // cecum: blind pouch below the ileocecal junction
  parts.push(S.ellipsoid(CECUM_POUCH.c, CECUM_POUCH.r, { t: 'colon_mucosa', l: 'dig_cecum' }));
  // anal canal
  const CA = { t: 'colon_mucosa', l: 'dig_anal_canal' };
  const canalR = [0.0120, 0.0068, 0.0060, 0.0055, 0.0055];
  const canal = S.tube(ANAL_CANAL, canalR, CA);
  // appendix (blind tube opening into the cecum)
  const app = S.tube(catmullRom(APPENDIX, 4), APPENDIX_R, { t: 'colon_mucosa', l: 'dig_appendix' });

  // haustra and semilunar folds, per sector between two taeniae: the folds are crescent shelves (each
  // spans one sector, not a full ring), staggered between the sectors; a haustrum bulges between two
  // folds of its sector
  const rnd = prng(23);
  const folds: SdfNode[] = [], bulges: SdfNode[] = [];
  for (let k = 0; k < 3; k++) {
    const mid = taeniaAngle(k) + Math.PI / 3;
    const at: number[] = [];
    for (let s = sA + [0, 0.5, 0.25][k] * HAUSTRUM; s < sB; s += HAUSTRUM) at.push(s + (rnd() - 0.5) * 0.2 * HAUSTRUM);
    for (const sj of at) {
      const i = nearest(sj);
      const tags = { t: 'colon_mucosa', l: labelAt(i) };
      folds.push(crescentFold(pointAt(tp, cum, sj), fr.t[i], radial(i, mid + (rnd() - 0.5) * 0.15), rIn[i],
        radii[i] * (0.14 + 0.06 * rnd()), deg(48 + 6 * rnd()), 0.0013, 0.0011, tags));
    }
    for (let j = 0; j + 1 < at.length; j++) {
      const sm = (at[j] + at[j + 1]) / 2, half = (at[j + 1] - at[j]) / 2;
      const i = nearest(sm), r = radii[i], e = radial(i, mid);
      const ry = 0.42 * r;
      const c = add(pointAt(tp, cum, sm), mul(e, rIn[i] + HAUSTRA_IN * ramp(sm) - 0.0005 - ry));
      bulges.push(S.ellipsoid(c, [0.72 * r, ry, half - 0.0022],
        { m: frame(cross(e, fr.t[i]), e, fr.t[i]), t: 'colon_mucosa', l: labelAt(i) }));
    }
  }
  const body = S.smooth(0.004, ...parts, canal, app, S.union(...bulges));
  const Cb = compile(body, RES);
  // the taeniae seen from inside: three flat longitudinal bands where the haustra do not bulge (the
  // lumen between the folds becomes rounded-triangular)
  const bandsIn: SdfNode[] = [];
  const iA = 2 * per - 2;
  for (let k = 0; k < 3; k++) {
    const bp: V3[] = [], br: number[] = [];
    for (let i = iA; i < tp.length; i++) {
      const e = Math.min(1, (i - iA) / 3, (tp.length - 1 - i) / 3);
      bp.push(add(tp[i], mul(radial(i, taeniaAngle(k)), rIn[i] + 0.0040 - 0.0012 * e)));
      br.push(0.0040);
    }
    bandsIn.push(S.tube(bp, br, { t: 'colon_mucosa', l: 'dig_taenia' }));
  }

  // transverse rectal folds (Houston's valves): thin crescent shelves from alternating sides — upper and
  // lower on the left (+x), the largest middle one on the right
  const rect = COLON.filter((c) => c.l === 'dig_rectum');
  const valves: SdfNode[] = [];
  const sides: V3[] = [[1, 0, 0], [-1, 0, 0], [1, 0, 0]];
  for (let i = 0; i < 3; i++) {
    const target = add(rect[i].p, mul(sub(rect[i + 1].p, rect[i].p), 0.5));
    let j = 1;
    pts.forEach((q, m) => { if (m > 0 && m < pts.length - 1 && len(sub(q, target)) < len(sub(pts[j], target))) j = m; });
    const t = norm(sub(pts[j + 1], pts[j - 1]));
    const e = norm(sub(sides[i], mul(t, dot(sides[i], t))));
    const r = radii[j];
    valves.push(crescentFold(pts[j], t, e, r, r * (i === 1 ? 0.46 : 0.38), deg(i === 1 ? 80 : 72), 0.0014, 0.0013,
      // (the ampulla is wider than its radius there: a shorter root ended short of the wall, a slit along the fold)
      { t: 'colon_mucosa', l: 'dig_rectum' }, 0.004));
  }

  // ileocecal valve (ileal papilla): an upper and a lower lip projecting from the medial cecal wall
  // around the transverse slit through which the ileum opens (the slit itself is the end of the
  // small-intestine lumen, intestine.ts), with a low fold (frenulum) running on from each corner
  const W = ILEAL_PAPILLA.base, ap = ILEAL_PAPILLA.axis;
  const up = norm(sub([0, 1, 0], mul(ap, ap[1])));
  const across = cross(up, ap);
  const fm = frame(across, up, ap);
  const IV = { t: 'colon_mucosa', l: 'dig_ileocecal_valve' };
  const lips = [
    S.ellipsoid(add(add(W, mul(ap, 0.0015)), mul(up, 0.0029)), [0.0078, 0.0033, 0.0056], { m: fm, ...IV }),
    S.ellipsoid(add(add(W, mul(ap, 0.0010)), mul(up, -0.0029)), [0.0072, 0.0033, 0.0050], { m: fm, ...IV }),
  ];
  const frenula: SdfNode[] = [];
  for (const sgn of [1, -1]) {
    const fp: V3[] = [], fr0: number[] = [];
    for (let j = 0; j < 6; j++) {
      // a point beside the lip corner, projected onto the nearest cecal wall
      const q = projectToSurface(Cb, add(add(W, mul(ap, 0.0008)), mul(across, sgn * (0.0062 + j * 0.0026))));
      if (!q) break;
      fp.push(add(q.p, mul(q.n, 0.0002)));
      fr0.push([0.0017, 0.0015, 0.0012, 0.0009, 0.0006, 0.0003][j]);
    }
    if (fp.length >= 3) frenula.push(S.tube(fp, fr0, IV));
  }

  // anal canal: anal columns (longitudinal mucosal ridges) in its upper half, down to the pectinate line
  const columns = surfaceRidges(body, ANAL_CANAL.slice(0, 4), {
    count: 8, s0: 0.10, s1: 0.60, step: 0.0015, r: () => 0.0010, wobble: 0.04, wobbleFreq: 300,
    seed: 31, sink: 0.0003, tags: CA, maxR: 0.016, phase: 0.2,
  });

  let lumen = S.subtract(body, S.union(...folds), 0.0016);
  lumen = S.subtract(lumen, S.union(...bandsIn), 0.0020);
  // (hardly rounded into the wall: a wider fillet, wet, mirrors the lamp as a broad ragged white band)
  lumen = S.subtract(lumen, S.union(...valves), 0.0008);
  lumen = S.subtract(lumen, S.union(...lips, ...frenula), 0.0018);
  lumen = S.subtract(lumen, S.union(...columns), 0.0006);

  // taeniae coli: three longitudinal muscle bands on the outside (cecum → sigmoid)
  const bands: SdfNode[] = [];
  for (let k = 0; k < 3; k++) {
    const bp: V3[] = [], br: number[] = [];
    tp.forEach((p, i) => {
      bp.push(add(p, mul(radial(i, taeniaAngle(k)), rIn[i] - 0.07 * radii[i] + 0.0025)));
      br.push(i < 2 || i > tp.length - 3 ? 0.0012 : 0.0021);
    });
    bands.push(S.tube(bp, br));
  }
  const taeniae = S.tag(S.union(...bands), 'colon_wall', 'dig_taenia');

  // anal sphincters (outside the 2.5 mm wall): the internal one — the thickened circular smooth muscle
  // of the upper two-thirds — and around it the external one of skeletal muscle, down to ≈ 9 mm above
  // the anus (lower down the skin of the natal cleft is too close). Shells between rIn and rOut around
  // the canal lumen, cut square at u0 / u1 (fractions of the canal from the anorectal junction to the anus).
  const cc = resample(ANAL_CANAL.slice(0, 4), 0.002);
  const cl = arcLengths(cc);
  const Lc = cl[cl.length - 1];
  const rc = cc.map((_, i) => profile([0, 12.1 / 34, 26.1 / 34, 1], canalR.slice(0, 4), cl[i] / Lc));
  const shell = (u0: number, u1: number, rIn: number, rOut: number) => {
    const i0 = Math.max(1, cl.findIndex((x) => x >= u0 * Lc)), i1 = cl.findIndex((x) => x >= u1 * Lc);
    const p2 = cc.slice(i0 - 1, i1 + 2), r2 = rc.slice(i0 - 1, i1 + 2);
    const t0 = norm(sub(cc[i0 + 1], cc[i0 - 1])), t1 = norm(sub(cc[i1 + 1], cc[i1 - 1]));
    const ext = (pp: V3[]) => [add(pp[0], mul(t0, -0.005)), ...pp, add(pp[pp.length - 1], mul(t1, 0.005))];
    const extR = (rr: number[]) => [rr[0], ...rr, rr[rr.length - 1]];
    const ring = S.subtract(S.tube(ext(p2), extR(r2).map((r) => r + rOut)), S.tube(ext(p2), extR(r2).map((r) => r + rIn)), 0.0006);
    return S.smoothInter(0.0008, ring,
      S.plane(mul(t0, -1), -dot(t0, cc[i0])),
      S.plane(t1, dot(t1, cc[i1])));
  };
  const sphincters = S.union(
    S.tag(shell(0.12, 0.62, 0.0015, 0.0050), 'colon_wall', 'dig_anal_sphincter_int'),
    S.tag(shell(0.36, 0.74, 0.0052, 0.0090), 'muscle', 'dig_anal_sphincter_ext'),
  );
  return { lumen, centre: pts, radii, taeniae, sphincters };
}

/** Simple solid proxy of the large intestine (capsules), for impressions / checks. */
export function colonProxy(extra: number): SdfNode {
  const parts: SdfNode[] = [];
  for (let i = 1; i < COLON.length; i++) {
    parts.push(S.cone(COLON[i - 1].p, COLON[i].p, COLON[i - 1].r + extra, COLON[i].r + extra));
  }
  return S.union(...parts);
}

/** Simple proxy of the duodenum (round cones). */
export function duodenumProxy(extra: number): SdfNode {
  const parts: SdfNode[] = [];
  for (let i = 1; i < DUODENUM.length; i++) {
    parts.push(S.cone(DUODENUM[i - 1].p, DUODENUM[i].p, DUODENUM[i - 1].r + extra, DUODENUM[i].r + extra));
  }
  return S.union(...parts);
}

/** Simple proxy of the stomach lumen (fundus ellipsoid + round cones). */
export function stomachProxy(extra: number): SdfNode {
  const parts: SdfNode[] = [S.ellipsoid(STOMACH.fundus.c, STOMACH.fundus.r.map((v) => v + extra) as V3)];
  for (let i = 1; i < STOMACH.path.length; i++) {
    parts.push(S.cone(STOMACH.path[i - 1], STOMACH.path[i], STOMACH.radii[i - 1] + extra, STOMACH.radii[i] + extra));
  }
  return S.union(...parts);
}


