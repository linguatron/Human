/**
 * Hollow GI tract below the mouth: oesophagus (longitudinal folds), stomach (fundus, body, antrum,
 * pylorus, rugae), duodenum (C-loop, circular folds, major papilla), large intestine (cecum,
 * appendix, colon with haustra, rectum with transverse folds, anal canal).
 * The jejunum/ileum coil lives in intestine.ts.
 *
 * Mucosal folds that must not show on the outer surface are SUBTRACTED from the lumen as thin
 * ridges lying on the lumen surface (the wall = offset of the lumen stays almost smooth outside).
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, norm, dot, catmullRom, catmullRomRadii, frameY } from '../../../sdf/math';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';
import { arcLengths, pointAt, profile, resample, transportFrames, prng } from './util';
import {
  ESOPHAGUS, ESOPHAGUS_R, STOMACH, FUNDUS_GAP, DUODENUM, PAPILLA, COLON, ANAL_CANAL, APPENDIX, APPENDIX_R, CECUM_POUCH,
} from './layout';
import { domeBody, crura } from '../respiratory/thorax';

const RES = { tissue: () => 0, label: () => 0 };

/** Push a point from `c` along `dir` until it reaches the surface of a compiled solid. */
function surfacePoint(root: ReturnType<typeof compile>, c: V3, dir: V3, maxR: number): V3 {
  let lo = 0, hi = maxR;
  if (evalD(root, c[0] + dir[0] * hi, c[1] + dir[1] * hi, c[2] + dir[2] * hi) < 0) return add(c, mul(dir, hi));
  for (let i = 0; i < 16; i++) {
    const m = (lo + hi) / 2;
    if (evalD(root, c[0] + dir[0] * m, c[1] + dir[1] * m, c[2] + dir[2] * m) < 0) lo = m; else hi = m;
  }
  return add(c, mul(dir, lo));
}

/**
 * Longitudinal mucosal ridges lying on the inner surface of `lumen` around a centreline.
 * Returns tubes (to be subtracted from the lumen).
 */
function surfaceRidges(
  lumen: SdfNode, centre: V3[], opts: {
    count: number; s0: number; s1: number; step: number; r: (u: number) => number; wobble: number;
    wobbleFreq: number; seed: number; sink: number; tags: { t: string; l: string } | ((u: number) => { t: string; l: string });
    pieces?: number; maxR?: number; phase?: number;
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
  for (let k = 0; k < opts.count; k++) {
    const base = (2 * Math.PI * k) / opts.count + (opts.phase ?? 0) + (rnd() - 0.5) * 0.3;
    const ph1 = rnd() * 6.28, ph2 = rnd() * 6.28;
    const s0 = opts.s0 + (rnd() - 0.5) * 0.01, s1 = opts.s1 + (rnd() - 0.5) * 0.01;
    const n = Math.max(2, Math.round(((s1 - s0) * L) / opts.step));
    for (let p = 0; p < pieces; p++) {
      const ridge: V3[] = [], rr: number[] = [];
      const i0 = Math.floor((n * p) / pieces), i1 = Math.floor((n * (p + 1)) / pieces);
      for (let i = i0; i <= i1; i++) {
        const u = s0 + ((s1 - s0) * i) / n;
        const s = u * L;
        let j = 0;
        while (j < cum.length - 2 && cum[j + 1] < s) j++;
        const c = pointAt(pts, cum, s);
        const ang = base + opts.wobble * (Math.sin(s * opts.wobbleFreq + ph1) + 0.5 * Math.sin(s * opts.wobbleFreq * 2.3 + ph2));
        const dir = norm(add(mul(fr.n[j], Math.cos(ang)), mul(fr.b[j], Math.sin(ang))));
        const sp = surfacePoint(C, c, dir, opts.maxR ?? 0.06);
        ridge.push(add(sp, mul(dir, -opts.sink)));
        // taper at both ends
        const e = Math.min(1, (i / n) * 6, ((n - i) / n) * 6);
        rr.push(Math.max(0.0003, opts.r(u) * (0.35 + 0.65 * e)));
      }
      const tg = typeof opts.tags === 'function' ? opts.tags(s0 + ((s1 - s0) * (i0 + i1)) / (2 * n)) : opts.tags;
      out.push(S.tube(ridge, rr, tg));
    }
  }
  return out;
}

// ───────────────────────────── oesophagus ─────────────────────────────

export interface Tract { lumen: SdfNode; centre: V3[] }

export function esophagus(): Tract {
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
  const folds = surfaceRidges(tube, centre, {
    count: 6, s0: 0.05, s1: 0.95, step: 0.006, r: () => 0.0013, wobble: 0.12, wobbleFreq: 40,
    seed: 11, sink: 0.0002, tags: T, pieces: 3,
  });
  return { lumen: S.subtract(tube, S.union(...folds), 0.0008), centre };
}

// ───────────────────────────── stomach ─────────────────────────────

export interface StomachOut extends Tract {
  /** Smooth lumen envelope without folds (for neighbour impressions). */
  envelope: SdfNode;
  sphincter: SdfNode;
}

export function stomach(): StomachOut {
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
  const envelope = S.smooth(0.010,
    fundus,
    seg(0, k(1), 'dig_cardia'),
    seg(k(1), k(5), 'dig_stomach_body'),
    seg(k(5), k(8), 'dig_antrum'),
    seg(k(8), n - 1, 'dig_pylorus'),
  );
  // rugae: tortuous longitudinal folds; region label follows the position along the stomach
  const regionTag = (u: number) => ({
    t: 'stomach_mucosa',
    l: u < 0.12 ? 'dig_cardia' : u < 0.62 ? 'dig_stomach_body' : 'dig_antrum',
  });
  const rugae = surfaceRidges(envelope, path, {
    count: 11, s0: 0.10, s1: 0.86, step: 0.0045, r: (u) => (u < 0.6 ? 0.0016 : 0.0012), wobble: 0.22,
    wobbleFreq: 75, seed: 7, sink: 0.0003, tags: regionTag, pieces: 4, maxR: 0.05,
  });
  // a few folds radiating into the fundus from the cardia region
  const fc = STOMACH.fundus.c;
  const fundusFolds = surfaceRidges(envelope, [add(STOMACH.path[1], [0, -0.004, 0]), add(fc, [0.004, 0.006, -0.002])], {
    count: 7, s0: 0.15, s1: 0.95, step: 0.004, r: () => 0.0013, wobble: 0.3, wobbleFreq: 90,
    seed: 5, sink: 0.0003, tags: { t: 'stomach_mucosa', l: 'dig_fundus' }, maxR: 0.04,
  });
  const lumen = S.subtract(envelope, S.union(...rugae, ...fundusFolds), 0.0009);

  // pyloric sphincter: thick muscular ring around the pyloric canal
  const pe = STOMACH.path.length - 1;
  const pdir = norm(sub(STOMACH.path[pe], STOMACH.path[pe - 1]));
  const pc = add(STOMACH.pylorus, mul(pdir, -0.0015));
  const sphincter = S.torus(pc, STOMACH.radii[pe] + STOMACH.wall + 0.0006, 0.0030,
    { m: frameY(pdir), t: 'stomach_wall', l: 'dig_pylorus' });
  return { lumen, centre: path, envelope, sphincter };
}

// ───────────────────────────── duodenum ─────────────────────────────

export function duodenum(): Tract {
  const ctrl = DUODENUM.map((d) => d.p);
  const pts = catmullRom(ctrl, 5);
  const r = catmullRomRadii(DUODENUM.map((d) => d.r), 5);
  const T = { t: 'intestine_mucosa', l: 'dig_duodenum' };
  const iBulb = 2 * 5; // first two control segments: pyloric canal + smooth duodenal bulb
  const bulb = S.tube(pts.slice(0, iBulb + 1), r.slice(0, iBulb + 1), T);
  const rest = S.tube(pts.slice(iBulb), r.slice(iBulb), { ...T, ringAmp: -0.11, ringPeriod: 0.0065 });
  const papilla = S.ellipsoid(PAPILLA, [0.0026, 0.0034, 0.0026], { t: 'intestine_mucosa', l: 'dig_papilla' });
  return { lumen: S.subtract(S.union(bulb, rest), papilla, 0.0012), centre: pts };
}

// ───────────────────────────── large intestine ─────────────────────────────

export interface ColonOut extends Tract {
  /** Lumen centreline + radius per point (for taeniae, checks). */
  radii: number[];
  taeniae: SdfNode;
}

export function colon(): ColonOut {
  const ctrl = COLON.map((c) => c.p);
  const per = 5;
  const pts = catmullRom(ctrl, per);
  const radii = catmullRomRadii(COLON.map((c) => c.r), per);
  // split into labelled segments (control point i covers samples [i*per - per/2, i*per + per/2])
  const parts: SdfNode[] = [];
  let start = 0;
  const labelAt = (i: number) => COLON[Math.min(COLON.length - 1, Math.round(i / per))].l;
  for (let i = 1; i <= pts.length; i++) {
    if (i === pts.length || labelAt(i) !== labelAt(start)) {
      const end = Math.min(i, pts.length - 1);
      const l = labelAt(start);
      const haustra = l !== 'dig_rectum';
      parts.push(S.tube(pts.slice(start, end + 1), radii.slice(start, end + 1), {
        t: 'colon_mucosa', l, ...(haustra ? { ringAmp: -0.15, ringPeriod: 0.022 } : {}),
      }));
      start = end;
    }
  }
  // cecum: blind pouch below the ileocecal junction
  parts.push(S.ellipsoid(CECUM_POUCH.c, CECUM_POUCH.r, { t: 'colon_mucosa', l: 'dig_cecum' }));
  // anal canal
  const canal = S.tube(ANAL_CANAL, [0.0120, 0.0068, 0.0060, 0.0055, 0.0055], { t: 'colon_mucosa', l: 'dig_anal_canal' });
  // appendix (blind tube opening into the cecum)
  const app = S.tube(catmullRom(APPENDIX, 4), APPENDIX_R, { t: 'colon_mucosa', l: 'dig_appendix' });
  const body = S.smooth(0.004, ...parts, canal, app);

  // transverse rectal folds (Houston's valves): three shelves from alternating sides
  const rect = COLON.filter((c) => c.l === 'dig_rectum');
  const valves: SdfNode[] = [];
  const sides: V3[] = [[1, 0, 0], [-1, 0, 0], [1, 0, 0]];
  for (let i = 0; i < 3; i++) {
    const a = rect[Math.min(i, rect.length - 2)].p, b = rect[Math.min(i + 1, rect.length - 1)].p;
    const c = add(add(a, mul(sub(b, a), 0.5)), mul(sides[i], 0.0165));
    valves.push(S.ellipsoid(c, [0.0100, 0.0022, 0.0130], { t: 'colon_mucosa', l: 'dig_rectum', m: frameY(norm(sub(b, a))) }));
  }
  const lumen = S.subtract(body, S.union(...valves), 0.002);

  // taeniae coli: three longitudinal muscle bands on the outside (cecum → sigmoid)
  const iEnd = pts.findIndex((_, i) => labelAt(i) === 'dig_rectum');
  const tp = pts.slice(0, iEnd > 0 ? iEnd + 1 : pts.length);
  const fr = transportFrames(tp, [0, 0, 1]);
  const bands: SdfNode[] = [];
  for (let k = 0; k < 3; k++) {
    const ang = (2 * Math.PI * k) / 3 + 0.4;
    const bp: V3[] = [], br: number[] = [];
    tp.forEach((p, i) => {
      const d = add(mul(fr.n[i], Math.cos(ang)), mul(fr.b[i], Math.sin(ang)));
      bp.push(add(p, mul(d, radii[i] * 0.93 + 0.0025)));
      br.push(i < 2 || i > tp.length - 3 ? 0.0012 : 0.0021);
    });
    bands.push(S.tube(bp, br));
  }
  const taeniae = S.tag(S.union(...bands), 'colon_wall', 'dig_taenia');
  return { lumen, centre: pts, radii, taeniae };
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

void dot;
