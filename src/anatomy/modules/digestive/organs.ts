/**
 * Solid abdominal organs: liver (right, left, caudate and quadrate lobes, falciform notch,
 * impressions of the neighbours), gallbladder with cystic and common bile ducts, pancreas
 * (head in the duodenal C, body across the aorta, tail to the spleen) and spleen.
 *
 * Every organ is trimmed by (a) the diaphragm domes, (b) the torso interior with a rib-cage
 * margin and (c) "impressions" = inflated proxies of its neighbours, so organs never touch each
 * other or the reserved corridors (IVC, aorta, oesophagus).
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, mul, norm, cross, frame, catmullRom } from '../../../sdf/math';
import { CORRIDORS, CLEARANCE, VESSELS } from '../../landmarks';
import { halfSpace, torsoInterior } from './util';
import {
  GALLBLADDER, PORTA, PAPILLA, PANCREAS, SPLEEN, DIAPHRAGM_GAP, STOMACH, ESOPHAGUS,
} from './layout';
import { colonProxy, duodenumProxy, stomachProxy } from './gut';
import { kidneyProxy } from './urinary';
import { domeBody, crura } from '../respiratory/thorax';
import { buildVessels } from '../cardio/vessels';

/**
 * Region below the diaphragm: the respiratory module's dome body (domes, central tendon moulded to
 * the heart, posterior recesses) shrunk by the sheet half-thickness + a small gap.
 */
export function underDiaphragm(gap = DIAPHRAGM_GAP): SdfNode {
  return S.offset(domeBody(), -gap);
}

/** Abdominal oesophagus (hiatus → cardia) inflated by `extra` (lumen r ≈ 7–9 mm). */
function abdominalEsophagusProxy(extra: number): SdfNode {
  const pts = ESOPHAGUS.slice(-3);
  return S.union(S.capsule(pts[0], pts[1], 0.0072 + extra), S.capsule(pts[1], pts[2], 0.0085 + extra));
}

/**
 * Right renal pedicle (renal vein and artery of the cardio module, lumen + wall) inflated by `extra`:
 * the posterior-inferior border of the liver stays above the right renal hilum.
 */
function rightRenalPedicle(extra: number): SdfNode {
  const vs = buildVessels().vessels.filter((v) => v.id === 'renal_v_r' || v.id === 'renal_a_r');
  return S.union(...vs.map((v) => S.tube(v.pts, v.r.map((r) => r + 0.0014 + extra), { smooth: v.smooth })));
}

/**
 * Coeliac trunk with the splenic and left gastric arteries (cardio module, lumen + wall) inflated by
 * `extra`: the caudate and left lobes stay clear of the trifurcation (the common hepatic artery runs
 * on to the porta hepatis and is not carved out).
 */
function coeliacBranches(extra: number): SdfNode {
  const vs = buildVessels().vessels.filter((v) => v.id === 'celiac' || v.id === 'splenic_a' || v.id === 'lga');
  return S.union(...vs.map((v) => S.tube(v.pts, v.r.map((r) => r + (v.id === 'celiac' ? 0.0014 : 0.0011) + extra), { smooth: v.smooth })));
}

/** Capsule chain of a named corridor inflated by `extra`. */
export function corridorProxy(name: string, extra: number): SdfNode {
  const c = CORRIDORS.find((q) => q.name === name);
  if (!c) return S.sphere([0, -10, 0], 0.001);
  return S.union(...c.pts.slice(1).map((p, i) => S.capsule(c.pts[i], p, c.r + extra)));
}

// ───────────────────────────── gallbladder & bile ducts ─────────────────────────────

export function gallbladder(): { node: SdfNode; ducts: SdfNode; proxy: SdfNode } {
  const G = GALLBLADDER;
  const node = S.tag(S.smooth(0.006,
    S.ellipsoid(G.fundus, [0.0125, 0.0115, 0.0130]),
    S.cone(G.fundus, G.body, 0.0118, 0.0092),
    S.cone(G.body, G.neck, 0.0092, 0.0052),
  ), 'gallbladder', 'dig_gallbladder');
  // cystic duct → joins the common hepatic duct → common bile duct behind the duodenum,
  // through the back of the pancreatic head to the major papilla
  const junction: V3 = [-0.0335, 1.0640, 0.0215];
  const cystic = S.tube(catmullRom([G.neck, [-0.0330, 1.0700, 0.0270], junction], 4), 0.0016);
  const hepatic = S.tube([PORTA, [-0.0320, 1.0720, 0.0205], junction], 0.0019);
  const cbd = S.tube(catmullRom([
    junction, [-0.0380, 1.0560, 0.0160], [-0.0410, 1.0460, 0.0120], [-0.0435, 1.0390, 0.0135],
    [PAPILLA[0] + 0.0010, PAPILLA[1] + 0.0010, PAPILLA[2]],
  ], 4), 0.0021);
  const ducts = S.tag(S.union(cystic, hepatic, cbd), 'gallbladder', 'dig_bile_duct');
  const proxy = S.smooth(0.006,
    S.ellipsoid(G.fundus, [0.0125, 0.0115, 0.0130]),
    S.cone(G.fundus, G.body, 0.0118, 0.0092),
    S.cone(G.body, G.neck, 0.0092, 0.0052));
  return { node, ducts, proxy };
}

// ───────────────────────────── liver ─────────────────────────────

export function liver(gbProxy: SdfNode): SdfNode {
  const T = (l: string) => ({ t: 'liver', l });
  const lobes = S.smooth(0.016,
    // right lobe: the lower part keeps the inferior border, the upper part fills the right dome up to
    // ≈ the 5th–6th rib (the diaphragm trims it); the bare area lies against the diaphragm at the IVC
    S.ellipsoid([-0.0660, 1.1060, 0.0080], [0.0680, 0.0640, 0.0740], T('dig_liver_right')),
    S.ellipsoid([-0.0600, 1.1620, 0.0030], [0.0680, 0.0680, 0.0760], T('dig_liver_right')),
    // left lobe: thinner wedge across the midline over the stomach, under the central tendon (and the
    // heart above it), tapering to the left under the left dome
    S.ellipsoid([0.0060, 1.1220, 0.0340], [0.0540, 0.0340, 0.0440], T('dig_liver_left')),
    S.ellipsoid([0.0040, 1.1580, 0.0380], [0.0500, 0.0380, 0.0460], T('dig_liver_left')),
    S.ellipsoid([0.0500, 1.1340, 0.0280], [0.0300, 0.0160, 0.0300], T('dig_liver_left')),
    S.ellipsoid([0.0460, 1.1660, 0.0360], [0.0300, 0.0180, 0.0320], T('dig_liver_left')),
    // caudate lobe between the IVC and the fissure for the ligamentum venosum, up to the diaphragm
    S.ellipsoid([-0.0120, 1.1400, -0.0120], [0.0130, 0.0320, 0.0130], T('dig_liver_caudate')),
  );
  // inferior (visceral) surface: rises from right-front to left-back; sharp inferior border
  const visceral = halfSpace([0.55, -1.0, -0.25], [0, 1.0925, 0]);
  const shape = S.smoothInter(0.006,
    lobes,
    visceral,
    underDiaphragm(),
    torsoInterior(1.00, 1.24, 0.016),
  );
  // quadrate lobe: small bulge between the gallbladder and the round ligament
  const quadrate = S.inter(
    S.ellipsoid([-0.0220, 1.0700, 0.0480], [0.0120, 0.0140, 0.0160], T('dig_liver_quadrate')),
    underDiaphragm(),
  );
  const whole = S.smooth(0.004, shape, quadrate);
  // impressions of the neighbours + reserved corridors (IVC passes through the bare area)
  const imp = S.union(
    stomachProxy(STOMACH.wall + 0.0030),
    S.offset(gbProxy, 0.0012),
    duodenumProxy(0.0030 + 0.0030),
    colonProxy(0.0025 + 0.0040),
    kidneyProxy(0.0035),
    rightRenalPedicle(0.0030),
    coeliacBranches(CLEARANCE),
    // the caudate lobe lies in front of the right crus
    S.offset(crura(), 0.0025),
    corridorProxy('ivc', CLEARANCE + 0.0010),
    // the abdominal oesophagus (refined path; the corridor's old lower end is not used any more)
    abdominalEsophagusProxy(0.0030 + 0.0025),
    corridorProxy('aorta', CLEARANCE + 0.0010),
    // fissure for the round ligament (falciform notch) on the anterior border
    S.capsule([0.0040, 1.0950, 0.0820], [-0.0020, 1.0700, 0.0400], 0.0028),
  );
  return S.tag(S.subtract(whole, imp, 0.003), 'liver');
}

// ───────────────────────────── pancreas ─────────────────────────────

export function pancreas(): SdfNode {
  const pts = PANCREAS.map((p) => p.p);
  const body = S.smooth(0.006,
    ...PANCREAS.slice(1).map((p, i) => S.cone(PANCREAS[i].p, p.p, PANCREAS[i].r, p.r)),
    S.ellipsoid([-0.0300, 1.0360, 0.0120], [0.0120, 0.0130, 0.0100]),
  );
  void pts;
  const lob = S.disp(body, 'bumps', 0.0007, 380, { seed: 3 });
  const imp = S.union(
    duodenumProxy(0.0030 + 0.0015),
    stomachProxy(STOMACH.wall + 0.0025),
    colonProxy(0.0025 + 0.0030),
    kidneyProxy(0.0030),
    corridorProxy('aorta', CLEARANCE + 0.0010),
    corridorProxy('ivc', CLEARANCE + 0.0010),
  );
  return S.tag(S.subtract(lob, imp, 0.002), 'pancreas', 'dig_pancreas');
}

// ───────────────────────────── spleen ─────────────────────────────

export function spleen(): SdfNode {
  const Sp = SPLEEN;
  const w = norm(cross(Sp.thick, Sp.long));
  const th = norm(cross(Sp.long, w));
  const m = frame(Sp.long, w, th);
  const core = S.ellipsoid(Sp.c, Sp.r, { m });
  // concave visceral (hilar) surface facing the stomach and the kidney
  const hilum = S.ellipsoid(add(Sp.c, mul(th, -0.040)), [0.050, 0.032, 0.030], { m });
  // notches on the superior border
  const notches = S.union(
    S.sphere(add(add(Sp.c, mul(Sp.long, 0.018)), mul(w, 0.030)), 0.0045),
    S.sphere(add(add(Sp.c, mul(Sp.long, -0.006)), mul(w, 0.031)), 0.0040),
  );
  const shape = S.smoothInter(0.004,
    S.subtract(core, S.union(hilum, notches), 0.004),
    underDiaphragm(),
    torsoInterior(1.02, 1.22, 0.017),
  );
  const imp = S.union(
    stomachProxy(STOMACH.wall + 0.0030),
    kidneyProxy(0.0030),
    colonProxy(0.0025 + 0.0030),
  );
  return S.tag(S.subtract(shape, imp, 0.003), 'spleen', 'dig_spleen');
}

void VESSELS;
