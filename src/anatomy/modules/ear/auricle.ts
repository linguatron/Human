/**
 * Auricle (pinna) of the LEFT ear as a hull part (skin).
 *
 * Built in a 2-D "template" (s = anterior, t = up, millimetres, upright ear) that is rotated
 * back by TILT (long axis leans posteriorly) and placed in a plane that stands FLARE degrees off
 * the side of the head (posterior edge further from the skull). `w` (mm) is the height above that
 * plane, positive = laterally outwards.
 *
 * Structures: helix (rolled rim) with the crus of the helix inside the concha, antihelix with its
 * superior and inferior crura (enclosing the triangular fossa), scaphoid fossa (between helix and
 * antihelix), concha (cymba + cavum) bowl that leads into the canal opening, tragus, antitragus,
 * intertragic notch and lobule.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, mul, frame } from '../../../sdf/math';
import { rotate, X, Y, ellip } from './geom';
import { HEAD } from '../../landmarks';

const FLARE = (25 * Math.PI) / 180;
const TILT = (15 * Math.PI) / 180;

/** Plane anchor (just lateral of the canal opening) and template origin offset (mm). */
const ANCHOR: V3 = add(HEAD.earCanalEntryL, [0.002, 0.003, 0.002]);
const U0 = -10.7, V0 = -1.5;

const eu: V3 = [-Math.sin(FLARE), 0, Math.cos(FLARE)]; // in-plane anterior
const ev: V3 = Y;
const ew: V3 = [Math.cos(FLARE), 0, Math.sin(FLARE)]; // plane normal, laterally outwards
const es: V3 = add(mul(eu, Math.cos(TILT)), mul(ev, Math.sin(TILT)));
const et: V3 = add(mul(eu, -Math.sin(TILT)), mul(ev, Math.cos(TILT)));
const ORIGIN: V3 = add(ANCHOR, add(mul(eu, U0 * 0.001), mul(ev, V0 * 0.001)));

/** Template (s, t, w in mm) → world. */
export function AP(s: number, t: number, w: number): V3 {
  return add(ORIGIN, add(add(mul(es, s * 0.001), mul(et, t * 0.001)), mul(ew, w * 0.001)));
}

/** Template-aligned frame (local x = s, y = t, z = w), optionally spun about the t axis. */
function M(spinT = 0, spinW = 0) {
  let ax = es, az = ew, ay = et;
  if (spinT) { ax = rotate(ax, et, spinT); az = rotate(az, et, spinT); }
  if (spinW) { ax = rotate(ax, az, spinW); ay = rotate(ay, az, spinW); }
  return frame(ax, ay, az);
}

const ell = (s: number, t: number, w: number, rs: number, rt: number, rw: number, l: string, spinT = 0, spinW = 0) =>
  ellip(AP(s, t, w), [rs * 0.001, rt * 0.001, rw * 0.001], { t: 'skin', l, m: M(spinT, spinW) });

/** Tube through template points [s, t, w, r] (mm). */
function ttube(pts: [number, number, number, number][], l: string, smooth = 4): SdfNode {
  return S.tube(pts.map(([s, t, w]) => AP(s, t, w)), pts.map((p) => p[3] * 0.001), { t: 'skin', l, smooth });
}

export function buildAuricle(): SdfNode {
  // ── scapha / fossae plate (cartilage + skin, ~3 mm) ──
  const plate = S.smooth(0.004,
    ell(-4.5, 15.5, 1.1, 11.5, 13.0, 1.4, 'ear_auricle'),
    ell(-8.5, 1.0, 1.3, 8.5, 13.5, 1.4, 'ear_auricle'),
    ell(-3.0, 23.0, 1.5, 9.0, 6.0, 1.3, 'ear_auricle'),
    // anterior end of the triangular fossa: the plate reaches under the ascending helix (a 2 mm gap
    // there left a slit through the auricle above the crus of the helix)
    ell(7.8, 16.2, 1.0, 3.2, 5.0, 1.3, 'ear_auricle'),
  );

  // ── helix: rolled rim from the root (front) over the top and down the back to the lobule ──
  const helix = ttube([
    [11.0, 8.5, 0.3, 2.3],
    [11.6, 14.5, 1.1, 2.6],
    [9.4, 21.0, 2.0, 2.8],
    [4.4, 26.3, 2.6, 3.0],
    [-2.8, 29.4, 3.1, 3.1],
    [-9.6, 28.4, 3.5, 3.1],
    [-14.2, 23.8, 3.8, 3.1],
    [-16.6, 16.8, 3.9, 3.0], // Darwin's tubercle region
    [-17.2, 9.0, 3.8, 3.0],
    [-16.6, 1.0, 3.6, 2.9],
    [-15.0, -6.0, 3.3, 2.7],
    [-12.6, -12.0, 2.8, 2.5],
    [-9.6, -16.5, 2.3, 2.3],
  ], 'ear_helix', 5);

  // ── antihelix (Y-shaped fold) ──
  const antihelix = S.smooth(0.0015,
    ttube([
      [-1.5, -10.0, 1.2, 2.0],
      [-6.0, -5.5, 2.2, 2.4],
      [-9.0, 0.5, 2.8, 2.6],
      [-9.6, 7.5, 3.0, 2.6],
      [-8.4, 12.5, 3.0, 2.4],
    ], 'ear_antihelix'),
    // superior crus (up towards the top of the helix)
    ttube([
      [-8.4, 12.5, 3.0, 2.3],
      [-7.2, 17.5, 2.8, 2.1],
      [-5.6, 22.0, 2.6, 1.8],
    ], 'ear_antihelix'),
    // inferior crus (forwards, roof of the cymba conchae), running into the helix under its rim
    // (ending short of it left a deep narrow pocket that rendered as a black slit)
    ttube([
      [-8.4, 12.5, 3.0, 2.2],
      [-4.0, 13.6, 2.6, 2.0],
      [1.0, 13.0, 2.0, 1.8],
      [6.0, 12.0, 1.2, 1.6],
      [9.6, 11.4, 0.6, 1.7],
    ], 'ear_antihelix'),
  );

  // ── lobule: soft, thick, no cartilage ──
  const lobule = S.smooth(0.003,
    ell(-3.0, -20.0, 1.0, 8.4, 7.6, 2.1, 'ear_lobule'),
    ell(-6.5, -15.0, 1.6, 5.5, 5.5, 2.0, 'ear_lobule'),
    ell(2.0, -16.5, 0.0, 5.5, 5.0, 2.2, 'ear_lobule'),
  );

  // ── concha base: the cup that attaches the auricle to the side of the head ──
  const conchaBase = S.smooth(0.003,
    ell(3.0, -3.0, -4.2, 10.0, 11.5, 5.2, 'ear_concha'),
    ell(2.0, 6.0, -2.6, 8.5, 5.5, 4.0, 'ear_concha'),
    // posterior wall of the cavum: joins the floor of the cup to the plate under the antihelix (without
    // it a gap thinner than 0.3 mm ran right through the auricle there — a black slit)
    ell(-5.8, -1.5, -1.0, 3.2, 7.5, 2.0, 'ear_concha'),
  );

  const solid = S.smooth(0.0018, plate, helix, antihelix, lobule, conchaBase);

  // ── concha air: cavum (below the crus of the helix) + cymba (above it) ──
  const conchaAir = S.smooth(0.003,
    // cavum conchae: deep bowl whose anterior floor turns into the canal opening
    ellip(AP(5.2, -4.3, 2.4), [0.0086, 0.0068, 0.0062], { t: 'skin', l: 'ear_concha', m: M(0, 0.2) }),
    // cymba conchae above the crus of the helix
    ellip(AP(1.8, 6.0, 2.4), [0.0072, 0.0040, 0.0050], { t: 'skin', l: 'ear_concha', m: M(0, 0.15) }),
    // posterior junction of cymba and cavum (behind the end of the crus)
    ellip(AP(-1.5, 1.0, 2.6), [0.0045, 0.0060, 0.0052], { t: 'skin', l: 'ear_concha' }),
    // intertragic notch opening downwards
    ellip(AP(7.5, -10.5, 3.0), [0.0030, 0.0042, 0.0045], { t: 'skin', l: 'ear_concha' }),
  );
  const carved = S.subtract(solid, conchaAir, 0.0018);

  // ── crus of the helix: ridge crossing the concha from its floor to the helix root ──
  const crus = ttube([
    [-0.5, 1.0, -2.8, 1.0],
    [3.0, 2.4, -1.4, 1.5],
    [6.0, 4.2, -0.6, 1.8],
    [8.6, 6.4, 0.0, 2.0],
    [11.0, 8.5, 0.3, 2.3],
  ], 'ear_helix', 4);

  // ── tragus: flattened flap in front of the canal opening, its free edge leaning back over it ──
  // (spun about the t axis so its long axis runs from the cheek outwards and backwards; thin across)
  const tragus = S.smooth(0.0015,
    ell(15.4, -4.2, -2.6, 2.6, 5.8, 2.4, 'ear_tragus', -0.3),
    // the flap runs along the anterior wall of the canal entrance (its inner face is that wall), so the
    // canal does not shave it into a thin ragged edge
    ell(13.3, -4.6, 0.9, 3.6, 5.2, 1.4, 'ear_tragus', -0.9),
  );

  // ── antitragus: tubercle on the postero-inferior rim of the cavum conchae, above the lobule, its tip
  //    pointing up and forwards to the tragus across the intertragic notch (added after carving the
  //    concha, so the bowl does not swallow it) ──
  const antitragus = S.smooth(0.002,
    ell(4.0, -9.5, 2.3, 3.1, 2.4, 2.0, 'ear_antitragus', 0, -0.45),
    ell(1.4, -10.6, 2.0, 3.0, 2.7, 2.0, 'ear_antitragus', 0, -0.2),
  );

  // generous blends: the crus and the antitragus meet the bowl at shallow angles (thin creases there
  // render as black slits)
  return S.smooth(0.002, S.smooth(0.0028, carved, crus), tragus, antitragus);
}

/** Useful template points for POIs / checks. */
export const AURICLE_PTS = {
  center: AP(-2, 4, 2),
  canalTemplate: AP(9, -4, -2.7),
  outsideView: AP(-2, 2, 60),
  lobule: AP(-3.2, -20.5, 1.2),
};

void X;
