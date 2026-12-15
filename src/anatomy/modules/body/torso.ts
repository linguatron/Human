/**
 * Neck and trunk of the body hull.
 *
 * The trunk is a loft of superelliptic slices (ellipsoid ∪ rounded box, smoothly blended) interpolated
 * from TORSO.sections with a few local corrections so the liver / colon envelopes keep their margin.
 * It is refined with anatomical volumes: pectorals, scapulae, latissimus, erector spinae, rectus
 * abdominis, buttocks. The spine furrow and the navel are subtracted. No nipple / genital detail.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { TORSO, AIRWAY, DIGESTIVE } from '../../landmarks';
import { half, ellRot, ellAlong, interpDesc, norm, sub, lerp, cap } from './util';

/**
 * Skin cross-sections used by the loft: TORSO.sections plus corrections
 *  - y 1.03–1.17: lower rib cage wider (the liver envelope reaches x = −0.145 at y ≈ 1.10) and deeper
 *    behind (T11–L1 spinous processes); the waist is therefore ~7 mm wider than TORSO.sections,
 *  - y 1.00: belly slightly deeper so the transverse colon stays under the skin.
 */
const SECTIONS: { y: number; hw: number; front: number; back: number }[] = (() => {
  const s = TORSO.sections.map((q) => ({ ...q }));
  const set = (y: number, v: { hw: number; front: number; back: number }) => {
    const i = s.findIndex((q) => Math.abs(q.y - y) < 1e-6);
    if (i >= 0) s[i] = { y, ...v }; else s.push({ y, ...v });
  };
  set(1.44, { hw: 0.175, front: 0.065, back: -0.094 });
  set(1.41, { hw: 0.168, front: 0.082, back: -0.113 });
  set(1.17, { hw: 0.158, front: 0.108, back: -0.128 });
  set(1.11, { hw: 0.162, front: 0.107, back: -0.124 });
  set(1.06, { hw: 0.151, front: 0.102, back: -0.117 });
  set(1.03, { hw: 0.145, front: 0.104, back: -0.115 });
  set(1.00, { hw: 0.148, front: 0.106, back: -0.113 });
  return s.sort((a, b) => b.y - a.y);
})();

export function sectionAt(y: number) {
  const ys = SECTIONS.map((s) => s.y);
  return {
    hw: interpDesc(ys, SECTIONS.map((s) => s.hw), y),
    front: interpDesc(ys, SECTIONS.map((s) => s.front), y),
    back: interpDesc(ys, SECTIONS.map((s) => s.back), y),
  };
}

/** Superellipse-ish trunk slice: ellipsoid blended with a rounded box that fills the "corners". */
function slice(y: number, ry: number, box: number, label: string): SdfNode {
  const s = sectionAt(y);
  const shrink = 0.0065;
  const zc = (s.front + s.back) / 2, hd = (s.front - s.back) / 2 - shrink, hw = s.hw - shrink;
  const c: V3 = [0, y, zc];
  if (box <= 0) return S.ellipsoid(c, [hw, ry, hd], { l: label });
  const rc = Math.min(0.052, ry * 0.85);
  return S.smooth(0.02,
    S.ellipsoid(c, [hw, ry, hd], { l: label }),
    S.box(c, [hw * box, rc, hd * box], { round: rc, l: label }),
  );
}

function loft(): SdfNode {
  const out: SdfNode[] = [];
  const ry = 0.08;
  for (let y = 1.425; y >= 0.93; y -= 0.033) {
    // corner fullness: strongest over the lower ribs / upper abdomen, none at the shoulders
    const box = y > 1.36 ? 0 : y > 1.30 ? 0.80 : y > 1.22 ? 0.885 : y > 1.02 ? 0.95 : 0.86;
    out.push(slice(y, ry, box, y > 1.16 ? 'body_chest' : 'body_abdomen'));
  }
  return S.smooth(0.024, ...out);
}

function neck(): SdfNode {
  const lx = AIRWAY.larynx;
  return S.smooth(0.014,
    S.ellipsoid([0, 1.505, -0.012], [0.0575, 0.095, 0.0605], { l: 'body_neck' }),
    // nape (back of the neck), broad over the cervical spinous processes
    S.ellipsoid([0, 1.528, -0.044], [0.046, 0.075, 0.036], { l: 'body_nape' }),
    // base of the nape over C7 / T1 (vertebra prominens)
    S.ellipsoid([0, 1.462, -0.066], [0.048, 0.034, 0.026], { l: 'body_nape' }),
    // laryngeal prominence ("Adam's apple") over the thyroid cartilage
    S.ellipsoid([0, lx[1] + 0.008, lx[2] + 0.0125], [0.0085, 0.0115, 0.0105], { l: 'body_adams_apple' }),
    // sternocleidomastoid muscles: mastoid → sternal head
    S.bilateral(S.cone([0.048, 1.596, -0.030], [0.017, 1.442, 0.050], 0.0090, 0.0075, { l: 'body_scm' })),
  );
}

function shoulderGirdle(): SdfNode[] {
  const a: V3 = [0.034, 1.506, -0.046], b: V3 = [0.160, 1.442, -0.026];
  const dir = norm(sub(b, a));
  return [
    // upper trapezius: broad muscle slope from the side of the neck to the acromion
    S.bilateral(ellAlong(lerp(a, b, 0.48), [0.024, 0.074, 0.036], dir, { l: 'body_trapezius' }, [0, 1, 0])),
    S.bilateral(S.cone(a, b, 0.022, 0.018, { l: 'body_trapezius' })),
    // clavicles (subcutaneous S-shaped ridge)
    S.bilateral(S.tube([[0.021, 1.4365, 0.0555], [0.075, 1.4435, 0.0545], [0.148, 1.453, 0.006]], [0.0062, 0.0055, 0.0058],
      { l: 'body_clavicle', smooth: 4 })),
    // skin over the acromion (top of the shoulder behind the clavicle's lateral end)
    S.bilateral(S.ellipsoid([0.157, 1.4445, -0.034], [0.022, 0.0125, 0.020], { l: 'body_deltoid' })),
    // posterior deltoid over the scapula's acromial angle
    S.bilateral(S.ellipsoid([0.138, 1.425, -0.053], [0.019, 0.024, 0.011], { l: 'body_deltoid' })),
  ];
}

function trunkDetails(): SdfNode[] {
  return [
    // pectoralis major: broad and flat (fibres converge towards the armpit)
    S.bilateral(ellRot([0.068, 1.322, 0.072], [0.074, 0.050, 0.030], 0.0, 0.30, 0.26, { l: 'body_pectoral' })),
    // scapulae (shoulder blades): very flat, deeply blended hint under the skin of the upper back
    S.bilateral(ellRot([0.080, 1.340, -0.094], [0.056, 0.084, 0.0225], 0.10, -0.42, 0.12, { l: 'body_scapula' })),
    // latissimus dorsi / back width
    S.bilateral(S.ellipsoid([0.106, 1.235, -0.058], [0.046, 0.105, 0.062], { l: 'body_back' })),
    // rectus abdominis
    S.ellipsoid([0, 1.080, 0.066], [0.084, 0.135, 0.036], { l: 'body_abdomen' }),
    // lower abdomen above the pubic symphysis
    S.ellipsoid([0, 0.898, 0.053], [0.082, 0.054, 0.0405], { l: 'body_pubic' }),
    // lateral hip over the greater trochanter
    S.bilateral(S.ellipsoid([0.127, 0.905, -0.012], [0.041, 0.060, 0.064], { l: 'body_hip' })),
  ];
}

/** Buttocks, gluteal cleft floor and perineum (lower trunk between the thighs). */
function pelvisFloor(): SdfNode {
  const an = DIGESTIVE.anus;
  const butt = ellRot([0.062, 0.872, -0.068], [0.072, 0.090, 0.058], 0.18, 0.12, 0.08, { l: 'body_buttocks' });
  // perineal body: its posterior-inferior surface passes through the anus with the normal pointing
  // down and back (the anal canal is carved there by the digestive module)
  // (the target point sits 5.5 mm inside the anus to compensate for the smooth-union inflation)
  const ry = 0.024, rz = 0.034, ny = -0.6, nz = -0.8;
  const k = Math.sqrt(ry * ry * ny * ny + rz * rz * nz * nz);
  const tgt: V3 = [0, an[1] - ny * 0.0055, an[2] - nz * 0.0055];
  const perC: V3 = [0, tgt[1] - (ry * ry * ny) / k, tgt[2] - (rz * rz * nz) / k];
  return S.smooth(0.022,
    // interior core of the pelvis (keeps the field deep between the small surface volumes)
    S.ellipsoid([0, 0.888, -0.022], [0.105, 0.055, 0.070], { l: 'body_buttocks' }),
    // hard union of the two buttocks keeps a gluteal cleft along the midline
    S.union(butt, S.mirrorX(butt)),
    // floor of the cleft over the sacrum, and the pad over the coccyx
    S.tube([[0, 0.965, -0.099], [0, 0.920, -0.097], [0, 0.885, -0.093]], [0.014, 0.014, 0.013], { l: 'body_buttocks', smooth: 3 }),
    S.ellipsoid([0, 0.874, -0.077], [0.032, 0.044, 0.031], { l: 'body_buttocks' }),
    S.ellipsoid(perC, [0.026, ry, rz], { l: 'body_perineum' }),
    // recessed bridge between the thighs (smooth mannequin crotch, no detail)
    S.ellipsoid([0, 0.850, 0.006], [0.046, 0.030, 0.036], { l: 'body_perineum' }),
  );
}

function spineFurrow(): SdfNode {
  // broad shallow groove between the erector spinae along the midline of the back; both ends of the
  // carving tube are buried inside the body so the groove fades out smoothly
  const pts: V3[] = [];
  const rs: number[] = [];
  const r = 0.028;
  for (let y = 1.44; y >= 0.90; y -= 0.03) {
    const s = sectionAt(y);
    const fade = Math.max(0, Math.min(1, (1.40 - y) / 0.10, (y - 0.97) / 0.08));
    const depth = (0.0010 + 0.0016 * Math.max(0, Math.min(1, (1.25 - y) / 0.2))) * fade - 0.012 * (1 - fade);
    pts.push([0, y, s.back - r + depth]);
    rs.push(r);
  }
  return S.tube(pts, rs, { l: 'body_back', smooth: 2 });
}

export function buildTrunk(): SdfNode {
  const L = loft();
  // back side of the loft carries the "back" labels (inflated caps, faded at their borders)
  const backHalf = (): SdfNode => half([0, 0, 1], [0, 0, -0.035]);
  const loftTagged = S.union(
    L,
    cap(L, 0.0002, 0.02, 'skin', 'body_back', backHalf()),
    cap(L, 0.0004, 0.02, 'skin', 'body_lower_back', backHalf(), half([0, 1, 0], [0, 1.10, 0])),
    // flanks: lateral abdominal wall between the lower ribs and the iliac crest (both sides)
    ...[1, -1].map((sx) => cap(L, 0.0003, 0.02, 'skin', 'body_flank',
      half([-sx, 0, 0], [sx * 0.112, 0, 0]), half([0, 1, 0], [0, 1.15, 0]), half([0, -1, 0], [0, 0.965, 0]),
      half([0, 0, -1], [0, 0, -0.030]), half([0, 0, 1], [0, 0, 0.070]))),
  );
  const core = S.smooth(0.018, loftTagged, ...trunkDetails());
  const trunk = S.smooth(0.022, core, pelvisFloor());
  const withNeck = S.smooth(0.018, trunk, neck(), ...shoulderGirdle());
  const nav = TORSO.navel;
  const carve = S.union(
    S.sphere([nav[0], nav[1], nav[2] + 0.0062], 0.0062, { l: 'body_navel' }),
    spineFurrow(),
  );
  return S.subtract(withNeck, carve, 0.006);
}
