/**
 * Muscles of the neck. The platysma is a band of the hull field that follows the skin exactly; the
 * sternocleidomastoid, the infrahyoid straps, the anterior belly of the digastric, the mylohyoid and the splenius
 * capitis are baked sheets (strips.ts → plates.ts); the scalenes (cervical transverse processes →
 * 1st / 2nd ribs; the brachial plexus and the subclavian artery pass between the anterior and middle scalenes)
 * and the posterior belly and intermediate tendon of the digastric are baked deep tubes.
 * The trapezius and the levator scapulae belong to the muscles of the trunk (muscles agent).
 */
import type { SdfNode } from '../../../../sdf/types';
import * as S from '../../../../sdf/build';
import { buildHead } from '../../body/head';
import { buildTrunk } from '../../body/torso';
import { strip, tube, half, MUSCLE } from './util';
import { pruneTo } from './prune';

/**
 * Platysma (left): a sheet that follows the skin of the neck exactly — the band of the hull field from 5.4 mm
 * under the skin surface (≥ 1.4 mm under the 4 mm skin shell) to 7.9 mm, down the side of the neck to 11 mm
 * (under the scanned skin, slimmer than the atlas', the thin sheet broke into dots there) — cut by its outline: from the
 * lower face over the base of the mandible down the front and side of the neck to just over the clavicle; the
 * medial borders converge under the chin. The field is the hard union of the head and the trunk (with the neck)
 * of the body hull, pruned to the sheet's box: it is never below the real hull's field (a smooth union), so the
 * sheet is never shallower than intended.
 */
function platysmaL(): { sheet: SdfNode; over: SdfNode } {
  const box = [0.0, 1.425, -0.025, 0.105, 1.565, 0.105];
  const hull = pruneTo(S.union(buildHead(), buildTrunk()), box, 0.002);
  if (!hull) throw new Error('headneck: no hull at the platysma');
  const D0 = 0.0054, T = 0.0025, LOW = 0.0056;
  const sheet = (t: number) => S.shell(S.offset(hull, -(D0 + t / 2)), t / 2);
  const band = S.union(sheet(T), S.inter(sheet(LOW), half([0, 1, 0], [0, 1.500, 0]), half([-1, 0, 0], [0.026, 0, 0])));
  const outline = S.inter(
    S.box([(box[0] + box[3]) / 2, (box[1] + box[4]) / 2, (box[2] + box[5]) / 2], [(box[3] - box[0]) / 2, (box[4] - box[1]) / 2, (box[5] - box[2]) / 2]),
    half([-0.4, 1, 0], [0, 1.531, 0]),          // upper border: over the mandible, higher laterally (mouth corner)
    half([0, -1, 0], [0, 1.438, 0]),            // lower border: just over the clavicle
    half([-1, -0.2, 0], [0.005, 1.531, 0]),     // medial border: diverging downwards from under the chin
    half([0, 0, -1], [0, 0, -0.008]),           // posterior border: the side of the neck
    half([0.885, 0.466, 0], [0.050, 1.535, 0]), // lateral border: angle of the mandible → acromial end of the clavicle
  );
  // under the chin the floor of the mouth (tongue) comes within 7 mm of the skin: the sheet leaves it out there
  const floorOfMouth = S.ellipsoid([0, 1.5245, 0.0455], [0.0195, 0.0068, 0.0100]);
  // fibres from the upper chest up and medially to the base of the mandible and the corner of the mouth
  const node = S.fiber(S.tag(S.subtract(S.smoothInter(0.0006, band, outline), floorOfMouth, 0.0008), MUSCLE, 'mus_platysma'), [-0.4, 1, 0.15]);
  // what the muscles under the sheet leave to it: down to OVER below its outer face (their own faces came
  // level with it, and strips of the sternocleidomastoid broke through as crumpled patches)
  const OVER = 0.0036;
  const over = S.tag(S.subtract(S.inter(S.neg(S.offset(hull, -(D0 + OVER))), outline), floorOfMouth), MUSCLE, 'mus_platysma');
  return { sheet: node, over };
}

export function neckMuscles(): SdfNode[] {
  const digastric = [tube('digastric_post'), tube('digastric_tendon'), strip('digastric_ant')].filter((n): n is SdfNode => !!n);
  const platysma = platysmaL();
  const under = ([
    strip('scm'), strip('scm_clav'),
    strip('sternohyoid'), strip('thyrohyoid'), strip('omohyoid'),
    digastric.length ? S.smooth(0.0012, ...digastric) : null,
  ] as (SdfNode | null)[]).filter((n): n is SdfNode => !!n);
  return ([
    S.bilateral(platysma.sheet),
    S.subtract(S.union(...under), S.bilateral(platysma.over), 0.0006),
    strip('mylohyoid'),
    strip('splenius'),
    tube('scalene_ant'), tube('scalene_mid'), tube('scalene_post'),
  ] as (SdfNode | null)[]).filter((n): n is SdfNode => !!n);
}
