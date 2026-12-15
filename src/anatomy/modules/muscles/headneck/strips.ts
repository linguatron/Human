/**
 * Control lines of the sheet- and strap-like muscles of the face and neck (LEFT side unless `mirror: false`;
 * the module mirrors them). Lengths in the spec are millimetres.
 *
 * The ribbon generator ./gen.ts (`npx tsx src/anatomy/modules/muscles/headneck/gen.ts`) bakes ./plates.ts from
 * this file. It casts the centre line onto the body hull along its direction, resamples it on the skin into
 * stations every `step` mm and builds a smooth swept ribbon through them (./ribbon.ts: a round sweep for the width
 * cut by a curved shell for the faces) whose outer face lies `depth` mm under the skin surface (default 5.6: the
 * 4 mm skin shell + 1.6 mm) — or, in 'deep' mode, whose inner face rests on the first structure beneath (0.3 mm
 * into a bone, or `clr` from a soft structure); a strip with `band` is instead a skin band between two depths,
 * which follows the skin exactly, cut by the ribbon's outline. The ribbon is then verified on its real surface and
 * repaired station by station: ≥ 1 mm under the inner skin surface, ≥ `clr` from organs, vessels, nerves, glass,
 * lumens and the body-layer walls, ≥ CLEARANCE from the reserved corridors (also as the validator measures them),
 * ≥ 0.3 mm from the trunk muscles (muscles agent) and from the strips named in `under`; where the soft tissue allows
 * it, the outer face stays above the bone (visible). Stations without room are cut out. Regenerate plates.ts after
 * editing.
 */
import type { V3 } from '../../../../sdf/types';

export interface Strip {
  /** Blob group id (unique). */
  id: string;
  /** Label key of the muscle. */
  key: string;
  /** Centre line from origin to insertion (Catmull–Rom), points near the skin surface. */
  pts: V3[];
  /** Cast direction onto the skin (default straight back, −Z), or one per point. */
  dir?: V3;
  dirs?: V3[];
  /** Width across the fibres (mm), per point or one value. */
  w: number | number[];
  /** Thickness (mm), per point or one value (in 'deep' mode: the most it may be). */
  t: number | number[];
  /** Depth of the outer face under the skin surface (mm), default 5.6. */
  depth?: number | number[];
  /** 'skin': at `depth`; 'deep': the inner face on the first structure beneath (per point or one value). */
  mode?: 'skin' | 'deep' | ('skin' | 'deep')[];
  closed?: boolean;
  /** Mirror to the right side (default true; false for midline rings authored whole). */
  mirror?: boolean;
  /** Station spacing along the strip on the skin (mm), default 2.5. */
  step?: number;
  /** Clearance (mm) from soft structures, default 1.6 (muscles of the lips and cheek rest on the mucosa: less). */
  clr?: number;
  /** Minimum thickness (mm) the fitting may thin the ribbon to, default 1.0. */
  minT?: number;
  /** Minimum width (mm) the fitting may narrow the ribbon to (then it thins it), default 2.0. */
  minW?: number;
  /** false: the body-layer walls of cavities (the mucosa of the oral vestibule fills the lips and cheeks) are
   *  not obstacles — the muscle lies inside the wall, hidden by it, short of the lumen (`clr`); the skin shell
   *  itself is always kept ≥ 1 mm away. */
  walls?: boolean;
  /** Prefer placements whose outer face lies above the bone (default true in 'skin' mode): where the soft
   *  tissue is thin the ribbon thins or rises to the skin limit instead of sinking into the skull; false keeps the
   *  plain depth. */
  visible?: boolean;
  /** Clearance (mm) from the trunk muscles (muscles agent), default 0.3; negative: may sink that deep into them
   *  (the splenius lies under the trapezius and the deep muscles of the back of the neck: where they meet it is
   *  inside them and hidden, it shows in the posterior triangle of the neck). */
  trunkClr?: number;
  /** Strips (ids, generated earlier) this one lies under: kept ≥ 0.3 mm from them. */
  under?: string[];
  /** Fibre direction (LEFT side, mirrored with the muscle) when it is not along the centre line (default). */
  fiber?: V3;
  /** Depths (mm) of a skin band: the sheet follows the skin exactly between them (ribbon.ts bandNode), the
   *  stations give only its outline (width); for thin soft tissue over bone. */
  band?: [number, number];
  /** Normal of the sheet: the skin normal (default) or the cast direction reversed ('cast', the lips). */
  normal?: 'skin' | 'cast';
}

const B: V3 = [0, 0, -1];

export const STRIPS: Strip[] = [
  // ── muscles of facial expression ──
  {
    // orbital part of the orbicularis oculi: a broad flat ring around the margin of the orbit (attached medially to
    // the nasal part of the frontal bone, the medial palpebral ligament and the frontal process of the maxilla),
    // spreading onto the forehead, the temple and the cheek; concentric fibres. A skin band 5.05–6.15 mm under the
    // skin surface (just under the skin limit): it follows the skin exactly and lies over the bone wherever the
    // soft tissue is ≥ 6.2 mm; over the infraorbital margin and the upper medial rim (soft tissue 6–13 mm) the
    // ring covers the margin itself, over the brow ridge and the upper lateral rim (3–5 mm of soft tissue, less
    // than the skin limit) it passes just outside the crest, where the tissue thickens. The lids are skin-deep in
    // this model, so the palpebral part is not built.
    id: 'orb_oculi', key: 'mus_orbicularis_oculi', closed: true, walls: false, t: 1.1, clr: 1.5, depth: 5.05, band: [5.05, 6.15],
    w: [10, 11, 12, 12, 12, 11, 9, 9],
    pts: [
      [0.0350, 1.6625, 0.0830], [0.0530, 1.6560, 0.0700], [0.0575, 1.6330, 0.0590], [0.0504, 1.6176, 0.0690],
      [0.0330, 1.6140, 0.0800], [0.0210, 1.6200, 0.0840], [0.0170, 1.6340, 0.0870], [0.0190, 1.6480, 0.0870],
    ],
    dirs: [[0, -0.2, -1], [-0.5, -0.2, -1], [-1, 0, -0.5], [-0.5, 0.1, -1], [0, 0.2, -1], [-0.2, 0.2, -1], [-0.4, 0, -1], [-0.1, -0.2, -1]],
  },
  {
    // corrugator supercilii: medial supraorbital ridge → skin of the middle of the brow (thin: the soft tissue
    // over the brow ridge leaves 1–2 mm under the skin)
    id: 'corrugator', key: 'mus_corrugator', w: 6, t: 1.2, minT: 0.8,
    pts: [[0.0100, 1.6500, 0.0890], [0.0200, 1.6560, 0.0880], [0.0300, 1.6600, 0.0850]],
  },
  {
    // procerus: nasal bones → skin between the brows (the two halves meet in the midline)
    id: 'procerus', key: 'mus_procerus', w: 8, t: 1.2, minT: 0.8, clr: 1.2,
    pts: [[0.0050, 1.6380, 0.0920], [0.0050, 1.6500, 0.0920], [0.0060, 1.6620, 0.0900]],
  },
  {
    // nasalis, transverse part: maxilla above the canine → over the side of the nose to the dorsal aponeurosis
    id: 'nasalis', walls: false, key: 'mus_nasalis', w: 6, t: 1.0, clr: 1.0,
    pts: [[0.0210, 1.5930, 0.0890], [0.0180, 1.6030, 0.0930], [0.0120, 1.6120, 0.0990]],
    dirs: [[-0.5, 0, -1], [-0.8, 0, -0.7], [-0.9, 0.1, -0.5]],
  },
  {
    // levator labii superioris: infraorbital margin → skin of the upper lip and the nasolabial fold
    id: 'lev_labii', walls: false, key: 'mus_levator_labii', w: [12, 10, 8], t: 1.6, under: ['orb_oculi'],
    pts: [[0.0265, 1.6130, 0.0830], [0.0210, 1.5950, 0.0890], [0.0155, 1.5790, 0.0950]],
  },
  {
    id: 'zyg_minor', walls: false, key: 'mus_zygomaticus_minor', w: 6, t: 1.5, under: ['orb_oculi'],
    pts: [[0.0440, 1.6110, 0.0720], [0.0320, 1.5940, 0.0830], [0.0200, 1.5770, 0.0920]],
  },
  {
    // zygomaticus major: zygomatic bone in front of the zygomaticotemporal suture → modiolus at the mouth corner
    id: 'zyg_major', walls: false, key: 'mus_zygomaticus_major', w: [9, 8, 7, 6], t: [2.2, 2.6, 2.4, 2.0],
    pts: [[0.0580, 1.6120, 0.0520], [0.0480, 1.5970, 0.0650], [0.0380, 1.5820, 0.0750], [0.0290, 1.5680, 0.0830]],
    dirs: [[-1, 0, -0.6], [-0.6, 0, -1], [-0.3, 0, -1], [-0.2, 0, -1]],
  },
  {
    // risorius: masseteric fascia → corner of the mouth (horizontal)
    id: 'risorius', walls: false, key: 'mus_risorius', w: [7, 6, 4], t: 1.2, clr: 0.8,
    pts: [[0.0600, 1.5650, 0.0400], [0.0450, 1.5650, 0.0640], [0.0310, 1.5650, 0.0800]],
    dirs: [[-1, 0, -0.4], [-0.7, 0, -1], [-0.3, 0, -1]],
  },
  {
    // depressor anguli oris: triangular, from the base of the mandible (oblique line) → corner of the mouth
    id: 'dao', walls: false, key: 'mus_depressor_anguli', w: [18, 11, 5], t: 1.6, clr: 0.8,
    pts: [[0.0400, 1.5300, 0.0660], [0.0340, 1.5450, 0.0740], [0.0290, 1.5590, 0.0810]],
    dirs: [[-0.4, 0.5, -1], [-0.3, 0.2, -1], [-0.2, 0, -1]],
  },
  {
    // depressor labii inferioris: mandible between the mental foramen and the symphysis → lower lip (deep to the DAO)
    id: 'dli', walls: false, key: 'mus_depressor_labii', w: 10, t: 1.3, clr: 0.8, depth: 6.4,
    pts: [[0.0170, 1.5330, 0.0850], [0.0140, 1.5430, 0.0890], [0.0100, 1.5530, 0.0920]],
    dirs: [[0, 0.4, -1], B, B],
  },
  {
    // mentalis: incisive fossa of the mandible → skin of the chin (the two muscles meet in the midline)
    id: 'mentalis', walls: false, key: 'mus_mentalis', w: 7, t: 2.5, mode: 'deep', clr: 0.8,
    pts: [[0.0050, 1.5480, 0.0890], [0.0060, 1.5330, 0.0920]],
  },
  {
    // orbicularis oris: a ring in both lips around the mouth (built whole, not mirrored); it rests on the
    // mucosa of the oral vestibule
    id: 'orb_oris', walls: false, key: 'mus_orbicularis_oris', closed: true, mirror: false, t: 1.6,
    w: [6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6],
    mode: 'deep', clr: 0.5, minT: 0.9, minW: 3, normal: 'cast',
    pts: [
      [0.0000, 1.5790, 0.0990], [0.0100, 1.5785, 0.0975], [0.0200, 1.5765, 0.0920], [0.0280, 1.5720, 0.0850],
      [0.0335, 1.5655, 0.0790], [0.0280, 1.5590, 0.0820], [0.0200, 1.5555, 0.0860], [0.0100, 1.5545, 0.0950],
      [0.0000, 1.5545, 0.0980], [-0.0100, 1.5545, 0.0950], [-0.0200, 1.5555, 0.0860], [-0.0280, 1.5590, 0.0820],
      [-0.0335, 1.5655, 0.0790], [-0.0280, 1.5720, 0.0850], [-0.0200, 1.5765, 0.0920], [-0.0100, 1.5785, 0.0975],
    ],
    dirs: [B, B, [-0.3, 0, -1], [-0.5, 0, -1], [-0.7, 0, -1], [-0.5, 0, -1], [-0.3, 0, -1], B, B, B, [0.3, 0, -1], [0.5, 0, -1], [0.7, 0, -1], [0.5, 0, -1], [0.3, 0, -1], B],
  },
  {
    // buccinator: the muscular wall of the cheek, lateral to the oral vestibule, from the pterygomandibular
    // raphe and the alveolar processes at the molars forward to the modiolus
    id: 'buccinator', walls: false, key: 'mus_buccinator', w: [16, 18, 14, 8], t: 2.2, mode: 'deep', clr: 0.5,
    pts: [[0.0470, 1.5660, 0.0400], [0.0450, 1.5660, 0.0520], [0.0400, 1.5650, 0.0640], [0.0320, 1.5650, 0.0740]],
    dirs: [[-1, 0, -0.2], [-1, 0, -0.5], [-0.8, 0, -1], [-0.5, 0, -1]],
  },

  // ── muscles of mastication ──
  {
    // masseter: superficial part from the anterior two thirds of the zygomatic arch down and back to the angle and
    // the lower lateral ramus; the deep part (posterior arch, vertical fibres) lies under it in one belly, on the
    // lateral surface of the ramus.
    id: 'masseter', key: 'mus_masseter', w: [24, 26, 26, 24, 18], t: [5, 7, 8, 7, 5],
    pts: [[0.0640, 1.6080, 0.0340], [0.0620, 1.5920, 0.0280], [0.0600, 1.5750, 0.0220], [0.0580, 1.5580, 0.0160], [0.0550, 1.5430, 0.0110]],
    dir: [-1, 0, -0.1],
    // one fibre record for the whole belly (zygomatic arch → angle of the mandible); per-piece records crossfade
    fiber: [-0.13, -0.94, -0.33],
  },

  // ── muscles of the neck ──
  {
    // sternocleidomastoid: mastoid process and the lateral superior nuchal line → sternal head (the front of the
    // manubrium beside the jugular notch); under the platysma, over the carotid sheath
    id: 'scm', key: 'mus_sternocleidomastoid', w: [15, 18, 18, 17, 16, 13, 10], t: [5, 7, 7, 7, 6, 5, 4], depth: 6.6,
    pts: [[0.0575, 1.5880, -0.0200], [0.0520, 1.5620, -0.0040], [0.0450, 1.5340, 0.0130], [0.0370, 1.5050, 0.0290], [0.0290, 1.4760, 0.0440], [0.0220, 1.4520, 0.0560], [0.0150, 1.4200, 0.0720]],
    dirs: [[-1, 0, 0.1], [-0.9, 0, -0.3], [-0.8, 0, -0.6], [-0.7, 0, -0.7], [-0.6, 0, -0.8], [-0.4, 0.2, -0.9], [-0.2, 0.2, -1]],
  },
  {
    // clavicular head of the sternocleidomastoid: medial third of the clavicle → joins the sternal head
    id: 'scm_clav', key: 'mus_sternocleidomastoid', w: [10, 12, 14], t: [6, 5, 4], depth: 6.8,
    pts: [[0.0400, 1.5000, 0.0260], [0.0420, 1.4720, 0.0360], [0.0450, 1.4480, 0.0440]],
    dirs: [[-0.8, 0, -0.6], [-0.7, 0, -0.7], [-0.5, 0.2, -0.9]],
  },
  {
    // infrahyoid: sternohyoid — back of the manubrium (behind the jugular notch) → body of the hyoid, beside the
    // midline, in front of the larynx
    id: 'sternohyoid', key: 'mus_sternohyoid', w: 8, t: 2.2, mode: 'deep', depth: 6.6, clr: 1.2,
    pts: [[0.0100, 1.4240, 0.0650], [0.0095, 1.4400, 0.0640], [0.0095, 1.4620, 0.0580], [0.0090, 1.4860, 0.0500], [0.0075, 1.5010, 0.0470]],
  },
  {
    // thyrohyoid: oblique line of the thyroid cartilage → greater horn of the hyoid (on the cartilage)
    id: 'thyrohyoid', key: 'mus_thyrohyoid', w: 8, t: 1.6, mode: 'deep', depth: 6.6, clr: 1.0,
    pts: [[0.0170, 1.4870, 0.0440], [0.0180, 1.5020, 0.0400]],
    dir: [-0.4, 0, -1],
  },
  {
    // omohyoid, superior belly: body of the hyoid → down and out over the carotid sheath to the intermediate
    // tendon beside the internal jugular vein (deep to the sternocleidomastoid)
    id: 'omohyoid', key: 'mus_omohyoid', w: 7, t: 2.0, mode: 'deep', depth: 6.6, clr: 1.2,
    pts: [[0.0140, 1.5020, 0.0460], [0.0230, 1.4830, 0.0460], [0.0330, 1.4650, 0.0440], [0.0430, 1.4500, 0.0400]],
    dir: [-0.3, 0, -1],
  },
  {
    // digastric, anterior belly: intermediate tendon at the hyoid → digastric fossa of the mandible, just above the
    // platysma in the submental triangle (the posterior belly and the tendon are deep tubes, TUBES)
    id: 'digastric_ant', key: 'mus_digastric', w: [5, 7, 6], t: 3.0, depth: 6.4, clr: 1.0, minT: 0.8,
    pts: [[0.0140, 1.5170, 0.0420], [0.0110, 1.5220, 0.0520], [0.0080, 1.5270, 0.0630]],
    dirs: [[0, 0.6, -0.8], [0, 1, -0.3], [0, 1, -0.15]],
  },
  {
    // mylohyoid: the muscular floor of the mouth (oral diaphragm) from the mylohyoid line of the mandible to the
    // median raphe and the hyoid, under the tongue; cast from below (the submental skin), resting on the floor of
    // the mouth — the part over the submental triangle (behind it the skin below is the neck); transverse fibres
    id: 'mylohyoid', key: 'mus_mylohyoid', w: [12, 16, 16], t: 1.6, mode: 'deep', clr: 0.8,
    under: ['digastric_ant'], fiber: [1, -0.35, 0],
    pts: [[0.0110, 1.5260, 0.0740], [0.0130, 1.5240, 0.0630], [0.0150, 1.5220, 0.0530]],
    dir: [0, 1, -0.15],
  },
  {
    // splenius capitis: nuchal ligament and spinous processes C7–Th3 → mastoid process and the lateral superior
    // nuchal line; under the trapezius (muscles of the trunk), which hides its lower part: only the upper part,
    // seen in the posterior triangle of the neck, is built
    id: 'splenius', key: 'mus_splenius_capitis', w: [16, 20, 18, 14], t: 3.5, depth: 13, trunkClr: -40,
    pts: [[0.0200, 1.5050, -0.0680], [0.0310, 1.5400, -0.0550], [0.0420, 1.5720, -0.0460], [0.0490, 1.5940, -0.0370]],
    dirs: [[-0.3, 0, 1], [-0.5, 0, 1], [-0.8, 0, 1], [-0.9, 0, 0.6]],
  },
];

/**
 * Deep round muscles (fascicle tubes, LEFT side; mirrored). The generator samples each centre line (Catmull–Rom)
 * and nudges it away from soft structures on BOTH sides (the right copy is the mirror image, but the anatomy
 * around it is not exactly symmetric) and under the skin limit; where it cannot move far enough the radius
 * shrinks (to 60 % at most). Radii in mm.
 */
export interface TubeSpec {
  id: string;
  key: string;
  pts: V3[];
  r: number | number[];
  /** Clearance (mm) from soft structures, default 1.6. */
  clr?: number;
  tissue?: 'muscle' | 'tendon';
}

export const TUBES: TubeSpec[] = [
  // scalenes: transverse processes of the cervical vertebrae → 1st rib (anterior, middle) and 2nd rib (posterior);
  // the roots of the brachial plexus and the subclavian artery pass between the anterior and middle scalenes
  {
    id: 'scalene_ant', key: 'mus_scalene_anterior', r: [2.2, 3.0, 3.2, 3.0, 2.4],
    pts: [[0.0225, 1.5295, -0.0180], [0.0300, 1.5050, -0.0100], [0.0400, 1.4820, -0.0080], [0.0500, 1.4600, -0.0040], [0.0580, 1.4440, 0.0020]],
  },
  {
    id: 'scalene_mid', key: 'mus_scalene_middle', r: [2.2, 3.2, 3.6, 3.4, 2.6],
    pts: [[0.0240, 1.5480, -0.0340], [0.0320, 1.5200, -0.0400], [0.0400, 1.4950, -0.0420], [0.0500, 1.4700, -0.0400], [0.0600, 1.4500, -0.0300]],
  },
  {
    id: 'scalene_post', key: 'mus_scalene_posterior', r: [1.8, 2.5, 2.5, 2.0],
    pts: [[0.0280, 1.5000, -0.0440], [0.0420, 1.4750, -0.0470], [0.0580, 1.4520, -0.0460], [0.0720, 1.4360, -0.0420]],
  },
  // digastric: posterior belly from the mastoid notch down and forward, medial to the angle of the mandible and
  // lateral to the internal jugular vein, to the intermediate tendon held to the hyoid by a fibrous loop; the
  // anterior belly (a sheet, STRIPS) runs from there to the digastric fossa
  {
    id: 'digastric_post', key: 'mus_digastric', r: [2.0, 3.0, 3.0, 2.4, 1.6],
    pts: [[0.0460, 1.5880, -0.0200], [0.0475, 1.5650, -0.0030], [0.0390, 1.5400, 0.0120], [0.0260, 1.5220, 0.0240], [0.0180, 1.5120, 0.0310]],
  },
  {
    id: 'digastric_tendon', key: 'mus_digastric', r: 1.2, tissue: 'tendon', clr: 1.0,
    pts: [[0.0180, 1.5120, 0.0310], [0.0160, 1.5140, 0.0370], [0.0140, 1.5170, 0.0420]],
  },
  // pterygoids (deep, infratemporal fossa): lateral — lateral pterygoid plate / greater wing → neck of the
  // condylar process (horizontal); medial — pterygoid fossa → medial surface of the angle of the mandible
  {
    id: 'pterygoid_lat', key: 'mus_pterygoid_lateral', r: [4.2, 4.0, 3.2],
    pts: [[0.0265, 1.6000, 0.0290], [0.0390, 1.6005, 0.0190], [0.0520, 1.6010, 0.0095]],
  },
  {
    id: 'pterygoid_med', key: 'mus_pterygoid_medial', r: [3.4, 3.8, 4.0],
    pts: [[0.0235, 1.5950, 0.0255], [0.0320, 1.5750, 0.0185], [0.0405, 1.5560, 0.0115]],
  },
];
