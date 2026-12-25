/**
 * Anatomy module: Сердце и сосуды (cardiovascular system).
 *
 * Heart: four chambers (lumens) in a myocardial body, septa, fossa ovalis, valves (glass membranes),
 * papillary muscles + chordae, moderator band, trabeculae, auricles, epicardial fat in the grooves,
 * coronary arteries (proximal parts flyable) and cardiac veins.
 * Vessels: aorta with branches down to the hands and feet, venae cavae with tributaries,
 * neck vessels, pulmonary trunk / arteries / veins. See cardio/*.ts.
 */
import type { AnatomyModule, LumenSystem, ModuleOutput, PathDef, Poi } from '../types';
import type { SdfNode, V3 } from '../../sdf/types';
import * as S from '../../sdf/build';
import { add, sub, mul, norm, len } from '../../sdf/math';
import { buildHeart, type Part, L as LAX, SD, LVc, AV, AVn, PT_PTS, APEX } from './cardio/heart';
import { buildVessels } from './cardio/vessels';
import { vesselNode, vesselSamples, closestOnPolyline, type LumenSys, type Vessel } from './cardio/geom';
import { CARDIO_LABELS, CARDIO_TISSUES } from './cardio/labels';

const SYSTEMS: Record<LumenSys, Omit<LumenSystem, 'node'>> = {
  heart: { id: 'cardio_heart', name: 'Камеры сердца', wall: 0.0015, wallLayer: 'organs', wallTissue: 'myocardium' },
  aorta: { id: 'cardio_aorta', name: 'Аорта', wall: 0.0020, wallLayer: 'vessels', wallTissue: 'artery' },
  arteries: { id: 'cardio_arteries', name: 'Артерии', wall: 0.0014, wallLayer: 'vessels', wallTissue: 'artery' },
  arteries_small: { id: 'cardio_arteries_small', name: 'Мелкие артерии', wall: 0.0011, wallLayer: 'vessels', wallTissue: 'artery' },
  veins: { id: 'cardio_veins', name: 'Вены', wall: 0.0011, wallLayer: 'vessels', wallTissue: 'vein' },
  // pulmonary arteries carry venous blood (blue in atlases), pulmonary veins arterial blood (red)
  pulm_art: { id: 'cardio_pulm_art', name: 'Лёгочные артерии', wall: 0.0015, wallLayer: 'vessels', wallTissue: 'vein' },
  pulm_veins: { id: 'cardio_pulm_veins', name: 'Лёгочные вены', wall: 0.0011, wallLayer: 'vessels', wallTissue: 'artery' },
};

/** Builds the module output plus the named lumen parts (used by dev tooling for separation checks). */
export function buildCardio(): { out: ModuleOutput; parts: Part[] } {
  const h = buildHeart();
  const vb = buildVessels();
  const vessels: Vessel[] = [...h.coronaries, ...vb.vessels];
  const byId = new Map(vessels.map((v) => [v.id, v]));
  const line = (id: string): V3[] => vesselSamples(byId.get(id)!).p;

  // ── lumen systems ──
  const bySys = new Map<LumenSys, SdfNode[]>();
  const push = (s: LumenSys, n: SdfNode) => { if (!bySys.has(s)) bySys.set(s, []); bySys.get(s)!.push(n); };
  for (const p of h.parts) push('heart', p.node);
  push('aorta', h.aorticRoot);
  for (const v of vessels) push(v.sys, vesselNode(v));
  for (const n of h.coronaryFillets) push('arteries_small', n);
  const lumens: LumenSystem[] = [];
  for (const [s, nodes] of bySys) lumens.push({ ...SYSTEMS[s], node: nodes.length === 1 ? nodes[0] : S.union(...nodes) });

  const lig = ligamentumArteriosum(byId);
  const ligament = S.capsule(lig.a, lig.b, lig.r, { t: 'tendon', l: 'cardio_lig_arteriosum' });
  const archLine = vb.aortaLine;

  const parts: Part[] = [
    ...h.parts,
    { id: 'aorta_root', node: h.aorticRoot, conn: ['LV', 'cor_lmca', 'cor_rca', 'ao_asc'] },
    ...vessels.map((v) => ({ id: v.id, node: vesselNode(v), conn: v.conn })),
  ];

  const out: ModuleOutput = {
    lumens,
    solids: [
      ...h.organs.map((node) => ({ layer: 'organs' as const, node })),
      { layer: 'vessels', node: S.union(...h.vesselSolids, ligament, ...vb.tails) },
    ],
    membranes: h.membranes,
    labels: CARDIO_LABELS,
    tissues: CARDIO_TISSUES,
    paths: paths(h.way, line, archLine, h.coronaryPath),
    pois: pois(h.way, line, archLine),
  };
  return { out, parts };
}

/**
 * Ligamentum arteriosum (remnant of the fetal ductus arteriosus): the shortest link between the upper
 * surface of the proximal left pulmonary artery and the underside of the arch at its isthmus, just distal
 * to the origin of the left subclavian artery (adults: ≈ 1.5 cm long, 0.6–2.7 cm). Returns the capsule
 * (its ends sunk into the two walls) and the axis points it joins.
 */
export function ligamentumArteriosum(byId: Map<string, Vessel>): { a: V3; b: V3; r: number; lpa: V3; arch: V3 } {
  const lpaS = vesselSamples(byId.get('lpa')!);
  let lig = { g: Infinity, a: lpaS.p[0], b: lpaS.p[0], ra: 0, rb: 0 };
  for (const q of isthmus(byId.get('ao_arch')!, byId.get('sca_l')!.pts[0])) {
    for (let j = 0; j < lpaS.p.length / 2; j++) {
      const g = len(sub(q.p, lpaS.p[j])) - q.r - lpaS.r[j];
      if (g < lig.g) lig = { g, a: lpaS.p[j], b: q.p, ra: lpaS.r[j], rb: q.r };
    }
  }
  const d = norm(sub(lig.b, lig.a));
  return { a: add(lig.a, mul(d, lig.ra + 0.0008)), b: sub(lig.b, mul(d, lig.rb + 0.0012)), r: 0.0018, lpa: lig.a, arch: lig.b };
}

/**
 * Isthmus of the aorta: the arch axis (every ≈ 0.5 mm, with the lumen radius) from 4 mm (the distal
 * edge of its ostium) to 20 mm beyond the foot of the left subclavian artery's origin.
 */
function isthmus(arch: Vessel, scaOstium: V3): { p: V3; r: number }[] {
  const q: { p: V3; r: number; s: number }[] = [];
  let s = 0;
  for (let i = 0; i < arch.pts.length - 1; i++) {
    const a = arch.pts[i], b = arch.pts[i + 1], l = len(sub(b, a)), k = Math.max(1, Math.ceil(l / 0.0005));
    for (let j = 0; j < k; j++) q.push({ p: add(a, mul(sub(b, a), j / k)), r: arch.r[i] + ((arch.r[i + 1] - arch.r[i]) * j) / k, s: s + (l * j) / k });
    s += l;
  }
  const foot = closestOnPolyline(q.map((x) => x.p), scaOstium);
  const s0 = q[foot.i].s + len(sub(foot.p, q[foot.i].p));
  return q.filter((x) => x.s >= s0 + 0.004 && x.s <= s0 + 0.020);
}

// ───────────────────────────── guided routes ─────────────────────────────
function paths(w: Record<string, V3>, line: (id: string) => V3[], aorta: V3[], coronary: V3[]): PathDef[] {
  return [
    {
      id: 'cardio_right_heart', name: 'Верхняя полая вена → правое сердце → лёгочная артерия', throughMembranes: true,
      points: [...line('svc'), w.RA, w.TV, w.TV_in, w.RV_in, w.RV, w.RVOT, w.PV, ...PT_PTS.slice(1), ...line('rpa').slice(1)],
    },
    {
      id: 'cardio_ivc', name: 'Подвздошные вены → нижняя полая вена → правое предсердие',
      points: [...line('civ_r').slice().reverse(), ...line('ivc'), w.RA],
    },
    {
      id: 'cardio_systemic', name: 'Левое сердце → аорта → бедренная и подколенная артерии', throughMembranes: true, clearance: 0.0006,
      points: [w.LA, w.MV, w.MV_in, w.LV, w.LVOT, w.AV, add(AV, mul(AVn, 0.008)), ...aorta,
        ...line('cia_l'), ...line('eia_l').slice(1), ...line('fem_a_l').slice(1), ...line('pop_a_l').slice(1)],
    },
    {
      id: 'cardio_carotid', name: 'Дуга аорты → левая общая сонная → внутренняя сонная артерия', clearance: 0.0006,
      points: [closestOnPolyline(aorta, line('cca_l')[0]).p, ...line('cca_l'), ...line('ica_l').slice(1)],
    },
    {
      id: 'cardio_pulmonary_left', name: 'Лёгочный ствол → левая лёгочная артерия', clearance: 0.0006,
      points: [w.PV, ...PT_PTS.slice(1), ...line('lpa').slice(1), ...line('lpa_low').slice(1)],
    },
    {
      id: 'cardio_pulmonary_veins', name: 'Правая верхняя лёгочная вена → левое предсердие', clearance: 0.0006,
      points: [...line('pv_rs'), w.LA],
    },
    {
      id: 'cardio_coronary', name: 'Корень аорты → левая коронарная артерия → передняя межжелудочковая ветвь', clearance: 0.0006,
      points: coronary,
    },
    {
      id: 'cardio_arm', name: 'Левая подключичная → плечевая → лучевая артерия', clearance: 0.0006,
      points: [...line('sca_l'), ...line('axa_l').slice(1), ...line('bra_l').slice(1), ...line('rad_l').slice(1)],
    },
  ];
}

// ───────────────────────────── teleport points ─────────────────────────────
function pois(w: Record<string, V3>, line: (id: string) => V3[], aorta: V3[]): Poi[] {
  const at = (pts: V3[], t: number) => pts[Math.min(pts.length - 1, Math.max(0, Math.round((pts.length - 1) * t)))];
  const aortaAtY = (y: number) => aorta.reduce((b, p) => (Math.abs(p[1] - y) < Math.abs(b[1] - y) && p[2] < 0 ? p : b), aorta[aorta.length - 1]);
  const arch = closestOnPolyline(aorta, [0.030, 1.372, 0.012]).p;
  const cca = line('cca_l'), fem = line('fem_a_l'), ivc = line('ivc');
  // basal LV cavity, beside the mitral funnel: the line of sight to the aortic valve is clear here
  const lvPos = add(add(LVc, mul(LAX, -0.012)), mul(SD, -0.004));
  return [
    {
      id: 'heart_lv', name: 'Сердце: левый желудочек', group: 'cardio',
      pos: lvPos, look: AV, scale: 0.0025, // ≥ ~1/3 of the free space: the headlamp scales with the observer
      desc: 'Внутри самой мощной камеры сердца, у её основания. Впереди — выносящий тракт и закрытый аортальный клапан из трёх полулунных заслонок, сбоку — воронка митрального клапана, а ниже, к верхушке, — трабекулы, сосочковые мышцы и сухожильные хорды.',
    },
    {
      id: 'cardio_ra', name: 'Правое предсердие', group: 'cardio',
      pos: add(w.RA, [-0.005, 0.003, 0.0]), look: w.TV, scale: 0.003,
      desc: 'Сюда впадают полые вены. Впереди — трёхстворчатый клапан, на перегородке — овальная ямка.',
    },
    {
      id: 'cardio_rv', name: 'Правый желудочек', group: 'cardio',
      pos: w.RV, look: w.PV, scale: 0.002,
      desc: 'Полость правого желудочка с трабекулами и сосочковыми мышцами; вверху — артериальный конус и клапан лёгочного ствола.',
    },
    {
      id: 'cardio_la', name: 'Левое предсердие', group: 'cardio',
      pos: w.LA, look: w.MV, scale: 0.0025,
      desc: 'Сюда по четырём лёгочным венам приходит кровь, насыщенная кислородом. Впереди и ниже — митральный клапан, ведущий в левый желудочек.',
    },
    {
      id: 'cardio_aortic_valve', name: 'Аортальный клапан (вид из аорты)', group: 'cardio',
      pos: line('ao_asc')[Math.min(8, line('ao_asc').length - 1)], look: AV, scale: 0.0025,
      desc: 'Три полулунные заслонки аортального клапана и синусы аорты, из которых начинаются коронарные артерии.',
    },
    {
      id: 'cardio_aortic_arch', name: 'Дуга аорты', group: 'cardio',
      pos: add(arch, [0, -0.003, 0]), look: line('bct')[0], scale: 0.0025,
      desc: 'Изгиб аорты. Впереди — устье плечеголовного ствола; дальше по выпуклой стороне дуги отходят левая общая сонная и левая подключичная артерии.',
    },
    {
      id: 'cardio_aorta_abdominal', name: 'Брюшная аорта', group: 'cardio',
      pos: aortaAtY(1.088), look: aortaAtY(1.0), scale: 0.0022,
      desc: 'Брюшная часть аорты. От её передней стенки отходят чревный ствол и верхняя брыжеечная артерия, от боковых — почечные артерии.',
    },
    {
      id: 'cardio_ivc', name: 'Нижняя полая вена у печени', group: 'cardio',
      pos: at(ivc.filter((p) => p[1] > 1.13 && p[1] < 1.16), 0.5), look: at(ivc.filter((p) => p[1] > 1.18), 0.25), scale: 0.0025,
      desc: 'Нижняя полая вена поднимается к сердцу в борозде на задней поверхности печени. Чуть выше в неё открываются печёночные вены.',
    },
    {
      id: 'cardio_pulmonary_trunk', name: 'Лёгочный ствол', group: 'cardio',
      pos: PT_PTS[1], look: PT_PTS[PT_PTS.length - 1], scale: 0.0025,
      desc: 'Лёгочный ствол несёт венозную кровь к лёгким и делится на правую и левую лёгочные артерии.',
    },
    {
      id: 'cardio_carotid', name: 'Общая сонная артерия на шее', group: 'cardio',
      pos: at(cca, 0.62), look: at(cca, 0.95), scale: 0.0007,
      desc: 'Внутри левой общей сонной артерии. Выше, на уровне верхнего края щитовидного хряща, она делится на наружную и внутреннюю сонные артерии.',
    },
    {
      id: 'cardio_femoral', name: 'Бедренная артерия', group: 'cardio',
      pos: at(fem, 0.45), look: at(fem, 0.7), scale: 0.0008,
      desc: 'Главная артерия бедра. Отсюда кровь идёт к колену и голени.',
    },
    {
      id: 'cardio_coronary', name: 'Левая коронарная артерия', group: 'cardio',
      // looking down the left main towards its split into the LAD and the circumflex branch
      pos: at(line('cor_lmca'), 0.55), look: at(line('cor_lmca'), 1), scale: 0.0004,
      desc: 'Ствол левой коронарной артерии делится на переднюю межжелудочковую и огибающую ветви, питающие миокард.',
    },
    {
      // ≈ 7 cm in front of the sternocostal surface, outside the chest (skin, bones and the intercostal
      // nerves hidden; the pericardium and the gap behind the sternum are only a few mm deep), slightly
      // from the left so the anterior interventricular sulcus and the diagonal branches face the viewer
      id: 'cardio_heart_outside', name: 'Сердце снаружи', group: 'cardio',
      pos: [0.072, 1.252, 0.158], look: [0.034, 1.238, 0.058], scale: 0.008,
      layers: { body: false, skeleton: false, nervous: false },
      desc: 'Грудинно-рёберная (передняя) поверхность сердца; кожа, кости и нервы скрыты. Большую её часть образует правый желудочек, у левого края — полоска левого желудочка, справа — правое предсердие с ушком. Между желудочками, в жировой клетчатке передней межжелудочковой борозды, к верхушке спускаются передняя межжелудочковая ветвь левой коронарной артерии и большая вена сердца. От ветви к левому краю отходят диагональные ветви; истончаясь, концевые веточки уходят в толщу миокарда. По бокам сердце прикрывают передние края лёгких, снизу — диафрагма.',
    },
    {
      id: 'cardio_heart_front', name: 'Сердце в грудной клетке (без кожи и костей)', group: 'cardio',
      pos: [0.020, 1.280, 0.360], look: [0.020, 1.250, 0.040], scale: 0.02,
      layers: { body: false, skeleton: false },
      desc: 'Обзор спереди: сердце лежит между лёгкими, сверху — аорта, лёгочный ствол и верхняя полая вена, снизу — диафрагма.',
    },
    // ── views for the «Венечные артерии» tour (src/data/tours.ts) ──
    {
      // the pose of cardio_heart_outside with the chest muscles hidden too (a tour turns every layer on)
      id: 'cardio_tour_heart_sulcus', name: 'Сердце снаружи: передняя межжелудочковая борозда', group: 'cardio',
      pos: [0.072, 1.252, 0.158], look: [0.034, 1.238, 0.058], scale: 0.008,
      layers: { body: false, skeleton: false, nervous: false, muscles: false },
      desc: 'Передняя поверхность сердца; кожа, мышцы, кости и нервы скрыты. Между правым и левым желудочками, в жировой клетчатке передней межжелудочковой борозды, к верхушке спускаются передняя межжелудочковая ветвь левой коронарной артерии и большая вена сердца; к левому краю отходят диагональные ветви.',
    },
    {
      // on the axis of the aortic root 3 cm above the valve, looking down between the two coronary
      // ostia: the three cusps and both ostia (in the left and right sinuses) in one frame
      id: 'cardio_tour_aortic_root', name: 'Луковица аорты: заслонки и устья коронарных артерий', group: 'cardio',
      pos: add(AV, mul(AVn, 0.030)),
      look: add(AV, mul(sub(mul(add(line('cor_lmca')[0], line('cor_rca')[0]), 0.5), AV), 0.55)), scale: 0.004,
      desc: 'Вид в корень аорты сверху: внизу — три полулунные заслонки аортального клапана, над ними — расширения стенки (синусы аорты). В левом и правом синусах открываются устья левой и правой коронарных артерий.',
    },
    {
      // in front of and below the apex, from the left: the LAD leaves the sulcus, rounds the inferior
      // border and thins out at the apex
      id: 'cardio_tour_lad_apex', name: 'Верхушка сердца и передняя межжелудочковая ветвь', group: 'cardio',
      pos: add(APEX, [0.011, -0.003, 0.030]), look: add(APEX, [-0.009, 0.002, 0.0]), scale: 0.003,
      layers: { body: false, skeleton: false, nervous: false, muscles: false },
      desc: 'Верхушка сердца спереди и снизу; кожа, мышцы, кости и нервы скрыты. Передняя межжелудочковая ветвь выходит из борозды, огибает край сердца у верхушки и, истончаясь, уходит в толщу миокарда.',
    },
  ].map((p) => ({ ...p, pos: p.pos as V3, look: p.look as V3, group: 'cardio' as const }));
}

export const cardioModule: AnatomyModule = {
  id: 'cardio',
  name: 'Сердце и сосуды',
  build(): ModuleOutput {
    return buildCardio().out;
  },
};

