/**
 * Teleport points of the nervous module (group 'nervous').
 */
import type { Poi } from '../../types';
import { LV, IV_VIEW, THIRD_VIEW } from './ventricles';

export function nervousPois(): Poi[] {
  return [
    {
      id: 'brain_outside', name: 'Головной мозг', group: 'nervous',
      pos: [0.102, 1.726, 0.084], look: [0, 1.668, -0.012], scale: 0.02, layers: { body: false, skeleton: false, organs: false, glass: false },
      desc: 'Два полушария с извилинами и бороздами, мозжечок и ствол мозга. Кожа и череп скрыты. Подлетите к извилине поближе — на панели появится её название.',
    },
    {
      id: 'nerv_motor_cortex', name: 'Двигательная и чувствительная кора', group: 'nervous',
      pos: [0.150, 1.775, 0.020], look: [0.030, 1.712, -0.010], scale: 0.015, layers: { body: false, skeleton: false, organs: false, glass: false },
      desc: 'Центральная борозда разделяет предцентральную извилину (двигательная кора) и постцентральную (чувствительная кора). Ниже, у латеральной борозды, лежат речевые центры Брока и Вернике.',
    },
    {
      id: 'nerv_brain_top', name: 'Мозг сверху', group: 'nervous',
      // the crosshair 8 mm left of the midline: on the midline it looked down the longitudinal fissure
      // (the HUD named the callosal sulcus at its bottom), now it rests on the central sulcus
      pos: [0.010, 1.880, -0.060], look: [0.008, 1.715, -0.006], scale: 0.015, layers: { body: false, skeleton: false },
      desc: 'Продольная щель разделяет полушария; поперёк них идут центральная, предцентральная и постцентральная борозды, вдоль — верхние лобные борозды и внутритеменные борозды.',
    },
    {
      id: 'nerv_brain_base', name: 'Основание мозга', group: 'nervous',
      // 20 % closer along the same line of sight than the first placement: from there the nearest
      // nervous surface (the HUD label) was an intercostal nerve, now it is the optic chiasm
      pos: [0.040, 1.5276, 0.120], look: [0, 1.638, 0.000], scale: 0.015, layers: { body: false, skeleton: false, vessels: false, organs: false, glass: false },
      desc: 'Вид снизу и спереди: обонятельные луковицы и тракты в обонятельных бороздах, прямые и глазничные извилины, височные полюса за началом латеральной борозды, зрительные нервы и их перекрёст, гипофиз и мост.',
    },
    {
      id: 'nerv_chiasm', name: 'Перекрёст зрительных нервов', group: 'nervous',
      pos: [0.0085, 1.6330, 0.0130], look: [0, 1.6395, 0.0230], scale: 0.0011,
      desc: 'Над турецким седлом зрительные нервы обоих глаз частично перекрещиваются.',
    },
    {
      id: 'nerv_ventricles', name: 'Внутри боковых желудочков', group: 'nervous',
      pos: [0.0102, 1.6820, -0.0060], look: [LV.anterior[0][0], LV.anterior[0][1], LV.anterior[0][2]], scale: 0.0007,
      desc: 'Полости мозга, заполненные ликвором. Отсюда можно пролететь через межжелудочковое отверстие (Монро) в III желудочек и по водопроводу мозга в IV.',
    },
    {
      id: 'nerv_third_ventricle', name: 'III желудочек', group: 'nervous',
      pos: THIRD_VIEW.pos, look: THIRD_VIEW.look, scale: 0.0012,
      desc: 'Узкая щель между правым и левым таламусами. Прямо перед вами её пересекает межталамическое сращение — его можно облететь сверху, снизу и сзади. На задней стенке — надшишковидное и шишковидное углубления, под ними вход в водопровод мозга; позади вас и ниже — зрительное углубление над перекрёстом зрительных нервов и углубление воронки.',
    },
    {
      id: 'nerv_fourth_ventricle', name: 'IV желудочек', group: 'nervous',
      pos: IV_VIEW.pos, look: IV_VIEW.look, scale: 0.0006,
      desc: 'Шатровидная полость между стволом мозга и мозжечком. Перед вами её дно — ромбовидная ямка со срединной бороздой и лицевыми бугорками; от боковых углов уходят латеральные карманы к отверстиям Люшки. За спиной крыша поднимается к шатру в мозжечке.',
    },
    {
      id: 'nerv_cerebellum', name: 'Мозжечок', group: 'nervous',
      pos: [0.095, 1.595, -0.175], look: [0, 1.622, -0.060], scale: 0.012, layers: { body: false, skeleton: false, organs: false, glass: false },
      desc: 'Мозжечок с тонкими параллельными листками под затылочными долями полушарий.',
    },
    {
      id: 'nerv_spinal_cord', name: 'Спинной мозг', group: 'nervous',
      pos: [0.17, 1.27, -0.42], look: [0, 1.25, -0.095], scale: 0.03,
      layers: { body: false, skeleton: false, organs: false, vessels: false, glass: false },
      desc: 'Спинной мозг (позвоночник скрыт), корешки спинномозговых нервов и симпатические стволы.',
    },
    {
      id: 'nerv_cauda_equina', name: 'Конский хвост', group: 'nervous',
      pos: [0.11, 1.01, -0.24], look: [0, 0.98, -0.080], scale: 0.01, layers: { body: false, skeleton: false, organs: false, glass: false },
      desc: 'Корешки поясничных и крестцовых нервов ниже конца спинного мозга.',
    },
    {
      id: 'nerv_brachial_plexus', name: 'Плечевое сплетение', group: 'nervous',
      pos: [0.25, 1.52, 0.22], look: [0.095, 1.44, -0.02], scale: 0.02, layers: { body: false, organs: false, glass: false },
      desc: 'Нервы C5–Th1 сплетаются над первым ребром и дают срединный, локтевой и лучевой нервы руки.',
    },
    {
      id: 'nerv_sciatic', name: 'Седалищный нерв', group: 'nervous',
      pos: [0.32, 0.82, -0.45], look: [0.10, 0.76, -0.04], scale: 0.035, layers: { body: false, vessels: false },
      desc: 'Самый крупный нерв тела выходит из таза и спускается по задней поверхности бедра.',
    },
  ];
}
