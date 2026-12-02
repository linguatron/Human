/**
 * Teleport points of the nervous module (group 'nervous').
 */
import type { Poi } from '../../types';
import { LV, FOURTH } from './ventricles';

export function nervousPois(): Poi[] {
  return [
    {
      id: 'brain_outside', name: 'Головной мозг', group: 'nervous',
      pos: [0.135, 1.745, 0.115], look: [0, 1.668, -0.012], scale: 0.02, layers: { body: false, skeleton: false },
      desc: 'Два полушария с извилинами и бороздами, мозжечок и ствол мозга. Кожа и череп скрыты.',
    },
    {
      id: 'nerv_brain_base', name: 'Основание мозга', group: 'nervous',
      pos: [0.095, 1.500, -0.150], look: [0, 1.632, 0.008], scale: 0.015, layers: { body: false, skeleton: false, vessels: false },
      desc: 'Снизу видны обонятельные луковицы, зрительные нервы и их перекрёст, гипофиз, мост и продолговатый мозг.',
    },
    {
      id: 'nerv_chiasm', name: 'Перекрёст зрительных нервов', group: 'nervous',
      pos: [0.0085, 1.6315, 0.0205], look: [0, 1.6360, 0.0300], scale: 0.0011,
      desc: 'Над турецким седлом зрительные нервы обоих глаз частично перекрещиваются.',
    },
    {
      id: 'nerv_ventricles', name: 'Внутри боковых желудочков', group: 'nervous',
      pos: [0.0102, 1.6955, -0.0070], look: [LV.anterior[0][0], LV.anterior[0][1], LV.anterior[0][2]], scale: 0.0007,
      desc: 'Полости мозга, заполненные ликвором. Отсюда можно пролететь через межжелудочковое отверстие (Монро) в III желудочек и по водопроводу мозга в IV.',
    },
    {
      id: 'nerv_fourth_ventricle', name: 'IV желудочек', group: 'nervous',
      pos: [FOURTH[0] + 0.0035, FOURTH[1] - 0.0010, FOURTH[2]], look: [0, 1.6290, -0.0345], scale: 0.0005,
      desc: 'Шатровидная полость между стволом мозга и мозжечком.',
    },
    {
      id: 'nerv_cerebellum', name: 'Мозжечок', group: 'nervous',
      pos: [0.095, 1.595, -0.175], look: [0, 1.622, -0.060], scale: 0.012, layers: { body: false, skeleton: false },
      desc: 'Мозжечок с тонкими параллельными листками под затылочными долями полушарий.',
    },
    {
      id: 'nerv_spinal_cord', name: 'Спинной мозг', group: 'nervous',
      pos: [0.17, 1.27, -0.42], look: [0, 1.25, -0.095], scale: 0.03,
      layers: { body: false, skeleton: false, organs: false, vessels: false },
      desc: 'Спинной мозг (позвоночник скрыт), корешки спинномозговых нервов и симпатические стволы.',
    },
    {
      id: 'nerv_cauda_equina', name: 'Конский хвост', group: 'nervous',
      pos: [0.11, 1.01, -0.24], look: [0, 0.98, -0.080], scale: 0.01, layers: { body: false, skeleton: false, organs: false },
      desc: 'Корешки поясничных и крестцовых нервов ниже конца спинного мозга.',
    },
    {
      id: 'nerv_brachial_plexus', name: 'Плечевое сплетение', group: 'nervous',
      pos: [0.25, 1.52, 0.22], look: [0.095, 1.44, -0.02], scale: 0.02, layers: { body: false, organs: false },
      desc: 'Нервы C5–Th1 сплетаются над первым ребром и дают срединный, локтевой и лучевой нервы руки.',
    },
    {
      id: 'nerv_sciatic', name: 'Седалищный нерв', group: 'nervous',
      pos: [0.32, 0.82, -0.45], look: [0.10, 0.76, -0.04], scale: 0.035, layers: { body: false, vessels: false },
      desc: 'Самый крупный нерв тела выходит из таза и спускается по задней поверхности бедра.',
    },
  ];
}
