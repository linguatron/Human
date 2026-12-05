/**
 * Default muscle-fibre directions by tissue (compile.ts CompileOptions.fiberDefaults): leaves outside
 * every fiber() subtree whose tissue has an entry get it. Only for tissues that belong to a single
 * organ whose fibre architecture follows a simple rule (the modules themselves stay untouched):
 *
 *  - myocardium: a helix around the heart's long axis (HEART.center → apex). The subepicardial fibres
 *    run as a left-handed helix ≈ 60° from the circumferential direction (base → apex, obliquely across
 *    the sternocostal surface towards the vortex at the apex), the subendocardial ones as a
 *    right-handed helix (+60°: surfaces facing the axis, e.g. the inner walls). Papillary muscles and
 *    the moderator band run along their own axis.
 *  - diaphragm: radial, from the central tendon out to the costal, sternal and lumbar origins.
 */
import type { FiberSpec, Prim, V3 } from './types';
import { HEART, LUNGS } from '../anatomy/landmarks';

/** A tissue's default fibre: a spec, or a rule per leaf (label key: the leaf's resolved label). */
export type TissueFiber = FiberSpec | ((leaf: Prim, label: string | undefined) => FiberSpec | undefined);

const DEG = Math.PI / 180;
const heartAxis: V3 = [HEART.apex[0] - HEART.center[0], HEART.apex[1] - HEART.center[1], HEART.apex[2] - HEART.center[2]];
const MYOCARDIUM: FiberSpec = { ring: HEART.center, axis: heartAxis, tilt: -60 * DEG, tiltIn: 60 * DEG, radius: 0.035 };
/** Centre of the central tendon (respiratory/thorax.ts DOMES.tendon: x 0.020, z 0.040, top at centralTendonY). */
const TENDON: V3 = [0.020, LUNGS.centralTendonY - 0.002, 0.040];
/** Fibres radiate in every direction around the vertical: the chart's pole is straight up. */
const DIAPHRAGM: FiberSpec = { fan: TENDON, axis: [0, 1, 0], radius: 0.08 };

export const TISSUE_FIBERS: Record<string, TissueFiber> = {
  myocardium: (_leaf, label) => (label === 'cardio_papillary' || label === 'cardio_moderator_band' ? 'each' : MYOCARDIUM),
  diaphragm: DIAPHRAGM,
};
