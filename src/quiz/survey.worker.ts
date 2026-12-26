/**
 * Survey Web Worker (see survey.ts): surveys the atlas for the quizzes off the main thread (4–17 s
 * of ray tracing, App starts it ahead). It receives the compiled trees once ('load', behind the loading screen: copying
 * them stops the main thread for ≈ 0.1 s), surveys them on 'run', answers once and is terminated. Created by
 * QuizSession with
 *   new Worker(new URL('./survey.worker.ts', import.meta.url), { type: 'module' })
 */
import type { Anatomy } from '../anatomy/registry';
import type { Poi } from '../anatomy/types';
import { surveyNow, type SurveyResult } from './survey';
import { registerGridBuffers, type GridBuffer } from '../sdf/grid';
import { registerRestMapSpecs, type RestMapSpec } from '../sdf/restMap';

/**
 * grids / maps: the sampled SDF grids and the rest maps of warp nodes the trees reference by id
 * (sdf/grid.ts, sdf/restMap.ts), registered first.
 */
export type ToSurvey = {
  type: 'load'; anatomy: Pick<Anatomy, 'layers' | 'hull' | 'hullGeo' | 'lumens' | 'labels' | 'paths'>; pois: Poi[];
  grids?: GridBuffer[]; maps?: RestMapSpec[];
} | { type: 'run' };
export type FromSurvey = { type: 'done'; result: SurveyResult } | { type: 'error'; message: string };

interface WorkerScope {
  postMessage(msg: FromSurvey): void;
  onmessage: ((e: MessageEvent<ToSurvey>) => void) | null;
}
const scope = self as unknown as WorkerScope;

let load: Extract<ToSurvey, { type: 'load' }> | null = null;

scope.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'load') { load = m; return; }
  try {
    if (!load) throw new Error('no anatomy');
    registerGridBuffers(load.grids);
    registerRestMapSpecs(load.maps);
    scope.postMessage({ type: 'done', result: surveyNow(load.anatomy as Anatomy, load.pois) });
  } catch (err) {
    scope.postMessage({ type: 'error', message: String((err as Error)?.message ?? err) });
  }
};
