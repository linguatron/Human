/**
 * The default test mode (vite.config.ts setupFiles; HUMAN_SKIN=procedural turns it off): every buildAnatomy() of the test files builds in
 * the scan space (anatomy/registry.ts ScanSpace; plan R2) — the scanned hull grid as the outer hull, the
 * atlas anatomy through the fitted rest map, the anatomy's POIs and paths, the built-in POIs, the tours'
 * own points and the physiology field mapped to S (physio/field.ts setRestMap). Assets (in git):
 * HUMAN_SKIN_GRID (default public/skin/scan_hull.bin) and HUMAN_SKIN_MAP (default public/skin/restmap.bin).
 *
 *   HUMAN_SKIN=procedural npx vitest run tests/airway.test.ts …   (the procedural atlas)
 */
import { resolve } from 'node:path';
import { loadGridFile } from '../../tools/grid/node';
import { loadRestMapFile } from '../../tools/restmap/node';
import { setDefaultScanSpace } from '../../src/anatomy/registry';
import { BUILTIN_POIS } from '../../src/data/pois';
import { TOURS } from '../../src/data/tours';
import { mapAppToScan, scanSpaceOf, SCAN_GRID_ID, SCAN_MAP_ID } from '../../src/app/scanSpace';
import { setRestMap } from '../../src/physio/field';
import { getRestMap } from '../../src/sdf/restMap';

if (process.env.HUMAN_SKIN !== 'procedural') {
  const root = resolve(__dirname, '../..');
  loadGridFile(process.env.HUMAN_SKIN_GRID ?? resolve(root, 'public/skin/scan_hull.bin'), SCAN_GRID_ID);
  loadRestMapFile(SCAN_MAP_ID, process.env.HUMAN_SKIN_MAP ?? resolve(root, 'public/skin/restmap.bin'));
  const space = scanSpaceOf();
  setDefaultScanSpace(space);
  const mapped = mapAppToScan(space, BUILTIN_POIS, TOURS);
  // the physiology field through the rest map (as App does)
  setRestMap(getRestMap(SCAN_MAP_ID));
  BUILTIN_POIS.splice(0, BUILTIN_POIS.length, ...mapped);
}
