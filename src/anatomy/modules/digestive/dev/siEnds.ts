/**
 * DEV TOOL (not imported by the app): the pinned ends of the jejunum/ileum centreline, shared by
 * growSI.ts and laySI.ts. Their first/last few millimetres are hand-placed exits out of the duodenum
 * and into the cecum (exempt from the clearance field: there the tube joins those lumens).
 */
import type { V3 } from '../../../../sdf/types';

/** Exit from the duodenojejunal flexure: down and forward, under the transverse colon. */
export const SI_START: V3[] = [
  [0.033, 1.027, 0.017], [0.0332, 1.02361, 0.01911], [0.03351, 1.0201, 0.021], [0.03368, 1.01669, 0.0231],
  [0.0337, 1.01331, 0.02523], [0.03368, 1.00986, 0.02726], [0.03362, 1.00639, 0.02924], [0.03347, 1.00293, 0.03125],
  [0.03337, 0.99949, 0.0333],
];
/** Terminal ileum: enters the cecum from medially, through the gap between cecum and iliac vessels. */
export const SI_END: V3[] = [
  [-0.04785, 0.97844, 0.02679], [-0.04979, 0.97721, 0.02351], [-0.05192, 0.97616, 0.0203],
  [-0.05427, 0.97544, 0.01714], [-0.05681, 0.97504, 0.01407], [-0.05948, 0.97478, 0.01111], [-0.0625, 0.9745, 0.0085],
];
