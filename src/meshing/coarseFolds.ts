/**
 * Folds of the brain for a mesh of a given cell size: a copy of the tree whose 'gyri' and 'folia'
 * displacements know the cell (sdf/gyri.ts). A groove narrower than about two cells falls between the grid
 * samples: its floor broke into sawteeth and the leaves of the cerebellum into rows of beads. The floor of a
 * sulcus rises to where the sulcus is wide enough, and too fine leaves fade out. Both only ever carve less
 * than at full detail, so every bound of the tree stays valid. The materials keep the full sulci (the floor of
 * a shallow coarse sulcus is as dark as the real one) and lose the fine leaves with the geometry.
 */
import type { CNode, COp } from '../sdf/types';
import { isCPrim } from '../sdf/types';
import { FOLDS_FULL } from '../sdf/gyri';

export function coarseFolds(root: CNode, cell: number, material = false): CNode {
  if (cell <= FOLDS_FULL) return root;
  const rec = (n: CNode): CNode => {
    if (isCPrim(n)) return n;
    const o = n as COp;
    switch (o.op) {
      case 'union': case 'inter': {
        const ch = o.ch.map(rec);
        return ch.every((c, i) => c === o.ch[i]) ? o : { ...o, ch };
      }
      case 'sub': {
        const a = rec(o.a), b = rec(o.b);
        return a === o.a && b === o.b ? o : { ...o, a, b };
      }
      case 'disp': {
        const ch = rec(o.ch);
        if (o.fn === 'folia' || (o.fn === 'gyri' && !material)) return { ...o, ch, axis: [cell, 0, 0] };
        return ch === o.ch ? o : { ...o, ch };
      }
      default: {
        const ch = rec(o.ch);
        return ch === o.ch ? o : ({ ...o, ch } as CNode);
      }
    }
  };
  return rec(root);
}
