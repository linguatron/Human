/**
 * Back-face culling of the opaque chunk layers (draw side of the LOD, docs/ARCHITECTURE.md §5.1).
 *
 * Every chunk surface is closed (Surface Nets on the sign of an SDF, LOD seams covered by skirts) and
 * its faces wind outwards. While the camera is outside every solid — in a lumen, outside the body, in
 * the body cavity between the organs — each back face therefore lies behind a front face of the same
 * surface: drawing it costs rasterisation (≈ half of all triangles in view) and never shows. Inside a
 * solid (flying through walls with collisions off, or with the near plane grazing a wall) the back
 * faces are the visible "cut flesh" (render/tissueShader.ts tints them), so the layers go back to
 * DoubleSide. Transparent materials (the X-ray skin, the glass membranes) always draw both faces.
 *
 * The materials are shared by every chunk mesh of a layer (render/materials.ts); switching `side`
 * selects the FrontSide / DoubleSide program variant of the same tissue shader (compiled once each,
 * then cached by three.js). Front faces shade identically in both variants.
 */
import * as THREE from 'three';
import type { LayerId } from '../anatomy/types';

/** Layers that may cull back faces (all solid ones; glass membranes are seen from both sides). */
export const CULLABLE: readonly LayerId[] = ['body', 'skeleton', 'organs', 'vessels', 'nervous', 'muscles', 'gut'];

/**
 * … but this one goes on drawing them: a sulcus of the brain is shallower in a coarser mesh by several of its cells, so
 * where two levels meet the skirts do not reach its floor; there the back face (tinted as dark flesh) closes the hole.
 */
const KEEP_BACK: LayerId = 'nervous';

/**
 * The camera keeps at least this many observer sizes of free space around it for culling: the near
 * plane (0.02 × size, App.frame) must not cut into a wall, whose inside would then show through.
 */
export const CULL_MARGIN = 0.1;

/** Side a layer material should use: FrontSide when culling and opaque, otherwise DoubleSide. */
export function sideFor(material: THREE.Material, cull: boolean): THREE.Side {
  return cull && !material.transparent ? THREE.FrontSide : THREE.DoubleSide;
}

/**
 * Apply back-face culling to the layer materials (returns the number of materials switched; a switch
 * costs a program lookup on the next draw, and a compile the first time a variant is used).
 */
export function setBackfaceCulling(layers: Partial<Record<LayerId, THREE.Material>>, cull: boolean): number {
  let n = 0;
  for (const id of CULLABLE) {
    const m = layers[id];
    if (!m) continue;
    const side = sideFor(m, cull && id !== KEEP_BACK);
    if (m.side === side) continue;
    m.side = side;
    m.needsUpdate = true;
    n++;
  }
  return n;
}
