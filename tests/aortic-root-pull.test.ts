import { describe, expect, it } from 'vitest';
import { MODULES } from '../src/anatomy/modules';
import { buildAnatomy } from '../src/anatomy/registry';
import { evalD, evalInfo } from '../src/sdf/evalScalar';
import { aorticRoot } from '../src/render/materials';
import { DEPTH_PULL_ROOT } from '../src/render/shaderUtil';

/**
 * The vessel layer is drawn a few micrometres in front of the heart in the aortic root (shaderUtil.ts
 * VERTEX_DEPTH_PULL), where both carry the same lumen wall. The pull must be full where the heart's wall ends
 * (else single heart triangles show through the aorta) and 0 where the vessel's wall ends (else its edge shows as
 * a ring in the outflow tract) - in the space the app draws in: the scan body moves the heart by about 2 cm.
 */
describe('depth pull of the aortic root', () => {
  const A = buildAnatomy(MODULES);
  const root = aorticRoot(A)!, lumens = A.lumens!;
  const geo = (l: 'organs' | 'vessels') => { const L = A.layers[l] as { geo?: unknown; root: unknown }; return (L.geo ?? L.root) as Parameters<typeof evalD>[0]; };

  it('starts above the end of the vessel wall and is full below the end of the heart wall', () => {
    expect(root).not.toBeNull();
    const c = root.c.toArray(), n = root.n.toArray(), info = { d: 0, tid: 0, lid: 0 };
    const organs = geo('organs'), vessels = geo('vessels');
    let vesselEnd = Infinity, heartEnd = Infinity, heartFar = 0, both = 0;
    for (let k = 0; k < 4000; k++) {
      // rays from the axis of the outflow to the lumen wall
      const a = [-0.012, -0.006, 0.002, 0.006, 0.01, 0.014][k % 6];
      const o = c.map((x, i) => x + n[i] * a);
      const z = 1 - 2 * ((k * 0.618034) % 1), ph = k * 2.399963, r = Math.sqrt(1 - z * z), d = [r * Math.cos(ph), z, r * Math.sin(ph)];
      let t = 0, hit = false;
      for (let i = 0; i < 90 && t < 0.022; i++) {
        const m = -evalD(lumens, o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t);
        if (m < 3e-6) { hit = true; break; }
        t += m * 0.7;
      }
      if (!hit) continue;
      const p = o.map((x, i) => x + d[i] * t), q = p.map((x, i) => x - c[i]);
      const h = q[0] * n[0] + q[1] * n[1] + q[2] * n[2], dist = Math.hypot(...q);
      evalInfo(lumens, p[0], p[1], p[2], info, true);
      const label = A.labels[info.lid]?.key;
      const heart = evalD(organs, p[0], p[1], p[2]) < 3e-5, vessel = evalD(vessels, p[0], p[1], p[2]) < 3e-5;
      if (heart && !vessel) vesselEnd = Math.min(vesselEnd, -h);
      if (vessel && !heart) heartEnd = Math.min(heartEnd, h);
      if (heart && vessel) { both++; if (label === 'cardio_aortic_root' && h > 0) heartFar = Math.max(heartFar, dist); }
    }
    expect(both).toBeGreaterThan(800);
    // heights along the axis: the vessel wall is whole above -vesselEnd, the heart wall below heartEnd
    expect(DEPTH_PULL_ROOT.h[0]).toBeGreaterThan(-vesselEnd);
    expect(DEPTH_PULL_ROOT.h[1]).toBeGreaterThan(DEPTH_PULL_ROOT.h[0]);
    expect(DEPTH_PULL_ROOT.h[1]).toBeLessThan(heartEnd);
    // below the valve the vessel is drawn behind the heart (its end shone through the cusps as pale scraps): in full
    // wherever it ends (all round the ring, not only where it reaches deepest), and no more where the pull begins
    expect(DEPTH_PULL_ROOT.back[0]).toBeGreaterThanOrEqual(-vesselEnd);
    expect(DEPTH_PULL_ROOT.back[1]).toBeGreaterThan(DEPTH_PULL_ROOT.back[0]);
    expect(DEPTH_PULL_ROOT.back[1]).toBeLessThan(DEPTH_PULL_ROOT.h[0]);
    expect(heartFar).toBeLessThan(DEPTH_PULL_ROOT.r[0] + 0.0005);
  }, 30_000); // seconds of ray marching: slow when the whole suite runs in parallel
});
