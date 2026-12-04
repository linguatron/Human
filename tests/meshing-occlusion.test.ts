import { describe, it, expect } from 'vitest';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import type { Box, CNode, SdfNode, V3 } from '../src/sdf/types';
import { Cavities, ContactSearch } from '../src/meshing/occlusion';
import * as THREE from 'three';
import { QueryCuller, insideFrustum, queryBoxVertices } from '../src/meshing/occlusionQuery';
import type { ChunkMesh } from '../src/meshing/chunkMesh';

const C = (n: SdfNode): CNode => compile(n, { tissue: () => 0, label: () => 0 });
const CLAMP: Box = [-1, -1, -1, 1, 1, 1];

/**
 * Body: a 10 cm ball. Lumen A: an L-shaped tube (up the y axis, then along +x) whose horizontal leg
 * leaves the ball (an opening). B: a small chamber at the corner of the L (a portal with A).
 * C: a closed cavity of another component.
 */
function scene() {
  const hull = C(S.sphere([0, 0, 0], 0.1));
  const A = C(S.union(
    S.capsule([0, -0.06, 0], [0, 0.05, 0], 0.006),
    S.capsule([0, 0.05, 0], [0.12, 0.05, 0], 0.006),
  ));
  const B = C(S.sphere([-0.012, 0.05, 0], 0.009));
  const Cc = C(S.sphere([0, -0.05, 0.05], 0.01));
  const cav = new Cavities(hull, [A, B, Cc], [0, 0, 1], CLAMP);
  for (let i = 0; i < 10000 && !cav.prepare(performance.now() + 5); i++);
  return cav;
}

describe('occlusion: cavities seen from the camera', () => {
  const cav = scene();

  it('finds openings and portals by subdivision', () => {
    expect(cav.ready).toBe(true);
    const oa = cav.opening(0)!;
    expect(oa.length).toBeGreaterThan(0);
    // opening points lie in the horizontal leg, outside the ball
    for (const p of oa) {
      expect(Math.hypot(p[0], p[1], p[2])).toBeGreaterThan(0.1);
      expect(Math.abs(p[1] - 0.05)).toBeLessThan(0.007);
    }
    expect(cav.opening(1)).toEqual([]);
    expect(cav.opening(2)).toEqual([]);
    expect(cav.isOpen(0)).toBe(true);
    expect(cav.isOpen(1)).toBe(false);
    const ab = cav.portal(0, 1)!;
    expect(ab.length).toBeGreaterThan(0);
    for (const p of ab) expect(Math.hypot(p[0] + 0.012, p[1] - 0.05, p[2])).toBeLessThan(0.0095);
    expect(cav.portal(0, 2)).toEqual([]);
    // the outside sees into the open component only
    expect(cav.openSystems()).toEqual([0, 1]);
  });

  it('line of sight: the corner chamber is visible from the vertical leg, the opening is not', () => {
    const v = cav.fromLumen([0, -0.05, 0], [0], 0.0004, 0.001);
    expect(v.systems).toEqual([0, 1]);
    expect(v.outside).toBe(false);
    // in the horizontal leg the opening is in sight
    const w = cav.fromLumen([0.06, 0.05, 0], [0], 0.0004, 0.001);
    expect(w.outside).toBe(true);
    // the closed cavity of the other component is never visible from A
    expect(w.systems).not.toContain(2);
    // from inside the chamber: A through the portal, not the opening around the corner
    const b = cav.fromLumen([-0.014, 0.05, 0], [1], 0.0004, 0.001);
    expect(b.systems).toEqual([0, 1]);
    expect(b.outside).toBe(true); // straight along the horizontal leg
    const c = cav.fromLumen([0, -0.05, 0.05], [2], 0.0004, 0.001);
    expect(c).toEqual({ systems: [2], outside: false });
  });

  it('sight test: blocked by a wall, free inside the lumen', () => {
    const field = C(S.union(
      S.capsule([0, -0.06, 0], [0, 0.05, 0], 0.006),
      S.capsule([0, 0.05, 0], [0.12, 0.05, 0], 0.006),
    ));
    const p: V3 = [0, 0.04, 0], q: V3 = [0.05, 0.05, 0], r: V3 = [0, -0.05, 0];
    expect(cav.sight(r, p, 0.0004, field)).toBe(true);
    expect(cav.sight(r, q, 0.0004, field)).toBe(false);
  });

  it('contact search: resumable, undecided beyond its budget', () => {
    const x = C(S.sphere([0.3, 0.2, 0.1], 0.02));
    const s = new ContactSearch(x, [0, 0, 0, 0.5, 0.5, 0.5], CLAMP);
    let slices = 0;
    while (!s.run(performance.now() - 1)) slices++;
    expect(slices).toBeGreaterThan(0);
    expect(s.result!.length).toBeGreaterThan(0);
    for (const p of s.result!) expect(Math.hypot(p[0] - 0.3, p[1] - 0.2, p[2] - 0.1)).toBeLessThan(0.021);
    const none = new ContactSearch(x, [-0.5, -0.5, -0.5, -0.2, -0.2, -0.2], CLAMP);
    none.run();
    expect(none.result).toEqual([]);
  });
});

/**
 * A WebGL2 stand-in for the occlusion queries: records draws, answers each query with
 * `answer(box)` (true = some sample passed) once `available` is set.
 */
function mockGl(answer: (min: number[], size: number[]) => boolean) {
  let qid = 0;
  const results = new Map<object, { any: boolean; ready: boolean }>();
  let cur: object | null = null;
  const u = { min: [0, 0, 0], size: [0, 0, 0] };
  const gl = {
    QUERY_RESULT_AVAILABLE: 1, QUERY_RESULT: 2, ANY_SAMPLES_PASSED_CONSERVATIVE: 3, VERTEX_SHADER: 4, FRAGMENT_SHADER: 5,
    LINK_STATUS: 6, ARRAY_BUFFER: 7, ELEMENT_ARRAY_BUFFER: 8, STATIC_DRAW: 9, FLOAT: 10, TRIANGLES: 11, UNSIGNED_BYTE: 12,
    DEPTH_TEST: 13, LEQUAL: 14, BLEND: 15, CULL_FACE: 16, POLYGON_OFFSET_FILL: 17, SAMPLE_ALPHA_TO_COVERAGE: 18,
    issued: 0,
    createQuery: () => ({ id: ++qid }),
    deleteQuery: () => {},
    beginQuery: (_t: number, q: object) => { cur = q; },
    endQuery: () => { cur = null; },
    drawArrays: () => { gl.issued++; results.set(cur!, { any: answer([...u.min], [...u.size]), ready: false }); },
    getQueryParameter: (q: object, p: number) => {
      const r = results.get(q)!;
      return p === 1 ? r.ready : r.any ? 1 : 0;
    },
    /** Make every issued query's result available (the next frame). */
    deliver: () => { for (const r of results.values()) r.ready = true; },
    uniform3f: (loc: string, x: number, y: number, z: number) => { (loc === 'uMin' ? u.min : u.size).splice(0, 3, x, y, z); },
    getUniformLocation: (_p: unknown, name: string) => name,
    createShader: () => ({}), shaderSource: () => {}, compileShader: () => {}, deleteShader: () => {},
    createProgram: () => ({}), attachShader: () => {}, bindAttribLocation: () => {}, linkProgram: () => {},
    getProgramParameter: () => true, getProgramInfoLog: () => '', deleteProgram: () => {}, useProgram: () => {},
    createVertexArray: () => ({}), bindVertexArray: () => {}, deleteVertexArray: () => {}, createBuffer: () => ({}),
    bindBuffer: () => {}, bufferData: () => {}, enableVertexAttribArray: () => {}, vertexAttribPointer: () => {},
    uniformMatrix4fv: () => {}, uniform1f: () => {}, colorMask: () => {}, depthMask: () => {}, enable: () => {},
    disable: () => {}, depthFunc: () => {}, cullFace: () => {}, frontFace: () => {},
  };
  const renderer = { getContext: () => gl, resetState: () => {} } as unknown as THREE.WebGLRenderer;
  return { gl, renderer };
}

/** A fake chunk: a 1 cm box of `tris` triangles at `min`. */
function chunk(min: [number, number, number], tris = 2000): ChunkMesh {
  const g = new THREE.BufferGeometry();
  g.boundingBox = new THREE.Box3(new THREE.Vector3(0, 0, 0), new THREE.Vector3(0.01, 0.01, 0.01));
  const mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial());
  mesh.position.set(min[0], min[1], min[2]);
  return { mesh, geometry: g, triangles: tris } as unknown as ChunkMesh;
}

describe('occlusion queries: chunks hidden behind the drawn depth are not drawn', () => {
  const cam = new THREE.PerspectiveCamera(70, 4 / 3, 0.001, 50);
  cam.position.set(0, 0, 0);
  cam.lookAt(0, 0, -1);
  cam.updateMatrixWorld();
  const frustum = new THREE.Frustum().setFromProjectionMatrix(
    new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));

  it('insideFrustum: whole boxes only', () => {
    const b = (x: number, z: number, s = 0.01) => new THREE.Box3(new THREE.Vector3(x, 0, z), new THREE.Vector3(x + s, s, z + s));
    expect(insideFrustum(frustum, b(0, -0.1))).toBe(true);
    expect(insideFrustum(frustum, b(0, 0.1))).toBe(false); // behind
    expect(insideFrustum(frustum, b(-0.005, -0.0005))).toBe(false); // through the near plane
    expect(insideFrustum(frustum, b(0.08, -0.1, 0.05))).toBe(false); // across the right edge
  });

  it('query box: sub-quads tile the faces, wind outwards, and are never drawn behind the true surface', () => {
    const v = queryBoxVertices(4);
    const F = 11, n = v.length / F;
    expect(n).toBe(6 * 16 * 6);
    const at = (i: number) => {
      const o = v.subarray(i * F, i * F + 3), du = v.subarray(i * F + 3, i * F + 6), dv = v.subarray(i * F + 6, i * F + 9);
      const cu = v[i * F + 9], cv = v[i * F + 10];
      return { o: [...o], du: [...du], dv: [...dv], p: [0, 1, 2].map((k) => o[k] + cu * du[k] + cv * dv[k]) };
    };
    const sub = (a: number[], b: number[]) => a.map((x, k) => x - b[k]);
    const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let area = 0;
    // a camera-relative view-projection looking at the unit box from outside, slightly rotated
    const c = new THREE.PerspectiveCamera(70, 4 / 3, 0.001, 50);
    c.position.set(-0.7, 1.9, 2.3);
    c.lookAt(0.4, 0.6, 0.5);
    c.updateMatrixWorld();
    const vp = new THREE.Matrix4().multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse).elements;
    const w = (p: number[]) => vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
    const wr = [vp[3], vp[7], vp[11]];
    for (let t = 0; t < n; t += 3) {
      const a = at(t), b = at(t + 1), d = at(t + 2);
      const nrm = cross(sub(b.p, a.p), sub(d.p, a.p));
      area += Math.hypot(...nrm) / 2;
      // counter-clockwise seen from outside: the triangle normal points away from the box centre
      const ctr = [0, 1, 2].map((k) => (a.p[k] + b.p[k] + d.p[k]) / 3 - 0.5);
      expect(dot(nrm, ctr)).toBeGreaterThan(0);
      expect(dot(nrm, cross(a.du, a.dv))).toBeGreaterThan(0);
      // the depth of the vertex's sub-quad (as in the VS) is ≤ the view depth of every point of it
      const wMin = w(a.o) + Math.min(dot(wr, a.du), 0) + Math.min(dot(wr, a.dv), 0);
      for (const [s1, s2] of [[0, 0], [1, 0], [0, 1], [1, 1], [0.3, 0.7]]) {
        const q = [0, 1, 2].map((k) => a.o[k] + s1 * a.du[k] + s2 * a.dv[k]);
        expect(w(q)).toBeGreaterThanOrEqual(wMin - 1e-12);
      }
    }
    expect(area).toBeCloseTo(6, 9); // the 6 unit faces, no overlap
  });

  it('culls after two hidden results, draws again the frame a visible result arrives; motion grows boxes', () => {
    let hidden = true;
    const { gl, renderer } = mockGl(() => !hidden);
    const qc = new QueryCuller();
    const far = chunk([-0.005, -0.005, -0.1]);
    const small = chunk([0.02, -0.005, -0.1], 100);
    const pos = new THREE.Vector3();
    let f = 0;
    const frame = (move = 0) => {
      pos.z -= move;
      qc.beginFrame(++f, pos, 0.002, 0.01);
      const r = { far: qc.test(far, frustum, 0.0004), small: qc.test(small, frustum, 0.0004) };
      (qc.hook.onAfterRender as unknown as (r: THREE.WebGLRenderer, s: unknown, c: THREE.Camera) => void)(renderer, null, cam);
      qc.endFrame();
      gl.deliver();
      return r;
    };
    /** Frames until the far chunk is culled (or `max`). */
    const untilCulled = (max: number): number => {
      let n = 0;
      while (n < max && frame().far) n++;
      return n;
    };
    // no context seen yet: everything drawn
    expect(frame().far).toBe(true); // frame 1 (a batch frame)
    expect(qc.active).toBe(true);
    // standing still: batches every 8 frames; the chunk is queried in the batches of frames 9 and
    // 17, two hidden results: culled from frame 18 on
    const seen: boolean[] = [];
    for (let i = 0; i < 17; i++) seen.push(frame().far);
    expect(seen.indexOf(false)).toBe(16);
    expect(seen.slice(16).every((d) => !d)).toBe(true);
    expect(frame().small).toBe(true); // small chunks are never queried
    expect(qc.stats.culled).toBe(1);
    expect(gl.issued).toBe(2); // one query per batch, none for the small chunk
    // the box shows: drawn again as soon as the next batch's result arrives
    hidden = false;
    let late = 0;
    while (!frame().far && late < 20) late++;
    expect(late).toBeLessThanOrEqual(8);
    // hidden again, standing still: culled again within two batches
    hidden = true;
    expect(untilCulled(20)).toBeLessThan(20);
    // the camera now moves fast close to a wall: grown boxes, results of boxes grown for
    // standing still no longer count
    expect(frame(0.002).far).toBe(true);
    // once it slows down, culled again
    expect(untilCulled(60)).toBeLessThan(60);
    // a camera jump forgets everything
    pos.set(0, 0, 0.5);
    expect(frame().far).toBe(true);
    // disabled: everything drawn
    qc.enabled = false;
    expect(frame().far).toBe(true);
    qc.dispose();
  });

  it('transparent chunks are culled like opaque ones when the opaque depth hides them', () => {
    let hidden = true;
    const { gl, renderer } = mockGl(() => !hidden);
    const qc = new QueryCuller();
    const glassy = chunk([-0.005, -0.005, -0.1]);
    (glassy.mesh.material as THREE.Material).transparent = true;
    const pos = new THREE.Vector3();
    let f = 0;
    const frame = () => {
      qc.beginFrame(++f, pos, 0.002, 0.01);
      const r = qc.test(glassy, frustum, 0.0004);
      (qc.hook.onAfterRender as unknown as (r: THREE.WebGLRenderer, s: unknown, c: THREE.Camera) => void)(renderer, null, cam);
      gl.deliver();
      return r;
    };
    const seen: boolean[] = [];
    for (let i = 0; i < 20; i++) seen.push(frame());
    expect(seen.includes(false)).toBe(true);
    expect(gl.issued).toBeGreaterThan(0);
    hidden = false;
    let late = 0;
    while (!frame() && late < 20) late++;
    expect(late).toBeLessThanOrEqual(8);
    qc.dispose();
  });

  it('only boxes entirely in view are culled; leaving the view forgets the result', () => {
    const { gl, renderer } = mockGl(() => false);
    const qc = new QueryCuller();
    const edge = chunk([0.085, -0.005, -0.1]); // straddles the right edge of the view
    const inside = chunk([-0.005, -0.005, -0.1]);
    const pos = new THREE.Vector3();
    let f = 0;
    const frame = (fr = frustum) => {
      qc.beginFrame(++f, pos, 0.002, 0.01);
      const r = { edge: qc.test(edge, fr, 0.0004), inside: qc.test(inside, fr, 0.0004) };
      (qc.hook.onAfterRender as unknown as (r: THREE.WebGLRenderer, s: unknown, c: THREE.Camera) => void)(renderer, null, cam);
      gl.deliver();
      return r;
    };
    for (let i = 0; i < 19; i++) frame();
    expect(frame()).toEqual({ edge: true, inside: false });
    // turned away (empty frustum) and back: no stale result applies
    const away = new THREE.Frustum().setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(
      cam.projectionMatrix, new THREE.Matrix4().makeRotationY(Math.PI).multiply(cam.matrixWorldInverse)));
    frame(away);
    expect(frame().inside).toBe(true);
    qc.dispose();
  });
});
