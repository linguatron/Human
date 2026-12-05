import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { QueryCuller } from '../src/meshing/occlusionQuery';
import type { ChunkMesh } from '../src/meshing/chunkMesh';

// Animated anatomy (physiology): occlusion-query boxes grow by the displacement bounds, so that no
// displaced chunk is culled wrongly (QueryCuller.test `pad` / `occluders`).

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

describe('occlusion queries with animated anatomy', () => {
  const cam = new THREE.PerspectiveCamera(70, 4 / 3, 0.001, 50);
  cam.position.set(0, 0, 0);
  cam.lookAt(0, 0, -1);
  cam.updateMatrixWorld();
  const frustum = new THREE.Frustum().setFromProjectionMatrix(
    new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));

  it('the query box grows by the chunk\'s own displacement; occluders moving near the camera stop the culling', () => {
    const sizes: number[][] = [];
    const { gl, renderer } = mockGl((_m, s) => { sizes.push(s); return false; });
    const qc = new QueryCuller();
    const far = chunk([-0.005, -0.005, -0.1]);
    const pos = new THREE.Vector3();
    let f = 0;
    const boxes: THREE.Box3[] = [];
    const frame = (pad: number, occ: ((b: THREE.Box3) => number) | null) => {
      qc.beginFrame(++f, pos, 0.002, 0.01);
      const r = qc.test(far, frustum, 0.0004, pad, occ);
      (qc.hook.onAfterRender as unknown as (r: THREE.WebGLRenderer, s: unknown, c: THREE.Camera) => void)(renderer, null, cam);
      qc.endFrame();
      gl.deliver();
      return r;
    };
    // still animation off: the box is the chunk's (1 cm) grown by a cell and the angular margin
    frame(0, null);
    for (let i = 0; i < 9; i++) frame(0, null);
    const plain = sizes.at(-1)![0];
    // its own surface moves by up to 2 mm: the box grows by that on every side
    for (let i = 0; i < 9; i++) frame(0.002, null);
    // (the margin of the camera distance shrinks a little: the grown box is 2 mm nearer)
    expect(Math.abs(sizes.at(-1)![0] - (plain + 0.004))).toBeLessThan(1e-4);
    // occluders between the camera and the chunk move by 0.1 mm at ≥ 1 cm (the nearest wall):
    // + 0.01 rad of the distance; the occluder bound is asked for the box spanning camera and chunk
    for (let i = 0; i < 9; i++) frame(0.002, (b) => { boxes.push(b.clone()); return 0.0001; });
    const span = boxes.at(-1)!;
    expect(span.containsPoint(pos)).toBe(true);
    expect(span.min.z).toBeLessThanOrEqual(-0.1);
    expect(sizes.at(-1)![0]).toBeGreaterThan(plain + 0.004 + 0.009 * 2 * 0.01);
    // hidden in every batch: culled
    let culled = false;
    for (let i = 0; i < 24 && !culled; i++) culled = !frame(0.002, () => 0.0001);
    expect(culled).toBe(true);
    // occluders moving by 1 cm at 1 cm from the camera: nothing can be ruled out — always drawn
    for (let i = 0; i < 24; i++) expect(frame(0.002, () => 0.01)).toBe(true);
    qc.dispose();
  });
});
