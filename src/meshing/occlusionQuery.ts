/**
 * Hardware occlusion culling of chunk meshes (draw side of the LOD, docs/ARCHITECTURE.md §5.1).
 *
 * Inside the body most chunks in the view frustum are hidden behind the walls around the camera
 * (the rest of the head seen from the ear canal, intestinal loops behind the next fold, bones
 * behind a lumen wall): measured 30–65 % of the triangles in the frustum at the inside points of
 * interest. The occlusion model (occlusion.ts) and the line of sight (sight.ts) are conservative
 * by design and only hold such chunks coarse; this pass removes them from the draw:
 *
 *  - After the opaque chunks of a frame are drawn (a hook object drawn right after them in three.js's
 *    opaque list — before the other opaque objects such as the micro-structures, whose depth must not
 *    hide anything: they come and go while the camera stands — and before the transparent glass and
 *    its depth prepass), the dilated bounding box of every
 *    candidate chunk is drawn into an ANY_SAMPLES_PASSED_CONSERVATIVE query against that depth buffer
 *    (no colour / depth writes, front faces at a conservative per-vertex depth: see VS).
 *  - The queries go out in batches (each candidate once per batch), every QUERY_EVERY frames while
 *    the camera moves and every QUERY_EVERY_STILL frames while it stands (nothing hides anything
 *    new then, but for LOD swaps). On ANGLE / Metal a frame that issues occlusion queries measures
 *    ≈ 5 ms longer in about half the cases with EXT_disjoint_timer_query, while its true latency
 *    (timed with a pixel read-back) does not change: rare query frames keep such measurements, and
 *    the CPU cost of the queries, low.
 *  - A chunk whose last QUERY_HIDDEN_RUN results all came back "no sample passed" — and that stayed
 *    in the frustum since the oldest of them was issued — is not drawn while the newest of those
 *    results is at most the batch interval + AGE_SLACK frames old. Results arrive a frame or two late; a culled chunk is
 *    queried in every batch, so it is drawn again as soon as its box result comes back visible.
 *  - The box is grown by GROW_CELLS mesh cells plus GROW_ANGLE radians of its distance (a few dozen
 *    pixels): the box shows up well before the geometry inside it when the camera moves, which
 *    covers the result latency. A chunk entering the frustum (turning) has no fresh result and is
 *    drawn; a camera jump (teleport) forgets everything.
 *  - Only boxes entirely inside the view frustum are tested: the part of a box off screen cannot be
 *    tested, and turning brings it into view at once (rotation alone never changes what hides what,
 *    so a box tested whole stays valid while turning).
 *  - Small chunks (< MIN_TRIS triangles) and chunks the camera is in or near are always drawn.
 *    Transparent chunks (the X-ray skin layer, the glass membranes) are tested like the others: the
 *    queries see the opaque depth only, so a transparent chunk is culled only when opaque surfaces
 *    hide it (in X-ray, the walls of the bronchial tree inside the opaque lungs), never because of
 *    another transparent surface in front of it.
 *
 * Errors only ever cost triangles: no result, a stale result or an unsupported context ⇒ drawn.
 */
import * as THREE from 'three';
import type { ChunkMesh } from './chunkMesh';

/** Chunks with fewer triangles are always drawn (a query costs about as much CPU as their draw). */
const MIN_TRIS = 400;
/**
 * Draw order of the hook that issues the queries: after the opaque chunks (chunkMesh.ts
 * CHUNK_RENDER_ORDER = −1), before every other opaque object (order 0).
 */
export const QUERY_RENDER_ORDER = -0.5;
/** Box growth: cells of the chunk's mesh and radians of the camera distance (plus the motion margin). */
const GROW_CELLS = 1;
const GROW_ANGLE = 0.01;
/**
 * Motion margin: a camera move of Δ per frame shifts a surface behind an occluder edge at distance
 * d_o by up to Δ / d_o radians per frame relative to that edge (parallax). A result is used until
 * its age limit (batch interval + AGE_SLACK frames after the query was issued), so the boxes grow by
 * that many frames · Δ / d_o radians, with d_o the distance to the nearest visible solid (no
 * occluder is nearer): standing still culls the most, flying fast past near walls culls little —
 * nothing hidden can show through before its box result arrives.
 */
const QUERY_EVERY = 3;
const QUERY_EVERY_STILL = 8;
/** The camera counts as standing while it moves less than this many observer sizes per frame. */
const STILL_MOTION = 0.002;
/** Consecutive hidden results needed to cull; a result is stale after the batch interval + AGE_SLACK frames. */
const QUERY_HIDDEN_RUN = 2; // (runGrow / prevResult track exactly the last two results)
const AGE_SLACK = 3;
/** Beyond this angular growth (fast motion close to walls) nothing is culled. */
const MAX_GROW_ANGLE = 0.6;
/** A camera move longer than this many observer sizes in one frame forgets all results. */
const JUMP_SIZES = 8;

/** Each box face is drawn as FACE_DIV × FACE_DIV sub-quads (see VS). */
const FACE_DIV = 4;
/**
 * The query box: its front faces (back faces culled), each split into sub-quads. Every sub-quad is
 * drawn at ONE depth, the smallest view depth w of its corners (w is affine in the position, so that
 * is the minimum over the sub-quad): never behind the true box surface, so a box whose true surface
 * would pass the depth test anywhere passes there too (the depth buffer holds the scene's per-vertex
 * logarithmic depth, which in turn is never in front of the true surface: on a triangle the chord of
 * the convex depth-vs-1/w curve lies behind it). Depth is written per vertex, in the mapping of
 * three.js and the tissue shader (window depth = log2( 1 + w ) / log2( far + 1 )), so the GPU keeps
 * its early depth test: a gl_FragDepth write here made the queries cost more than the triangles
 * they saved (every box fragment shaded and depth-tested late; ≈ +4 ms at heart_lv).
 */
const VS = `#version 300 es
in vec3 aOrg;
in vec3 aDu;
in vec3 aDv;
in vec2 aCorner;
uniform mat4 uViewProj;
uniform vec3 uMin;
uniform vec3 uSize;
uniform float uLogC;
void main() {
  vec3 o = uMin + aOrg * uSize, du = aDu * uSize, dv = aDv * uSize;
  gl_Position = uViewProj * vec4( o + aCorner.x * du + aCorner.y * dv, 1.0 );
  vec3 wr = vec3( uViewProj[ 0 ][ 3 ], uViewProj[ 1 ][ 3 ], uViewProj[ 2 ][ 3 ] );
  float w = dot( wr, o ) + uViewProj[ 3 ][ 3 ] + min( dot( wr, du ), 0.0 ) + min( dot( wr, dv ), 0.0 );
  gl_Position.z = ( log2( max( 1.0 + w, 1e-6 ) ) * uLogC - 1.0 ) * gl_Position.w;
}`;
const FS = `#version 300 es
precision mediump float;
out vec4 oColor;
void main() {
  oColor = vec4( 0.0 );
}`;

/**
 * Vertices of the query box (unit cube): per vertex its sub-quad's origin, edges du, dv (du × dv =
 * the outward face normal, so front faces wind counter-clockwise) and its corner (0/1, 0/1).
 */
export function queryBoxVertices(div = FACE_DIV): Float32Array {
  const out: number[] = [];
  const s = 1 / div;
  for (let axis = 0; axis < 3; axis++)
    for (const side of [0, 1]) {
      // face normal ±e_axis; edges along the two other axes, ordered so that du × dv = normal
      const a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
      const [ua, va] = side ? [a1, a2] : [a2, a1];
      for (let i = 0; i < div; i++)
        for (let j = 0; j < div; j++) {
          const org = [0, 0, 0], du = [0, 0, 0], dv = [0, 0, 0];
          org[axis] = side;
          org[ua] = i * s;
          org[va] = j * s;
          du[ua] = s;
          dv[va] = s;
          for (const [cu, cv] of [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]]) out.push(...org, ...du, ...dv, cu, cv);
        }
    }
  return new Float32Array(out);
}
/** Floats per query-box vertex (aOrg, aDu, aDv, aCorner). */
const QV_FLOATS = 11;

interface QState {
  /** Query in flight and the frame it was issued (0 = none). */
  q: WebGLQuery | null;
  issued: number;
  /** Frames (issue frames) of the latest result and of the one before it; hiddenRun = consecutive
   *  hidden results. */
  resultFrame: number;
  prevResult: number;
  hiddenRun: number;
  /** Frame since which the chunk has been in the frustum without a break. */
  inFrustumSince: number;
  /** Last frame the chunk was a candidate (states of chunks gone are dropped). */
  seen: number;
  /** Angular box growth of the query in flight, of the latest result, and the smallest one of the
   *  last QUERY_HIDDEN_RUN hidden results. */
  qGrow: number;
  lastGrow: number;
  runGrow: number;
}

interface Item {
  st: QState;
  grow: number;
  /** Camera-relative box (min, size), world units. */
  min: [number, number, number];
  size: [number, number, number];
}

export interface QueryStats {
  candidates: number;
  culled: number;
  culledTris: number;
  issued: number;
  pending: number;
}

/** The box lies entirely inside the frustum (every corner on the inner side of every plane). */
export function insideFrustum(f: THREE.Frustum, b: THREE.Box3): boolean {
  for (const p of f.planes) {
    const n = p.normal;
    // the corner farthest along −n
    const x = n.x > 0 ? b.min.x : b.max.x, y = n.y > 0 ? b.min.y : b.max.y, z = n.z > 0 ? b.min.z : b.max.z;
    if (n.x * x + n.y * y + n.z * z + p.constant < 0) return false;
  }
  return true;
}

export class QueryCuller {
  /** Drawn last among the opaque objects; its onAfterRender issues the frame's queries. */
  readonly hook: THREE.Mesh;
  enabled = true;
  readonly stats: QueryStats = { candidates: 0, culled: 0, culledTris: 0, issued: 0, pending: 0 };

  private gl: WebGL2RenderingContext | null = null;
  private unsupported = false;
  private prog: WebGLProgram | null = null;
  private vao: WebGLVertexArrayObject | null = null;
  private vertCount = 0;
  private uViewProj: WebGLUniformLocation | null = null;
  private uMin: WebGLUniformLocation | null = null;
  private uSize: WebGLUniformLocation | null = null;
  private uLogC: WebGLUniformLocation | null = null;
  private readonly pool: WebGLQuery[] = [];
  private readonly states = new Map<ChunkMesh, QState>();
  private readonly pendingList: QState[] = [];
  private items: Item[] = [];
  private frame = 0;
  /** Camera move per frame (decaying maximum) and this frame's angular box growth (rad). */
  private motion = 0;
  private growAngle = GROW_ANGLE;
  /** Lower bound of the distance to the nearest possible occluder this frame (m). */
  private wall = 1;
  /** This frame issues a batch of queries; the frame of the last batch; interval and result age limit. */
  private batch = false;
  private every = QUERY_EVERY;
  private maxAge = QUERY_EVERY + AGE_SLACK;
  private lastBatch = -Infinity;
  /** Results of queries issued before this frame are ignored (see forget). */
  private forgotAt = 0;
  private readonly lastCam = new THREE.Vector3(Infinity, 0, 0);
  private readonly cam = new THREE.Vector3();
  private readonly box = new THREE.Box3();
  /** test(): per frustum plane, the distance of the box's nearest corner inside it (/ |n|₁). */
  private readonly inner = new Float64Array(6);
  private readonly viewProj = new THREE.Matrix4();
  private readonly rot = new THREE.Matrix4();
  private readonly f32 = new Float32Array(16);

  constructor() {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(9), 3));
    const m = new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false, depthTest: false });
    this.hook = new THREE.Mesh(g, m);
    this.hook.name = 'lod:occlusion-queries';
    this.hook.frustumCulled = false;
    this.hook.renderOrder = QUERY_RENDER_ORDER;
    this.hook.matrixAutoUpdate = false;
    this.hook.onAfterRender = (renderer, _scene, camera) => this.issue(renderer, camera);
  }

  /** Occlusion queries can run (a WebGL2 context was seen and the program compiled). */
  get active(): boolean {
    return this.enabled && !!this.gl && !this.unsupported;
  }

  /**
   * Start of a frame (before the chunks are chosen): collect the query results that arrived.
   * `eff`: observer size (camera jumps forget every result); `wall`: a lower bound of the camera's
   * distance to the nearest visible solid (the nearest possible occluder, for the motion margin).
   */
  beginFrame(frame: number, camPos: THREE.Vector3, eff: number, wall: number): void {
    this.frame = frame;
    this.items = [];
    this.stats.candidates = this.stats.culled = this.stats.culledTris = 0;
    this.cam.copy(camPos);
    const step = camPos.distanceTo(this.lastCam);
    if (step > JUMP_SIZES * eff) {
      this.forget(frame);
      this.motion = 0;
    } else {
      this.motion = Math.max(step, this.motion * 0.8);
    }
    this.lastCam.copy(camPos);
    // batch interval, result age limit (results of the moving interval stay valid when it stops)
    this.every = this.motion < STILL_MOTION * eff ? QUERY_EVERY_STILL : QUERY_EVERY;
    this.maxAge = this.every + AGE_SLACK;
    this.wall = Math.max(wall, 1e-9);
    this.growAngle = GROW_ANGLE + (this.maxAge * this.motion) / this.wall;
    this.batch = frame - this.lastBatch >= this.every || frame < this.lastBatch;
    if (this.batch) this.lastBatch = frame;
    const gl = this.gl;
    if (!gl) return;
    const list = this.pendingList;
    let w = 0;
    for (let i = 0; i < list.length; i++) {
      const st = list[i];
      const q = st.q;
      if (!q) continue;
      if (!gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)) {
        // a query lost for many frames (context trouble): give up on it
        if (frame - st.issued > 60) { gl.deleteQuery(q); st.q = null; continue; }
        list[w++] = st;
        continue;
      }
      const any = gl.getQueryParameter(q, gl.QUERY_RESULT) as number;
      st.q = null;
      this.pool.push(q);
      // (out of order, or issued before everything was forgotten)
      if (st.issued < st.resultFrame || st.issued < this.forgotAt) continue;
      st.prevResult = st.resultFrame;
      st.resultFrame = st.issued;
      // smallest box growth among the last QUERY_HIDDEN_RUN (= 2) hidden results
      st.runGrow = any ? Infinity : Math.min(st.hiddenRun ? st.lastGrow : Infinity, st.qGrow);
      st.lastGrow = st.qGrow;
      st.hiddenRun = any ? 0 : st.hiddenRun + 1;
    }
    list.length = w;
    this.stats.pending = w;
  }

  /**
   * A chunk known to lie outside the frustum (its LOD node is out of view): drawn (three.js culls it),
   * its result lost as in test(). Cheap: no box test.
   */
  outside(c: ChunkMesh): true {
    const st = c.mesh.userData.qst as QState | undefined;
    if (st) st.inFrustumSince = Infinity;
    return true;
  }

  /**
   * Should this chunk be drawn this frame? (`cellSize`: its mesh cell, m.) Registers it for this
   * frame's queries. Chunks outside the frustum (culled by three.js anyway) lose their result.
   *
   * Animated anatomy (physiology: vertices displaced in the shader by a bounded amount): `pad` is the
   * largest displacement of the chunk's own surface (its box grows by it), `occluders` bounds the
   * displacement of anything in a box — the occluders between the camera and the chunk lie in the box
   * spanning both, and an edge of one moving by D at distance ≥ `wall` (the nearest solid) uncovers
   * at most D / wall radians, which the box grows by as for camera motion.
   */
  test(c: ChunkMesh, frustum: THREE.Frustum, cellSize: number, pad = 0, occluders: ((box: THREE.Box3) => number) | null = null): boolean {
    if (!this.active || this.growAngle > MAX_GROW_ANGLE) return true;
    const tris = c.triangles;
    if (tris < MIN_TRIS || Array.isArray(c.mesh.material)) return true;
    // dilated world box of the mesh
    const bb = c.geometry.boundingBox;
    if (!bb) return true;
    // (the state rides on the mesh: a property read instead of a map lookup per chunk and frame)
    let st = c.mesh.userData.qst as QState | undefined;
    const p = c.mesh.position, box = this.box;
    box.min.copy(bb.min).add(p);
    box.max.copy(bb.max).add(p);
    if (pad > 0) box.expandByScalar(pad);
    // one pass over the planes: the box misses the frustum (→ three.js culls it), and how far inside
    // each plane its nearest corner lies (the grown box must stay inside, below)
    const P = frustum.planes, inner = this.inner;
    const x0 = box.min.x, y0 = box.min.y, z0 = box.min.z, x1 = box.max.x, y1 = box.max.y, z1 = box.max.z;
    for (let i = 0; i < 6; i++) {
      const q = P[i].normal, k = P[i].constant;
      if (q.x * (q.x > 0 ? x1 : x0) + q.y * (q.y > 0 ? y1 : y0) + q.z * (q.z > 0 ? z1 : z0) + k < 0) {
        if (st) st.inFrustumSince = Infinity;
        return true;
      }
      inner[i] = (q.x * (q.x > 0 ? x0 : x1) + q.y * (q.y > 0 ? y0 : y1) + q.z * (q.z > 0 ? z0 : z1) + k) / (Math.abs(q.x) + Math.abs(q.y) + Math.abs(q.z));
    }
    const dist = box.distanceToPoint(this.cam);
    let angle = this.growAngle;
    if (occluders) {
      box.expandByPoint(this.cam);
      const d = occluders(box);
      box.min.copy(bb.min).add(p);
      box.max.copy(bb.max).add(p);
      if (pad > 0) box.expandByScalar(pad);
      if (d > 0) angle += d / this.wall;
      if (angle > MAX_GROW_ANGLE) return true;
    }
    const g = GROW_CELLS * cellSize + angle * dist;
    // the camera in (or at) the box: its faces are clipped by the near plane — always drawn
    if (dist <= g) return true;
    // a box reaching out of the view can only be tested on screen: turning would bring its untested
    // part into view (with whatever it hides) before a new result arrives — always drawn (the box
    // grown by g moves its nearest corner g·|n|₁ towards each plane's back side: inner[i] < g)
    for (let i = 0; i < 6; i++)
      if (inner[i] < g) {
        if (st) st.inFrustumSince = Infinity;
        return true;
      }
    box.expandByScalar(g);
    if (!st) {
      st = { q: null, issued: 0, resultFrame: -1, prevResult: -1, hiddenRun: 0, inFrustumSince: this.frame, seen: this.frame, qGrow: 0, lastGrow: 0, runGrow: Infinity };
      this.states.set(c, st);
      c.mesh.userData.qst = st;
    }
    if (st.inFrustumSince === Infinity) st.inFrustumSince = this.frame;
    st.seen = this.frame;
    this.stats.candidates++;
    // (results of boxes grown for slower motion than now do not count)
    const culled = st.hiddenRun >= QUERY_HIDDEN_RUN && this.frame - st.resultFrame <= this.maxAge &&
      st.inFrustumSince <= st.prevResult && st.runGrow >= 0.7 * angle;
    if (culled) {
      this.stats.culled++;
      this.stats.culledTris += tris;
    }
    // every candidate is (re-)tested in every batch
    if (this.batch && !st.q) {
      const c0 = this.cam;
      this.items.push({
        st, grow: angle,
        min: [box.min.x - c0.x, box.min.y - c0.y, box.min.z - c0.z],
        size: [box.max.x - box.min.x, box.max.y - box.min.y, box.max.z - box.min.z],
      });
    }
    return !culled;
  }

  /** Drop the states of chunks not seen for a while (call once per frame after the tests). */
  endFrame(): void {
    if (this.states.size < 4096 && this.frame % 64) return;
    for (const [c, st] of this.states)
      if (this.frame - st.seen > 120 && !st.q) {
        this.states.delete(c);
        if (c.mesh.userData.qst === st) delete c.mesh.userData.qst;
      }
  }

  /**
   * Forget every result (teleport, layer / quality / X-ray switch): everything is drawn until
   * re-tested; results of queries issued before frame `from` are ignored.
   */
  forget(from = this.frame + 1): void {
    this.forgotAt = from;
    for (const st of this.states.values()) {
      st.hiddenRun = 0;
      st.runGrow = Infinity;
      st.resultFrame = -1;
      st.prevResult = -1;
      st.inFrustumSince = Infinity;
    }
  }

  dispose(): void {
    const gl = this.gl;
    if (gl) {
      for (const st of this.states.values()) if (st.q) gl.deleteQuery(st.q);
      for (const q of this.pool) gl.deleteQuery(q);
      if (this.prog) gl.deleteProgram(this.prog);
      if (this.vao) gl.deleteVertexArray(this.vao);
    }
    for (const c of this.states.keys()) delete c.mesh.userData.qst;
    this.states.clear();
    this.pool.length = 0;
    this.pendingList.length = 0;
    this.hook.geometry.dispose();
    (this.hook.material as THREE.Material).dispose();
    this.hook.removeFromParent();
    this.gl = null;
  }

  // ───────────────────────── GL ─────────────────────────

  private init(renderer: THREE.WebGLRenderer): boolean {
    if (this.gl) return true;
    if (this.unsupported) return false;
    const gl = renderer.getContext() as WebGL2RenderingContext;
    // WebGL2 (queries, vertex arrays); duck-typed so a test double can stand in
    if (typeof gl?.createQuery !== 'function' || typeof gl.createVertexArray !== 'function') {
      this.unsupported = true;
      return false;
    }
    const sh = (type: number, src: string): WebGLShader | null => {
      const s = gl.createShader(type);
      if (!s) return null;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      return s;
    };
    const vs = sh(gl.VERTEX_SHADER, VS), fs = sh(gl.FRAGMENT_SHADER, FS);
    const prog = gl.createProgram();
    if (!vs || !fs || !prog) { this.unsupported = true; return false; }
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    ['aOrg', 'aDu', 'aDv', 'aCorner'].forEach((name, i) => gl.bindAttribLocation(prog, i, name));
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.warn('[lod] occlusion query program:', gl.getProgramInfoLog(prog));
      gl.deleteProgram(prog);
      this.unsupported = true;
      return false;
    }
    // unit cube of sub-quads (queryBoxVertices)
    const verts = queryBoxVertices();
    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    const stride = QV_FLOATS * 4;
    [3, 3, 3, 2].reduce((off, n, i) => {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, n, gl.FLOAT, false, stride, off * 4);
      return off + n;
    }, 0);
    gl.bindVertexArray(null);
    this.vertCount = verts.length / QV_FLOATS;
    this.prog = prog;
    this.vao = vao;
    this.uViewProj = gl.getUniformLocation(prog, 'uViewProj');
    this.uMin = gl.getUniformLocation(prog, 'uMin');
    this.uSize = gl.getUniformLocation(prog, 'uSize');
    this.uLogC = gl.getUniformLocation(prog, 'uLogC');
    this.gl = gl;
    renderer.resetState();
    return true;
  }

  /** Issue this frame's queries against the opaque depth buffer (hook.onAfterRender). */
  private issue(renderer: THREE.WebGLRenderer, camera: THREE.Camera): void {
    this.stats.issued = 0;
    if (!this.enabled || !this.init(renderer)) return;
    const items = this.items;
    this.items = [];
    if (!items.length || !(camera instanceof THREE.PerspectiveCamera)) return;
    const gl = this.gl!;
    // camera-relative view-projection (rotation only): boxes are sent relative to the camera, so
    // float32 keeps full precision at micrometre observer sizes
    this.rot.copy(camera.matrixWorldInverse).setPosition(0, 0, 0);
    this.viewProj.multiplyMatrices(camera.projectionMatrix, this.rot);
    this.f32.set(this.viewProj.elements);
    gl.useProgram(this.prog);
    gl.bindVertexArray(this.vao);
    gl.uniformMatrix4fv(this.uViewProj, false, this.f32);
    gl.uniform1f(this.uLogC, 2.0 / (Math.log(camera.far + 1.0) / Math.LN2));
    gl.colorMask(false, false, false, false);
    gl.depthMask(false);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.BLEND);
    // front faces only (the camera is never inside a tested box): half the fill
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.frontFace(gl.CCW);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    for (const it of items) {
      const st = it.st;
      const q = this.pool.pop() ?? gl.createQuery();
      if (!q) break;
      gl.uniform3f(this.uMin, it.min[0], it.min[1], it.min[2]);
      gl.uniform3f(this.uSize, it.size[0], it.size[1], it.size[2]);
      gl.beginQuery(gl.ANY_SAMPLES_PASSED_CONSERVATIVE, q);
      gl.drawArrays(gl.TRIANGLES, 0, this.vertCount);
      gl.endQuery(gl.ANY_SAMPLES_PASSED_CONSERVATIVE);
      st.q = q;
      st.qGrow = it.grow;
      st.issued = this.frame;
      this.pendingList.push(st);
      this.stats.issued++;
    }
    gl.bindVertexArray(null);
    // three.js caches GL state: make it re-apply everything for the objects drawn after this
    renderer.resetState();
  }
}
