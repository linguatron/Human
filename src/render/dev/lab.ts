/**
 * Render lab (developer page, not part of the app): the real LodManager, TissueMaterials, Lighting
 * and MicroSystem on a small synthetic anatomy (every tissue pattern / micro prototype) or on the
 * full anatomy. Driven from the console / browser automation via `window.lab`:
 *
 *   lab.pose([x,y,z], [lx,ly,lz], scale)   place the observer (insideness follows like in App)
 *   lab.at('liver', 1e-4)                  observer 4·scale in front of the sphere of a tissue
 *   await lab.near('lung', 1.2e-4)         oblique view along a tissue sphere (micro structures)
 *   lab.inside('gut', 1e-3)                inside a lumen of the synthetic body
 *   lab.board({ inside, scale, dist })     4×4 viewports: every pattern side by side (null: off)
 *   await lab.go('trachea')                ?real: teleport to a point of interest
 *   await lab.wall(1e-5)                   fly to just above the nearest wall
 *   lab.set('xray', true) / lab.set('headlamp', false) / lab.quality('high') / lab.layer('body', false)
 *   await lab.run(n) / await lab.settle()  drive frames directly (the pane may be hidden: no rAF)
 *
 *   /src/render/dev/lab.html            synthetic anatomy
 *   /src/render/dev/lab.html?real       full anatomy (all modules) + teleport points
 *   /src/render/dev/lab.html?gallery    all micro prototypes side by side (studio light)
 *   &quiet hides the overlay, &live allows Vite full reloads.
 *
 * Shader compile/link errors are listed on screen and in lab.errors.
 */
import * as THREE from 'three';
import * as S from '../../sdf/build';
import type { V3 } from '../../sdf/types';
import { buildAnatomy } from '../../anatomy/registry';
import { AnatomyRuntime } from '../../anatomy/runtime';
import type { AnatomyModule, LayerId, LabelDef, Poi } from '../../anatomy/types';
import { LAYERS } from '../../anatomy/types';
import { AppState, QUALITY, type QualityId } from '../../app/state';
import { createRenderer } from '../renderer';
import { TissueMaterials } from '../materials';
import { Lighting } from '../lighting';
import { LodManager } from '../../meshing/LodManager';
import { MicroSystem } from '../../micro/MicroSystem';
import { PROTOS } from '../../micro/catalog';
import { buildMicroGeometry } from '../../micro/geometries';
import { createMicroMaterial } from '../../micro/microMaterials';

const logEl = document.getElementById('log')!;
if (new URLSearchParams(location.search).has('quiet')) logEl.style.visibility = 'hidden';
const errors: string[] = [];
function log(msg: string, err = false): void {
  if (err) errors.push(msg);
  logEl.textContent = (errors.length ? errors.join('\n') + '\n' : '') + (err ? '' : msg);
  logEl.className = errors.length ? 'err' : '';
}

// ───────────────────────── synthetic anatomy ─────────────────────────

/** Tissue spheres outside the body (studio light), one per tissue. */
const SPHERES: { t: string; layer: Exclude<LayerId, 'glass'> }[] = [
  { t: 'skin', layer: 'organs' }, { t: 'bone', layer: 'skeleton' }, { t: 'liver', layer: 'organs' },
  { t: 'muscle', layer: 'organs' }, { t: 'brain_gray', layer: 'nervous' }, { t: 'lung', layer: 'organs' },
  { t: 'tongue', layer: 'organs' }, { t: 'tooth', layer: 'skeleton' }, { t: 'myocardium', layer: 'organs' },
  { t: 'kidney', layer: 'organs' }, { t: 'cartilage', layer: 'skeleton' }, { t: 'fat', layer: 'organs' },
  { t: 'retina', layer: 'organs' }, { t: 'nerve', layer: 'nervous' }, { t: 'stomach_mucosa', layer: 'organs' },
  { t: 'cochlea_lining', layer: 'organs' },
];
const SPH_R = 0.02, SPH_Y = 1.55, SPH_X0 = -0.45, SPH_DX = 0.06;
const sphereCentre = (i: number): V3 => [SPH_X0 + i * SPH_DX, SPH_Y, 0];

const LUMENS: Record<string, { a: V3; b: V3; r: number }> = {
  gut: { a: [-0.15, 1.0, 0], b: [0.15, 1.0, 0], r: 0.015 },
  artery: { a: [-0.15, 1.2, 0], b: [0.15, 1.2, 0.01], r: 0.004 },
  airway: { a: [-0.15, 0.8, 0], b: [0.15, 0.8, 0], r: 0.008 },
  colon: { a: [0.12, 0.9, -0.07], b: [0.12, 0.9, 0.07], r: 0.01 },
};

const labModule: AnatomyModule = {
  id: 'renderlab',
  name: 'render lab',
  build: () => {
    const labels: LabelDef[] = [{ key: 'lab_skin', name: 'Кожа', system: 'general', desc: '' }];
    const L = (k: string) => { labels.push({ key: k, name: k, system: 'general', desc: '' }); return k; };
    const tube = (id: string, t: string) => S.tube([LUMENS[id].a, LUMENS[id].b], LUMENS[id].r, { t, l: L(`lab_${id}`) });
    return {
      hull: [S.box([0, 1.0, 0], [0.2, 0.3, 0.1], { round: 0.02, t: 'skin', l: 'lab_skin' })],
      lumens: [
        { id: 'gut', name: 'gut', node: tube('gut', 'intestine_mucosa'), wall: 0.003, wallLayer: 'body', wallTissue: 'gi_wall' },
        { id: 'artery', name: 'artery', node: tube('artery', 'artery_lumen'), wall: 0.001, wallLayer: 'vessels', wallTissue: 'artery' },
        { id: 'airway', name: 'airway', node: tube('airway', 'airway_mucosa'), wall: 0.002, wallLayer: 'body', wallTissue: 'airway_wall' },
        { id: 'colon', name: 'colon', node: tube('colon', 'colon_mucosa'), wall: 0.002, wallLayer: 'body', wallTissue: 'colon_wall' },
      ],
      solids: SPHERES.map((s, i) => ({ layer: s.layer, node: S.sphere(sphereCentre(i), SPH_R, { t: s.t, l: L(`lab_sph_${s.t}`) }) })),
      membranes: [S.ellipsoid([0, 1.45, 0], [0.03, 0.03, 0.002], { t: 'cornea', l: L('lab_cornea') })],
      labels,
    };
  },
};

// ───────────────────────── harness ─────────────────────────

const canvas = document.createElement('canvas');
document.body.prepend(canvas);
const state = new AppState();
const renderer = createRenderer(canvas, state);
renderer.debug.checkShaderErrors = true;
renderer.debug.onShaderError = (gl, program, vs, fs) => {
  const parts = [gl.getProgramInfoLog(program), gl.getShaderInfoLog(vs), gl.getShaderInfoLog(fs)].filter(Boolean);
  log(`SHADER ERROR: ${parts.join('\n').slice(0, 3000)}`, true);
  console.error('[lab] shader error', ...parts);
};

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(70, 1, 0.001, 60);
scene.add(camera);
const gallery = new URLSearchParams(location.search).has('gallery');
/** ?real: the full anatomy (all modules) with the built-in teleport points (lab.go(id)). */
const real = new URLSearchParams(location.search).has('real');

const anatomy = real ? buildAnatomy((await import('../../anatomy/modules')).MODULES) : buildAnatomy([labModule]);
const pois: Poi[] = real ? [...(await import('../../data/pois')).BUILTIN_POIS, ...anatomy.pois] : [];
for (const w of anatomy.warnings) console.warn('[lab]', w);
const runtime = new AnatomyRuntime(anatomy, state);
const materials = new TissueMaterials(anatomy);
const lighting = new Lighting(scene);
const lod = gallery ? null : new LodManager({ scene, anatomy, materials, quality: state.quality });
const micro = gallery ? null : new MicroSystem(scene, runtime, state);

if (gallery) buildGallery();

function buildGallery(): void {
  // every prototype at 4 cm, 6 per row, studio lighting
  const size = 0.04, cols = 6;
  const mats = [createMicroMaterial(false), createMicroMaterial(true)];
  PROTOS.forEach((p, i) => {
    const g = buildMicroGeometry(p.key);
    const m = new THREE.InstancedMesh(g, mats[p.open ? 1 : 0], 1);
    const x = ((i % cols) - (cols - 1) / 2) * 0.075, y = 1.6 - Math.floor(i / cols) * 0.075;
    const k = p.key === 'muscle_fibers' || p.key === 'axons' ? 0.25 : p.key === 'cardiomyocytes' ? 0.8 : 1;
    m.setMatrixAt(0, new THREE.Matrix4().compose(new THREE.Vector3(x, y - 0.02, 0), new THREE.Quaternion().setFromEuler(new THREE.Euler(0.5, 0.6, 0)), new THREE.Vector3(1, 1, 1).multiplyScalar(size * k)));
    m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array([1, 1, 1]), 3);
    m.name = `gallery:${p.key}`;
    scene.add(m);
  });
  pose([0, 1.48, 0.42], [0, 1.48, 0], 0.25);
}

const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
let time = 0;
let frames = 0;
const clock = new THREE.Timer();
const frameMs: number[] = [];

function resize(): void {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();

function pose(pos: V3, look: V3, scale: number): void {
  camera.position.set(...pos);
  camera.lookAt(...look);
  state.userScale = scale;
  state.effectiveScale = scale;
  camera.updateMatrixWorld();
}

// ───────────────────────── board: 4×4 viewports of tissue spheres ─────────────────────────

const OUT_BOARD = ['skin', 'scalp', 'lip', 'bone', 'liver', 'muscle', 'brain_gray', 'lung', 'tongue', 'tooth', 'myocardium',
  'kidney', 'cartilage', 'fat', 'nerve', 'iris'];
const IN_BOARD = ['nasal_mucosa', 'airway_mucosa', 'alveolar', 'oral_mucosa', 'pharynx_mucosa', 'esophagus_mucosa', 'stomach_mucosa',
  'intestine_mucosa', 'colon_mucosa', 'endocardium', 'artery_lumen', 'vein_lumen', 'retina', 'middle_ear_mucosa', 'ear_canal_skin', 'subcutis'];

interface Board { inside: boolean; scale: number; dist: number; group: THREE.Group; cells: { mesh: THREE.Mesh; cam: THREE.PerspectiveCamera }[]; labels: HTMLElement }
let board: Board | null = null;

function tissueSphere(tissue: string, R: number, inside: boolean): THREE.BufferGeometry {
  const g = new THREE.SphereGeometry(R, 192, 96);
  const ti = anatomy.tissues.findIndex((t) => t.key === tissue);
  const t = anatomy.tissues[Math.max(0, ti)];
  const ch = anatomy.tissueChannels, o = Math.max(0, ti) * 6;
  const n = g.getAttribute('position').count;
  const col = new Float32Array(n * 3), mat = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    col.set([ch[o], ch[o + 1], ch[o + 2]], i * 3);
    mat.set([t.rough, t.wet, t.bump, t.pattern], i * 4);
  }
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  g.setAttribute('aMat', new THREE.BufferAttribute(mat, 4));
  if (inside) {
    // cavity: normals point inwards, winding flipped (front faces seen from inside)
    const nr = g.getAttribute('normal');
    for (let i = 0; i < nr.count; i++) nr.setXYZ(i, -nr.getX(i), -nr.getY(i), -nr.getZ(i));
    const idx = g.getIndex()!;
    for (let i = 0; i < idx.count; i += 3) { const a = idx.getX(i + 1); idx.setX(i + 1, idx.getX(i + 2)); idx.setX(i + 2, a); }
  }
  return g;
}

function setBoard(opts: { inside?: boolean; scale: number; dist?: number; tissues?: string[] } | null): void {
  if (board) {
    scene.remove(board.group);
    board.group.traverse((o) => { if (o instanceof THREE.Mesh) o.geometry.dispose(); });
    board.labels.remove();
    board = null;
  }
  const chunks = scene.getObjectByName('lod-chunks');
  if (chunks) chunks.visible = !opts;
  if (!opts) return;
  const inside = !!opts.inside;
  const dist = opts.dist ?? opts.scale * 4;
  const tissues = opts.tissues ?? (inside ? IN_BOARD : OUT_BOARD);
  const R = inside ? dist * 3 : Math.max(dist * 1.2, opts.scale * 4);
  const group = new THREE.Group();
  const labels = document.createElement('div');
  labels.style.cssText = 'position:fixed;inset:0;pointer-events:none;display:grid;grid-template:repeat(4,1fr)/repeat(4,1fr)';
  const cells: Board['cells'] = [];
  tissues.forEach((tk, i) => {
    const t = anatomy.tissues.find((x) => x.key === tk);
    const layer = tk === 'skin' || tk === 'scalp' || tk === 'lip' ? 'body' : 'organs';
    const mesh = new THREE.Mesh(tissueSphere(tk, R, inside), materials.layers[layer]);
    // spread far apart (only one sphere per viewport), near body coordinates for realistic precision
    const c = new THREE.Vector3(-0.4 + (i % 4) * 0.27 + 0.0123, 0.6 + Math.floor(i / 4) * 0.27 + 0.0071, 0.0049);
    mesh.position.copy(c);
    group.add(mesh);
    const cam = new THREE.PerspectiveCamera(60, 1, Math.max(opts.scale * 0.02, 1e-7), 60);
    const dir = new THREE.Vector3(0.3, 0.45, 1).normalize();
    if (inside) {
      // inside the cavity, looking at the wall obliquely
      cam.position.copy(c).addScaledVector(dir, R - dist);
      cam.lookAt(c.clone().addScaledVector(dir, R).add(new THREE.Vector3(0, -dist * 1.5, 0)));
    } else {
      cam.position.copy(c).addScaledVector(dir, R + dist);
      cam.lookAt(c.clone().addScaledVector(dir, R * 0.6));
    }
    scene.add(cam);
    cells.push({ mesh, cam });
    const lab = document.createElement('div');
    lab.textContent = `${t?.key ?? tk} (p${t?.pattern}, b${t?.bump})`;
    lab.style.cssText = 'align-self:end;padding:2px 4px;color:#fff;font:11px monospace;text-shadow:0 1px 2px #000';
    labels.append(lab);
  });
  document.body.append(labels);
  scene.add(group);
  state.effectiveScale = opts.scale;
  state.insideness = inside ? 1 : 0;
  board = { inside, scale: opts.scale, dist, group, cells, labels };
}

function renderBoard(dt: number): void {
  const b = board!;
  const w = renderer.domElement.clientWidth, h = renderer.domElement.clientHeight;
  const cw = w / 4, chh = h / 4;
  renderer.setScissorTest(true);
  b.cells.forEach(({ cam }, i) => {
    const x = (i % 4) * cw, y = h - (Math.floor(i / 4) + 1) * chh;
    renderer.setViewport(x, y, cw, chh);
    renderer.setScissor(x, y, cw, chh);
    cam.aspect = cw / chh;
    cam.updateProjectionMatrix();
    state.insideness = b.inside ? 1 : 0;
    materials.update(cam, state, time);
    lighting.update(cam, state, i === 0 ? dt : 0);
    renderer.render(scene, cam);
  });
  renderer.setScissorTest(false);
  renderer.setViewport(0, 0, w, h);
}

// The browser pane may be hidden (no requestAnimationFrame): lab.run() drives frames directly.
renderer.setAnimationLoop(() => {
  clock.update();
  frame(Math.min(clock.getDelta(), 0.1));
});

function frame(dt: number): void {
  time += dt;
  frames++;
  if (board) {
    materials.update(camera, state, time);
    renderBoard(dt);
    return;
  }
  const s = state;
  const p = camera.position;
  const hd = runtime.hullD(p.x, p.y, p.z);
  const inside = THREE.MathUtils.clamp(-hd / Math.max(s.effectiveScale * 2, 0.002) + 0.5, 0, 1);
  s.insideness = THREE.MathUtils.lerp(s.insideness, inside, 1 - Math.exp(-dt * 12));
  const near = THREE.MathUtils.clamp(s.effectiveScale * 0.02, 1e-7, 0.05);
  if (Math.abs(camera.near - near) / near > 0.05) {
    camera.near = near;
    camera.far = 60;
    camera.updateProjectionMatrix();
  }
  const t0 = performance.now();
  lod?.update(camera, s);
  micro?.update(camera, dt);
  materials.update(camera, s, time);
  lighting.update(camera, s, dt);
  renderer.render(scene, camera);
  frameMs.push(performance.now() - t0);
  if (frameMs.length > 120) frameMs.shift();
  if (!errors.length && frames % 20 === 0) {
    const ms = micro?.stats();
    log(`scale ${s.effectiveScale.toExponential(2)} · inside ${s.insideness.toFixed(2)} · xray ${materials.xray.toFixed(2)}` +
      (lod ? ` · lod ${JSON.stringify(lod.stats())}` : '') +
      (ms ? `\nmicro ${ms.active ? 'on' : 'off'} ${ms.instances} ${JSON.stringify(ms.perProto)} ${ms.frameMs.toFixed(2)} ms` : '') +
      `\nprograms ${renderer.info.programs?.length ?? 0} · calls ${renderer.info.render.calls}`);
  }
}

/** Run n frames now (dt seconds each), yielding to the event loop every few frames (worker results). */
async function run(n: number, dt = 1 / 60): Promise<void> {
  for (let i = 0; i < n; i++) {
    frame(dt);
    if (i % 4 === 3) await wait(5);
  }
}

const lab = {
  THREE, scene, camera, renderer, state, materials, lighting, lod, micro, runtime, anatomy, errors,
  pose, run,
  /** Observer at `dist` (default 4·scale) in front of the tissue sphere, looking at it (from +z, slightly above). */
  at(tissue: string, scale: number, dist = scale * 4, dir: V3 = [0.25, 0.35, 1]): string {
    const i = SPHERES.findIndex((s) => s.t === tissue);
    if (i < 0) return `unknown tissue ${tissue}`;
    const c = sphereCentre(i);
    const l = Math.hypot(...dir);
    const n: V3 = [dir[0] / l, dir[1] / l, dir[2] / l];
    const surf: V3 = [c[0] + n[0] * SPH_R, c[1] + n[1] * SPH_R, c[2] + n[2] * SPH_R];
    pose([surf[0] + n[0] * dist, surf[1] + n[1] * dist, surf[2] + n[2] * dist], surf, scale);
    return tissue;
  },
  /**
   * Observer `h`·scale above the tissue sphere, looking along the surface towards a point `ahead`·scale away
   * (oblique view of micro structures); waits for meshing and returns micro stats.
   */
  async near(tissue: string, scale: number, h = 5, ahead = 10): Promise<string> {
    const i = SPHERES.findIndex((s) => s.t === tissue);
    if (i < 0) return `unknown tissue ${tissue}`;
    const c = sphereCentre(i);
    const n = new THREE.Vector3(0.25, 0.35, 1).normalize();
    const s = new THREE.Vector3(...c).addScaledVector(n, SPH_R);
    const t = new THREE.Vector3(0, 1, 0).addScaledVector(n, -n.y).normalize();
    const pos = s.clone().addScaledVector(n, h * scale);
    const look = s.clone().addScaledVector(t, ahead * scale);
    pose([pos.x, pos.y, pos.z], [look.x, look.y, look.z], scale);
    await lab.settle();
    await run(120);
    const st = micro?.stats();
    return `${JSON.stringify(st?.perProto)} ${st?.frameMs.toFixed(2)} ms`;
  },
  /** Observer inside a lumen, `frac` of the radius off-axis towards +y, looking along the tube (tilted to the wall). */
  inside(id: string, scale: number, frac = 0.5, tilt = 0.35): string {
    const T = LUMENS[id];
    const m: V3 = [(T.a[0] + T.b[0]) / 2, (T.a[1] + T.b[1]) / 2, (T.a[2] + T.b[2]) / 2];
    const ax: V3 = [T.b[0] - T.a[0], T.b[1] - T.a[1], T.b[2] - T.a[2]];
    const al = Math.hypot(...ax);
    const pos: V3 = [m[0], m[1] + T.r * frac, m[2]];
    const look: V3 = [pos[0] + ax[0] / al, pos[1] + tilt, pos[2] + ax[2] / al];
    pose(pos, look, scale);
    return id;
  },
  pois,
  /** ?real only: teleport to a point of interest (optionally at another observer size), wait for meshing. */
  async go(id: string, scale?: number): Promise<string> {
    const p = pois.find((x) => x.id === id);
    if (!p) return `unknown poi ${id}`;
    for (const l of LAYERS) lab.layer(l, p.layers?.[l] ?? true);
    lab.set('xray', !!p.xray);
    pose(p.pos, p.look, scale ?? p.scale);
    return lab.settle();
  },
  /** From the current position, fly to `h`·scale above the nearest wall and look along it (micro structures). */
  async wall(scale: number, h = 5, ahead = 10): Promise<string> {
    const c = camera.position;
    const hit = runtime.projectToSurface([c.x, c.y, c.z], 0.05);
    if (!hit) return 'no surface within 5 cm';
    const n = new THREE.Vector3(...hit.n);
    const fwd = camera.getWorldDirection(new THREE.Vector3());
    const t = fwd.addScaledVector(n, -fwd.dot(n));
    if (t.lengthSq() < 1e-8) t.set(0, 1, 0).addScaledVector(n, -n.y);
    t.normalize();
    const p = new THREE.Vector3(...hit.p);
    const pos = p.clone().addScaledVector(n, h * scale);
    const look = p.clone().addScaledVector(t, ahead * scale);
    pose([pos.x, pos.y, pos.z], [look.x, look.y, look.z], scale);
    await lab.settle();
    await run(120);
    const st = micro?.stats();
    return `${anatomy.tissues[hit.tid]?.key} ${JSON.stringify(st?.perProto)} rbc ${st?.rbc} ${st?.frameMs.toFixed(2)} ms`;
  },
  /** 4×4 viewports of tissue spheres (outside) or cavities (inside) seen from `dist`; null → back to the scene. */
  board: setBoard,
  set(key: 'xray' | 'headlamp', on: boolean): void {
    state.set(key, on);
    if (key === 'xray') materials.setXray(on);
  },
  quality(id: QualityId): void {
    const q = QUALITY.find((x) => x.id === id)!;
    state.set('quality', q);
    lod?.setQuality(q);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, q.pixelRatio));
  },
  layer(id: LayerId, on: boolean): void {
    state.setLayer(id, on);
    lod?.setLayerVisible(id, on);
  },
  async settle(max = 15000): Promise<string> {
    const t0 = performance.now();
    await run(20);
    while (lod && performance.now() - t0 < max && lod.stats().pending > 0) await run(8);
    await run(40);
    const sorted = [...frameMs].sort((a, b) => a - b);
    return JSON.stringify({
      scale: state.effectiveScale, inside: +state.insideness.toFixed(3), lod: lod?.stats(), micro: micro?.stats(),
      cpuMsMedian: +(sorted[sorted.length >> 1] ?? 0).toFixed(2), programs: renderer.info.programs?.length, errors: errors.length,
    });
  },
};
// Other teams edit their modules all the time: keep running instead of full-reloading on every
// dependency update (reload the page manually after editing render/ or micro/).
if (import.meta.hot) {
  import.meta.hot.accept([
    '../../sdf/build', '../../anatomy/registry', '../../anatomy/runtime', '../../anatomy/types', '../../app/state',
    '../renderer', '../materials', '../lighting', '../../meshing/LodManager', '../../micro/MicroSystem',
    '../../micro/catalog', '../../micro/geometries', '../../micro/microMaterials', '../../anatomy/modules', '../../data/pois',
  ], () => console.info('[lab] dependency updated — reload to apply'));
  // full reloads caused by other pages' modules: retarget them to a page that is never open
  import.meta.hot.on('vite:beforeFullReload', (p: { path?: string }) => {
    if (!new URLSearchParams(location.search).has('live')) p.path = '/__render_lab_no_reload__.html';
  });
}

for (const l of LAYERS) lod?.setLayerVisible(l, state.layers[l]);
(window as unknown as { lab: typeof lab }).lab = lab;
if (real) pose([0.9, 1.25, 2.3], [0, 0.95, 0], 0.25);
else if (!gallery) pose([0.25, 1.5, 0.45], [0, 1.45, 0], 0.1);
