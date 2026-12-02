/**
 * Controls playground (dev only, not part of the app bundle):
 *   http://localhost:5173/src/controls/playground/index.html
 *
 * A room with obstacles, a 1 mm "membrane" slab, a 2 cm tunnel narrowing to a 5 mm tube that
 * leads to a small chamber. The analytic distance field below matches the meshes, so collision,
 * sliding and auto-scale can be tried by hand without the full anatomy.
 */
import * as THREE from 'three';
import { FlyControls } from '../FlyControls';
import { AppState } from '../../app/state';
import type { AnatomyRuntime } from '../../anatomy/runtime';

// ───────────── distance field (positive = free space) ─────────────

function box(x: number, y: number, z: number, c: number[], h: number[]): number {
  const qx = Math.abs(x - c[0]) - h[0], qy = Math.abs(y - c[1]) - h[1], qz = Math.abs(z - c[2]) - h[2];
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qy, qz), 0);
}
function cylZ(x: number, y: number, z: number, cx: number, cy: number, R: number, z0: number, z1: number): number {
  const d0 = Math.hypot(x - cx, y - cy) - R;
  const d1 = Math.abs(z - (z0 + z1) / 2) - (z1 - z0) / 2;
  return Math.min(Math.max(d0, d1), 0) + Math.hypot(Math.max(d0, 0), Math.max(d1, 0));
}
const sph = (x: number, y: number, z: number, c: number[], r: number) => Math.hypot(x - c[0], y - c[1], z - c[2]) - r;

const ROOM = { c: [0, 1, 0], h: [1.5, 1, 1.5] };
const TUNNEL = { R: 0.02, z0: -1.8, z1: -1.48 };
const NARROW = { R: 0.005, z0: -2.0, z1: -1.79 };
const CHAMBER = { c: [0, 1, -2.04], r: 0.045 };
const BALL = { c: [0.5, 0.8, 0], r: 0.3 };
const SLAB = { c: [-0.8, 0.7, 0], h: [0.0005, 0.7, 1] };
const PILLAR = { c: [-0.4, 1, 0.8], h: [0.1, 1, 0.1] };

function free(x: number, y: number, z: number): number {
  const space = Math.min(
    box(x, y, z, ROOM.c, ROOM.h),
    cylZ(x, y, z, 0, 1, TUNNEL.R, TUNNEL.z0, TUNNEL.z1),
    cylZ(x, y, z, 0, 1, NARROW.R, NARROW.z0, NARROW.z1),
    sph(x, y, z, CHAMBER.c, CHAMBER.r),
  );
  return Math.min(-space, sph(x, y, z, BALL.c, BALL.r), box(x, y, z, SLAB.c, SLAB.h), box(x, y, z, PILLAR.c, PILLAR.h));
}

// ───────────── scene ─────────────

const canvas = document.createElement('canvas');
document.body.prepend(canvas);
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x05070a);
const camera = new THREE.PerspectiveCamera(70, 1, 0.001, 60);
scene.add(camera);
scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x3a2f28, 1.2));
const lamp = new THREE.DirectionalLight(0xffffff, 1.6);
lamp.position.set(0, 0, 1);
camera.add(lamp);
camera.add(lamp.target);
lamp.target.position.set(0, 0, -1);

function gridTexture(): THREE.Texture {
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const g = c.getContext('2d')!;
  g.fillStyle = '#c9b8a6';
  g.fillRect(0, 0, 256, 256);
  g.strokeStyle = '#8d7a69';
  for (let i = 0; i <= 256; i += 32) {
    g.lineWidth = i % 128 === 0 ? 3 : 1;
    g.beginPath(); g.moveTo(i, 0); g.lineTo(i, 256); g.stroke();
    g.beginPath(); g.moveTo(0, i); g.lineTo(256, i); g.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}
const tex = gridTexture();
const wallMat = (repeat: number, color = 0xffffff) => {
  const t = tex.clone();
  t.repeat.set(repeat, repeat);
  t.needsUpdate = true;
  return new THREE.MeshStandardMaterial({ map: t, color, roughness: 0.85, side: THREE.DoubleSide });
};

// room walls (the back wall z = −1.5 has the tunnel hole)
const [W, H, D] = [ROOM.h[0] * 2, ROOM.h[1] * 2, ROOM.h[2] * 2];
const floor = new THREE.Mesh(new THREE.PlaneGeometry(W, D), wallMat(6));
floor.rotation.x = -Math.PI / 2;
const ceil = new THREE.Mesh(new THREE.PlaneGeometry(W, D), wallMat(6, 0xbfd0e0));
ceil.rotation.x = Math.PI / 2; ceil.position.y = H;
const front = new THREE.Mesh(new THREE.PlaneGeometry(W, H), wallMat(6, 0xe0d0ff));
front.position.set(0, H / 2, ROOM.h[2]); front.rotation.y = Math.PI;
const left = new THREE.Mesh(new THREE.PlaneGeometry(D, H), wallMat(6, 0xd0ffd8));
left.position.set(-ROOM.h[0], H / 2, 0); left.rotation.y = Math.PI / 2;
const right = new THREE.Mesh(new THREE.PlaneGeometry(D, H), wallMat(6, 0xffe0d0));
right.position.set(ROOM.h[0], H / 2, 0); right.rotation.y = -Math.PI / 2;
const backShape = new THREE.Shape();
backShape.moveTo(-ROOM.h[0], 0); backShape.lineTo(ROOM.h[0], 0); backShape.lineTo(ROOM.h[0], H); backShape.lineTo(-ROOM.h[0], H); backShape.closePath();
const hole = new THREE.Path(); hole.absarc(0, 1, TUNNEL.R, 0, Math.PI * 2, true); backShape.holes.push(hole);
const backGeo = new THREE.ShapeGeometry(backShape, 64);
{ // planar UVs for the grid
  const p = backGeo.attributes.position, uv = backGeo.attributes.uv;
  for (let i = 0; i < p.count; i++) uv.setXY(i, p.getX(i) / 0.5, p.getY(i) / 0.5);
}
const back = new THREE.Mesh(backGeo, wallMat(1, 0xfff0c0));
back.position.z = -ROOM.h[2];
scene.add(floor, ceil, front, left, right, back);

function tubeZ(R: number, z0: number, z1: number, color: number): THREE.Mesh {
  const g = new THREE.CylinderGeometry(R, R, z1 - z0, 64, 8, true);
  g.rotateX(Math.PI / 2);
  const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color, roughness: 0.5, side: THREE.DoubleSide }));
  m.position.set(0, 1, (z0 + z1) / 2);
  return m;
}
scene.add(tubeZ(TUNNEL.R, TUNNEL.z0, -ROOM.h[2], 0xd06a6a));
scene.add(tubeZ(NARROW.R, NARROW.z0 + 0.01, TUNNEL.z0, 0xc84f7a));
const ring = new THREE.Mesh(new THREE.RingGeometry(NARROW.R, TUNNEL.R, 64), new THREE.MeshStandardMaterial({ color: 0xa04060, side: THREE.DoubleSide }));
ring.position.set(0, 1, TUNNEL.z0);
scene.add(ring);
const chamber = new THREE.Mesh(new THREE.SphereGeometry(CHAMBER.r, 64, 32), new THREE.MeshStandardMaterial({ color: 0xe8a0b0, roughness: 0.4, side: THREE.BackSide }));
chamber.position.fromArray(CHAMBER.c);
scene.add(chamber);
// a few tiny landmarks inside the chamber (1 mm and 0.1 mm beads) for the micro scale
for (let i = 0; i < 24; i++) {
  const a = (i / 24) * Math.PI * 2;
  const r = i % 2 ? 0.001 : 0.0002;
  const b = new THREE.Mesh(new THREE.SphereGeometry(r, 24, 12), new THREE.MeshStandardMaterial({ color: i % 2 ? 0x4060ff : 0xffd040 }));
  b.position.set(CHAMBER.c[0] + Math.cos(a) * 0.043, CHAMBER.c[1] + Math.sin(a) * 0.043, CHAMBER.c[2]);
  scene.add(b);
}
const ball = new THREE.Mesh(new THREE.SphereGeometry(BALL.r, 64, 32), new THREE.MeshStandardMaterial({ color: 0x6aa0d0, roughness: 0.35 }));
ball.position.fromArray(BALL.c);
const slab = new THREE.Mesh(new THREE.BoxGeometry(SLAB.h[0] * 2, SLAB.h[1] * 2, SLAB.h[2] * 2),
  new THREE.MeshStandardMaterial({ color: 0x90ffd0, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false }));
slab.position.fromArray(SLAB.c);
const pillar = new THREE.Mesh(new THREE.BoxGeometry(PILLAR.h[0] * 2, PILLAR.h[1] * 2, PILLAR.h[2] * 2), wallMat(1, 0xd0d0d0));
pillar.position.fromArray(PILLAR.c);
scene.add(ball, slab, pillar);

// ───────────── controls ─────────────

const state = new AppState();
const runtime = { free } as unknown as AnatomyRuntime;
const controls = new FlyControls(camera, canvas, runtime, state);
const POSES = {
  start: { pos: [0.9, 1.3, 1.2] as [number, number, number], look: [0, 1, -1.5] as [number, number, number], scale: 0.25 },
  tunnel: { pos: [0, 1, -1.3] as [number, number, number], look: [0, 1, -2] as [number, number, number], scale: 0.05 },
  chamber: { pos: [0, 1, -2.04] as [number, number, number], look: [0, 1, -2.1] as [number, number, number], scale: 0.01 },
};
controls.setPose(POSES.start);

const fadeEl = document.getElementById('fade')!;
const fade = (a: number) => { fadeEl.style.opacity = String(a); };
const hint = document.getElementById('hint')!;
document.addEventListener('pointerlockchange', () => {
  state.set('flying', controls.locked);
  hint.style.display = controls.locked ? 'none' : 'flex';
});
canvas.addEventListener('click', () => controls.lock());
window.addEventListener('keydown', (e) => {
  switch (e.code) {
    case 'KeyN': state.set('collision', !state.collision); break;
    case 'KeyM': state.set('autoScale', !state.autoScale); break;
    case 'Digit1': void controls.teleport(POSES.start, fade); break;
    case 'Digit2': void controls.teleport(POSES.tunnel, fade); break;
    case 'Digit3': void controls.teleport(POSES.chamber, fade); break;
    case 'Backspace': e.preventDefault(); void controls.back(fade); break;
  }
});

document.getElementById('help')!.textContent = [
  'Клик — захват мыши, Esc — отпустить',
  'W A S D — полёт, Пробел/Shift — вверх/вниз',
  'Ctrl или двойное W — ускорение',
  'Q/E, колесо — размер наблюдателя',
  'N — столкновения, M — автомасштаб',
  '1/2/3 — телепорт (комната/туннель/камера), Backspace — назад',
].join('\n');

function fmtLen(v: number): string {
  if (!Number.isFinite(v)) return '∞';
  const a = Math.abs(v);
  if (a >= 1) return `${v.toFixed(2)} м`;
  if (a >= 0.01) return `${(v * 100).toFixed(1)} см`;
  if (a >= 1e-3) return `${(v * 1000).toFixed(2)} мм`;
  if (a === 0) return '0';
  return `${(v * 1e6).toFixed(1)} мкм`;
}

const hud = document.getElementById('hud')!;
let last = performance.now(), hudT = 0, frames = 0, fps = 0, cost = 0, worst = 0;
function resize(): void {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();
renderer.setAnimationLoop(() => {
  const now = performance.now();
  const dt = Math.min((now - last) / 1000, 0.1);
  last = now;
  const t0 = performance.now();
  controls.update(dt);
  const ms = performance.now() - t0;
  cost += ms; worst = Math.max(worst, ms); frames++;
  const near = THREE.MathUtils.clamp(state.effectiveScale * 0.02, 1e-7, 0.05);
  if (Math.abs(camera.near - near) / near > 0.05) { camera.near = near; camera.updateProjectionMatrix(); }
  renderer.render(scene, camera);
  hudT += dt;
  if (hudT > 0.1) {
    fps = frames / hudT;
    const m = controls.model, p = m.pos;
    hud.textContent = [
      `размер: ${fmtLen(state.effectiveScale)}  (выбран ${fmtLen(state.userScale)})`,
      `скорость: ${fmtLen(state.speed)}/с${controls.input.sprint ? '  ×2,5' : ''}`,
      `до стенки: ${fmtLen(m.lastFree)}  радиус: ${fmtLen(m.radius)}`,
      `позиция: ${p.map((v) => v.toFixed(5)).join(', ')}`,
      `столкновения: ${state.collision ? 'вкл' : 'выкл'}${m.ghost ? ' (внутри стенки)' : ''}${m.contact ? ' · касание' : ''}`,
      `автомасштаб: ${state.autoScale ? 'вкл' : 'выкл'}`,
      `update: ${(cost / frames).toFixed(3)} мс (макс ${worst.toFixed(2)}), запросов ${m.queries}`,
      `FPS: ${fps.toFixed(0)}  история: ${controls.teleporter.history.length}`,
    ].join('\n');
    hudT = 0; frames = 0; cost = 0; worst = 0;
  }
});

/** Drive frames by hand (automation / background tabs where rAF is throttled). */
function step(frames: number, dt = 1 / 60): void {
  for (let i = 0; i < frames; i++) controls.update(dt);
  const near = THREE.MathUtils.clamp(state.effectiveScale * 0.02, 1e-7, 0.05);
  camera.near = near;
  camera.updateProjectionMatrix();
  renderer.render(scene, camera);
}
(window as unknown as { pg: unknown }).pg = { controls, state, camera, free, renderer, step };
