/**
 * Pure geometry for the mini-map: a simplified front / side silhouette of the 1.75 m body
 * (A-pose, see anatomy/landmarks.ts) plus faint organ outlines, and the view-window maths.
 *
 * Map coordinates are metres with v pointing UP:
 *   front view: (u, v) = (x, y)  — seen from the front, the body's left (+X) is on the right
 *   side view:  (u, v) = (z, y)  — seen from the body's right side, the face (+Z) is on the right
 * No DOM here (unit-tested in node).
 */
import {
  AIRWAY, DIGESTIVE, HEAD, HEART, LIMBS, LUNGS, SACRUM, URINARY, VERTEBRAE, VESSELS,
} from '../anatomy/landmarks';
import type { SystemId } from '../anatomy/types';

export type Vec2 = [number, number];
export type MapView = 'front' | 'side';
export const MAP_VIEWS: MapView[] = ['front', 'side'];

/** Closed polygon (filled) or open polyline (stroked). */
export interface MapShape {
  pts: Vec2[];
  closed: boolean;
}

export interface OrganShape extends MapShape {
  system: SystemId;
  name: string;
}

export interface Bounds { u0: number; u1: number; v0: number; v1: number }

/** Extent of the body in each view (metres), used for fitting and clamping the windows. */
export const BODY_BOUNDS: Record<MapView, Bounds> = {
  front: { u0: -0.37, u1: 0.37, v0: -0.01, v1: 1.765 },
  side: { u0: -0.14, u1: 0.225, v0: -0.01, v1: 1.765 },
};

type P3 = readonly number[];

export function project(view: MapView, p: P3): Vec2 {
  return view === 'front' ? [p[0], p[1]] : [p[2], p[1]];
}

// ───────────────────────────── primitives ─────────────────────────────

export function ellipsePts(c: Vec2, rx: number, ry: number, rotDeg = 0, n = 28): Vec2[] {
  const a = (rotDeg * Math.PI) / 180, ca = Math.cos(a), sa = Math.sin(a);
  const out: Vec2[] = [];
  for (let i = 0; i < n; i++) {
    const t = (i / n) * Math.PI * 2;
    const x = Math.cos(t) * rx, y = Math.sin(t) * ry;
    out.push([c[0] + x * ca - y * sa, c[1] + x * sa + y * ca]);
  }
  return out;
}

const circle = (c: Vec2, r: number, n = 20): MapShape => ({ pts: ellipsePts(c, r, r, 0, n), closed: true });
const ellipse = (c: Vec2, rx: number, ry: number, rot = 0): MapShape => ({ pts: ellipsePts(c, rx, ry, rot), closed: true });
const poly = (pts: Vec2[]): MapShape => ({ pts, closed: true });

/**
 * Tapered capsule chain: a circle at every joint plus the quad between the outer common
 * tangents of consecutive circles. All parts are filled with the same colour, so their
 * union reads as one smooth limb.
 */
export function limbShapes(joints: { p: Vec2; r: number }[]): MapShape[] {
  const out: MapShape[] = joints.map((j) => circle(j.p, j.r));
  for (let i = 1; i < joints.length; i++) {
    const A = joints[i - 1], B = joints[i];
    const dx = B.p[0] - A.p[0], dy = B.p[1] - A.p[1];
    const d = Math.hypot(dx, dy);
    if (d <= Math.abs(A.r - B.r) + 1e-9) continue; // one circle contains the other
    const ux = dx / d, uy = dy / d, nx = -uy, ny = ux;
    const c = (A.r - B.r) / d, sn = Math.sqrt(Math.max(0, 1 - c * c));
    const t = (P: Vec2, r: number, sgn: number): Vec2 =>
      [P[0] + r * (c * ux + sgn * sn * nx), P[1] + r * (c * uy + sgn * sn * ny)];
    out.push(poly([t(A.p, A.r, 1), t(B.p, B.r, 1), t(B.p, B.r, -1), t(A.p, A.r, -1)]));
  }
  return out;
}

/** Polygon given as its left (u ≥ 0) half from top to bottom → mirrored closed outline. */
function mirroredOutline(left: Vec2[]): MapShape {
  const right = left.slice().reverse().filter((p) => p[0] > 1e-6).map(([u, v]) => [-u, v] as Vec2);
  return poly([...left, ...right]);
}

const mirrorShape = (s: MapShape): MapShape => ({ ...s, pts: s.pts.map(([u, v]) => [-u, v] as Vec2) });

// ───────────────────────────── body silhouette ─────────────────────────────

function frontBody(): MapShape[] {
  const left: MapShape[] = [];
  // ear
  left.push(ellipse([0.077, 1.623], 0.011, 0.03));
  // deltoid
  left.push(circle([0.183, 1.417], 0.05));
  // arm: shoulder → elbow → wrist (LIMBS), then the hand seen edge-on
  const sh = project('front', LIMBS.shoulder), el = project('front', LIMBS.elbow), wr = project('front', LIMBS.wrist);
  const dx = wr[0] - el[0], dy = wr[1] - el[1], dl = Math.hypot(dx, dy) || 1;
  const down: Vec2 = [dx / dl, dy / dl];
  const along = (k: number): Vec2 => [wr[0] + down[0] * k, wr[1] + down[1] * k];
  left.push(...limbShapes([
    { p: [sh[0] + 0.004, sh[1] - 0.004], r: LIMBS.upperArmR[0] },
    { p: el, r: LIMBS.upperArmR[1] },
  ]));
  left.push(...limbShapes([
    { p: el, r: LIMBS.forearmR[0] },
    { p: wr, r: LIMBS.forearmR[1] },
  ]));
  left.push(...limbShapes([
    { p: wr, r: 0.02 }, { p: along(0.07), r: 0.022 }, { p: along(0.18), r: 0.011 },
  ]));
  // leg: hip → knee → ankle, foot from the front
  const hip = project('front', LIMBS.hip), knee = project('front', LIMBS.knee), ank = project('front', LIMBS.ankle);
  left.push(...limbShapes([
    { p: hip, r: LIMBS.thighR[0] },
    { p: [(hip[0] + knee[0]) / 2, 0.70], r: 0.067 },
    { p: knee, r: LIMBS.calfR[0] },
    { p: [knee[0] + 0.002, 0.37], r: LIMBS.calfR[0] },
    { p: ank, r: 0.03 },
  ]));
  left.push(ellipse([ank[0] + 0.006, 0.03], 0.042, 0.032));

  const out: MapShape[] = [];
  // head (vertex 1.75, chin ≈ 1.52)
  out.push(ellipse([0, (HEAD.vertex[1] + HEAD.chin[1]) / 2], 0.077, (HEAD.vertex[1] - HEAD.chin[1]) / 2 + 0.002));
  // neck
  out.push(poly([[-0.05, 1.545], [0.05, 1.545], [0.058, 1.47], [0.066, 1.44], [-0.066, 1.44], [-0.058, 1.47]]));
  // torso from neck base to crotch (TORSO.sections half-widths)
  out.push(mirroredOutline([
    [0, 1.476], [0.06, 1.474], [0.11, 1.46], [0.155, 1.448], [0.178, 1.436], [0.172, 1.40],
    [0.162, 1.38], [0.16, 1.27], [0.148, 1.17], [0.138, 1.06], [0.155, 0.98], [0.172, 0.92],
    [0.17, 0.86], [0.15, 0.82], [0.07, 0.795], [0, 0.785],
  ]));
  for (const s of left) out.push(s, mirrorShape(s));
  return out;
}

function sideBody(): MapShape[] {
  const out: MapShape[] = [];
  // head + neck profile (nose, lips and chin follow HEAD landmarks)
  out.push(poly([
    [HEAD.vertex[2], HEAD.vertex[1]], [0.03, 1.744], [0.062, 1.724], [0.083, 1.695],
    [HEAD.glabella[2], HEAD.glabella[1]], [HEAD.nasion[2], HEAD.nasion[1]], [0.088, 1.64], [0.104, 1.618],
    [HEAD.noseTip[2], HEAD.noseTip[1]], [0.110, 1.589], [HEAD.subnasale[2], HEAD.subnasale[1]],
    [0.098, 1.576], [0.100, 1.568], [0.094, HEAD.mouthCenter[1]], [0.095, 1.554], [0.089, 1.541],
    [HEAD.chin[2], HEAD.chin[1]], [0.080, 1.512], [0.05, 1.5], [0.044, 1.48], [0.046, 1.44],
    [-0.062, 1.44], [-0.06, 1.48], [-0.062, 1.53], [-0.082, 1.57], [-0.098, 1.6], [-0.107, 1.64],
    [-0.105, 1.68], [-0.092, 1.715], [-0.062, 1.74],
  ]));
  // torso (TORSO.sections front / back)
  out.push(poly([
    [0.046, 1.46], [0.065, 1.44], [0.095, 1.38], [0.112, 1.3], [0.115, 1.27], [0.108, 1.17],
    [0.098, 1.06], [0.1, 0.98], [0.092, 0.92], [0.08, 0.85], [0.045, 0.8], [-0.02, 0.785],
    [-0.085, 0.8], [-0.12, 0.85], [-0.13, 0.92], [-0.112, 0.98], [-0.112, 1.06], [-0.125, 1.17],
    [-0.135, 1.27], [-0.12, 1.38], [-0.085, 1.44], [-0.062, 1.46],
  ]));
  out.push(ellipse([-0.07, 0.885], 0.065, 0.075));
  // leg
  const hip = project('side', LIMBS.hip), knee = project('side', LIMBS.knee), ank = project('side', LIMBS.ankle);
  out.push(...limbShapes([
    { p: hip, r: LIMBS.thighR[0] },
    { p: [0, 0.70], r: 0.066 },
    { p: [knee[0] + 0.003, knee[1]], r: 0.049 },
    { p: [knee[0] - 0.017, 0.36], r: 0.052 },
    { p: ank, r: 0.03 },
  ]));
  out.push(poly([
    [-0.072, 0], [-0.08, 0.025], [-0.07, 0.06], [-0.04, 0.085], [0, 0.088], [0.04, 0.07],
    [0.1, 0.048], [0.16, 0.032], [0.205, 0.022], [0.215, 0.01], [0.21, 0],
  ]));
  // arm (both arms coincide in this view) + hand seen flat
  const sh = project('side', LIMBS.shoulder), el = project('side', LIMBS.elbow), wr = project('side', LIMBS.wrist);
  out.push(...limbShapes([
    { p: sh, r: 0.05 }, { p: el, r: LIMBS.upperArmR[1] },
  ]));
  out.push(...limbShapes([
    { p: el, r: LIMBS.forearmR[0] }, { p: wr, r: LIMBS.forearmR[1] },
  ]));
  const dz = wr[0] - el[0], dy = wr[1] - el[1];
  const rot = (Math.atan2(dz, -dy) * 180) / Math.PI;
  const dl = Math.hypot(dz, dy) || 1;
  out.push(ellipse([wr[0] + (dz / dl) * 0.09, wr[1] + (dy / dl) * 0.09], 0.043, 0.093, rot));
  return out;
}

let bodyCache: Record<MapView, MapShape[]> | null = null;

export function bodyShapes(view: MapView): MapShape[] {
  bodyCache ??= { front: frontBody(), side: sideBody() };
  return bodyCache[view];
}

// ───────────────────────────── organ outlines ─────────────────────────────

function organs(view: MapView): OrganShape[] {
  const P = (p: P3) => project(view, p);
  const line = (pts: P3[]): Vec2[] => pts.map(P);
  const front = view === 'front';
  const out: OrganShape[] = [];
  const add = (system: SystemId, name: string, s: MapShape) => out.push({ ...s, system, name });

  // brain (≈ brainEnvelope cerebrum) + cerebellum
  if (front) add('nervous', 'Головной мозг', ellipse([0, 1.68], 0.066, 0.058));
  else {
    add('nervous', 'Головной мозг', ellipse([-0.01, 1.68], 0.084, 0.058));
    add('nervous', 'Мозжечок', ellipse([-0.058, 1.624], 0.032, 0.025));
  }
  // eyes
  if (front) {
    add('sensory', 'Глаз', circle(P(HEAD.eyeL), 0.012, 14));
    add('sensory', 'Глаз', circle(P(HEAD.eyeR), 0.012, 14));
  } else {
    add('sensory', 'Глаз', circle(P(HEAD.eyeL), 0.012, 14));
    add('sensory', 'Ушная раковина', ellipse(P(HEAD.auricleL), 0.017, 0.031));
  }
  // nasal cavity + airway
  const nc = AIRWAY.nasalCavity;
  if (front) add('respiratory', 'Носовая полость', poly([[-nc.xHalf, nc.yMin], [nc.xHalf, nc.yMin], [nc.xHalf, nc.yMax], [-nc.xHalf, nc.yMax]]));
  else add('respiratory', 'Носовая полость', poly([[nc.zBack, nc.yMin], [nc.zFront, nc.yMin], [nc.zFront - 0.01, nc.yMax], [nc.zBack, nc.yMax]]));
  add('respiratory', 'Дыхательные пути', {
    pts: line(front
      ? [AIRWAY.larynx, AIRWAY.tracheaTop, AIRWAY.carina]
      : [AIRWAY.choanae, AIRWAY.nasopharynx, AIRWAY.oropharynx, AIRWAY.laryngopharynx, AIRWAY.larynx, AIRWAY.tracheaTop, AIRWAY.carina]),
    closed: false,
  });
  add('respiratory', 'Правый бронх', { pts: line([AIRWAY.carina, AIRWAY.hilumR]), closed: false });
  add('respiratory', 'Левый бронх', { pts: line([AIRWAY.carina, AIRWAY.hilumL]), closed: false });
  for (const [name, L] of [['Правое лёгкое', LUNGS.right], ['Левое лёгкое', LUNGS.left]] as const) {
    add('respiratory', name, ellipse(P(L.center), front ? L.radii[0] : L.radii[2], L.radii[1]));
  }
  // heart (long axis from the base towards the apex) + great vessels
  const hc = P(HEART.center), ap = P(HEART.apex);
  const hAng = (Math.atan2(ap[1] - hc[1], ap[0] - hc[0]) * 180) / Math.PI;
  add('cardiovascular', 'Сердце', front ? ellipse(hc, 0.062, 0.046, hAng) : ellipse(hc, 0.05, 0.056, hAng * 0.3));
  add('cardiovascular', 'Аорта', { pts: line(VESSELS.aorta), closed: false });
  // digestive
  add('digestive', 'Пищевод', { pts: line(DIGESTIVE.esophagus), closed: false });
  const L = DIGESTIVE.liver;
  add('digestive', 'Печень', ellipse(P(L.center), front ? L.radii[0] : L.radii[2], L.radii[1]));
  const sb = P(DIGESTIVE.stomachBody);
  add('digestive', 'Желудок', front ? ellipse([sb[0] - 0.012, sb[1] + 0.005], 0.05, 0.058, 25) : ellipse([sb[0] - 0.005, sb[1] + 0.005], 0.042, 0.058));
  const b = DIGESTIVE.smallIntestineBox;
  const [u0, u1] = front ? [b.min[0], b.max[0]] : [b.min[2], b.max[2]];
  add('digestive', 'Тонкая кишка', poly([[u0, b.min[1]], [u1, b.min[1]], [u1, b.max[1]], [u0, b.max[1]]]));
  add('digestive', 'Толстая кишка', { pts: line(DIGESTIVE.colon), closed: false });
  // urinary
  for (const k of [URINARY.kidneyR, URINARY.kidneyL]) {
    add('urinary', 'Почка', ellipse(P(k.center), front ? k.radii[0] : k.radii[2], k.radii[1]));
  }
  add('urinary', 'Мочевой пузырь', circle(P(URINARY.bladder.center), URINARY.bladder.radius, 16));
  // spine (side view only — in the front view it would hide the airway)
  if (!front) {
    add('skeletal', 'Позвоночник', { pts: [...VERTEBRAE.map((v) => P(v.c)), P(SACRUM.top), P(SACRUM.tip)], closed: false });
  }
  return out;
}

let organCache: Record<MapView, OrganShape[]> | null = null;

export function organShapes(view: MapView): OrganShape[] {
  organCache ??= { front: organs('front'), side: organs('side') };
  return organCache[view];
}

/** SVG path data for a shape (in map metres; the caller transforms to pixels). */
export function shapePath(s: MapShape, digits = 4): string {
  if (s.pts.length === 0) return '';
  const f = (n: number) => +n.toFixed(digits);
  let d = `M${f(s.pts[0][0])} ${f(s.pts[0][1])}`;
  for (let i = 1; i < s.pts.length; i++) d += `L${f(s.pts[i][0])} ${f(s.pts[i][1])}`;
  return s.closed ? `${d}Z` : d;
}

// ───────────────────────────── view windows ─────────────────────────────

/** Visible map window: centre (metres) and scale (pixels per metre). */
export interface MapWindow { cu: number; cv: number; s: number }
export interface PanelRect { x: number; y: number; w: number; h: number }

/**
 * Horizontal extent of the trunk + head in each view. In the close-up the window prefers to
 * show this whole cross-section (front-to-back / side-to-side) when the camera still fits.
 */
export const CORE_BOUNDS: Record<MapView, { u0: number; u1: number }> = {
  front: { u0: -0.18, u1: 0.18 },
  side: { u0: -0.14, u1: 0.12 },
};

/** Zoom factor of the «close-up» mode relative to the whole-body fit. */
export const MAP_ZOOM = 2.2;
/** The whole-body window may shrink its scale down to this fraction to keep the camera on the map. */
export const MAP_MIN_FULL = 0.7;

function fitScale(b: Bounds, p: PanelRect, pad = 0): number {
  return Math.min(p.w / (b.u1 - b.u0 + 2 * pad), p.h / (b.v1 - b.v0 + 2 * pad));
}

const clamp = (x: number, a: number, b: number) => (a > b ? (a + b) / 2 : Math.min(b, Math.max(a, x)));

/** Scale at which the whole body fits in both panels (same scale for both views). */
export function bodyFitScale(panels: Record<MapView, PanelRect>, bounds: Record<MapView, Bounds> = BODY_BOUNDS): number {
  return Math.min(fitScale(bounds.front, panels.front, 0.02), fitScale(bounds.side, panels.side, 0.02));
}

/**
 * Compute the windows for both views.
 * - 'full': the whole body; when `cam` is just outside the body bounds the window grows a
 *   little (scale ≥ MAP_MIN_FULL × fit) so the observer stays on the map; the body always stays
 *   fully visible.
 * - 'zoom': MAP_ZOOM× close-up centred on the camera, clamped to the body bounds.
 * `bounds`: the body's extent (default the atlas body's; the scan's in scan mode, ui/scanSilhouette.ts).
 */
export function computeWindows(
  mode: 'full' | 'zoom',
  panels: Record<MapView, PanelRect>,
  cam: Record<MapView, Vec2> | null,
  bounds: Record<MapView, Bounds> = BODY_BOUNDS,
): Record<MapView, MapWindow> {
  const sBody = bodyFitScale(panels, bounds);
  const out = {} as Record<MapView, MapWindow>;
  if (mode === 'zoom') {
    const s = sBody * MAP_ZOOM;
    for (const v of MAP_VIEWS) {
      const B = bounds[v], P = panels[v];
      const hw = P.w / s / 2, hh = P.h / s / 2;
      const c = cam?.[v] ?? [(B.u0 + B.u1) / 2, (B.v0 + B.v1) / 2];
      let cu = clamp(c[0], B.u0 + hw, B.u1 - hw);
      // keep the whole trunk cross-section in view while the camera stays comfortably inside
      const C = CORE_BOUNDS[v];
      const core = clamp(c[0], C.u1 - hw, C.u0 + hw);
      if (Math.abs(core - c[0]) <= hw * 0.85) cu = core;
      out[v] = { s, cu, cv: clamp(c[1], B.v0 + hh, B.v1 - hh) };
    }
    return out;
  }
  // full: the whole body; the window may grow a little (down to MAP_MIN_FULL × scale) so an
  // observer hovering near the body stays on the map. Farther away the marker sits on the edge.
  const ext: Record<MapView, Bounds> = { front: { ...bounds.front }, side: { ...bounds.side } };
  if (cam) {
    for (const v of MAP_VIEWS) {
      const E = ext[v], m = 0.06;
      E.u0 = Math.min(E.u0, cam[v][0] - m); E.u1 = Math.max(E.u1, cam[v][0] + m);
      E.v0 = Math.min(E.v0, cam[v][1] - m); E.v1 = Math.max(E.v1, cam[v][1] + m);
    }
  }
  const s = Math.max(sBody * MAP_MIN_FULL,
    Math.min(sBody, fitScale(ext.front, panels.front, 0.02), fitScale(ext.side, panels.side, 0.02)));
  const pad = 0.02;
  for (const v of MAP_VIEWS) {
    const B = bounds[v], E = ext[v], P = panels[v];
    const hw = P.w / s / 2, hh = P.h / s / 2;
    // centre on the extended bounds but never cut the body off
    out[v] = {
      s,
      cu: clamp((E.u0 + E.u1) / 2, B.u1 + pad - hw, B.u0 - pad + hw),
      cv: clamp((E.v0 + E.v1) / 2, B.v1 + pad - hh, B.v0 - pad + hh),
    };
  }
  return out;
}

/** Map metres → panel pixels. */
export function toPixels(win: MapWindow, panel: PanelRect, p: Vec2): Vec2 {
  return [panel.x + panel.w / 2 + (p[0] - win.cu) * win.s, panel.y + panel.h / 2 - (p[1] - win.cv) * win.s];
}

/** SVG transform for a group whose children are in map metres. */
export function windowTransform(win: MapWindow, panel: PanelRect): string {
  const tx = panel.x + panel.w / 2 - win.cu * win.s;
  const ty = panel.y + panel.h / 2 + win.cv * win.s;
  return `translate(${tx.toFixed(2)} ${ty.toFixed(2)}) scale(${win.s.toFixed(4)} ${(-win.s).toFixed(4)})`;
}

/** Exponential approach of one window to another (scale interpolated in log space). */
export function lerpWindow(a: MapWindow, b: MapWindow, t: number): MapWindow {
  return {
    cu: a.cu + (b.cu - a.cu) * t,
    cv: a.cv + (b.cv - a.cv) * t,
    s: Math.exp(Math.log(a.s) + (Math.log(b.s) - Math.log(a.s)) * t),
  };
}

export function windowsClose(a: MapWindow, b: MapWindow): boolean {
  return Math.abs(a.cu - b.cu) * b.s < 0.2 && Math.abs(a.cv - b.cv) * b.s < 0.2 && Math.abs(a.s / b.s - 1) < 0.002;
}
