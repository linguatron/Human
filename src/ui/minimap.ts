/**
 * Mini-map (bottom-left): front and side silhouettes of the body with faint organ outlines,
 * the observer position and a facing-direction tick. Zooms in automatically inside the body.
 */
import { h, nextId, prefersReducedMotion, s, setText, storage } from './dom';
import { icon } from './icons';
import { systemColor } from './format';
import {
  BODY_BOUNDS, MAP_VIEWS, bodyShapes, computeWindows, lerpWindow, organShapes, project, shapePath, toPixels,
  windowTransform, windowsClose, type Bounds, type MapShape, type MapView, type MapWindow, type OrganShape, type PanelRect, type Vec2,
} from './silhouette';
import type { MapSpace } from './scanSilhouette';

export type MiniMapMode = 'auto' | 'full' | 'zoom';
const MODES: MiniMapMode[] = ['auto', 'full', 'zoom'];
const MODE_NAMES: Record<MiniMapMode, string> = { auto: 'Авто', full: 'Весь рост', zoom: 'Крупно' };
const MODE_KEY = 'hv-minimap-mode';

const W = 150, H = 178, LABEL_H = 14;
const PANELS: Record<MapView, PanelRect> = {
  front: { x: 0, y: 0, w: 78, h: H },
  side: { x: 88, y: 0, w: 62, h: H },
};

type V3 = [number, number, number];

interface Marker { g: SVGGElement; dot: SVGCircleElement; tick: SVGLineElement }

/** Fewer points than this per route polyline (the mini-map is ≈ 150 px wide). */
const ROUTE_MAX_POINTS = 240;

export class MiniMap {
  readonly el: HTMLElement;
  private readonly modeBtn: HTMLButtonElement;
  private readonly content = {} as Record<MapView, SVGGElement>;
  private readonly markers = {} as Record<MapView, Marker>;
  private readonly routes = {} as Record<MapView, SVGPathElement>;
  private readonly bodies = {} as Record<MapView, SVGGElement>;
  private readonly organs = {} as Record<MapView, SVGGElement>;
  /** The body's extent per view (the atlas', or the scan's: setSpace). */
  private bounds: Record<MapView, Bounds> = BODY_BOUNDS;
  private pendingSpace: (() => MapSpace) | null = null;
  private mode: MiniMapMode = 'auto';
  private visible = false;
  private cur: Record<MapView, MapWindow> | null = null;
  private target: Record<MapView, MapWindow> | null = null;
  private cam: Record<MapView, Vec2> | null = null;
  private dir: V3 | null = null;
  private raf = 0;
  private lastT = 0;
  private inside = false;

  constructor(private readonly opts: { onClose(): void }) {
    const saved = storage.get(MODE_KEY) as MiniMapMode | null;
    if (saved && MODES.includes(saved)) this.mode = saved;

    const svg = s('svg', {
      class: 'hv-mm-svg', width: W, height: H + LABEL_H, viewBox: `0 0 ${W} ${H + LABEL_H}`,
      role: 'img', 'aria-label': 'Положение наблюдателя на силуэте тела: спереди и сбоку',
    });
    const defs = s('defs');
    svg.appendChild(defs);
    for (const v of MAP_VIEWS) {
      const P = PANELS[v];
      const clipId = nextId('hv-mm-clip');
      defs.appendChild(s('clipPath', { id: clipId }, s('rect', { x: P.x, y: P.y, width: P.w, height: P.h, rx: 6 })));
      const content = s('g', { class: 'hv-mm-content' });
      // floor line (y = 0) — a reference when the observer is outside the body
      content.appendChild(s('path', { class: 'hv-mm-floor', d: 'M-20 0L20 0', 'vector-effect': 'non-scaling-stroke' }));
      const body = s('g', { class: 'hv-mm-body' });
      this.bodies[v] = body;
      this.fillBody(v, bodyShapes(v), false);
      content.appendChild(body);
      const org = s('g', { class: 'hv-mm-organs' });
      this.organs[v] = org;
      this.fillOrgans(org, organShapes(v));
      content.appendChild(org);
      // guided tour route (setRoute)
      const route = s('path', { class: 'hv-mm-route', d: '', 'vector-effect': 'non-scaling-stroke' });
      content.appendChild(route);
      this.routes[v] = route;
      this.content[v] = content;
      const tick = s('line', { class: 'hv-mm-tick', x1: 0, y1: 0, x2: 0, y2: 0 });
      const dot = s('circle', { class: 'hv-mm-dot', r: 3.6, cx: 0, cy: 0 });
      const mg = s('g', { class: 'hv-mm-marker' }, tick, dot);
      this.markers[v] = { g: mg, dot, tick };
      svg.append(
        s('rect', { class: 'hv-mm-panel', x: P.x + 0.5, y: P.y + 0.5, width: P.w - 1, height: P.h - 1, rx: 6 }),
        s('g', { 'clip-path': `url(#${clipId})` }, content),
        mg,
        s('text', { class: 'hv-mm-label', x: P.x + P.w / 2, y: H + LABEL_H - 3, 'text-anchor': 'middle' }, v === 'front' ? 'спереди' : 'сбоку'),
      );
    }

    this.modeBtn = h('button', { class: 'hv-mm-btn hv-mm-mode', type: 'button', onclick: () => this.cycleMode() });
    this.el = h('section', { class: 'hv-minimap hv-glass', 'aria-label': 'Мини-карта' },
      h('div', { class: 'hv-mm-head' },
        h('span', { class: 'hv-mm-title' }, icon('map', 14), 'Карта'),
        this.modeBtn,
        h('button', { class: 'hv-mm-btn hv-mm-close', type: 'button', 'aria-label': 'Скрыть мини-карту (V)', title: 'V — скрыть', onclick: () => this.opts.onClose() }, icon('close', 14)),
      ),
      svg,
    );
    this.renderModeBtn();
  }

  get isVisible(): boolean { return this.visible; }

  /**
   * The body the map shows (scan mode: the scanned hull's silhouettes and the organs moved into its space,
   * ui/scanSilhouette.ts; the camera positions update() gets are in the same space).
   */
  setSpace(space: MapSpace | (() => MapSpace)): void {
    // (built when the map is first shown: tracing the scan's outlines takes ≈ 0.1 s)
    if (typeof space === 'function') {
      this.pendingSpace = space;
      if (this.visible) this.resolveSpace();
      return;
    }
    this.pendingSpace = null;
    this.bounds = space.bounds;
    for (const v of MAP_VIEWS) {
      this.fillBody(v, space.body[v], true);
      this.fillOrgans(this.organs[v], space.organs ? space.organs(v) : organShapes(v));
    }
    this.cur = null;
    this.retarget();
  }

  private resolveSpace(): void {
    const f = this.pendingSpace;
    if (!f) return;
    this.pendingSpace = null;
    try {
      this.setSpace(f());
    } catch (e) {
      console.warn('[minimap] the scan outline is unavailable, the atlas body is shown:', e);
    }
  }

  /** The body silhouette: one path per shape (the atlas' overlapping limbs), or one even-odd path (traced outlines with holes). */
  private fillBody(v: MapView, shapes: readonly MapShape[], evenOdd: boolean): void {
    const g = this.bodies[v];
    g.replaceChildren();
    if (evenOdd) g.appendChild(s('path', { d: shapes.map((sh) => shapePath(sh)).join(''), 'fill-rule': 'evenodd' }));
    else for (const sh of shapes) g.appendChild(s('path', { d: shapePath(sh) }));
  }

  private fillOrgans(g: SVGGElement, shapes: readonly OrganShape[]): void {
    g.replaceChildren();
    for (const o of shapes) {
      const c = systemColor(o.system);
      g.appendChild(s('path', {
        d: shapePath(o), stroke: c, fill: o.closed ? c : 'none', 'fill-opacity': o.closed ? 0.1 : null,
        'vector-effect': 'non-scaling-stroke',
      }, s('title', null, o.name)));
    }
  }

  setVisible(on: boolean): void {
    this.visible = on;
    this.el.toggleAttribute('hidden', !on);
    if (on) { this.resolveSpace(); this.cur = null; this.retarget(); }
    else this.stop();
  }

  /** Draw the route of the running guided tour (null / empty: none). */
  setRoute(lines: readonly V3[][] | null): void {
    for (const v of MAP_VIEWS) {
      let d = '';
      for (const line of lines ?? []) {
        if (line.length < 2) continue;
        const step = Math.max(1, Math.ceil(line.length / ROUTE_MAX_POINTS));
        const pts = line.filter((_, i) => i % step === 0 || i === line.length - 1).map((p) => project(v, p));
        d += shapePath({ pts, closed: false });
      }
      this.routes[v].setAttribute('d', d);
    }
  }

  private cycleMode(): void {
    this.mode = MODES[(MODES.indexOf(this.mode) + 1) % MODES.length];
    storage.set(MODE_KEY, this.mode);
    this.renderModeBtn();
    this.retarget();
  }

  private renderModeBtn(): void {
    setText(this.modeBtn, MODE_NAMES[this.mode]);
    this.modeBtn.setAttribute('aria-label', `Масштаб карты: ${MODE_NAMES[this.mode]}. Нажмите, чтобы сменить`);
    this.modeBtn.title = 'Масштаб: авто / весь рост / крупно';
  }

  /**
   * New observer sample (≈10 Hz).
   * @param pos camera position (metres)
   * @param dir unit facing direction, or null when unknown
   * @param inside the observer is inside the body (auto mode zooms in)
   */
  update(pos: V3, dir: V3 | null, inside: boolean): void {
    if (!this.visible) return;
    this.cam = { front: project('front', pos), side: project('side', pos) };
    this.dir = dir;
    this.inside = inside;
    this.retarget();
  }

  private retarget(): void {
    if (!this.visible) return;
    const zoom = this.mode === 'zoom' || (this.mode === 'auto' && this.inside);
    this.target = computeWindows(zoom ? 'zoom' : 'full', PANELS, this.cam, this.bounds);
    if (!this.cur || prefersReducedMotion()) {
      this.cur = this.target;
      this.draw();
      return;
    }
    if (MAP_VIEWS.every((v) => windowsClose(this.cur![v], this.target![v]))) {
      this.cur = this.target;
      this.draw();
      return;
    }
    if (!this.raf) {
      this.lastT = performance.now();
      this.raf = requestAnimationFrame((t) => this.step(t));
    }
  }

  private step(t: number): void {
    this.raf = 0;
    if (!this.cur || !this.target || !this.visible) return;
    const dt = Math.min(0.1, Math.max(0, (t - this.lastT) / 1000));
    this.lastT = t;
    const k = 1 - Math.exp(-dt * 9);
    let done = true;
    for (const v of MAP_VIEWS) {
      this.cur[v] = lerpWindow(this.cur[v], this.target[v], k);
      if (windowsClose(this.cur[v], this.target[v])) this.cur[v] = this.target[v];
      else done = false;
    }
    this.draw();
    if (!done) this.raf = requestAnimationFrame((tt) => this.step(tt));
  }

  private stop(): void {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
  }

  private draw(): void {
    if (!this.cur) return;
    for (const v of MAP_VIEWS) {
      const P = PANELS[v], win = this.cur[v];
      this.content[v].setAttribute('transform', windowTransform(win, P));
      const m = this.markers[v];
      if (!this.cam) { m.g.style.display = 'none'; continue; }
      m.g.style.display = '';
      const [px, py] = toPixels(win, P, this.cam[v]);
      const pad = 4;
      const cx = Math.min(P.x + P.w - pad, Math.max(P.x + pad, px));
      const cy = Math.min(P.y + P.h - pad, Math.max(P.y + pad, py));
      const off = cx !== px || cy !== py;
      m.g.classList.toggle('is-off', off);
      m.dot.setAttribute('cx', cx.toFixed(1));
      m.dot.setAttribute('cy', cy.toFixed(1));
      let tx = cx, ty = cy;
      if (this.dir && !off) {
        const d = v === 'front' ? [this.dir[0], this.dir[1]] : [this.dir[2], this.dir[1]];
        tx = cx + d[0] * 12;
        ty = cy - d[1] * 12;
      }
      m.tick.setAttribute('x1', cx.toFixed(1));
      m.tick.setAttribute('y1', cy.toFixed(1));
      m.tick.setAttribute('x2', tx.toFixed(1));
      m.tick.setAttribute('y2', ty.toFixed(1));
    }
  }

  dispose(): void {
    this.stop();
  }
}
