/**
 * Glue between App and the phase-2 features: guided tours (TourPlayer), bookmarks (BookmarkStore)
 * and view links (#v=… hash). App creates one TourSession, spreads `actions()` into the UI actions,
 * routes the tour keys to it and calls `update()` every frame after FlyControls.update().
 */
import type { Anatomy } from '../anatomy/registry';
import type { AnatomyRuntime } from '../anatomy/runtime';
import type { Poi } from '../anatomy/types';
import { LAYERS } from '../anatomy/types';
import type { AppState } from '../app/state';
import type { FlyControls } from '../controls/FlyControls';
import { BELOW_SLACK, evalBelow, evalD, evalInfo } from '../sdf/evalScalar';
import { withWarpEstimate } from '../sdf/restMap';
import type { CNode, V3 } from '../sdf/types';
import type { UI, UIActions } from '../ui/UI';
import { storage } from '../ui/dom';
import { BookmarkStore } from './bookmarks';
import { TourPlayer } from './player';
import { RouteResolver } from './route';
import { decodeViewHash, encodeViewHash, viewDirection, viewUrl, yawPitchOf, type Bookmark, type SavedView } from './views';

export interface SessionHost {
  readonly state: AppState;
  readonly controls: FlyControls;
  readonly runtime: AnatomyRuntime;
  readonly anatomy: Anatomy;
  readonly pois: Poi[];
  readonly ui: UI;
  /** App.teleport: fade, jump, apply the point's layers / x-ray in the dark, toast its name. */
  teleport(poi: Poi): void;
  /**
   * Links (#v=…) and bookmarks are kept in the atlas space P, the same in every mode; the scan space
   * (scan mode, app/scanSpace.ts scanViewSpace) converts them to and from its runtime space S. Absent: P.
   */
  readonly viewSpace?: ViewSpace | null;
}

/** Conversion of saved views between the shared atlas space (links, bookmarks) and the runtime space. */
export interface ViewSpace {
  toApp(v: SavedView): SavedView;
  toShared(v: SavedView): SavedView;
}

/**
 * Free space (rest space, m) with every solid layer shown and no x-ray — the walls of a tour
 * (TourPlayer's TOUR_LAYERS), whatever the view on screen hides. The same min-query as
 * AnatomyRuntime.freeRest (the last nearest layer first, the others only below the best so far), so it
 * answers bit-identically to freeRest while all layers are shown.
 */
export function tourFree(anatomy: Anatomy): (x: number, y: number, z: number) => number {
  const roots: CNode[] = [];
  for (const id of LAYERS) {
    const L = anatomy.layers[id];
    if (L.solid && L.root) roots.push(L.geo ?? L.root);
  }
  let first = 0;
  return (x, y, z) => {
    const n = roots.length;
    if (!n) return Infinity;
    let best = evalD(roots[first], x, y, z), win = first;
    for (let i = 0; i < n; i++) {
      if (i === first) continue;
      const d = evalBelow(roots[i], x, y, z, best + BELOW_SLACK);
      if (d < best) { best = d; win = i; }
    }
    first = win;
    return best;
  };
}

/** Margin of the free-space estimate inside the body (sdf/restMap.ts withWarpEstimate). */
export const VIEW_FREE_MARGIN = 1.1;

/**
 * Free space for sizing the video camera (tours/cinema.ts planCinema, CinemaPilot): tourFree, but inside the
 * body hull an estimate of the warped walls' distance (sdf/restMap.ts withWarpEstimate) instead of the certified
 * bound — in scan mode the bound is 2.6× short in the stomach, and the camera flew it 2.4× smaller than in the
 * atlas: close along the folds, coarse seams refining in view («Путь пищи» 224–270 s). Outside the hull (the
 * face, the lips) the certified value as before: there the estimate overshoots (1.3× at the lips). Without
 * warped layers (the atlas) the same as tourFree.
 */
export function tourFreeView(anatomy: Anatomy): (x: number, y: number, z: number) => number {
  const cert = tourFree(anatomy);
  const hull = anatomy.hullGeo ?? anatomy.hull;
  if (!hull) return cert;
  return (x, y, z) => {
    const c = cert(x, y, z);
    if (!(c > 0) || !(evalD(hull, x, y, z) < 0)) return c;
    return Math.max(c, withWarpEstimate(VIEW_FREE_MARGIN, () => cert(x, y, z)));
  };
}

type SessionActions = Pick<UIActions,
  'getTours' | 'warmTours' | 'startTour' | 'stopTour' | 'pauseTour' | 'nextStop' | 'setTourSpeed' | 'setTourVoice' |
  'activeTourId' | 'getBookmarks' | 'saveBookmark' | 'goBookmark' | 'renameBookmark' | 'deleteBookmark' | 'viewLink'>;

export class TourSession {
  readonly player: TourPlayer;
  readonly bookmarks: BookmarkStore;
  readonly resolver: RouteResolver;
  private startT = -Infinity;

  constructor(private readonly host: SessionHost) {
    const A = host.anatomy;
    const info = { d: 0, tid: 0, lid: 0 };
    const freeAll = tourFree(A);
    this.resolver = new RouteResolver({
      paths: A.paths,
      pois: host.pois,
      labels: A.labels,
      lumenLabel: (p) => {
        if (!A.lumens) return null;
        evalInfo(A.lumens, p[0], p[1], p[2], info, true);
        return info.d < 0 ? A.labels[info.lid]?.key ?? null : null;
      },
      // routes are rest-space paths: the rest anatomy's free space (physiology animation moves only
      // what is drawn; FlightModel keeps colliding with the drawn walls). The duration estimate is the
      // flight with the tour's walls (all layers), whatever the view shows when the list is opened.
      free: freeAll,
    });
    this.player = new TourPlayer({
      controls: host.controls,
      state: host.state,
      resolver: this.resolver,
      // the autopilot's size cap and the leg-start teleports sample the rest-space path: rest free space
      // (the drawn free space at a rest point is meaningless while the walls breathe and beat)
      free: (x, y, z) => host.runtime.freeRest(x, y, z),
      // the leg-start teleports are computed under the layers of the view before (a stop may hide the skin
      // and the bones): they are sized with the tour's own walls, the layers the teleport restores
      freeAll,
      freeView: tourFreeView(A),
      teleport: (t) => host.teleport({
        id: 'tour', name: t.name, group: 'outside', pos: t.pos, look: t.look, scale: t.scale, layers: t.layers, xray: t.xray,
      }),
      modalOpen: () => host.ui.modalOpen,
      toast: (m) => host.ui.toast(m),
      onChange: (v) => host.ui.setTour(v, () => this.player.routeLines()),
    });
    this.bookmarks = new BookmarkStore(storage);
    host.controls.onTakeOver = () => this.player.stopTour('Экскурсия остановлена — управление у вас');
    // «Озвучка» is one setting (AppState.narration) for the tours, the card and the teleport points
    this.player.voice = host.state.narration && this.player.narrator.available;
    host.state.on((key, s) => {
      if (key === 'narration' && this.player.voice !== (s.narration && this.player.narrator.available)) this.player.setVoice(s.narration);
      // flying again after the tour finished: the «completed» bar goes away
      if (key === 'flying' && s.flying && this.player.view()?.phase === 'done') this.player.stopTour();
      // the autopilot only flies with collision and auto-scale on: turning either off hands control back
      if ((key === 'collision' && !s.collision) || (key === 'autoScale' && !s.autoScale)) {
        if (this.player.active && this.player.view()?.phase !== 'done') {
          this.player.stopTour(key === 'collision' ? 'Экскурсия остановлена: столкновения выключены' : 'Экскурсия остановлена: автомасштаб выключен');
        }
      }
    });
    // Esc while the pointer was locked during a tour (the browser swallows that key): stop the tour.
    // Dialogs unlock the pointer too — they only hold the tour.
    document.addEventListener('pointerlockchange', () => {
      if (host.controls.locked || !this.player.flying || host.ui.modalOpen) return;
      // the unlock requested when the tour started arrives asynchronously: not an Esc
      if (performance.now() - this.startT < 600) return;
      this.player.stopTour('Экскурсия остановлена — управление у вас');
    });
    window.addEventListener('hashchange', () => this.onHash());
    window.addEventListener('storage', (e) => { if (e.key === 'hv-bookmarks') this.bookmarks.reload(); });
  }

  actions(): SessionActions {
    const p = this.player;
    return {
      getTours: () => p.catalog(),
      warmTours: (cb) => p.warm(cb),
      // release the mouse first: the unlock event of a running flight must not reach the new tour
      // (an unlock during a tour means Esc — it would stop it)
      startTour: (id) => { this.startT = performance.now(); this.host.controls.unlock(); p.start(id); },
      stopTour: () => p.stopTour(p.view()?.phase === 'done' ? undefined : 'Экскурсия остановлена'),
      pauseTour: () => p.togglePause(),
      nextStop: () => p.next(),
      setTourSpeed: (k) => p.setSpeed(k),
      setTourVoice: (on) => {
        // the setting drives the player (state listener above)
        this.host.state.set('narration', on);
        if (on && p.narrator.available && !p.narrator.hasRussianVoice) this.host.ui.toast('Русский голос не найден — текст прочитает голос по умолчанию');
      },
      activeTourId: () => (p.active ? p.view()?.id ?? null : null),
      getBookmarks: () => this.bookmarks.list(),
      saveBookmark: (name) => {
        try { return this.bookmarks.add(this.sharedView(), name); } catch { return null; }
      },
      goBookmark: (b) => this.goView(b, b.name),
      renameBookmark: (id, name) => this.bookmarks.rename(id, name),
      deleteBookmark: (id) => this.bookmarks.remove(id),
      viewLink: (b) => viewUrl(location.href, b ?? this.sharedView()),
    };
  }

  /** Per frame, after FlyControls.update(). */
  update(dt: number): void {
    this.player.update(dt);
  }

  /** The user teleports / goes back / opens a link: the tour ends first (silently). */
  interrupt(): void {
    if (this.player.active) this.player.stopTour();
  }

  /** Keyboard (App.onKey, after its typing / modifier checks). True when handled. */
  tourKey(code: string): boolean {
    const p = this.player;
    if (!p.active || this.host.ui.modalOpen) return false;
    switch (code) {
      case 'KeyP': p.togglePause(); return true;
      case 'ArrowRight': p.next(); return true;
      case 'BracketLeft': p.stepSpeed(-1); this.host.ui.toast(`Скорость экскурсии: ×${String(p.speed).replace('.', ',')}`); return true;
      case 'BracketRight': p.stepSpeed(1); this.host.ui.toast(`Скорость экскурсии: ×${String(p.speed).replace('.', ',')}`); return true;
    }
    return false;
  }

  /** L: copy a link to the current view. */
  copyLink(): void {
    const url = viewUrl(location.href, this.sharedView());
    void this.host.ui.copyLink(url);
    try { history.replaceState(null, '', encodeViewHash(this.sharedView())); } catch { /* sandboxed */ }
  }

  /** The view on screen. */
  currentView(): SavedView {
    const c = this.host.controls, s = this.host.state;
    const pose = c.getPose();
    const d: V3 = [pose.look[0] - pose.pos[0], pose.look[1] - pose.pos[1], pose.look[2] - pose.pos[2]];
    const { yaw, pitch } = yawPitchOf(d);
    const layers = Object.fromEntries(LAYERS.map((l) => [l, !!s.layers[l]])) as SavedView['layers'];
    return { pos: [pose.pos[0], pose.pos[1], pose.pos[2]], yaw, pitch, scale: s.effectiveScale || s.userScale, layers, xray: s.xray };
  }

  /** The view on screen in the shared space of links and bookmarks (SessionHost.viewSpace). */
  sharedView(): SavedView {
    const v = this.currentView(), s = this.host.viewSpace;
    return s ? s.toShared(v) : v;
  }

  /** A link's / bookmark's view in the runtime space. */
  private appView<T extends SavedView>(v: T): T {
    const s = this.host.viewSpace;
    return s ? { ...v, ...s.toApp(v) } : v;
  }

  /**
   * Called once at start-up, after the default pose: a valid `#v=…` in the address replaces it
   * (no fade). Returns true when a view was applied.
   */
  applyInitialView(): boolean {
    const h = decodeViewHash(location.hash);
    if (!h) return false;
    const v = this.appView(h);
    const d = viewDirection(v.yaw, v.pitch);
    this.host.controls.setPose({
      pos: v.pos, look: [v.pos[0] + d[0], v.pos[1] + d[1], v.pos[2] + d[2]], scale: v.scale, layers: v.layers, xray: v.xray,
    });
    return true;
  }

  private onHash(): void {
    const h = decodeViewHash(location.hash);
    if (!h) return;
    const v = this.appView(h);
    // our own replaceState does not fire hashchange; a pasted / edited link does
    const cur = this.currentView();
    if (Math.hypot(v.pos[0] - cur.pos[0], v.pos[1] - cur.pos[1], v.pos[2] - cur.pos[2]) < Math.max(1e-6, v.scale * 0.01)) return;
    this.goView(h, 'Вид по ссылке');
  }

  private goView(shared: SavedView | Bookmark, name: string): void {
    this.interrupt();
    const v = this.appView(shared);
    const d = viewDirection(v.yaw, v.pitch);
    this.host.teleport({
      id: 'view', name, group: 'outside', pos: v.pos, look: [v.pos[0] + d[0], v.pos[1] + d[1], v.pos[2] + d[2]],
      scale: v.scale, layers: v.layers, xray: v.xray,
    });
  }
}
