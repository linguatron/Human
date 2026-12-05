/**
 * Touch input on the scene canvas (DOM side of src/controls/touchGestures.ts) and the input mode.
 *
 * - Fingers (and pens) on the canvas feed the gesture recogniser: stick, look, pinch. The canvas
 *   gets `touch-action: none` (no page scroll / zoom from gestures that start on the scene).
 * - Input mode: 'touch' on coarse-pointer devices and after any touch; 'mouse' after a mouse button
 *   press on a device that has a fine pointer (hybrid laptops switch back and forth; a phone never
 *   leaves 'touch'). The overlay shows the stick and the buttons in touch mode only — both inputs
 *   always work.
 * - Fingers are dropped when the page is hidden, the window loses focus or the orientation changes
 *   (pointercancel is not guaranteed there).
 *
 * - Optional look by turning the device (touchGyro.ts), switched on from the «Ещё» sheet.
 *
 * The overlay (src/ui/touchpad.ts) binds to this object through `TouchSource`.
 */
import { DeviceGyro, gyroSupported, type GyroResult } from './touchGyro';
import { TouchGestures, joyRadius, zoneAt, type TouchButton, type TouchView } from './touchGestures';

export type InputMode = 'mouse' | 'touch';

/** What the overlay needs: the mode, redraws, and the on-screen buttons. */
export interface TouchSource {
  readonly mode: InputMode;
  /** No fine pointer at all (phones, tablets without a mouse): keyboard hints are pointless. */
  readonly touchOnly: boolean;
  /** Redraw the stick / pinch / buttons (called at most once per frame). */
  onView: ((v: TouchView) => void) | null;
  /** The input mode changed. */
  onMode: ((m: InputMode) => void) | null;
  /** An on-screen button: up / down held per pointer, sprint toggles on press. */
  setButton(b: TouchButton, on: boolean, pointerId?: number): void;
  view(): TouchView;
  /** Drag-to-look speed multiplier (1 = default). */
  lookSpeed: number;
  /** The browser has device orientation (the toggle is offered). */
  readonly gyroAvailable: boolean;
  readonly gyroOn: boolean;
  /** Switch the device-orientation look; call from a tap (iOS permission prompt). */
  setGyro(on: boolean): Promise<GyroResult>;
}

/** Look speed presets offered in the «Ещё» sheet. */
export const LOOK_SPEEDS = [0.6, 1, 1.6] as const;

function media(q: string): boolean {
  try {
    return typeof window !== 'undefined' && typeof window.matchMedia === 'function' && window.matchMedia(q).matches;
  } catch {
    return false;
  }
}

export class TouchInput implements TouchSource {
  readonly gestures = new TouchGestures();
  readonly gyro = new DeviceGyro();
  mode: InputMode;
  /** Drag-to-look speed multiplier (FlyControls.touchSensitivity × this). */
  lookSpeed = 1;
  touchOnly: boolean;
  onView: ((v: TouchView) => void) | null = null;
  onMode: ((m: InputMode) => void) | null = null;
  /** A finger touched the scene (FlyControls starts "touch flight": state.flying). */
  onEngage: (() => void) | null = null;
  /** Fingers by pointer id that belong to the scene (ignore others' moves / ups). */
  private readonly ids = new Set<number>();
  private readonly off: (() => void)[] = [];
  private w = 0;
  private h = 0;
  /** Canvas origin in the viewport (measured on touch-down / resize: no layout reads per move). */
  private ox = 0;
  private oy = 0;

  constructor(readonly dom: HTMLElement) {
    this.touchOnly = media('(pointer: coarse)') && !media('(any-pointer: fine)');
    this.mode = media('(pointer: coarse)') ? 'touch' : 'mouse';
    const st = (dom as Partial<HTMLElement>).style;
    if (st) {
      st.touchAction = 'none';
      st.setProperty?.('-webkit-user-select', 'none');
      st.setProperty?.('-webkit-touch-callout', 'none');
      st.userSelect = 'none';
    }
    this.measure();
    this.listen();
  }

  setButton(b: TouchButton, on: boolean, pointerId = 0): void {
    this.gestures.setButton(b, on, pointerId);
    if (on) { this.setMode('touch'); this.onEngage?.(); }
  }

  view(): TouchView { return this.gestures.view(); }

  get gyroAvailable(): boolean { return gyroSupported(); }
  get gyroOn(): boolean { return this.gyro.on; }

  setGyro(on: boolean): Promise<GyroResult> {
    if (!on) { this.gyro.disable(); return Promise.resolve('unsupported'); }
    return this.gyro.enable();
  }

  /** Redraw the overlay if something changed (FlyControls.update, once per frame). */
  flush(): void {
    if (this.gestures.dirty && this.onView) this.onView(this.gestures.view());
  }

  /** Drop every finger and held button. */
  cancelAll(): void {
    this.ids.clear();
    this.gestures.cancelAll();
    // the device may have turned meanwhile (hidden page, rotation): no jump when samples resume
    this.gyro.look.reset();
    this.gyro.look.take();
    this.flush();
  }

  dispose(): void {
    for (const f of this.off.splice(0)) f();
    this.gyro.disable();
    this.cancelAll();
  }

  private setMode(m: InputMode): void {
    if (m === this.mode) return;
    // a device without a fine pointer never shows the mouse layout (emulated / synthetic mouse events)
    if (m === 'mouse' && this.touchOnly) return;
    this.mode = m;
    this.onMode?.(m);
  }

  private measure(): void {
    const r = typeof this.dom.getBoundingClientRect === 'function' ? this.dom.getBoundingClientRect() : null;
    const win = typeof window !== 'undefined' ? window : null;
    this.w = r && r.width > 0 ? r.width : win?.innerWidth ?? 1024;
    this.h = r && r.height > 0 ? r.height : win?.innerHeight ?? 768;
    this.ox = r?.left ?? 0;
    this.oy = r?.top ?? 0;
    const rad = joyRadius(this.w, this.h);
    if (rad !== this.gestures.c.radius) { this.gestures.c.radius = rad; this.gestures.dirty = true; }
  }

  private on(t: EventTarget, type: string, fn: (e: Event) => void, opts?: AddEventListenerOptions): void {
    t.addEventListener(type, fn, opts);
    this.off.push(() => t.removeEventListener(type, fn, opts));
  }

  private listen(): void {
    const dom = this.dom;
    const isTouch = (e: PointerEvent) => e.pointerType === 'touch' || e.pointerType === 'pen';
    const local = (e: PointerEvent): [number, number] => [e.clientX - this.ox, e.clientY - this.oy];

    this.on(dom, 'pointerdown', (ev) => {
      const e = ev as PointerEvent;
      if (!isTouch(e)) return;
      e.preventDefault();
      this.setMode('touch');
      this.measure();
      const [x, y] = local(e);
      this.ids.add(e.pointerId);
      try { dom.setPointerCapture?.(e.pointerId); } catch { /* the pointer is already gone */ }
      this.gestures.down(e.pointerId, x, y, e.timeStamp, zoneAt(x, y, this.w, this.h));
      this.onEngage?.();
    }, { passive: false });

    this.on(dom, 'pointermove', (ev) => {
      const e = ev as PointerEvent;
      if (!this.ids.has(e.pointerId)) return;
      e.preventDefault();
      // coalesced events: every intermediate sample counts for the look speed / pinch
      const list = typeof e.getCoalescedEvents === 'function' ? e.getCoalescedEvents() : [];
      if (list.length > 1) {
        for (const c of list) { const [x, y] = local(c); this.gestures.move(e.pointerId, x, y, c.timeStamp || e.timeStamp); }
      } else {
        const [x, y] = local(e);
        this.gestures.move(e.pointerId, x, y, e.timeStamp);
      }
    }, { passive: false });

    const end = (ev: Event) => {
      const e = ev as PointerEvent;
      if (!this.ids.delete(e.pointerId)) return;
      if (e.type === 'pointercancel') this.gestures.cancel(e.pointerId);
      else this.gestures.up(e.pointerId, e.timeStamp);
    };
    this.on(dom, 'pointerup', end);
    this.on(dom, 'pointercancel', end);
    this.on(dom, 'lostpointercapture', end);
    // long press on the scene: no context menu / selection callout
    this.on(dom, 'contextmenu', (e) => { if (this.mode === 'touch') e.preventDefault(); });

    if (typeof window !== 'undefined') {
      // the input mode follows the last pointer that pressed anywhere (hybrid laptops)
      this.on(window, 'pointerdown', (ev) => {
        const e = ev as PointerEvent;
        if (e.pointerType === 'mouse') this.setMode('mouse');
        else if (e.pointerType === 'touch' || e.pointerType === 'pen') this.setMode('touch');
      }, { capture: true });
      this.on(window, 'resize', () => this.measure());
      this.on(window, 'orientationchange', () => { this.cancelAll(); this.measure(); });
      this.on(window, 'blur', () => this.cancelAll());
      // iOS Safari: page pinch-zoom gestures that start on the scene
      this.on(dom, 'gesturestart', (e) => e.preventDefault(), { passive: false });
    }
    if (typeof document !== 'undefined') {
      this.on(document, 'visibilitychange', () => { if (document.hidden) this.cancelAll(); });
    }
  }
}
