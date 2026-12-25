/**
 * Place titles: when the observer enters another part of the body, its name comes up large for a moment, as in
 * a film. PlaceGate decides when (pure logic, tests/ui-front.test.ts); PlaceTitle draws it.
 */
import { h } from './dom';
import { glue } from './format';

/** The name must stand this long before it counts as «entered» (s). */
export const PLACE_SETTLE = 1;
/** The same place is not announced again for this long (s). */
export const PLACE_REPEAT = 60;
/** After a teleport the name found within this time belongs to it (s). */
const PLACE_ARRIVAL = 2;
/** Between two titles at least (s): flying along a vessel tree changes the name every few seconds. */
export const PLACE_GAP = 5;

export class PlaceGate {
  private name: string | null = null;
  private since = 0;
  /** The current name was announced, or was on screen while titles were not wanted. */
  private done = false;
  private last = -Infinity;
  private arrived = -Infinity;
  private readonly told = new Map<string, number>();

  /**
   * `now` in seconds; `name`: where the observer is (null: nowhere in particular); `quiet`: no titles now (a
   * dialog, a tour, a quiz, the title screen…). Returns the name to announce, once.
   */
  step(now: number, name: string | null, quiet: boolean): string | null {
    if (name !== this.name) {
      this.name = name;
      this.since = now;
      this.done = false;
    }
    if (!name || this.done) return null;
    // (entered while titles were off: the player has read the name elsewhere, no late announcement)
    if (quiet) { this.done = true; return null; }
    if (now - this.since < PLACE_SETTLE) return null;
    // (the hollow a teleport led into: its point has just been announced)
    if (this.since - this.arrived < PLACE_ARRIVAL) { this.told.set(name, now); this.done = true; return null; }
    if (now - (this.told.get(name) ?? -Infinity) < PLACE_REPEAT) { this.done = true; return null; }
    if (now - this.last < PLACE_GAP) return null;
    this.told.set(name, now);
    this.last = now;
    this.done = true;
    return name;
  }

  /** Arrival by teleport: the point was announced under its own name, the hollow around it is not a second title. */
  arrive(now: number): void {
    this.arrived = this.last = now;
  }
}

/** What a place title says: the name, what it belongs to above it, another word for it below. */
export interface PlaceWords { kicker: string; name: string; sub: string }

/** Points named after the way of looking («Внутри улитки»): the thing itself. */
const THINGS: Readonly<Record<string, string>> = {
  'Внутри улитки': 'Улитка', 'Внутри боковых желудочков': 'Боковые желудочки', 'Внутри глаза: дно глаза': 'Дно глаза',
  'Лёгкие и сердце в грудной полости': 'Лёгкие и сердце',
  'Преддверно-улитковый нерв у внутреннего слухового прохода': 'Преддверно-улитковый нерв',
};
/** Camera words at the end of a part of the name. */
const CAMERA = /(?: (?:снаружи|изнутри|вблизи|сверху|снизу|сзади|целиком|в профиль|крупным планом|в грудной клетке))+(?=[:,(]| \(|$)/g;

/**
 * The names of the teleport points are a menu («Лицо крупным планом», «Сердце: левый желудочек»); a title
 * names the place: «Лицо», «Сердце / Левый желудочек». `null`: a view, not a place («Вид сзади», «Обзор…»).
 */
export function placeWords(name: string, group: string): PlaceWords | null {
  if (/^(Вид|Обзор|Рентген|Квиз)(?=[\s:]|$)/.test(name)) return null;
  name = (THINGS[name] ?? name).replace(CAMERA, '').replace(/(: вид |, с ).*$/, '').replace(/ \((вид|без) [^()]*\)$/, '');
  let kicker = group, sub = '';
  const m = /^([^:(]{2,30}): (.+)$/.exec(name);
  if (m) { kicker = m[1]; name = m[2][0].toUpperCase() + m[2].slice(1); }
  const b = /^(.{4,}) \(([^()]+)\)$/.exec(name);
  if (b) { name = b[1]; sub = b[2]; }
  // (a heading that only says the name again)
  if (name === kicker || name.startsWith(`${kicker} `) || name.endsWith(' система')) kicker = '';
  return { kicker, name, sub };
}

/** Seconds a title stays (the animation in styles.css). */
const SHOW_MS = 4200;

export class PlaceTitle {
  /** Not a live region: the HUD already names the place. */
  readonly el = h('div', { class: 'hv-place', 'aria-hidden': 'true', hidden: true });
  private timer = 0;

  show(w: PlaceWords, color: string): void {
    window.clearTimeout(this.timer);
    const card = h('div', { class: 'hv-place-in' }, h('div', { class: 'hv-place-words' },
      w.kicker ? h('div', { class: 'hv-place-kicker' }, w.kicker) : null,
      h('div', { class: w.name.length > 26 ? 'hv-place-name is-long' : 'hv-place-name' }, glue(w.name)),
      w.sub ? h('div', { class: 'hv-place-sub' }, glue(w.sub)) : null));
    card.style.setProperty('--hv-sys', color);
    this.el.replaceChildren(card);
    this.el.hidden = false;
    this.timer = window.setTimeout(() => this.clear(), SHOW_MS);
  }

  /** Something else needs the screen: fade out now. */
  drop(): void {
    if (this.el.hidden) return;
    this.el.firstElementChild?.classList.add('is-leaving');
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => this.clear(), 260);
  }

  private clear(): void {
    this.el.hidden = true;
    this.el.replaceChildren();
  }

  dispose(): void { window.clearTimeout(this.timer); }
}
