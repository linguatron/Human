/**
 * Heads-up display (top-left): where am I (with the colour of the body system), observer size & speed, quick
 * switches, and — with «Показатели» on — the technical line.
 */
import type { AppState } from '../app/state';
import { MAX_SCALE, MIN_SCALE } from '../app/state';
import type { LodStats } from '../meshing/LodManager';
import { h, setFlag, setText, tip } from './dom';
import {
  describeRegion, formatCount, formatScale, formatSpeed, fpsLevel, isAutoShrunk, logPosition,
  sizeComparison, systemColor, systemName, LAYER_NAMES,
} from './format';
import { icon, type IconName } from './icons';

/** Quick switches under the size scale: an icon with its key each (in flight there is no pointer to hover with), the name on hover / focus. */
export type HudSwitch = 'ghost' | 'autoScale' | 'xray' | 'headlamp';
const SWITCHES: readonly { id: HudSwitch; icon: IconName; name: string; key: string }[] = [
  { id: 'headlamp', icon: 'lamp', name: 'Фонарик', key: 'F' },
  { id: 'autoScale', icon: 'autosize', name: 'Автомасштаб', key: 'M' },
  { id: 'xray', icon: 'xray', name: 'Рентген', key: 'X' },
  { id: 'ghost', icon: 'ghost', name: 'Сквозь стены', key: 'N' },
];

const RULER_TICKS: [number, string][] = [[1e-5, '10 мкм'], [1e-3, '1 мм'], [1e-2, '1 см'], [1, '1 м']];

export class Hud {
  readonly el: HTMLElement;
  private kicker = h('div', { class: 'hv-hud-kicker' });
  private title = h('div', { class: 'hv-hud-title' });
  private sysName = h('span');
  private system = h('div', { class: 'hv-hud-system' }, this.sysName);
  private sizeV = h('span', { class: 'hv-hud-v' });
  private sizeCmp = h('span', { class: 'hv-hud-cmp' });
  private sizeAuto = h('span', { class: 'hv-hud-auto', title: 'Автомасштаб уменьшил наблюдателя' }, 'авто');
  private speedV = h('span', { class: 'hv-hud-speed', 'aria-label': 'Скорость' });
  private rulerMark = h('span', { class: 'hv-ruler-mark', 'aria-hidden': 'true' });
  private rulerGhost = h('span', { class: 'hv-ruler-ghost', 'aria-hidden': 'true' });
  private switches = {} as Record<HudSwitch, HTMLButtonElement>;
  private tech = h('div', { class: 'hv-hud-tech' });
  private tour = h('div', { class: 'hv-hud-tour', hidden: true });
  private fpsEl = h('span', { class: 'hv-fps' });
  private techRest = h('span');
  // physiology animation (src/physio): phase of the heart and of breathing, only while it runs
  private physHeartDot = h('span', { class: 'hv-sys-dot', 'aria-hidden': 'true' });
  private physHeart = h('span', { class: 'hv-hud-v' });
  private physHr = h('span', { class: 'hv-hud-speed' });
  private physBreathDot = h('span', { class: 'hv-sys-dot', 'aria-hidden': 'true' });
  private physBreath = h('span', { class: 'hv-hud-v' });
  private physRr = h('span', { class: 'hv-hud-speed' });
  private phys = h('div', { class: 'hv-hud-metrics hv-hud-phys', hidden: true, 'aria-label': 'Физиология' },
    h('div', { class: 'hv-hud-row' }, h('span', { class: 'hv-hud-k' }, 'Сердце'), this.physHeartDot, this.physHeart, this.physHr),
    h('div', { class: 'hv-hud-row' }, h('span', { class: 'hv-hud-k' }, 'Дыхание'), this.physBreathDot, this.physBreath, this.physRr),
  );

  constructor(private readonly state: AppState, toggle: (id: HudSwitch) => void) {
    const ruler = h('div', { class: 'hv-ruler', 'aria-hidden': 'true' },
      ...RULER_TICKS.map(([v, t]) => {
        const tick = h('span', { class: 'hv-ruler-tick' }, h('span', null, t));
        tick.style.left = `${(logPosition(v, MIN_SCALE, MAX_SCALE) * 100).toFixed(2)}%`;
        return tick;
      }),
      this.rulerGhost,
      this.rulerMark,
    );
    const badgeRow = h('div', { class: 'hv-hud-badges', role: 'group', 'aria-label': 'Режимы' });
    for (const s of SWITCHES) {
      const b = h('button', { class: 'hv-badge', type: 'button', 'aria-label': `${s.name} (${s.key})`, onclick: () => toggle(s.id) },
        icon(s.icon, 19), h('span', { class: 'hv-badge-key', 'aria-hidden': 'true' }, s.key), tip(s.name, s.key));
      this.switches[s.id] = b;
      badgeRow.appendChild(b);
    }
    this.tech.append(this.fpsEl, this.techRest);
    this.el = h('section', { class: 'hv-hud hv-glass', 'aria-label': 'Где вы находитесь' },
      this.tour,
      this.kicker,
      this.title,
      this.system,
      h('div', { class: 'hv-hud-metrics hv-hud-size' },
        h('div', { class: 'hv-hud-row' }, h('span', { class: 'hv-sr' }, 'Размер наблюдателя'), this.sizeV, this.sizeAuto, this.sizeCmp, this.speedV),
        ruler,
      ),
      this.phys,
      badgeRow,
      this.tech,
    );
    this.renderRegion();
    this.renderModes();
    this.update(null);
  }

  /** Outside and far from the body (UI.update decides, with hysteresis). */
  private far = false;

  setFar(far: boolean): void {
    if (far === this.far) return;
    this.far = far;
    this.renderRegion();
  }

  /** Quiz «Что это?»: the HUD must not name the structure in the crosshair (text: the kicker). */
  private mask: string | null = null;

  setMask(text: string | null): void {
    if (text === this.mask) return;
    this.mask = text;
    this.renderRegion();
  }

  renderRegion(): void {
    const r = this.state.region;
    if (this.mask) {
      setText(this.kicker, this.mask);
      setText(this.title, '?');
      this.el.dataset.where = r.where;
      delete this.el.dataset.aim;
      this.el.classList.remove('has-sys');
      setFlag(this.system, 'hidden', true);
      return;
    }
    const w = describeRegion(r, this.far, this.state.aim);
    setText(this.kicker, w.kicker);
    setText(this.title, w.title);
    this.el.dataset.where = r.where;
    if (w.aimed) this.el.dataset.aim = '1'; else delete this.el.dataset.aim;
    const sys = w.label?.system;
    const name = systemName(sys) || (r.where === 'solid' && r.layer ? `Слой: ${LAYER_NAMES[r.layer]}` : '');
    setText(this.sysName, name);
    this.el.style.setProperty('--hv-sys', systemColor(sys));
    this.el.classList.toggle('has-sys', !!sys);
    setFlag(this.system, 'hidden', !name);
  }

  /** Running guided tour line («Экскурсия · остановка 3 из 11»), or null to hide it. */
  setTour(text: string | null): void {
    setText(this.tour, text ?? '');
    setFlag(this.tour, 'hidden', !text);
  }

  renderModes(): void {
    const s = this.state;
    const on: Record<HudSwitch, boolean> = { ghost: !s.collision, autoScale: s.autoScale, xray: s.xray, headlamp: s.headlamp };
    for (const { id } of SWITCHES) this.switches[id].setAttribute('aria-pressed', String(on[id]));
    setFlag(this.tech, 'hidden', !s.stats);
  }

  /** «Физиология»: phase of the cardiac cycle and of breathing, rates (10 Hz, while the animation runs). */
  private renderPhysio(): void {
    const P = this.state.physioInfo;
    setFlag(this.phys, 'hidden', !P);
    if (!P) return;
    // (the slowed time stands with the breathing: the longest name of a heart phase fills its row)
    const sp = P.speed < 1 ? `×${String(P.speed).replace('.', ',')} · ` : '';
    setText(this.physHeart, P.heart);
    setText(this.physHr, `${P.hr}/мин`);
    this.physHeart.title = P.heartSub;
    setText(this.physBreath, P.breathName);
    setText(this.physRr, `${sp}${P.rr}/мин`);
    // the dots beat / breathe: red flashes in systole, blue swells in inspiration
    const sys = P.cardiac === 'atrialSystole' || P.cardiac === 'isoContraction' || P.cardiac === 'ejection';
    this.physHeartDot.style.background = sys ? '#ff5a5a' : '#7a3b3b';
    this.physHeartDot.style.transform = `scale(${sys ? 1.35 : 1})`;
    const ins = P.breath === 'inspiration';
    this.physBreathDot.style.background = ins ? '#6fb6ff' : '#3a5a7a';
    this.physBreathDot.style.transform = `scale(${ins ? 1.35 : 1})`;
  }

  /** 10 Hz refresh of the numbers. */
  update(info: { fps: number; lod?: LodStats } | null): void {
    const s = this.state;
    setText(this.sizeV, formatScale(s.effectiveScale));
    const cmp = sizeComparison(s.effectiveScale);
    setText(this.sizeCmp, cmp ? `≈ ${cmp}` : '');
    const shrunk = isAutoShrunk(s.autoScale, s.effectiveScale, s.userScale);
    setFlag(this.sizeAuto, 'hidden', !shrunk);
    this.rulerMark.style.left = `${(logPosition(s.effectiveScale, MIN_SCALE, MAX_SCALE) * 100).toFixed(2)}%`;
    this.rulerGhost.style.left = `${(logPosition(s.userScale, MIN_SCALE, MAX_SCALE) * 100).toFixed(2)}%`;
    setFlag(this.rulerGhost, 'hidden', !shrunk);
    setText(this.speedV, formatSpeed(s.speed));
    this.renderPhysio();
    if (!info || !s.stats) return;
    const fps = Math.round(info.fps);
    setText(this.fpsEl, `${fps} FPS`);
    this.fpsEl.dataset.level = fpsLevel(info.fps);
    const L = info.lod;
    const lod = L ? ` · узлы ${formatCount(L.nodes)} · меши ${formatCount(L.meshes)} · △ ${formatCount(L.triangles)}${L.pending ? ` · очередь ${L.pending}` : ''}` : '';
    setText(this.techRest, ` · ${s.quality.name}${lod}`);
  }
}
