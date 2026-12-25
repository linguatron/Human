/**
 * Settings panel: quality preset, layer visibility, mode switches.
 */
import type { LayerId } from '../anatomy/types';
import { LAYERS, UNLISTED } from '../anatomy/types';
import type { AppState, QualityId } from '../app/state';
import { QUALITY } from '../app/state';
import type { UIActions } from './UI';
import { h, nextId, setText } from './dom';
import { LAYER_HINTS, LAYER_NAMES, QUALITY_HINTS } from './format';
import { icon } from './icons';
import { PHYSIO_SPEEDS } from '../physio';

type ModeId = 'xray' | 'collision' | 'autoScale' | 'headlamp' | 'minimap' | 'narration' | 'stats';

interface SettingsOptions {
  state: AppState;
  actions: UIActions;
  getMinimap(): boolean;
  setMinimap(on: boolean): void;
  onClose(resume: boolean): void;
  onHelp(): void;
  /** The title screen is behind the dialog. */
  inMenu(): boolean;
  /** «Главное меню». */
  onMenu(): void;
}

export class SettingsPanel {
  readonly el: HTMLElement;
  private qualityBtns = new Map<QualityId, HTMLButtonElement>();
  private layerInputs = new Map<LayerId, HTMLInputElement>();
  private modeInputs = new Map<ModeId, HTMLInputElement>();
  private readonly menuBtn: HTMLButtonElement;
  private readonly doneIcon = icon('play', 16);
  private readonly doneText = h('span', null, 'Продолжить');

  constructor(private readonly o: SettingsOptions) {
    const titleId = nextId('hv-set-title');
    const qGroup = h('div', { class: 'hv-seg', role: 'radiogroup', 'aria-label': 'Детализация' });
    for (const q of QUALITY) {
      const b = h('button', {
        class: 'hv-seg-btn', type: 'button', role: 'radio', 'aria-checked': 'false', title: QUALITY_HINTS[q.id],
        onclick: () => o.actions.setQuality(q.id),
      }, h('span', { class: 'hv-seg-name' }, q.name), h('span', { class: 'hv-seg-hint' }, QUALITY_HINTS[q.id]));
      this.qualityBtns.set(q.id, b);
      qGroup.appendChild(b);
    }
    qGroup.addEventListener('keydown', (e) => this.onRadioKey(e));

    const layers = h('div', { class: 'hv-checks' });
    LAYERS.forEach((l, i) => {
      if (UNLISTED.includes(l)) return;
      const input = h('input', { type: 'checkbox', class: 'hv-check-input' });
      input.addEventListener('change', () => o.actions.setLayer(l, input.checked));
      this.layerInputs.set(l, input);
      layers.appendChild(h('label', { class: 'hv-check' },
        input,
        h('span', { class: 'hv-check-box', 'aria-hidden': 'true' }),
        h('span', { class: 'hv-check-text' },
          h('span', { class: 'hv-check-name' }, LAYER_NAMES[l]),
          h('span', { class: 'hv-check-hint' }, LAYER_HINTS[l])),
        h('span', { class: 'hv-check-key', 'aria-hidden': 'true' }, `⇧${i + 1}`),
      ));
    });

    const modes = h('div', { class: 'hv-checks' });
    const mode = (id: ModeId, name: string, hint: string, key: string, set: (on: boolean) => void) => {
      const input = h('input', { type: 'checkbox', role: 'switch', class: 'hv-check-input' });
      input.addEventListener('change', () => set(input.checked));
      this.modeInputs.set(id, input);
      modes.appendChild(h('label', { class: 'hv-check hv-switch' },
        input,
        h('span', { class: 'hv-switch-track', 'aria-hidden': 'true' }),
        h('span', { class: 'hv-check-text' },
          h('span', { class: 'hv-check-name' }, name),
          h('span', { class: 'hv-check-hint' }, hint)),
        key ? h('span', { class: 'hv-check-key', 'aria-hidden': 'true' }, key) : null,
      ));
    };
    mode('xray', 'Рентген', 'Кожа полупрозрачна — органы видны снаружи', 'X', (on) => o.actions.setXray(on));
    mode('collision', 'Столкновения', 'Выкл — можно пролетать сквозь стенки и органы', 'N', (on) => o.actions.setCollision(on));
    mode('autoScale', 'Автомасштаб', 'В тесных местах наблюдатель сам уменьшается', 'M', (on) => o.actions.setAutoScale(on));
    mode('headlamp', 'Фонарик', 'Свет «эндоскопа» внутри тела', 'F', (on) => o.actions.setHeadlamp(on));
    mode('minimap', 'Мини-карта', 'Положение наблюдателя на силуэте тела', 'V', (on) => o.setMinimap(on));
    mode('stats', 'Показатели', 'Строка в углу: кадры в секунду, узлы, меши, треугольники, очередь', '', (on) => o.state.set('stats', on));
    // «Озвучка» (no key): recorded narration (speech synthesis for texts without a recording); disabled where neither plays
    const voice = o.actions.narrationAvailable();
    mode('narration', 'Озвучка', voice
      ? 'Читать вслух карточку структуры (I), описание точки телепортации и остановки экскурсий'
      : 'Браузер не поддерживает синтез речи', '', (on) => o.actions.setNarration(on));
    if (!voice) this.modeInputs.get('narration')!.disabled = true;

    this.menuBtn = h('button', { class: 'hv-btn', type: 'button', onclick: () => o.onMenu() }, icon('menu', 16), 'Главное меню');
    this.el = h('div', { class: 'hv-dialog hv-glass hv-settings', role: 'dialog', tabindex: '-1', 'aria-modal': 'true', 'aria-labelledby': titleId },
      h('header', { class: 'hv-dialog-head' },
        h('h2', { class: 'hv-dialog-title', id: titleId }, icon('settings', 20), 'Настройки'),
        h('button', { class: 'hv-icon-btn', type: 'button', 'aria-label': 'Закрыть настройки', onclick: () => o.onClose(false) }, icon('close')),
      ),
      h('div', { class: 'hv-dialog-scroll' },
        h('section', { class: 'hv-sec' },
          h('h3', { class: 'hv-sec-title' }, 'Детализация', h('span', { class: 'hv-sec-keys' }, h('kbd', { class: 'hv-kbd' }, '+'), h('kbd', { class: 'hv-kbd' }, '−'))),
          h('p', { class: 'hv-sec-note' }, 'Чем выше, тем подробнее поверхность вблизи и тем больше нагрузка на видеокарту.'),
          qGroup),
        h('section', { class: 'hv-sec' },
          h('h3', { class: 'hv-sec-title' }, 'Слои'),
          layers),
        h('section', { class: 'hv-sec' },
          h('h3', { class: 'hv-sec-title' }, 'Режимы'),
          modes),
        this.physioSection(),
      ),
      h('footer', { class: 'hv-dialog-foot' },
        h('span', { class: 'hv-foot-group' },
          h('button', { class: 'hv-btn', type: 'button', onclick: () => o.onHelp() }, icon('help', 16), 'Справка'),
          this.menuBtn),
        h('button', { class: 'hv-btn hv-btn-primary', type: 'button', onclick: () => o.onClose(true) }, this.doneIcon, this.doneText),
      ),
    );
    this.sync();
  }

  /** The dialog opens: over the title screen it closes back to the menu, in flight it can lead there. */
  open(): void {
    const menu = this.o.inMenu();
    this.menuBtn.hidden = menu;
    this.doneIcon.toggleAttribute('hidden', menu);
    setText(this.doneText, menu ? 'Готово' : 'Продолжить');
    this.sync();
  }

  /** Reflect the current state (called on every relevant state change). */
  sync(): void {
    const s = this.o.state;
    for (const [id, b] of this.qualityBtns) {
      const on = s.quality.id === id;
      b.setAttribute('aria-checked', on ? 'true' : 'false');
      b.classList.toggle('is-on', on);
      b.tabIndex = on ? 0 : -1;
    }
    for (const [l, input] of this.layerInputs) input.checked = !!s.layers[l];
    const m = this.modeInputs;
    m.get('xray')!.checked = s.xray;
    m.get('collision')!.checked = s.collision;
    m.get('autoScale')!.checked = s.autoScale;
    m.get('headlamp')!.checked = s.headlamp;
    m.get('narration')!.checked = s.narration && this.o.actions.narrationAvailable();
    m.get('stats')!.checked = s.stats;
    m.get('minimap')!.checked = this.o.getMinimap();
    this.syncPhysio();
  }

  // ── «Физиология» (src/physio): the animation switch and its playback speed ──
  private physioInput: HTMLInputElement | null = null;
  private readonly physioSpeedBtns = new Map<number, HTMLButtonElement>();

  private physioSection(): HTMLElement {
    const s = this.o.state;
    const input = h('input', { type: 'checkbox', role: 'switch', class: 'hv-check-input' });
    input.addEventListener('change', () => s.set('physio', input.checked));
    this.physioInput = input;
    const hints: Record<number, string> = { 0.25: 'в 4 раза медленнее', 0.5: 'вдвое медленнее', 1: 'как в жизни' };
    const seg = h('div', { class: 'hv-seg', role: 'radiogroup', 'aria-label': 'Скорость анимации физиологии' });
    for (const v of PHYSIO_SPEEDS) {
      const b = h('button', {
        class: 'hv-seg-btn', type: 'button', role: 'radio', 'aria-checked': 'false', title: hints[v],
        onclick: () => s.set('physioSpeed', v),
      }, h('span', { class: 'hv-seg-name' }, `×${String(v).replace('.', ',')}`), h('span', { class: 'hv-seg-hint' }, hints[v]));
      this.physioSpeedBtns.set(v, b);
      seg.appendChild(b);
    }
    return h('section', { class: 'hv-sec' },
      h('h3', { class: 'hv-sec-title' }, 'Физиология', h('span', { class: 'hv-sec-keys' }, h('kbd', { class: 'hv-kbd' }, 'J'))),
      h('p', { class: 'hv-sec-note' },
        'Сердце сокращается 72 раза в минуту (систола предсердий, систола желудочков, диастола; створки клапанов открываются и закрываются), '
        + 'лёгкие дышат 14 раз в минуту (купол диафрагмы опускается на вдохе, грудная клетка расширяется), '
        + 'по пищеводу и антральному отделу желудка бегут перистальтические волны, эритроциты в артериях ускоряются в систолу. '
        + 'Немного нагружает видеокарту; Shift+J — сменить скорость.'),
      h('div', { class: 'hv-checks' },
        h('label', { class: 'hv-check hv-switch' },
          input,
          h('span', { class: 'hv-switch-track', 'aria-hidden': 'true' }),
          h('span', { class: 'hv-check-text' },
            h('span', { class: 'hv-check-name' }, 'Анимация физиологии'),
            h('span', { class: 'hv-check-hint' }, 'Сердцебиение, дыхание, перистальтика, ток крови')),
          h('span', { class: 'hv-check-key', 'aria-hidden': 'true' }, 'J'),
        )),
      seg,
    );
  }

  private syncPhysio(): void {
    const s = this.o.state;
    if (this.physioInput) this.physioInput.checked = s.physio;
    for (const [v, b] of this.physioSpeedBtns) {
      const on = Math.abs(s.physioSpeed - v) < 1e-6;
      b.setAttribute('aria-checked', on ? 'true' : 'false');
      b.classList.toggle('is-on', on);
      b.tabIndex = on ? 0 : -1;
    }
  }

  /** Focus the selected quality button (first control). */
  focusFirst(): void {
    this.qualityBtns.get(this.o.state.quality.id)?.focus({ preventScroll: true });
  }

  /** Arrow keys inside the radio group move the selection (WAI-ARIA radio pattern). */
  private onRadioKey(e: KeyboardEvent): void {
    const dir = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
    if (!dir) return;
    e.preventDefault();
    const i = QUALITY.findIndex((q) => q.id === this.o.state.quality.id);
    const next = QUALITY[(i + dir + QUALITY.length) % QUALITY.length];
    this.o.actions.setQuality(next.id);
    this.qualityBtns.get(next.id)?.focus();
  }
}
