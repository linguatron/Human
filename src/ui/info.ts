/**
 * Info card (non-modal): description and facts of the structure the observer is in / near.
 */
import type { LabelDef } from '../anatomy/types';
import type { AimTarget, Region } from '../app/state';
import { h, nextId, setFlag, setText } from './dom';
import { describeRegion, systemColor, systemName } from './format';
import { icon } from './icons';

export class InfoCard {
  readonly el: HTMLElement;
  private readonly kicker = h('div', { class: 'hv-kicker' });
  private readonly title: HTMLElement;
  private readonly chipDot = h('span', { class: 'hv-sys-dot', 'aria-hidden': 'true' });
  private readonly chipText = h('span');
  private readonly chip = h('div', { class: 'hv-chip' }, this.chipDot, this.chipText);
  private readonly body = h('div', { class: 'hv-info-body' });
  private lastKey = '';

  constructor(opts: { onClose(): void }) {
    const titleId = nextId('hv-info-title');
    this.title = h('h2', { class: 'hv-info-title', id: titleId });
    this.el = h('aside', { class: 'hv-info hv-glass', role: 'complementary', 'aria-labelledby': titleId },
      h('header', { class: 'hv-info-head' },
        h('div', { class: 'hv-info-heading' }, this.kicker, this.title, this.chip),
        h('button', { class: 'hv-icon-btn', type: 'button', 'aria-label': 'Скрыть карточку', title: 'I — скрыть', onclick: () => opts.onClose() }, icon('close')),
      ),
      this.body,
      h('footer', { class: 'hv-info-foot hv-k-only' }, h('kbd', { class: 'hv-kbd' }, 'I'), ' — скрыть карточку'),
    );
  }

  /** The card of a guided-tour stop (the structure the narration is about). */
  renderLabel(label: LabelDef, kicker: string): void {
    this.show(`label|${label.key}|${kicker}`, kicker, label.name, label, null);
  }

  /** Quiz «Что это?»: the card must not name the structure in the crosshair. */
  renderMasked(): void {
    setText(this.kicker, 'Квиз');
    setText(this.title, 'Что это?');
    setFlag(this.chip, 'hidden', true);
    if (this.lastKey === 'masked') return;
    this.lastKey = 'masked';
    this.body.replaceChildren(h('p', { class: 'hv-muted' }, 'Ответьте на вопрос квиза — после ответа карточка покажет структуру.'));
  }

  render(region: Region, far = false, aim: AimTarget | null = null): void {
    const w = describeRegion(region, far, aim);
    // rebuild the body only when the place (or the aimed structure) really changed
    const key = `${region.where}|${region.lid}|${w.label?.key ?? ''}|${far ? 1 : 0}|${w.aimed ? 1 : 0}`;
    this.show(key, w.kicker.replace(/:$/, ''), w.title, w.label, region);
  }

  private show(key: string, kicker: string, title: string, label: LabelDef | null, region: Region | null): void {
    setText(this.kicker, kicker);
    setText(this.title, title);
    const sys = systemName(label?.system);
    setText(this.chipText, sys);
    this.chipDot.style.background = systemColor(label?.system);
    setFlag(this.chip, 'hidden', !sys);
    if (key === this.lastKey) return;
    this.lastKey = key;
    if (!label) {
      this.body.replaceChildren(
        h('p', { class: 'hv-muted' },
          region?.where === 'outside'
            ? 'Подлетите ближе к телу или телепортируйтесь (T) — здесь появится описание ближайшей структуры.'
            : 'Для этого места описания пока нет. Двигайтесь дальше — карточка обновится сама.'),
      );
      return;
    }
    const facts = (label.facts ?? []).filter((f) => f && f.trim());
    this.body.replaceChildren(h('p', { class: 'hv-info-desc' }, label.desc || 'Описание пока не добавлено.'));
    if (facts.length) {
      this.body.appendChild(h('section', { class: 'hv-info-facts' },
        h('h3', { class: 'hv-sec-title' }, facts.length === 1 ? 'Интересный факт' : 'Интересные факты'),
        h('ul', null, ...facts.map((f) => h('li', null, f)))));
    }
    this.body.scrollTop = 0;
  }
}
