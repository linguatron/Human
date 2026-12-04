/**
 * Help overlay: controls in two columns plus short explanations of scale, layers and X-ray.
 */
import type { Poi } from '../anatomy/types';
import { h, kbds, nextId } from './dom';
import { FLIGHT_KEYS, QUIZ_KEYS, TOUR_KEYS, UI_KEYS, type KeyHelp } from './keys';
import { icon } from './icons';

export class HelpOverlay {
  readonly el: HTMLElement;
  private readonly stats: HTMLElement;
  private readonly quick: HTMLElement;
  private readonly quickList: HTMLElement;
  private readonly startBtn: HTMLButtonElement;
  private quickKey = '';

  constructor(opts: { onClose(resume: boolean): void }) {
    const titleId = nextId('hv-help-title');
    const table = (title: string, rows: KeyHelp[]) =>
      h('section', { class: 'hv-help-col' },
        h('h3', { class: 'hv-sec-title' }, title),
        h('dl', { class: 'hv-keys' },
          ...rows.flatMap((r) => [
            h('dt', null, kbds(r.keys, r.chord)),
            h('dd', null, r.text),
          ])));
    this.stats = h('p', { class: 'hv-help-stats' });
    this.quickList = h('ul', { class: 'hv-help-quick-list' });
    this.quick = h('section', { class: 'hv-help-quick', hidden: true },
      h('h3', { class: 'hv-sec-title' }, 'Быстрые клавиши 1–9'),
      this.quickList);
    this.startBtn = h('button', { class: 'hv-btn hv-btn-primary', type: 'button', onclick: () => opts.onClose(true) },
      icon('play', 16), 'Понятно — в полёт');
    this.el = h('div', { class: 'hv-dialog hv-glass hv-help', role: 'dialog', tabindex: '-1', 'aria-modal': 'true', 'aria-labelledby': titleId },
      h('header', { class: 'hv-dialog-head' },
        h('h2', { class: 'hv-dialog-title', id: titleId }, icon('help', 20), 'Как пользоваться'),
        h('button', { class: 'hv-icon-btn', type: 'button', 'aria-label': 'Закрыть справку', onclick: () => opts.onClose(false) }, icon('close')),
      ),
      h('div', { class: 'hv-dialog-scroll' },
        h('p', { class: 'hv-help-lead' },
          'Вы — крошечный наблюдатель. Летайте вокруг тела человека и внутри него: ',
          'залетите в нос или ухо, спуститесь по трахее к бронхам, проплывите по пищеводу в желудок, загляните в камеры сердца. ',
          'Не знаете, с чего начать? Нажмите ', h('kbd', { class: 'hv-kbd' }, 'G'), ' — автопилот проведёт экскурсию.'),
        h('div', { class: 'hv-help-cols' },
          table('Полёт', FLIGHT_KEYS),
          table('Интерфейс', UI_KEYS)),
        this.quick,
        h('div', { class: 'hv-help-tours' },
          h('section', null,
            h('h3', { class: 'hv-sec-title' }, 'Экскурсии'),
            h('p', null,
              'Меню ', h('kbd', { class: 'hv-kbd' }, 'G'), ' — маршруты с автопилотом: дыхание, путь пищи, слух, сердце и сосуды, ',
              'желудочки мозга, глаз. Наблюдатель сам летит по полостям, останавливается у главных структур и коротко ',
              'рассказывает о них (можно включить озвучку). Столкновения при этом работают как обычно.'),
            h('dl', { class: 'hv-keys' }, ...TOUR_KEYS.flatMap((r) => [h('dt', null, kbds(r.keys, r.chord)), h('dd', null, r.text)]))),
          h('section', null,
            h('h3', { class: 'hv-sec-title' }, 'Квиз'),
            h('p', null,
              'Меню ', h('kbd', { class: 'hv-kbd' }, 'K'), ' — проверка знаний по темам: дыхательная и пищеварительная системы, сердце и сосуды, ',
              'нервная система, органы чувств, скелет, мышцы. «Найди структуру» — долетите до неё и наведите прицел (HUD назовёт её); ',
              '«Что это?» — назовите то, что в центре прицела; «Факты» — вопросы с выбором ответа. ',
              'Подсказка или «Показать» дают половину балла; лучший результат по каждой теме сохраняется.'),
            h('dl', { class: 'hv-keys' }, ...QUIZ_KEYS.flatMap((r) => [h('dt', null, kbds(r.keys, r.chord)), h('dd', null, r.text)]))),
          h('section', null,
            h('h3', { class: 'hv-sec-title' }, 'Озвучка'),
            h('p', null,
              'Включите «Озвучку» в настройках (', h('kbd', { class: 'hv-kbd' }, 'O'), ') — браузер прочитает вслух карточку структуры ',
              '(', h('kbd', { class: 'hv-kbd' }, 'I'), '), описание точки телепортации по прибытии и остановки экскурсий. ',
              'Чтение прекращается, как только вы полетите дальше или телепортируетесь. Нужен русский голос в системе; ',
              'без него текст прочитает голос по умолчанию.'),
            h('p', null,
              'Без мыши: ', h('kbd', { class: 'hv-kbd' }, 'F6'), ' переводит фокус на панель экскурсии или квиза, карточку и кнопки, ',
              h('kbd', { class: 'hv-kbd' }, 'Tab'), ' — по их кнопкам, ', h('kbd', { class: 'hv-kbd' }, 'Esc'), ' — обратно к сцене.')),
          h('section', null,
            h('h3', { class: 'hv-sec-title' }, 'Закладки и ссылки'),
            h('p', null,
              h('kbd', { class: 'hv-kbd' }, 'B'), ' сохраняет текущий вид — место, взгляд, размер наблюдателя, слои и рентген — ',
              'в список закладок этого браузера. ', h('kbd', { class: 'hv-kbd' }, 'L'), ' копирует ссылку на вид: ',
              'открыв её, другой человек окажется в том же месте и увидит то же самое.')),
        ),
        h('div', { class: 'hv-help-notes' },
          h('section', null,
            h('h3', { class: 'hv-sec-title' }, 'Размер наблюдателя'),
            h('p', null,
              'Колесо мыши, ', h('kbd', { class: 'hv-kbd' }, 'Q'), ' и ', h('kbd', { class: 'hv-kbd' }, 'E'),
              ' меняют ваш размер — от 2 м до 5 мкм (это меньше эритроцита). Скорость полёта растёт и падает вместе с размером, ',
              'а чем ближе вы к поверхности, тем подробнее становится геометрия.'),
            h('p', null,
              h('b', null, 'Автомасштаб'), ' (', h('kbd', { class: 'hv-kbd' }, 'M'), ') сам уменьшает наблюдателя в узких местах — ',
              'в ноздре, слуховом проходе, бронхах — и возвращает выбранный размер на просторе. ',
              'В HUD это отмечено значком «авто».'),
          ),
          h('section', null,
            h('h3', { class: 'hv-sec-title' }, 'Слои и режимы'),
            h('p', null,
              'Слои (', h('kbd', { class: 'hv-kbd' }, 'O'), ' или ', h('kbd', { class: 'hv-kbd' }, 'Shift'), '+', h('kbd', { class: 'hv-kbd' }, '1…7'),
              ') прячут кожу, скелет, органы, сосуды, нервную систему, прозрачные перепонки и мышцы — так легче рассмотреть то, что внутри. ',
              'Скрытые слои не мешают полёту.'),
            h('p', null,
              h('b', null, 'Рентген'), ' (', h('kbd', { class: 'hv-kbd' }, 'X'), ') делает кожу полупрозрачной: органы видны снаружи. ',
              h('b', null, 'Сквозь стены'), ' (', h('kbd', { class: 'hv-kbd' }, 'N'), ') отключает столкновения. ',
              h('b', null, 'Фонарик'), ' (', h('kbd', { class: 'hv-kbd' }, 'F'), ') освещает полости изнутри.'),
          ),
        ),
        this.stats,
      ),
      h('footer', { class: 'hv-dialog-foot' },
        h('span', { class: 'hv-foot-hint' }, 'Анатомия упрощена и предназначена для обучения.'),
        this.startBtn,
      ),
    );
  }

  setStats(text: string): void {
    this.stats.textContent = text;
  }

  /** List the teleport points bound to keys 1–9 (rebuilt only when they change). */
  setHotkeys(pois: readonly Poi[]): void {
    const bound = pois.filter((p) => p.hotkey && p.hotkey >= 1 && p.hotkey <= 9)
      .sort((a, b) => (a.hotkey ?? 0) - (b.hotkey ?? 0));
    const key = bound.map((p) => `${p.hotkey}:${p.name}`).join('|');
    if (key === this.quickKey) return;
    this.quickKey = key;
    this.quickList.replaceChildren(...bound.map((p) =>
      h('li', null, h('kbd', { class: 'hv-kbd' }, String(p.hotkey)), h('span', null, p.name))));
    this.quick.hidden = bound.length === 0;
  }

  focusFirst(): void {
    this.startBtn.focus({ preventScroll: true });
  }
}
