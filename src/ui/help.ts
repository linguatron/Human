/**
 * Help overlay: controls in two columns plus short explanations of scale, layers and X-ray.
 * Touch mode (`.hv-touch` on the overlay root) shows the gestures and the toolbar icons first and
 * words the notes for fingers (`.hv-t-only` / `.hv-k-only`); on devices without a fine pointer
 * (`.hv-touch-only`) the keyboard tables are left out.
 */
import type { Poi } from '../anatomy/types';
import { byInput, gestureCaps, h, kbds, nextId } from './dom';
import { FLIGHT_KEYS, QUIZ_KEYS, TOUCH_KEYS, TOUR_KEYS, UI_KEYS, type KeyHelp } from './keys';
import { icon, type IconName } from './icons';

/** The toolbar on touch screens shows icons only: what each one opens. */
const TOUCH_TOOLS: { icon: IconName; name: string; text: string }[] = [
  { icon: 'teleport', name: 'Телепорт', text: 'точки тела: нос, ухо, сердце, желудок…' },
  { icon: 'route', name: 'Экскурсии', text: 'маршруты с автопилотом и рассказом' },
  { icon: 'quiz', name: 'Квиз', text: 'проверка знаний по темам' },
  { icon: 'bookmark', name: 'Закладки', text: 'сохранить вид и вернуться к нему' },
  { icon: 'info', name: 'Карточка', text: 'описание и факты о структуре' },
  { icon: 'settings', name: 'Настройки', text: 'детализация, слои, режимы' },
  { icon: 'more', name: 'Ещё', text: 'назад, обзор снаружи, рентген, сквозь стены, фонарик, физиология, мини-карта, ссылка' },
];

/** Gesture rows while a tour runs / a quiz round is on. */
const TOUCH_TOUR: KeyHelp[] = [
  { keys: ['Джойстик', '▲', '▼'], text: 'Полёт или движение пальцем по экрану — взять управление' },
  { keys: ['✕'], text: 'Завершить экскурсию' },
];
const TOUCH_QUIZ: KeyHelp[] = [
  { keys: ['Вариант'], text: 'Коснитесь ответа; «Далее» — следующий вопрос' },
  { keys: ['✕'], text: 'Завершить раунд и показать итоги' },
];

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
    const gestures = (rows: KeyHelp[], cls = 'hv-keys hv-gestures') =>
      h('dl', { class: cls }, ...rows.flatMap((r) => [h('dt', null, gestureCaps(r.keys)), h('dd', null, r.text)]));
    const k = (t: string) => h('kbd', { class: 'hv-kbd' }, t);
    this.stats = h('p', { class: 'hv-help-stats' });
    this.quickList = h('ul', { class: 'hv-help-quick-list' });
    this.quick = h('section', { class: 'hv-help-quick hv-k-only', hidden: true },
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
          'Не знаете, с чего начать? ',
          byInput(['Нажмите ', k('G'), ' — автопилот проведёт экскурсию.'],
            ['Откройте «Экскурсии» (', icon('route', 15), ' вверху) — автопилот проведёт вас по телу.'])),
        h('div', { class: 'hv-help-cols hv-help-touch hv-t-only' },
          h('section', { class: 'hv-help-col' },
            h('h3', { class: 'hv-sec-title' }, 'Полёт пальцами'),
            gestures(TOUCH_KEYS)),
          h('section', { class: 'hv-help-col' },
            h('h3', { class: 'hv-sec-title' }, 'Кнопки вверху'),
            h('dl', { class: 'hv-keys hv-help-tools' }, ...TOUCH_TOOLS.flatMap((t) => [
              h('dt', null, h('span', { class: 'hv-help-tool' }, icon(t.icon, 18))),
              h('dd', null, h('b', null, t.name), ' — ', t.text),
            ])))),
        h('div', { class: 'hv-help-cols hv-help-keys' },
          table('Полёт', FLIGHT_KEYS),
          table('Интерфейс', UI_KEYS)),
        this.quick,
        h('div', { class: 'hv-help-tours' },
          h('section', null,
            h('h3', { class: 'hv-sec-title' }, 'Экскурсии'),
            h('p', null,
              byInput(['Меню ', k('G')], ['Кнопка «Экскурсии»']), ' — маршруты с автопилотом: дыхание, путь пищи, слух, сердце и сосуды, ',
              'желудочки мозга, глаз. Наблюдатель сам летит по полостям, останавливается у главных структур и коротко ',
              'рассказывает о них (можно включить озвучку). Столкновения при этом работают как обычно.'),
            h('dl', { class: 'hv-keys hv-k-only' }, ...TOUR_KEYS.flatMap((r) => [h('dt', null, kbds(r.keys, r.chord)), h('dd', null, r.text)])),
            gestures(TOUCH_TOUR, 'hv-keys hv-gestures hv-t-only')),
          h('section', null,
            h('h3', { class: 'hv-sec-title' }, 'Квиз'),
            h('p', null,
              byInput(['Меню ', k('K')], ['Кнопка «Квиз»']), ' — проверка знаний по темам: дыхательная и пищеварительная системы, сердце и сосуды, ',
              'нервная система, органы чувств, скелет, мышцы. «Найди структуру» — долетите до неё и наведите прицел (HUD назовёт её); ',
              '«Что это?» — назовите то, что в центре прицела; «Факты» — вопросы с выбором ответа. ',
              'Подсказка или «Показать» дают половину балла; лучший результат по каждой теме сохраняется.'),
            h('dl', { class: 'hv-keys hv-k-only' }, ...QUIZ_KEYS.flatMap((r) => [h('dt', null, kbds(r.keys, r.chord)), h('dd', null, r.text)])),
            gestures(TOUCH_QUIZ, 'hv-keys hv-gestures hv-t-only')),
          h('section', null,
            h('h3', { class: 'hv-sec-title' }, 'Озвучка'),
            h('p', null,
              'Включите «Озвучку» в настройках', byInput([' (', k('O'), ')'], []), ' — диктор прочитает вслух карточку структуры ',
              byInput(['(', k('I'), ')'], ['(кнопка «Карточка»)']), ', описание точки телепортации по прибытии и остановки экскурсий. ',
              'Чтение прекращается, как только вы полетите дальше или телепортируетесь. Все тексты озвучены заранее и звучат без интернета; ',
              'текст, изменённый после записи, прочитает голос системы.'),
            h('p', { class: 'hv-k-only' },
              'Без мыши: ', h('kbd', { class: 'hv-kbd' }, 'F6'), ' переводит фокус на панель экскурсии или квиза, карточку и кнопки, ',
              h('kbd', { class: 'hv-kbd' }, 'Tab'), ' — по их кнопкам, ', h('kbd', { class: 'hv-kbd' }, 'Esc'), ' — обратно к сцене.')),
          h('section', null,
            h('h3', { class: 'hv-sec-title' }, 'Закладки и ссылки'),
            h('p', null,
              byInput([k('B')], ['«Закладки»']), ' сохраняет текущий вид — место, взгляд, размер наблюдателя, слои и рентген — ',
              'в список закладок этого браузера. ', byInput([k('L')], ['«Ещё» → «Ссылка»']), ' копирует ссылку на вид: ',
              'открыв её, другой человек окажется в том же месте и увидит то же самое.')),
          h('section', null,
            h('h3', { class: 'hv-sec-title' }, 'Физиология'),
            h('p', null,
              byInput([k('J')], ['«Настройки» → «Физиология»']), ' оживляет тело: сердце сокращается 72 раза в минуту — систола предсердий, ',
              'систола желудочков, диастола; створки клапанов открываются и закрываются, корень аорты пульсирует. Лёгкие дышат ',
              '14 раз в минуту: на вдохе купола диафрагмы опускаются на 1,5–2 см, грудная клетка расширяется. По пищеводу и желудку ',
              'бегут перистальтические волны, эритроциты в артериях ускоряются в систолу. Фаза цикла видна в HUD; ',
              byInput([k('Shift'), '+', k('J'), ' замедляет анимацию (×0,5, ×0,25).'], ['скорость меняется в настройках.']))),
        ),
        h('div', { class: 'hv-help-notes' },
          h('section', null,
            h('h3', { class: 'hv-sec-title' }, 'Размер наблюдателя'),
            h('p', null,
              byInput(['Колесо мыши, ', k('Q'), ' и ', k('E'), ' меняют'], ['Два пальца (развести или свести) меняют']),
              ' ваш размер — от 2 м до 5 мкм (это меньше эритроцита). Скорость полёта растёт и падает вместе с размером, ',
              'а чем ближе вы к поверхности, тем подробнее становится геометрия.'),
            h('p', null,
              h('b', null, 'Автомасштаб'), byInput([' (', k('M'), ')'], [' (в настройках)']), ' сам уменьшает наблюдателя в узких местах — ',
              'в ноздре, слуховом проходе, бронхах — и возвращает выбранный размер на просторе. ',
              'В HUD это отмечено значком «авто».'),
          ),
          h('section', null,
            h('h3', { class: 'hv-sec-title' }, 'Слои и режимы'),
            h('p', null,
              'Слои ', byInput(['(', k('O'), ' или ', k('Shift'), '+', k('1…7'), ')'], ['(в настройках)']),
              ' прячут кожу, скелет, органы, сосуды, нервную систему, прозрачные перепонки и мышцы — так легче рассмотреть то, что внутри. ',
              'Скрытые слои не мешают полёту.'),
            h('p', null,
              h('b', null, 'Рентген'), byInput([' (', k('X'), ')'], []), ' делает кожу полупрозрачной: органы видны снаружи. ',
              h('b', null, 'Сквозь стены'), byInput([' (', k('N'), ')'], []), ' отключает столкновения. ',
              h('b', null, 'Фонарик'), byInput([' (', k('F'), ')'], []), ' освещает полости изнутри.',
              h('span', { class: 'hv-t-only' }, ' Все три — в меню «Ещё».')),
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
