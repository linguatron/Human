/**
 * Keyboard / mouse reference shown in the help overlay and the start hint.
 * Must mirror the bindings in src/app/App.ts (global hotkeys, tour keys), src/controls/FlyControls.ts
 * (movement, autopilot take-over) and src/ui/UI.ts (Escape, V). Pure data — unit-tested.
 */

export interface KeyHelp {
  /** Key caps; each entry is rendered as one <kbd>. «/» between caps is added by the renderer. */
  keys: string[];
  text: string;
  /** Join keys with «+» (chord) instead of «/» (alternatives). */
  chord?: boolean;
}

export const FLIGHT_KEYS: KeyHelp[] = [
  { keys: ['Клик'], text: 'Захватить мышь и начать полёт' },
  { keys: ['Мышь'], text: 'Осмотреться (если браузер не захватывает мышь — ведите с зажатой левой кнопкой)' },
  { keys: ['W', 'A', 'S', 'D'], text: 'Вперёд / влево / назад / вправо (горизонтально, по взгляду)' },
  { keys: ['Пробел'], text: 'Вверх' },
  { keys: ['Shift'], text: 'Вниз' },
  { keys: ['Ctrl', 'W W'], text: 'Ускорение ×2,5 (удерживать Ctrl или дважды нажать W)' },
  { keys: ['Колесо', 'Q', 'E'], text: 'Размер наблюдателя: Q — меньше, E — больше (×1,25 за шаг)' },
  { keys: ['Esc'], text: 'Отпустить мышь (пауза)' },
];

export const UI_KEYS: KeyHelp[] = [
  { keys: ['T', 'Tab'], text: 'Меню телепортации' },
  { keys: ['1–9'], text: 'Быстрый телепорт к избранным точкам' },
  { keys: ['Backspace'], text: 'Назад — к месту до последнего телепорта' },
  { keys: ['R'], text: 'Вернуться к обзору тела снаружи' },
  { keys: ['I'], text: 'Карточка структуры (описание и факты)' },
  { keys: ['O'], text: 'Настройки: детализация, слои, режимы' },
  { keys: ['H', 'F1'], text: 'Эта справка' },
  { keys: ['X'], text: 'Рентген — полупрозрачная кожа' },
  { keys: ['N'], text: 'Столкновения ↔ полёт сквозь стены' },
  { keys: ['M'], text: 'Автомасштаб вкл/выкл' },
  { keys: ['F'], text: 'Фонарик-эндоскоп' },
  { keys: ['+', '−'], text: 'Детализация выше / ниже' },
  { keys: ['Shift', '1…6'], text: 'Слои: кожа, скелет, органы, сосуды, нервы, прозрачные', chord: true },
  { keys: ['V'], text: 'Мини-карта' },
  { keys: ['G'], text: 'Экскурсии с автопилотом' },
  { keys: ['B'], text: 'Закладки: сохранить вид, вернуться к нему' },
  { keys: ['L'], text: 'Скопировать ссылку на текущий вид' },
  { keys: ['Esc'], text: 'Закрыть панель' },
];

/** Keys while a guided tour runs (App.ts + FlyControls take-over). */
export const TOUR_KEYS: KeyHelp[] = [
  { keys: ['P'], text: 'Пауза / продолжить' },
  { keys: ['→'], text: 'Далее: к следующей остановке' },
  { keys: ['[', ']'], text: 'Медленнее / быстрее (×0,5 … ×4)' },
  { keys: ['Esc'], text: 'Завершить экскурсию' },
  { keys: ['W', 'A', 'S', 'D'], text: 'Любая клавиша полёта или движение мыши в полёте — взять управление' },
];

/** The four most important keys for the «click to start» hint. */
export const HINT_KEYS: KeyHelp[] = [
  { keys: ['W', 'A', 'S', 'D'], text: 'полёт' },
  { keys: ['Пробел', 'Shift'], text: 'вверх / вниз' },
  { keys: ['Q', 'E'], text: 'меньше / больше' },
  { keys: ['T'], text: 'телепорт' },
];

/** Every KeyboardEvent.code that App.ts / UI.ts bind (used by tests to keep the help in sync). */
export const DOCUMENTED_CODES = [
  'KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space', 'ShiftLeft', 'ControlLeft', 'KeyQ', 'KeyE',
  'KeyT', 'Tab', 'KeyI', 'KeyH', 'F1', 'KeyO', 'KeyX', 'KeyN', 'KeyF', 'KeyM', 'KeyR', 'Backspace',
  'Equal', 'Minus', 'NumpadAdd', 'NumpadSubtract', 'Digit1', 'Escape', 'KeyV',
  'KeyG', 'KeyB', 'KeyL', 'KeyP', 'ArrowRight', 'BracketLeft', 'BracketRight',
] as const;
