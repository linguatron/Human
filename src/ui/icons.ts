/**
 * Minimal stroke icons (24×24, currentColor). Inline SVG — no external assets.
 */
import { s } from './dom';

const PATHS: Record<string, string[]> = {
  teleport: ['M12 21s-6.5-5.6-6.5-10.5a6.5 6.5 0 0 1 13 0C18.5 15.4 12 21 12 21z', 'M12 8.2a2.3 2.3 0 1 1 0 4.6 2.3 2.3 0 0 1 0-4.6z'],
  info: ['M12 3a9 9 0 1 1 0 18 9 9 0 0 1 0-18z', 'M12 10.5V16.5', 'M12 7.4v.2'],
  settings: ['M4 7h9', 'M17 7h3', 'M4 17h3', 'M11 17h9', 'M15 5v4', 'M9 15v4', 'M4 12h5', 'M13 12h7', 'M11 10v4'],
  help: ['M12 3a9 9 0 1 1 0 18 9 9 0 0 1 0-18z', 'M9.6 9.3a2.5 2.5 0 1 1 3.4 2.4c-.6.3-1 .8-1 1.5v.6', 'M12 16.8v.2'],
  map: ['M3.5 6.5l5.5-2 6 2 5.5-2v13l-5.5 2-6-2-5.5 2z', 'M9 4.5v13', 'M15 6.5v13'],
  close: ['M6.5 6.5l11 11', 'M17.5 6.5l-11 11'],
  back: ['M14.5 6l-6 6 6 6'],
  search: ['M10.8 4.5a6.3 6.3 0 1 1 0 12.6 6.3 6.3 0 0 1 0-12.6z', 'M15.5 15.5L20 20'],
  zoom: ['M4 9V4h5', 'M20 9V4h-5', 'M4 15v5h5', 'M20 15v5h-5'],
  play: ['M8 5.5v13l10-6.5z'],
  route: ['M6 19.5a2 2 0 1 1 0-4 2 2 0 0 1 0 4z', 'M18 8.5a2 2 0 1 1 0-4 2 2 0 0 1 0 4z', 'M8 17.5h7.5a3 3 0 0 0 0-6h-7a3 3 0 0 1 0-6H16'],
  bookmark: ['M7 4h10a1 1 0 0 1 1 1v15l-6-4-6 4V5a1 1 0 0 1 1-1z'],
  pause: ['M9 6v12', 'M15 6v12'],
  next: ['M5 12h13', 'M13 6.5l5.5 5.5-5.5 5.5'],
  stop: ['M7 7h10v10H7z'],
  speaker: ['M4.5 9.5h3l4.5-4v13l-4.5-4h-3z', 'M15.5 9a4 4 0 0 1 0 6', 'M18 6.5a7.5 7.5 0 0 1 0 11'],
  mute: ['M4.5 9.5h3l4.5-4v13l-4.5-4h-3z', 'M16 10l4 4', 'M20 10l-4 4'],
  link: ['M10.5 13.5a3.5 3.5 0 0 0 5 0l3-3a3.5 3.5 0 0 0-5-5l-1 1', 'M13.5 10.5a3.5 3.5 0 0 0-5 0l-3 3a3.5 3.5 0 0 0 5 5l1-1'],
  edit: ['M4.5 19.5l1-4L15.8 5.2a1.8 1.8 0 0 1 2.5 0l.5.5a1.8 1.8 0 0 1 0 2.5L8.5 18.5z', 'M14 7l3 3'],
  trash: ['M5 7h14', 'M10 4h4', 'M7 7l1 12.5h8L17 7', 'M10.5 10.5v6', 'M13.5 10.5v6'],
  check: ['M5 12.5l4.5 4.5L19 7.5'],
  replay: ['M5 12a7 7 0 1 0 2.1-5', 'M5 4.5V9h4.5'],
};

export type IconName = keyof typeof PATHS;

export function icon(name: IconName, size = 18): SVGSVGElement {
  const el = s('svg', {
    class: 'hv-icon', width: size, height: size, viewBox: '0 0 24 24', fill: 'none',
    stroke: 'currentColor', 'stroke-width': 1.8, 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
    'aria-hidden': 'true', focusable: 'false',
  });
  for (const d of PATHS[name] ?? []) el.appendChild(s('path', { d }));
  return el;
}
