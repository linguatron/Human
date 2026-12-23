/**
 * The Russian texts and recordings of the tour videos in the form of tools/video/lang/<lang>.json, so that compose.py
 * and package.ts treat Russian like any other language. The source stays src/data/tours.ts and src/data/voice.json.
 *
 *   npx tsx tools/video/texts.ts <out.json>
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { TOURS } from '../../src/data/tours';
import VOICE from '../../src/data/voice.json';
import { collectPhrases } from '../lib/speech';
import { afterTitle, stopTitle } from './package-lib';

const items = (VOICE as unknown as { items: Record<string, [string, number, string]> }).items;
const files = JSON.parse(readFileSync(join(import.meta.dirname, 'tours.json'), 'utf8')) as { id: string; file: string; thumb: string }[];
interface Tour { file: string; title: string; thumb: string; hook: string; outro: string; stops: [string, string][] }
const tours: Record<string, Tour> = {};
const voice: Record<string, { file: string; dur: number; title: string; text: string }> = {};
for (const t of TOURS) {
  const { file, thumb } = files.find((f) => f.id === t.id)!;
  tours[t.id] = { file, title: t.title, thumb, hook: t.hook ?? '', outro: t.outro ?? '', stops: [] };
}
for (const p of collectPhrases()) {
  if (p.kind !== 'hook' && p.kind !== 'stop' && p.kind !== 'outro') continue;
  const id = p.id.split(':')[1].split('#')[0], it = items[p.key], T = tours[id];
  const title = p.kind === 'stop' ? stopTitle(p.text) : '', text = p.kind === 'stop' ? afterTitle(p.text) : p.text;
  if (p.kind === 'stop') T.stops.push([title, text]);
  const n = p.kind === 'hook' ? '00' : p.kind === 'outro' ? '99' : String(T.stops.length).padStart(2, '0');
  voice[`${id}_${n}`] = { file: it ? `public/voice/${it[0]}` : '', dur: it?.[1] ?? 0, title, text };
}
const file = process.argv[2];
if (!file) throw new Error('usage: npx tsx tools/video/texts.ts <out.json>');
mkdirSync(dirname(file), { recursive: true });
writeFileSync(file, JSON.stringify({ lang: 'ru', name: 'Русский', kicker: 'ПУТЕШЕСТВИЕ ПО ТЕЛУ ЧЕЛОВЕКА · ЭКСКУРСИЯ {n}', thumbKicker: 'ЭКСКУРСИЯ {n}', tours, clips: voice }, null, 1) + '\n');
