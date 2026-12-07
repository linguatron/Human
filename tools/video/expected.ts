/**
 * Expected narration of every tour video (tools/video/qc.py): the opening (the tour's hook, else «title. intro»),
 * each stop in order and the closing line (outro) when the tour has one, as the recordings of public/voice the
 * app plays for them.
 *
 *   npx tsx tools/video/expected.ts <out.json>
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import VOICE from '../../src/data/voice.json';
import { collectPhrases } from '../lib/speech';

const items = (VOICE as unknown as { items: Record<string, [string, number, string]> }).items;
type Clip = { id: string; kind: string; file: string; sec: number; text: string };
const all: Record<string, Clip[]> = {};
for (const p of collectPhrases()) {
  if (p.kind !== 'intro' && p.kind !== 'hook' && p.kind !== 'stop' && p.kind !== 'outro') continue;
  const tour = p.id.split(':')[1].split('#')[0];
  const it = items[p.key];
  (all[tour] ??= []).push({ id: p.id, kind: p.kind, file: it?.[0] ?? 'MISSING', sec: it?.[1] ?? 0, text: p.text.slice(0, 60) });
}
const out: Record<string, Clip[]> = {};
for (const [tour, l] of Object.entries(all)) {
  const hook = l.find((c) => c.kind === 'hook');
  out[tour] = [hook ?? l.find((c) => c.kind === 'intro')!, ...l.filter((c) => c.kind === 'stop'), ...l.filter((c) => c.kind === 'outro')];
}
const file = process.argv[2];
if (!file) throw new Error('usage: npx tsx tools/video/expected.ts <out.json>');
mkdirSync(dirname(file), { recursive: true });
writeFileSync(file, JSON.stringify(out, null, 1));
for (const [t, l] of Object.entries(out)) {
  const missing = l.filter((x) => x.file === 'MISSING').length;
  const stops = l.filter((x) => x.kind === 'stop').length;
  console.log(`${t}: ${stops} stops${l[0].kind === 'hook' ? ', hook' : ''}${l.some((x) => x.kind === 'outro') ? ', outro' : ''}` +
    `${missing ? `, ${missing} without a recording` : ''}`);
}
