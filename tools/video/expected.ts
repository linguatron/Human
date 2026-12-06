/**
 * Expected narration of every tour video (tools/video/qc.py): the intro and each stop in order, as the
 * recordings of public/voice the app plays for them.
 *
 *   npx tsx tools/video/expected.ts <out.json>
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import VOICE from '../../src/data/voice.json';
import { collectPhrases } from '../lib/speech';

const items = (VOICE as unknown as { items: Record<string, [string, number, string]> }).items;
const out: Record<string, { id: string; file: string; sec: number; text: string }[]> = {};
for (const p of collectPhrases()) {
  if (p.kind !== 'intro' && p.kind !== 'stop') continue;
  const tour = p.id.split(':')[1].split('#')[0];
  const it = items[p.key];
  (out[tour] ??= []).push({ id: p.id, file: it?.[0] ?? 'MISSING', sec: it?.[1] ?? 0, text: p.text.slice(0, 60) });
}
const file = process.argv[2];
if (!file) throw new Error('usage: npx tsx tools/video/expected.ts <out.json>');
mkdirSync(dirname(file), { recursive: true });
writeFileSync(file, JSON.stringify(out, null, 1));
for (const [t, l] of Object.entries(out)) {
  const missing = l.filter((x) => x.file === 'MISSING').length;
  console.log(`${t}: ${l.length - 1} stops${missing ? `, ${missing} without a recording` : ''}`);
}
