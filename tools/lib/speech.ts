/**
 * Narration texts and their «speech text» for the recorded voice (tools/voice.ts).
 *
 * Every text the app reads aloud is collected here exactly as the app builds it (tour stops: the
 * structure name and the stop text; structure cards: cardSpeech; teleport points: poiSpeech; tour
 * intros for videos). The speech text sent to Yandex SpeechKit is derived from it by
 *   1. per-phrase readings (tools/voice/readings.json): numbers, units, Roman numerals, vertebra
 *      codes, Latin words, abbreviations and context-dependent homographs, verbalised in Cyrillic;
 *   2. per-phrase stress of homographs (tools/voice/homographs.json: phrase id → word → form with
 *      «+»), whose stress depends on the case or meaning (о́рганы, кольца́ / ко́льца, пе́тли / петли́);
 *   3. the stress lexicon (tools/voice/stress.json): word form → the form with «+» before the
 *      stressed vowel (SpeechKit TTS markup), for terms, eponyms and ё-compounds.
 * Combining acute accents already in a text (у́же) become «+» marks too.
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { MODULES } from '../../src/anatomy/modules';
import { buildAnatomy } from '../../src/anatomy/registry';
import { BUILTIN_POIS } from '../../src/data/pois';
import { TOURS } from '../../src/data/tours';
import { cardSpeech, poiSpeech } from '../../src/tours/narration';
import { voiceKey } from '../../src/tours/voicekey';

/** intro: «title. intro» (videos of tours without a hook); hook / outro: the video's opening and closing lines. */
export type PhraseKind = 'intro' | 'hook' | 'outro' | 'stop' | 'card' | 'poi';

export interface Phrase {
  /** Stable id: `stop:breath#3`, `card:resp_trachea`, `poi:overview`, `intro:breath`. */
  id: string;
  kind: PhraseKind;
  /** The text exactly as the app reads it. */
  text: string;
  /** voiceKey(text). */
  key: string;
}

export function collectPhrases(): Phrase[] {
  const A = buildAnatomy(MODULES);
  const byKey = new Map(A.labels.map((l) => [l.key, l]));
  const out: Phrase[] = [];
  const add = (kind: PhraseKind, id: string, text: string) => out.push({ id: `${kind}:${id}`, kind, text, key: voiceKey(text) });
  for (const t of TOURS) {
    add('intro', t.id, `${t.title}. ${t.intro}`);
    if (t.hook) add('hook', t.id, t.hook);
    let n = 0;
    for (const seg of t.segments) {
      const stops = seg.kind === 'path' ? seg.stops : seg.stop ? [seg.stop] : [];
      for (const st of stops) add('stop', `${t.id}#${++n}`, `${byKey.get(st.label)?.name ?? st.label}. ${st.text}`);
    }
    if (t.outro) add('outro', t.id, t.outro);
  }
  for (const l of A.labels) if (l.key !== 'none' && (l.desc || l.facts?.length)) add('card', l.key, cardSpeech(l));
  for (const p of [...BUILTIN_POIS, ...A.pois]) add('poi', p.id, poiSpeech(p));
  return out;
}

export interface Reading { from: string; to: string }
export type Readings = Record<string, Reading[]>;
export type StressLexicon = Record<string, string>;
export type PhraseStress = Record<string, StressLexicon>;

const DATA = join(import.meta.dirname, '..', 'voice');
export function loadReadings(): Readings { return JSON.parse(readFileSync(join(DATA, 'readings.json'), 'utf8')) as Readings; }
export function loadStress(): StressLexicon { return JSON.parse(readFileSync(join(DATA, 'stress.json'), 'utf8')) as StressLexicon; }
export function loadHomographs(): PhraseStress { return JSON.parse(readFileSync(join(DATA, 'homographs.json'), 'utf8')) as PhraseStress; }

const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const WORD = /[+А-Яа-яЁё]+(?:-[+А-Яа-яЁё]+)*/g;

/** Put the «+» marks of `stressed` (lowercase) into `word`, keeping its letter case; null if they differ. */
export function applyStress(word: string, stressed: string): string | null {
  if (stressed.replace(/\+/g, '') !== word.toLowerCase()) return null;
  let out = '';
  let j = 0;
  for (const ch of stressed) out += ch === '+' ? '+' : word[j++];
  return out;
}

export interface SpeechResult {
  speech: string;
  /** Readings whose `from` is not in the text (the text changed since they were written). */
  missing: string[];
  /** Lexicon words used. */
  used: string[];
}

/** `local`: this phrase's homographs, looked up before the lexicon. */
export function toSpeech(text: string, readings: Reading[], stress: StressLexicon, local: StressLexicon = {}): SpeechResult {
  let s = text.replace(/([аеёиоуыэюяАЕЁИОУЫЭЮЯ])́/g, '+$1');
  const missing: string[] = [];
  const live = readings.filter((r) => {
    if (s.includes(r.from)) return true;
    missing.push(r.from);
    return false;
  });
  if (live.length) {
    // one pass, longest first: a replacement never re-replaces text produced by another one
    const map = new Map(live.map((r) => [r.from, r.to]));
    const re = new RegExp([...map.keys()].sort((a, b) => b.length - a.length).map(escapeRe).join('|'), 'g');
    s = s.replace(re, (m) => map.get(m)!);
  }
  const used: string[] = [];
  const look = (w: string): string | null => {
    const st = local[w.toLowerCase()] ?? stress[w.toLowerCase()];
    if (!st) return null;
    const r = applyStress(w, st);
    if (r) used.push(w.toLowerCase());
    return r;
  };
  s = s.replace(WORD, (w) => {
    if (w.includes('+')) return w;
    const whole = look(w);
    if (whole) return whole;
    return w.includes('-') ? w.split('-').map((p) => look(p) ?? p).join('-') : w;
  });
  return { speech: s, missing, used };
}

/** Characters the synthesiser should not see in a speech text (left unverbalised). */
export const UNSPOKEN = /[0-9A-Za-z%°×/¹²³⁴⁵⁶⁷⁸⁹⁰¼½¾]/;

/**
 * Split a speech text into requests of at most `max` characters at sentence boundaries (then at
 * «;», «:», «—», «,» inside an over-long sentence).
 */
export function splitSpeech(s: string, max: number): string[] {
  const sentences = s.split(/(?<=[.!?…»)])\s+(?=[«(+А-ЯЁA-Z0-9])/);
  const pieces: string[] = [];
  for (const sent of sentences) {
    if (sent.length <= max) { pieces.push(sent); continue; }
    let rest = sent;
    while (rest.length > max) {
      const head = rest.slice(0, max);
      const cut = Math.max(head.lastIndexOf('; '), head.lastIndexOf(': '), head.lastIndexOf(' — '), head.lastIndexOf(', '));
      const at = cut > max * 0.3 ? cut + 1 : head.lastIndexOf(' ');
      pieces.push(rest.slice(0, at).trim());
      rest = rest.slice(at).trim();
    }
    if (rest) pieces.push(rest);
  }
  const out: string[] = [];
  for (const p of pieces) {
    if (out.length && out[out.length - 1].length + 1 + p.length <= max) out[out.length - 1] += ' ' + p;
    else out.push(p);
  }
  return out;
}
