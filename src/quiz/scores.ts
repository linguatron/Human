/**
 * Best quiz results per topic and mode, kept in localStorage ('hv-quiz'). The stored value is
 * untrusted: anything malformed is dropped entry by entry, never thrown.
 */
import { QUIZ_TOPICS, type QuizTopicId } from '../data/quiz';
import { QUIZ_MODES, type QuizMode } from './bank';

export const QUIZ_STORE_KEY = 'hv-quiz';
const VERSION = 1;

export interface BestScore {
  /** Points (halves allowed). */
  score: number;
  /** Questions in the round. */
  total: number;
  /** When it was achieved (ms since epoch). */
  at: number;
}

export type BestTable = Partial<Record<QuizTopicId, Partial<Record<QuizMode, BestScore>>>>;

const TOPIC_IDS = new Set<string>(QUIZ_TOPICS.map((t) => t.id));
const MODE_IDS = new Set<string>(QUIZ_MODES);

function validScore(v: unknown): BestScore | null {
  if (!v || typeof v !== 'object') return null;
  const o = v as Record<string, unknown>;
  const { score, total, at } = o;
  if (typeof score !== 'number' || typeof total !== 'number' || !Number.isFinite(score) || !Number.isFinite(total)) return null;
  if (!Number.isInteger(total) || total < 1 || total > 100) return null;
  // halves only, within the round
  if (score < 0 || score > total || Math.round(score * 2) !== score * 2) return null;
  return { score, total, at: typeof at === 'number' && Number.isFinite(at) && at > 0 ? at : 0 };
}

/** Parse the stored table (null / invalid JSON / wrong shapes → an empty or partial table). */
export function parseBest(raw: string | null | undefined): BestTable {
  const out: BestTable = {};
  if (!raw) return out;
  let v: unknown;
  try { v = JSON.parse(raw); } catch { return out; }
  if (!v || typeof v !== 'object' || Array.isArray(v)) return out;
  const best = (v as { best?: unknown }).best;
  if (!best || typeof best !== 'object' || Array.isArray(best)) return out;
  for (const [topic, modes] of Object.entries(best as Record<string, unknown>)) {
    if (!TOPIC_IDS.has(topic) || !modes || typeof modes !== 'object' || Array.isArray(modes)) continue;
    for (const [mode, s] of Object.entries(modes as Record<string, unknown>)) {
      if (!MODE_IDS.has(mode)) continue;
      const b = validScore(s);
      if (!b) continue;
      ((out[topic as QuizTopicId] ??= {}) as Partial<Record<QuizMode, BestScore>>)[mode as QuizMode] = b;
    }
  }
  return out;
}

export function serializeBest(t: BestTable): string {
  return JSON.stringify({ v: VERSION, best: t });
}

/** Share of the points (0…1). */
export function ratio(s: BestScore): number {
  return s.total > 0 ? s.score / s.total : 0;
}

/** `b` beats `a`: a higher share, or the same share over more questions. */
export function better(a: BestScore | undefined | null, b: BestScore): boolean {
  if (!a) return true;
  const ra = ratio(a), rb = ratio(b);
  if (Math.abs(rb - ra) > 1e-9) return rb > ra;
  return b.total > a.total;
}

/** Record a finished round; returns the new table and whether it is a new best. */
export function recordBest(t: BestTable, topic: QuizTopicId, mode: QuizMode, score: number, total: number, now = Date.now()):
  { table: BestTable; record: boolean; previous: BestScore | null } {
  const s = validScore({ score, total, at: now });
  const prev = t[topic]?.[mode] ?? null;
  if (!s || !better(prev, s)) return { table: t, record: false, previous: prev };
  const table: BestTable = { ...t, [topic]: { ...(t[topic] ?? {}), [mode]: s } };
  return { table, record: true, previous: prev };
}

/** The best result of a topic over all modes. */
export function topicBest(t: BestTable, topic: QuizTopicId): BestScore | null {
  let best: BestScore | null = null;
  for (const s of Object.values(t[topic] ?? {})) if (s && better(best, s)) best = s;
  return best;
}

/** «7,5» */
export function formatPoints(v: number): string {
  return (Math.round(v * 2) / 2).toString().replace('.', ',');
}

/** Storage wrapper (never throws). */
export class BestStore {
  table: BestTable;
  constructor(private readonly store: { get(k: string): string | null; set(k: string, v: string): void }) {
    this.table = parseBest(store.get(QUIZ_STORE_KEY));
  }

  record(topic: QuizTopicId, mode: QuizMode, score: number, total: number): { record: boolean; previous: BestScore | null } {
    // another tab may have saved meanwhile
    this.table = parseBest(this.store.get(QUIZ_STORE_KEY));
    const r = recordBest(this.table, topic, mode, score, total);
    if (r.record) {
      this.table = r.table;
      this.store.set(QUIZ_STORE_KEY, serializeBest(this.table));
    }
    return { record: r.record, previous: r.previous };
  }

  get(topic: QuizTopicId, mode?: QuizMode): BestScore | null {
    return mode ? this.table[topic]?.[mode] ?? null : topicBest(this.table, topic);
  }
}
