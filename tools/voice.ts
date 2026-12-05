/**
 * Recorded narration: every text the app reads aloud, synthesised once with Yandex SpeechKit and
 * shipped as audio files (public/voice/*), so the app speaks with a good voice offline.
 *
 *   npx tsx tools/voice.ts check                      # coverage, readings and lexicon report (offline)
 *   npx tsx tools/voice.ts speech <id>...             # print the speech text of phrases
 *   npx tsx tools/voice.ts sample <dir> <id>... [--voice irina:narrator] [--raw]
 *   npx tsx tools/voice.ts build [--voice irina:narrator] [--limit N] [--dry] [--prune]
 *
 * Synthesis needs YC_API_KEY (a Yandex Cloud service-account API key with the role
 * ai.speechkit-tts.user) in the environment; nothing secret is stored in the repository.
 * `build` synthesises only what is missing or whose speech text changed (stress lexicon or
 * readings edited), writes public/voice/<key>.<ext> and the manifest src/data/voice.json
 * (voiceKey(text) → [file, seconds, speech hash]) that src/tours/narrator.ts plays from.
 */
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { voiceKey } from '../src/tours/voicekey';
import { collectPhrases, loadHomographs, loadReadings, loadStress, splitSpeech, toSpeech, UNSPOKEN, type Phrase } from './lib/speech';

const ROOT = join(import.meta.dirname, '..');
const OUT_DIR = join(ROOT, 'public', 'voice');
const MANIFEST = join(ROOT, 'src', 'data', 'voice.json');
const URL_V3 = 'https://tts.api.cloud.yandex.net/tts/v3/utteranceSynthesis';
/** Characters per request (SpeechKit v3 bills per started 250 characters). */
const MAX_REQ = 245;
/**
 * Pause between the pieces of a long text, seconds (each piece is trimmed first): ≈ 0.5 s at the joint, like a
 * pause between sentences inside one request (median 0.36 s, p90 0.49 s).
 */
const GAP = 0.45;
const FORMAT = { ext: 'ogg', args: ['-c:a', 'libopus', '-b:a', '32k', '-application', 'voip', '-ar', '48000', '-ac', '1'] };
const LIVETTS = new Set(['irina', 'denis', 'sofia', 'vera', 'vasily', 'sergey']);

interface Manifest {
  voice: string;
  format: string;
  /** voiceKey(text) → [file, seconds, voiceKey(speech text + voice)] */
  items: Record<string, [string, number, string]>;
}

const args = process.argv.slice(2);
const cmd = args[0];
const opt = (k: string) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : undefined; };
const flag = (k: string) => args.includes('--' + k);
const positional = () => {
  const out: string[] = [];
  for (let i = 1; i < args.length; i++) {
    if (args[i].startsWith('--')) { if (!['--raw', '--dry', '--prune'].includes(args[i])) i++; continue; }
    out.push(args[i]);
  }
  return out;
};

function speechOf(p: Phrase, raw = false): string {
  if (raw) return p.text.replace(/([аеёиоуыэюяАЕЁИОУЫЭЮЯ])́/g, '$1');
  return toSpeech(p.text, readings[p.id] ?? [], stress, homographs[p.id]).speech;
}

const phrases = collectPhrases();
const readings = loadReadings();
const stress = loadStress();
const homographs = loadHomographs();

function loadManifest(): Manifest {
  return existsSync(MANIFEST) ? JSON.parse(readFileSync(MANIFEST, 'utf8')) as Manifest : { voice: '', format: FORMAT.ext, items: {} };
}

function check(): void {
  const ids = new Set(phrases.map((p) => p.id));
  let problems = 0;
  for (const id of Object.keys(readings)) if (!ids.has(id)) { console.log(`readings: unknown phrase ${id}`); problems++; }
  for (const id of Object.keys(homographs)) if (!ids.has(id)) { console.log(`homographs: unknown phrase ${id}`); problems++; }
  const used = new Set<string>();
  let chars = 0;
  let units = 0;
  for (const p of phrases) {
    const r = toSpeech(p.text, readings[p.id] ?? [], stress, homographs[p.id]);
    r.used.forEach((w) => used.add(w));
    for (const m of r.missing) { console.log(`readings: «${m}» not in ${p.id}`); problems++; }
    const plain = r.speech.replace(/[«»"()]/g, '');
    if (UNSPOKEN.test(plain)) { console.log(`unverbalised in ${p.id}: ${plain.match(new RegExp(`.{0,25}${UNSPOKEN.source}.{0,25}`))?.[0]}`); problems++; }
    for (const piece of splitSpeech(r.speech, MAX_REQ)) { chars += piece.length; units += Math.ceil(piece.length / 250); }
  }
  const lex = Object.keys(stress);
  const unused = lex.filter((w) => !used.has(w));
  for (const [w, s] of Object.entries(stress)) if (s.replace(/\+/g, '') !== w || (s.match(/\+/g) ?? []).length < 1) { console.log(`stress: bad entry ${w} → ${s}`); problems++; }
  const m = loadManifest();
  const keys = new Set(phrases.map((p) => p.key));
  const missing = phrases.filter((p) => !m.items[p.key]).length;
  const stale = Object.keys(m.items).filter((k) => !keys.has(k)).length;
  console.log(`phrases ${phrases.length}, speech ${chars} chars, ${units} billing units`);
  console.log(`lexicon ${lex.length} words (${unused.length} unused), readings for ${Object.keys(readings).length} phrases`);
  console.log(`manifest: ${Object.keys(m.items).length} recordings, ${missing} texts without a recording, ${stale} stale`);
  if (problems) { console.log(`${problems} problem(s)`); process.exitCode = 1; }
}

function apiKey(): string {
  const k = process.env.YC_API_KEY?.trim();
  if (!k) { console.error('YC_API_KEY is not set (Yandex Cloud service-account API key, role ai.speechkit-tts.user)'); process.exit(1); }
  return k;
}

function voiceHints(spec: string): { hints: object[]; model?: string } {
  const [voice, role] = spec.split(':');
  const hints: object[] = [{ voice }];
  if (role) hints.push({ role });
  return LIVETTS.has(voice) ? { hints, model: 'livetts' } : { hints };
}

async function synthPiece(text: string, spec: string): Promise<Buffer> {
  const { hints, model } = voiceHints(spec);
  const body = JSON.stringify({ text, hints, ...(model ? { model } : {}), outputAudioSpec: { containerAudio: { containerAudioType: 'WAV' } }, loudnessNormalizationType: 'LUFS' });
  for (let attempt = 1; ; attempt++) {
    try {
      const r = await fetch(URL_V3, { method: 'POST', headers: { Authorization: `Api-Key ${apiKey()}`, 'Content-Type': 'application/json' }, body });
      const t = await r.text();
      if (!r.ok) {
        if ((r.status === 429 || r.status >= 500) && attempt < 5) { await new Promise((res) => setTimeout(res, 1500 * attempt)); continue; }
        throw new Error(`SpeechKit ${r.status}: ${t.slice(0, 300)}`);
      }
      const parts: Buffer[] = [];
      for (const line of t.split('\n')) {
        if (!line.trim()) continue;
        const d = (JSON.parse(line) as { result?: { audioChunk?: { data?: string } } }).result?.audioChunk?.data;
        if (d) parts.push(Buffer.from(d, 'base64'));
      }
      if (!parts.length) throw new Error(`empty SpeechKit answer: ${t.slice(0, 200)}`);
      return Buffer.concat(parts);
    } catch (e) {
      if (attempt >= 5 || String(e).includes('SpeechKit 4')) throw e;
      await new Promise((res) => setTimeout(res, 1500 * attempt));
    }
  }
}

const ff = (a: string[]) => execFileSync('ffmpeg', ['-nostdin', '-v', 'error', '-y', ...a]);
const duration = (f: string) => Number(execFileSync('ffprobe', ['-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f]).toString());
/** Leading / trailing silence off (the player times its own pauses). */
const TRIM = 'silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.03,'
  + 'areverse,silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.08,areverse';

/** Synthesise one speech text into `out` (encoded with FORMAT); returns seconds. */
async function synth(speech: string, spec: string, out: string): Promise<number> {
  const work = join(tmpdir(), `voice-${process.pid}-${Math.round(performance.now() * 1000)}`);
  mkdirSync(work, { recursive: true });
  try {
    const pieces = splitSpeech(speech, MAX_REQ);
    const wavs: string[] = [];
    for (const [i, piece] of pieces.entries()) {
      const f = join(work, `${i}.wav`);
      writeFileSync(f, await synthPiece(piece, spec));
      wavs.push(f);
    }
    const inputs = wavs.flatMap((f) => ['-i', f]);
    const n = wavs.length;
    // the synthesiser leaves silence at both ends of every request: trim each piece, then join with GAP
    const chain = wavs.map((_, i) => `[${i}:a]aresample=48000,aformat=channel_layouts=mono,${TRIM}${i < n - 1 ? `,apad=pad_dur=${GAP}` : ''}[p${i}]`).join(';');
    const filter = `${chain};${wavs.map((_, i) => `[p${i}]`).join('')}concat=n=${n}:v=0:a=1[out]`;
    // two passes: encoding straight out of areverse leaves wrong Ogg granule positions (a wrong duration)
    const all = join(work, 'all.wav');
    ff([...inputs, '-filter_complex', filter, '-map', '[out]', '-c:a', 'pcm_s16le', all]);
    ff(['-i', all, ...FORMAT.args, out]);
    return duration(all);
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

async function pool<T>(items: T[], n: number, fn: (x: T, i: number) => Promise<void>): Promise<void> {
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(n, items.length) }, async () => {
    while (next < items.length) { const i = next++; await fn(items[i], i); }
  }));
}

async function sample(): Promise<void> {
  const [dir, ...ids] = positional();
  const spec = opt('voice') ?? 'irina:narrator';
  const raw = flag('raw');
  mkdirSync(dir, { recursive: true });
  for (const id of ids) {
    const p = phrases.find((x) => x.id === id);
    if (!p) { console.error(`no phrase ${id}`); continue; }
    const speech = speechOf(p, raw);
    const name = `${id.replace(/[^\w#-]+/g, '_')}__${spec.replace(':', '-')}${raw ? '__raw' : ''}.${FORMAT.ext}`;
    const sec = await synth(speech, spec, join(dir, name));
    console.log(`${name}  ${sec.toFixed(1)} s\n  ${speech}\n`);
  }
}

async function build(): Promise<void> {
  const spec = opt('voice') ?? 'irina:narrator';
  const limit = Number(opt('limit') ?? Infinity);
  const m = loadManifest();
  if (m.voice && m.voice !== spec) console.log(`voice changes ${m.voice} → ${spec}: everything is re-synthesised`);
  const todo = phrases.filter((p) => {
    const have = m.items[p.key];
    return !have || m.voice !== spec || have[2] !== voiceKey(`${spec}|${speechOf(p)}`) || !existsSync(join(OUT_DIR, have[0]));
  });
  const uniq = [...new Map(todo.map((p) => [p.key, p])).values()].slice(0, limit);
  const units = uniq.reduce((s, p) => s + splitSpeech(speechOf(p), MAX_REQ).reduce((u, x) => u + Math.ceil(x.length / 250), 0), 0);
  console.log(`${uniq.length} to synthesise (${units} billing units), voice ${spec}`);
  if (flag('dry') || !uniq.length) return;
  mkdirSync(OUT_DIR, { recursive: true });
  m.voice = spec;
  m.format = FORMAT.ext;
  let done = 0;
  const failed: string[] = [];
  await pool(uniq, 4, async (p) => {
    const file = `${p.key}.${FORMAT.ext}`;
    const speech = speechOf(p);
    try {
      const sec = await synth(speech, spec, join(OUT_DIR, file));
      m.items[p.key] = [file, Math.round(sec * 100) / 100, voiceKey(`${spec}|${speech}`)];
    } catch (e) {
      // one failure (network, quota) must not stop the run: a rerun synthesises what is still missing
      failed.push(p.id);
      console.log(`failed ${p.id}: ${String(e).slice(0, 200)}`);
    }
    if (++done % 20 === 0 || done === uniq.length) {
      writeManifest(m);
      console.log(`${done}/${uniq.length}`);
    }
  });
  writeManifest(m);
  if (failed.length) { console.log(`${failed.length} failed — run build again to retry them`); process.exitCode = 1; }
  if (flag('prune')) prune(m);
}

function writeManifest(m: Manifest): void {
  const items = Object.fromEntries(Object.entries(m.items).sort(([a], [b]) => a.localeCompare(b)));
  writeFileSync(MANIFEST, JSON.stringify({ ...m, items }, null, 0).replace(/\],"/g, '],\n"') + '\n');
}

function prune(m: Manifest): void {
  const keys = new Set(phrases.map((p) => p.key));
  for (const k of Object.keys(m.items)) if (!keys.has(k)) delete m.items[k];
  const files = new Set(Object.values(m.items).map((v) => v[0]));
  let removed = 0;
  for (const f of readdirSync(OUT_DIR)) if (!files.has(f)) { rmSync(join(OUT_DIR, f)); removed++; }
  writeManifest(m);
  console.log(`pruned ${removed} file(s)`);
}

/** `say <out> --text "…" [--voice v]`: synthesise a literal speech text (markup included) for listening tests. */
async function say(): Promise<void> {
  const [out] = positional();
  const text = opt('text');
  if (!out || !text) { console.error('say <out.ogg> --text "…" [--voice irina:narrator]'); process.exit(1); }
  const sec = await synth(text, opt('voice') ?? 'irina:narrator', out);
  console.log(`${out}  ${sec.toFixed(1)} s`);
}

if (cmd === 'check') check();
else if (cmd === 'say') await say();
else if (cmd === 'speech') for (const id of positional()) { const p = phrases.find((x) => x.id === id); console.log(p ? `${id}\n  ${speechOf(p)}\n` : `no phrase ${id}`); }
else if (cmd === 'sample') await sample();
else if (cmd === 'build') await build();
else { console.error(readFileSync(import.meta.filename, 'utf8').split('\n').slice(0, 15).join('\n')); process.exit(1); }
