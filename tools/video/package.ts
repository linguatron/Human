/**
 * YouTube package of the tour videos: for every tour writes into OUT/<NN_name>/ the chapters, Russian
 * subtitles, title, description, tags and a checklist of the manual steps in Studio, from the narration events
 * the recorder saved (WORK/<id>/events.json). remaster.py puts the video itself there.
 *
 *   npx tsx tools/video/package.ts [ids|all] [--work out/video-work] [--out out/youtube] [--profile yt-v1-720p30]
 *                                  [--video out/videos-new]
 *
 * --video: a folder with finished videos (a new recording, recserver.py): <NN_name>.mp4 is linked into the package
 * and a thumbnail <NN_name>.thumb.png (rec.js R.thumb) becomes thumbnail.png (3840×2160) and thumbnail.jpg
 * (1920×1080, ≤ 2 MB).
 *
 * Exit code 1 when a chapter list, subtitle file, title or description breaks the rules (package-lib.ts).
 */
import { spawnSync } from 'node:child_process';
import { copyFileSync, existsSync, linkSync, mkdirSync, readFileSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';
import {
  LEAVE_AFTER_S, SILENCE, afterTitle, chapters, chaptersText, checkChapters, checkCues, checkDescription, checkTitle, cues,
  description, srt, tags, videoTitle, vtt, type Clip, type Pauses, type Series,
} from './package-lib';
import { TOURS } from '../../src/data/tours';

const HERE = import.meta.dirname;
const ROOT = resolve(HERE, '..', '..');
const read = <T>(f: string): T => JSON.parse(readFileSync(f, 'utf8')) as T;

const argv = process.argv.slice(2);
const opt = (name: string, def: string) => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv.splice(i, 2)[1] : def;
};
const WORK = resolve(opt('work', join(ROOT, 'out', 'video-work')));
const OUT = resolve(opt('out', join(ROOT, 'out', 'youtube')));
const PROFILE_NAME = opt('profile', 'yt-v1-720p30');
const VIDEO_DIR = opt('video', '');
const LIST = read<{ id: string; file: string }[]>(join(HERE, 'tours.json'));
const PROFILE = read<Record<string, { tailS?: number; width: number; height: number; fps: number }>>(join(HERE, 'profile.json'))[PROFILE_NAME];
if (!PROFILE) throw new Error(`no profile ${PROFILE_NAME} in tools/video/profile.json`);
const SERIES = read<Series>(join(HERE, 'youtube.json'));
const SOURCES = read<Record<string, string[] | boolean | string>>(join(HERE, 'sources.json'));
const OVERRIDES = read<Record<string, string>>(join(HERE, 'chapters.overrides.json'));

const want = (argv[0] ?? 'all') === 'all' ? LIST.map((t) => t.id) : argv[0].split(',');
for (const id of want) if (!LIST.some((t) => t.id === id)) throw new Error(`unknown tour ${id} (tools/video/tours.json)`);

function duration(f: string): number {
  const r = spawnSync('ffprobe', ['-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f], { encoding: 'utf8' });
  return parseFloat(r.stdout);
}

/** Silences inside a narration clip (pauses between the synthesised sentences, ≈ 0.45 s). */
function pauses(f: string, dur: number): Pauses {
  const r = spawnSync('ffmpeg', ['-hide_banner', '-nostats', '-i', f, '-af', SILENCE, '-f', 'null', '-'], { encoding: 'utf8' });
  const out: Pauses = [];
  let start: number | null = null;
  for (const line of r.stderr.split('\n')) {
    const a = /silence_start: (-?[\d.]+)/.exec(line);
    if (a) start = Math.max(0, parseFloat(a[1]));
    const b = /silence_end: ([\d.]+)/.exec(line);
    if (b && start !== null) { out.push([start, parseFloat(b[1])]); start = null; }
  }
  if (start !== null) out.push([start, dur]);
  return out;
}

/** The clip as recorded: the snapshot remaster.py keeps in WORK/<id>/clips, else the voice folder. */
const clipFile = (id: string, wav: string) => {
  const snap = join(WORK, id, 'clips', basename(wav));
  return existsSync(snap) ? snap : wav;
};

const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`;
let bad = 0;
for (const id of want) {
  const i = LIST.findIndex((t) => t.id === id);
  const name = LIST[i].file;
  const evFile = join(WORK, id, 'events.json');
  if (!existsSync(evFile)) { console.log(`${id}: no ${evFile}`); bad++; continue; }
  const clips = read<Clip[]>(evFile);
  const meta = read<{ title: string }>(join(WORK, id, 'meta.json'));
  const dir = join(OUT, name);
  mkdirSync(dir, { recursive: true });
  const video = join(dir, `${name}.mp4`);
  if (VIDEO_DIR) {
    const src = resolve(VIDEO_DIR, `${name}.mp4`);
    if (!existsSync(src)) { console.log(`${id}: no ${src}`); bad++; continue; }
    place(src, video);
    const th = resolve(VIDEO_DIR, `${name}.thumb.png`);
    if (existsSync(th)) thumbnails(th, dir);
  }
  const last = clips[clips.length - 1];
  const dur = existsSync(video) ? duration(video) : last.t / 1000 + last.dur + LEAVE_AFTER_S + (PROFILE.tailS ?? 0);

  const overrides: Record<number, string> = {};
  for (const [k, v] of Object.entries(OVERRIDES)) if (k.startsWith(`${id}:`)) overrides[Number(k.split(':')[1])] = v;
  const ch = chapters(clips, dur, overrides);
  const cs = cues(clips, Object.fromEntries(clips.map((c) => [c.k, c.wav ? pauses(clipFile(id, c.wav), c.dur) : []])));
  const n = i + 1, nextT = LIST[(i + 1) % LIST.length];
  const nextMeta = join(WORK, nextT.id, 'meta.json');
  // the next episode by its YouTube title without « | 3D-экскурсия №N», else the tour's own title
  const nextTitle = SERIES.tours[nextT.id]?.title?.replace(/\s*\|[^|]*$/, '') ?? (existsSync(nextMeta) ? read<{ title: string }>(nextMeta).title : nextT.id);
  const next = { id: nextT.id, n: ((i + 1) % LIST.length) + 1, title: nextTitle };
  const title = videoTitle(meta.title, n, SERIES.tours[id]?.title);
  const src = [...((SOURCES.common as string[]) ?? []), ...((SOURCES[id] as string[]) ?? [])];
  const desc = description({ id, n, total: LIST.length, tourTitle: meta.title, intro: clips[0].kind === 'hook' ? `${clips[0].text} ${TOURS.find((t) => t.id === id)?.intro ?? ''}` : afterTitle(clips[0].text), chapters: ch, next, sources: src, series: SERIES });
  const tg = tags(meta.title, ch, SERIES, id);

  writeFileSync(join(dir, 'chapters.txt'), chaptersText(ch) + '\n');
  writeFileSync(join(dir, 'chapters.json'), JSON.stringify(ch, null, 1) + '\n');
  writeFileSync(join(dir, `${name}.ru.srt`), srt(cs));
  writeFileSync(join(dir, `${name}.ru.vtt`), vtt(cs));
  writeFileSync(join(dir, 'title.txt'), title + '\n');
  writeFileSync(join(dir, 'description.txt'), desc + '\n');
  writeFileSync(join(dir, 'tags.txt'), tg.join(', ') + '\n');
  writeFileSync(join(dir, 'checklist.md'), checklist(name, title, dur, next, src.length > 0 && SOURCES.draft !== true));

  const probs = [...checkChapters(ch, dur), ...checkCues(cs), ...checkTitle(title), ...checkDescription(desc)];
  console.log(`${id.padEnd(12)} ${name}: ${mmss(dur)}, ${ch.length} chapters, ${cs.length} subtitles, description ${desc.length} chars  ` +
    (probs.length ? `PROBLEMS: ${probs.join('; ')}` : 'OK'));
  if (probs.length) bad++;
}
console.log(bad ? 'SOME PROBLEMS' : 'ALL OK');
process.exit(bad ? 1 : 0);

function checklist(name: string, title: string, dur: number, next: { n: number; title: string }, sourcesFinal: boolean): string {
  const p = PROFILE;
  return `# ${title}

Файл \`${name}.mp4\`: ${p.width}×${p.height}, ${p.fps} к/с, ${mmss(dur)}. Все тексты — в этой папке.

## Загрузка (YouTube Studio)
- [ ] Доступ «Открытый»; плейлист серии (\`youtube.json\`, \`playlistUrl\`).
- [ ] Название — \`title.txt\`, описание — \`description.txt\`, теги — \`tags.txt\`.
- [ ] Аудитория: «Нет, это видео не для детей» (D-03).
- [ ] Изменённый или синтетический контент: «Нет» — голос синтезирован, но не изображает реального человека (D-05). О том, как сделана озвучка, в описании не пишем: так решил владелец.
- [ ] Категория «Образование», язык видео — русский.
- [ ] Субтитры: загрузить \`${name}.ru.srt\` как «Русский».
- [ ] Автодубляж выключить: английская дорожка будет своя (D-11).
- [ ] Конечная заставка (последние 12 с затемнены): следующая экскурсия №${next.n} «${next.title}», плейлист серии, подписка, «лучшее для зрителя».
- [ ] Подсказки: 1–2, например на следующую экскурсию.
${sourcesFinal ? '' : '- [ ] Источники в описании — черновик: проверить издания в `tools/video/sources.json`, поставить `"draft": false` и пересобрать пакет.\n'}
## После обработки
- [ ] Главы видны на шкале, субтитры «Русский» без пометки «автоматически».
- [ ] \`yt-dlp -F <адрес>\`: какие кодеки выдал YouTube (vp9/av01 или только avc1).
- [ ] «Статистика для сисадминов»: content loudness около 0 dB.
- [ ] Вписать адрес ролика в \`tools/video/youtube.json\` (\`tours.<id>.url\`) и пересобрать пакет: появятся ссылки «Следующая экскурсия».

## Обложка
- [ ] \`thumbnail.jpg\` (до 2 МБ): «Своя обложка» в Studio.${PROFILE_NAME.startsWith('yt-v1') ? `

## Известные недостатки v1 (исправляются перезаписью)
- Неподвижная заставка с абзацем текста в начале.
- Нижняя подпись повторяет диктора; в стоп-кадре хвоста видна плашка экскурсии.
` : '\n'}`;
}

/** The video into the package without a copy (a hard link when on the same disk). */
function place(src: string, dst: string): void {
  if (existsSync(dst)) {
    if (statSync(dst).ino === statSync(src).ino) return;
    unlinkSync(dst);
  }
  try { linkSync(src, dst); } catch { copyFileSync(src, dst); }
}

/** thumbnail.png (the 3840×2160 render) and thumbnail.jpg: 1920×1080 JPEG, quality lowered until ≤ 2 MB. */
function thumbnails(png: string, dir: string): void {
  copyFileSync(png, join(dir, 'thumbnail.png'));
  const jpg = join(dir, 'thumbnail.jpg');
  for (const q of [2, 3, 4, 5, 6, 8]) {
    spawnSync('ffmpeg', ['-y', '-v', 'error', '-i', png, '-vf', 'scale=1920:1080:flags=lanczos', '-q:v', String(q), jpg]);
    if (existsSync(jpg) && statSync(jpg).size <= 2e6) return;
  }
}
