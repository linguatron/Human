/**
 * The plate server (tools/video/plateserver.py): frames posted by the recorder become one video per segment and a
 * timeline; a new recording keeps the previous plate in <id>.prev; a patch replaces only its own segments; a segment
 * with fewer frames than the recorder sent is refused and the plate in place stays.
 */
import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

const ROOT = join(import.meta.dirname, '..');
type Timeline = { recorded: string; segments: { file: string; frames: number; hash: string; patched?: string }[] };
let dir = '', port = 0, jpg: Buffer;
let server: ChildProcess | undefined;

const freePort = () =>
  new Promise<number>((resolve) => {
    const s = createServer().listen(0, '127.0.0.1', () => {
      const p = (s.address() as { port: number }).port;
      s.close(() => resolve(p));
    });
  });
const post = async (path: string, body: string | Buffer = '') =>
  (await (await fetch(`http://127.0.0.1:${port}${path}`, { method: 'POST', body: body as BodyInit })).json()) as { ok?: boolean; error?: string; frames?: number };
const plate = (...p: string[]) => join(dir, 'plates', ...p);
const timeline = (id: string) => JSON.parse(readFileSync(plate(id, 'timeline.json'), 'utf8')) as Timeline;

async function record(id: string, segs: [string, number][], opts: { patch?: boolean; claim?: number } = {}) {
  await post(`/begin?plate=${id}&profile=plate-720p30${opts.patch ? '&patch=1' : ''}`);
  for (const [name, n] of segs) {
    await post(`/seg?plate=${id}&name=${name}`);
    for (let i = 0; i < n; i++) await post(`/frame?plate=${id}`, i % 2 ? jpg : `data:image/jpeg;base64,${jpg.toString('base64')}`);
  }
  return post(`/end?plate=${id}`, JSON.stringify({
    id, width: 1280, height: 720, fps: 30, cinema: false,
    segments: segs.map(([name, n]) => ({ file: `${name}.mp4`, frames: opts.claim ?? n })),
  }));
}

beforeAll(async () => {
  dir = mkdtempSync(join(tmpdir(), 'plates-'));
  jpg = spawnSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'testsrc=s=1280x720', '-frames:v', '1', '-f', 'mjpeg', '-'], { maxBuffer: 1e7 }).stdout;
  port = await freePort();
  server = spawn('python3', [join(ROOT, 'tools', 'video', 'plateserver.py'), '--plates', join(dir, 'plates'), '--port', String(port)]);
  await new Promise<void>((resolve, reject) => {
    const t = setTimeout(() => reject(new Error('plateserver did not start')), 10000);
    server!.stdout!.on('data', (b: Buffer) => b.toString().includes('recording server on') && (clearTimeout(t), resolve()));
    server!.on('exit', (code) => reject(new Error(`plateserver exited ${code}`)));
  });
}, 15000);

afterAll(() => {
  server?.kill();
  if (dir) rmSync(dir, { recursive: true, force: true });
});

describe('plate server', () => {
  it('serves the recorder with its own address', async () => {
    const js = await (await fetch(`http://127.0.0.1:${port}/plate.js`)).text();
    expect(js).toContain(`http://127.0.0.1:${port}`);
  });

  it('makes one video per segment and keeps the previous plate', async () => {
    expect(await record('eye', [['01_hold', 6], ['02_fly', 4], ['02_hold', 5]])).toEqual({ ok: true, frames: 15 });
    expect(timeline('eye').segments.map((s) => s.frames)).toEqual([6, 4, 5]);
    expect(readdirSync(plate('eye')).sort()).toEqual(['01_hold.mp4', '02_fly.mp4', '02_hold.mp4', 'timeline.json']);
    await record('eye', [['01_hold', 3]]);
    expect(timeline('eye').segments).toHaveLength(1);
    expect(timeline('eye.prev').segments).toHaveLength(3);
    expect(existsSync(plate('eye.new'))).toBe(false);
  }, 30000);

  it('a patch replaces only its own segments', async () => {
    await record('ear', [['01_hold', 4], ['02_fly', 4], ['02_hold', 4]]);
    const before = timeline('ear');
    expect(await record('ear', [['02_fly', 7]], { patch: true })).toEqual({ ok: true, frames: 15 });
    const after = timeline('ear');
    expect(after.segments.map((s) => s.frames)).toEqual([4, 7, 4]);
    expect(after.segments[0]).toEqual(before.segments[0]);
    expect(after.segments[1].hash).not.toBe(before.segments[1].hash);
    expect(after.segments[1].patched).toBeTruthy();
    // a segment the plate does not have cannot be patched in
    expect((await record('ear', [['09_fly', 2]], { patch: true })).error).toMatch(/do not fit/);
    expect(timeline('ear').segments).toHaveLength(3);
  }, 30000);

  it('refuses a segment that lost frames', async () => {
    await record('nose', [['01_hold', 3]]);
    expect((await record('nose', [['01_hold', 3]], { claim: 5 })).error).toMatch(/3 frames, 5 were sent/);
    expect(timeline('nose').segments[0].frames).toBe(3);
    const st = (await (await fetch(`http://127.0.0.1:${port}/status`)).json()) as Record<string, { state: string }>;
    expect(st.nose.state).toBe('error');
  }, 30000);

  it('keeps a segment when the recorder opens it a second time', async () => {
    await post('/begin?plate=lung&profile=plate-720p30');
    for (const name of ['02_fly', '02_hold']) {
      await post(`/seg?plate=lung&name=${name}`);
      for (let i = 0; i < 4; i++) await post('/frame?plate=lung', jpg);
    }
    expect((await post('/seg?plate=lung&name=02_fly')).error).toMatch(/second time/);
    const n = spawnSync('ffprobe', ['-v', 'error', '-count_packets', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', plate('lung.new', '02_fly.mp4')], { encoding: 'utf8' });
    expect(parseInt(n.stdout)).toBe(4);
  }, 30000);
});
