/**
 * The recording server keeps the previous recording of a tour when a new one starts (R-43): WORK/<id> moves
 * to WORK/_archive/<id>-<time>/ with its narration events, meta and video, because they are the only source
 * for remastering, chapters and subtitles (tools/video/remaster.py, package.ts). Frames are dropped.
 */
import { spawn, type ChildProcess } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

const ROOT = join(import.meta.dirname, '..');
let dir = '';
let port = 0;
let server: ChildProcess | undefined;

const freePort = () =>
  new Promise<number>((resolve) => {
    const s = createServer().listen(0, '127.0.0.1', () => {
      const p = (s.address() as { port: number }).port;
      s.close(() => resolve(p));
    });
  });

const post = async (path: string) => (await fetch(`http://127.0.0.1:${port}${path}`, { method: 'POST', body: '' })).json();

beforeAll(async () => {
  dir = mkdtempSync(join(tmpdir(), 'recserver-'));
  port = await freePort();
  server = spawn('python3', [join(ROOT, 'tools', 'video', 'recserver.py'), '--work', join(dir, 'work'), '--out', join(dir, 'out'), '--port', String(port)]);
  await new Promise<void>((resolve, reject) => {
    const t = setTimeout(() => reject(new Error('recserver did not start')), 10000);
    server!.stdout!.on('data', (b: Buffer) => b.toString().includes('recording server on') && (clearTimeout(t), resolve()));
    server!.on('exit', (code) => reject(new Error(`recserver exited ${code}`)));
  });
}, 15000);

afterAll(() => {
  server?.kill();
  if (dir) rmSync(dir, { recursive: true, force: true });
});

describe('recording server /begin', () => {
  it('archives the previous recording of the tour instead of deleting it', async () => {
    const work = join(dir, 'work');
    expect(await post('/begin?tour=coronary')).toEqual({ ok: true });
    const d = join(work, 'coronary');
    expect(readdirSync(d).sort()).toEqual(['events.json', 'frames']);
    writeFileSync(join(d, 'meta.json'), '{"file":"09_venechnye_arterii"}');
    writeFileSync(join(d, 'video.mp4'), 'x');
    writeFileSync(join(d, 'frames', '000000.jpg'), 'x');

    expect(await post('/begin?tour=coronary')).toEqual({ ok: true });
    const arch = readdirSync(join(work, '_archive'));
    expect(arch).toHaveLength(1);
    expect(arch[0]).toMatch(/^coronary-\d{8}-\d{6}$/);
    expect(readdirSync(join(work, '_archive', arch[0])).sort()).toEqual(['events.json', 'meta.json', 'video.mp4']);
    // the new recording starts clean
    expect(readdirSync(d).sort()).toEqual(['events.json', 'frames']);
    expect(readdirSync(join(d, 'frames'))).toEqual([]);
  });

  it('does not archive a recording that has nothing but frames', async () => {
    const work = join(dir, 'work');
    await post('/begin?tour=eye');
    rmSync(join(work, 'eye', 'events.json'));
    writeFileSync(join(work, 'eye', 'frames', '000000.jpg'), 'x');
    await post('/begin?tour=eye');
    expect(readdirSync(join(work, '_archive')).some((n) => n.startsWith('eye-'))).toBe(false);
    expect(existsSync(join(work, 'eye', 'events.json'))).toBe(true);
  });
});
