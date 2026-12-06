/**
 * Render views through the view service (tools/views/README.md) and print where the images are.
 *
 *   npx tsx tools/views/shoot.ts tour <tour id | candidate.ts> [--stops 1,5]   the stop poses of a tour
 *   npx tsx tools/views/shoot.ts poi <id,id,…>                                  teleport points
 *   npx tsx tools/views/shoot.ts pose x,y,z lx,ly,lz scale [name]              one camera pose (m)
 *
 * A candidate file exports a TourDef as default (`export default { … } satisfies TourDef`): a tour can be
 * tried without touching src/data/tours.ts. Images: out/views/<job>_<k>.jpg (960×540, the app's 70° FOV).
 */
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { existsSync } from 'node:fs';
import { TOURS, type TourDef } from '../../src/data/tours';

const argv = process.argv.slice(2);
const opt = (k: string): string | undefined => {
  const i = argv.indexOf(k);
  return i >= 0 ? argv[i + 1] : undefined;
};
const port = Number(opt('--port') ?? 5820);
const S = `http://127.0.0.1:${port}`;
const usage = 'usage: shoot.ts tour <id|file.ts> [--stops 1,5] | poi <ids> | pose x,y,z lx,ly,lz scale [name]';
const v3 = (s: string): [number, number, number] => {
  const a = s.split(',').map(Number);
  if (a.length !== 3 || !a.every(Number.isFinite)) throw new Error(`bad point ${s}`);
  return [a[0], a[1], a[2]];
};

async function main(): Promise<void> {
  const [kind, what] = argv;
  let job: Record<string, unknown>;
  if (kind === 'tour' && what) {
    let def: TourDef | undefined;
    if (what.endsWith('.ts') || what.endsWith('.js')) {
      const f = resolve(what);
      if (!existsSync(f)) throw new Error(`no file ${f}`);
      def = ((await import(pathToFileURL(f).href)) as { default: TourDef }).default;
    } else def = TOURS.find((t) => t.id === what);
    if (!def) throw new Error(`no tour ${what}`);
    const stops = opt('--stops')?.split(',').map(Number).filter((n) => n > 0);
    job = { kind: 'tour', def, stops };
  } else if (kind === 'poi' && what) job = { kind: 'pois', ids: what.split(',') };
  else if (kind === 'pose' && argv.length >= 4) job = { kind: 'poses', poses: [{ pos: v3(argv[1]), look: v3(argv[2]), scale: Number(argv[3]), name: argv[4] ?? '' }] };
  else throw new Error(usage);
  const sub = (await (await fetch(`${S}/submit`, { method: 'POST', body: JSON.stringify(job) })).json()) as { id: string; ahead: number };
  console.log(`job ${sub.id} (${sub.ahead} ahead in the queue)`);
  const r = (await (await fetch(`${S}/wait?id=${sub.id}&timeout=1800`)).json()) as {
    status: string; error?: string; shots: { file: string; meta: Record<string, unknown> }[];
  };
  for (const s of r.shots) {
    const { text, ...m } = s.meta;
    console.log(`${s.file}\n  ${JSON.stringify(m)}${text ? `\n  «${String(text).slice(0, 140)}»` : ''}`);
  }
  if (r.status !== 'done') {
    console.error(`${r.status}: ${r.error ?? ''}`);
    process.exit(1);
  }
}

main().catch((e) => {
  console.error(e instanceof Error ? e.message : e);
  process.exit(1);
});
