/**
 * The tour video list (tools/video/tours.json, used by the recorder, QC and review) names every tour of
 * src/data/tours.ts once, in the same order, with a distinct «NN_name» video file; the visual review workflow
 * (.claude/workflows/tour-video-review.js, which cannot read files) reviews all of them by default.
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { TOURS } from '../src/data/tours';

const ROOT = join(import.meta.dirname, '..');
const LIST = JSON.parse(readFileSync(join(ROOT, 'tools', 'video', 'tours.json'), 'utf8')) as { id: string; file: string }[];

describe('tour video list', () => {
  it('has every tour in order', () => {
    expect(LIST.map((t) => t.id)).toEqual(TOURS.map((t) => t.id));
  });

  it('gives each tour a distinct numbered file name', () => {
    LIST.forEach((t, i) => expect(t.file, t.id).toMatch(new RegExp(`^${String(i + 1).padStart(2, '0')}_[a-z0-9_]+$`)));
    expect(new Set(LIST.map((t) => t.file)).size).toBe(LIST.length);
  });

  it('is reviewed in full by the review workflow by default', () => {
    const src = readFileSync(join(ROOT, '.claude', 'workflows', 'tour-video-review.js'), 'utf8');
    const m = /const GROUPS = A\.groups \|\| (\[[\s\S]*?\n\])/.exec(src);
    expect(m, 'GROUPS literal').not.toBeNull();
    const groups = JSON.parse(m![1].replace(/'/g, '"').replace(/,\s*\]/g, ']')) as string[][];
    expect(groups.flat().sort()).toEqual(LIST.map((t) => t.file).sort());
  });
});
