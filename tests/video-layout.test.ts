/**
 * Overlay layout of the tour videos (tools/video/layout.js, drawn by rec.js): text sizes as shares of the frame
 * height (R-11: label ≥ 5.5 % H, secondary lines ≥ 3.5 % H, title 7–8 % H) and every box inside the graphics-safe
 * area (EBU R95, 5 %) and above the bottom 15 % (R-12) at 720, 1080 and 1440 lines.
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
// @ts-expect-error plain JS module shared with the browser recorder
import { layout } from '../tools/video/layout.js';

const ROOT = join(import.meta.dirname, '..');
type Box = { x: number; y: number; w: number; h: number };

describe.each([[1280, 720], [1920, 1080], [2560, 1440]])('layout at %i×%i', (W, H) => {
  const L = layout(W, H);
  const inside = (b: Box) => {
    expect(b.x).toBeGreaterThanOrEqual(L.safe.x0 - 1e-6);
    expect(b.y).toBeGreaterThanOrEqual(L.safe.y0 - 1e-6);
    expect(b.x + b.w).toBeLessThanOrEqual(L.safe.x1 + 1e-6);
    expect(b.y + b.h).toBeLessThanOrEqual(L.safe.y1 + 1e-6);
  };

  it('sizes text by the frame height', () => {
    expect(L.label.size / H).toBeGreaterThanOrEqual(0.055);
    expect(L.progress.size / H).toBeGreaterThanOrEqual(0.035);
    expect(L.title.kicker / H).toBeGreaterThanOrEqual(0.035);
    expect(L.title.size / H).toBeGreaterThanOrEqual(0.07);
    expect(L.title.size / H).toBeLessThanOrEqual(0.08);
  });

  it('keeps the safe area at 5 % and the bottom 15 % free', () => {
    expect(L.safe).toEqual({ x0: 0.05 * W, y0: 0.05 * H, x1: 0.95 * W, y1: 0.85 * H });
  });

  it('puts the largest boxes rec.js can draw inside the safe area', () => {
    const T = L.title, lb = L.label, pr = L.progress;
    // the title: kicker + two lines at the widest
    inside({ x: (W - T.maxW) / 2, y: T.top, w: T.maxW, h: 2 * T.pad + T.kicker + T.gap + 2 * T.size * 1.15 });
    inside({ x: lb.x, y: lb.top, w: lb.maxW, h: lb.size * 1.2 + 2 * lb.pad });
    // «12 / 13»: ≤ 7 glyphs of ≈ 0.6 em, at most 15 % of the width (R-13)
    const pw = 7 * 0.6 * pr.size + 2 * pr.pad;
    expect(pw / W).toBeLessThanOrEqual(0.15);
    inside({ x: pr.x, y: pr.y, w: pw, h: pr.size * 1.15 + 2 * pr.pad });
  });

  it('the label does not overlap the progress box', () => {
    expect(L.label.top).toBeGreaterThan(L.progress.y + L.progress.size * 1.15 + 2 * L.progress.pad);
  });
});

describe('recorder', () => {
  const rec = readFileSync(join(ROOT, 'tools', 'video', 'rec.js'), 'utf8');
  it('takes the layout inlined by the recording server and draws no fixed pixel font sizes', () => {
    expect(rec).toContain('/*LAYOUT*/');
    expect(rec).not.toMatch(/\d+px \$\{/);
    expect(readFileSync(join(ROOT, 'tools', 'video', 'recserver.py'), 'utf8')).toContain("replace(b'/*LAYOUT*/', layout)");
  });
  it('has no «Конец экскурсии» card and no full-frame title card', () => {
    expect(rec).not.toContain('Конец экскурсии');
    expect(rec).not.toMatch(/fillRect\(0, 0, W, H\);\s*g\.textAlign = 'center'/);
  });
});
