// Overlay layout of the tour videos (rec.js draws it; tests/video-layout.test.ts checks it): every size is a share
// of the frame height H, every text box stays inside the graphics-safe area (EBU R95: 5 % of W and H) and out of
// the bottom 15 % of the frame (YouTube's progress bar, controls and captions). recserver.py inlines this file into
// rec.js, so it must stay a plain module: one exported function, no imports.
export function layout(W, H) {
  const safe = { x0: 0.05 * W, y0: 0.05 * H, x1: 0.95 * W, y1: 0.85 * H };
  return {
    safe,
    // PT Sans (ParaType, SIL Open Font License; ships with macOS) has full Cyrillic; fallbacks for other systems
    font: '"PT Sans", -apple-system, "Helvetica Neue", Arial, sans-serif',
    // cold open: the tour's title over the flight (top third), no darkening of the frame
    title: { kicker: 0.035 * H, size: 0.075 * H, top: 0.12 * H, gap: 0.025 * H, pad: 0.025 * H, radius: 0.014 * H, maxW: 0.8 * W },
    // the structure the narrator is on: one short label (≤ 40 characters), top left under the progress — the
    // tours frame their structure in the middle, a centred label covered it
    label: { size: 0.055 * H, x: safe.x0, top: 0.13 * H, pad: 0.022 * H, radius: 0.014 * H, maxW: 0.6 * W, maxChars: 40 },
    // progress «3 / 11» with route dots, top left
    progress: { size: 0.035 * H, x: safe.x0, y: safe.y0, pad: 0.014 * H, radius: 0.012 * H, dot: 0.009 * H, dotGap: 0.012 * H },
    // the end-screen tail: darkened, no text
    tail: { dim: 0.35 },
    // slow zoom of the picture while the camera holds (stops, tail): from 1 to 1 + zoom over `zoomS` seconds — long
    // enough for the longest hold (a stop reached during the opening line: ≈ 20 s), so the picture never freezes
    hold: { zoom: 0.1, zoomS: 24, easeS: 1.2 },
  };
}
