# Probe kit (`tools/lib/probe.ts`)

Fast, exact building blocks for throw-away measurement scripts (clearances, gaps, overlaps, sign
scans). Write the script anywhere (e.g. the scratchpad), import the kit by absolute path and run it
with `npx tsx my.mts` from the repo root.

**Exact means:** every sign answer (`inside`, marches, gaps, grids) is the one `evalD(tree, p) < 0`
gives on the whole tree. `value` equals `evalD` within ±margin up to rounding in the last bits
(≤ ~3e-17 m, not bitwise); beyond the margin only the side is known. Speed comes from pruning the
tree per 8 mm cell (memoised, like the mesher) and from skipping stretches of a march that the
culling bounds prove clear. Keep one `Field` per tree and reuse it: the memo is the speed.

The cells are pruned with `tools/lib/prune.ts`, not `src/sdf/prune.ts`: the core prune keeps signs,
but next to flat ellipsoids its values within the margin can be off by centimetres. Do not read
values of trees pruned by the core prune.

**Project rule:** never read `evalD` values as clearances (the field is not an exact distance away
from the surface). Measure gaps by **sign**: march rays / grow rings and find the first inside sample.

## Load only what you need

```ts
const K = await import('/Users/agent/p/Human/tools/lib/probe.ts');
const A = await K.anatomy(['respiratory', 'skeleton']); // module ids; omit for all (slower build)
const bone = A.footprint('skeleton'); // { full, geo, field }: full tree (labels), drawn surface, Field(geo)
const org = A.layer('organs');        // a layer, same shape;  A.hull() = the body hull
A.labelAt(bone.full, p);              // label key at a point you found inside
A.A;                                  // the raw Anatomy (labels, lumenSystems, paths, …)
```

Your own geometry: `K.field(K.compileNode(S.offset(vesselNode(v), 0.002)))` (`S` = `src/sdf/build.ts`).

## Point queries

```ts
const f = bone.field;     // defaults: cell 8 mm, margin 0.5 mm
f.inside(p);              // exact sign
f.value(p);               // = evalD within ±margin; beyond it a value (maybe ±Infinity) on the right side
f.exact(p);               // evalD everywhere (the whole tree beyond the margin: slow far out)
const f6 = K.field(bone.geo, { margin: 0.006 });
f6.settle(p, [0.004, 0]); // compares with 4 mm and with 0 exactly as evalD does
```

`settle` needs every threshold strictly inside the Field's margin and throws otherwise (beyond the
margin a pruned value is only "farther than the margin", e.g. +Infinity, and would compare wrongly).
So replacing a filter `evalD(...) > T` by `f.settle(p, [T]) > T` needs a Field built with a margin
above |T|. A larger margin keeps more of the tree per cell (slower, more memory): use what you need.

Memory: a Field keeps at most two generations of `maxCells` cells (default 40 000); older cells are
pruned again if revisited. Measured: an inside test over the whole organs layer every 8 mm (0.43 M
points) or 4 mm (3.4 M) peaks at ~0.7 GB RSS (0.5 GB heap, 0.12 GB live after GC), where the plain
`evalD` loop needs 0.24 GB; scripts on a few structures stay at 0.1–0.3 GB.

## Tubes, rings, marches

```ts
const s = vesselSamples(v);                     // src/anatomy/modules/cardio/geom.ts → { p, r }
const st = K.stations(s.p, s.r, 0.001);         // {p, t, r, i} every ≤ 1 mm (+ the last point)
K.ringDirs(st[0].t, 48); K.ring(st[0], r, 16);  // directions ⊥ tangent / ring points
K.firstInsideK(f, o, d, t0, step, n);           // first k in 0…n with o + d·(t0 + k·step) inside, −1: none
K.firstInside(f, o, d, t0, t1, step);           // the same as a t (NaN: none)
K.segmentFirstInside(f, a, b, 0.0005);          // first inside point on a segment (every ≤ 0.5 mm), or null
// gap of a tube station by sign: smallest g with a point at radius r + wall + g inside (ties: first dir)
K.radialGap(f, st[0], { n: 48, wall: 0.002, from: -0.002, to: 0.008, step: 0.00025 }); // {g, q, dir} | null
K.ringGap(f, st[0]);                             // growing ring: 16 dirs, −1…+2 mm in 0.1 mm
```

Lumen + wall clearance of a vessel to a neighbour (rings every ≤ 1 mm, sign test):

```ts
for (const x of K.stations(s.p, s.r, 0.001)) {
  const g = K.radialGap(nb.field, x, { wall: 0.002, to: 0.006 });
  if (g && g.g < 0.0015) console.log(K.mm(g.g, 2), A.labelAt(nb.full, g.q));
}
```

## Grids and timing

```ts
const G = K.gridInside(f, [x0, y0, z0, x1, y1, z1], 0.001); // G.v[G.idx(i, j, k)], G.p(i, j, k)
K.timed('scan', () => { /* … */ });                          // prints "scan: 1.23 s" to stderr
```

## Self-test and the other fast tools

`npx tsx tools/lib/probe-selftest.ts` compares the kit with plain `evalD` on real anatomy (signs,
values, marches, gaps, grids, thresholds, the settle() margin check), prints timings and exits 1 on
any difference.

- `tools/render.ts`: the same PNG as before, faster (anatomy built once, tiles on demand, cell
  pruning, rays that provably miss are not marched). `--verify` compares every fast value with the
  whole trees, `--full` renders the old way, `--workers N` sets the thread count (fewer threads use
  less memory). `--modules` still pays most on small images (the build dominates).
- `tools/validate.ts`: the same report; `--time` prints the time per section (stderr).
- `npx tsx src/anatomy/modules/body/check.ts`: the same report, the dense scans on cell-pruned hulls.

## Speed and memory (measured)

Old and new code run alternately on the same frozen copy of the tree (2026-12-15, the current core,
not the core patch). Median of 3 runs: wall time · CPU (user) time · peak RSS (`/usr/bin/time -l`;
the renderer with its default 11 workers). Load average 12–34 during the renders, 2–28 during the rest.

| task | before | after |
| --- | --- | --- |
| `render.ts --view iso --span 2.0` (whole body, 360 px) | 80 s · cpu 732 · 2.4 GB | 7.2 s · cpu 61 · 2.6 GB |
| `render.ts` face, all layers, 360 px | 111 s · cpu 1010 · 2.5 GB | 22 s · cpu 222 · 1.9 GB |
| `render.ts --modules body` face, 720 px | 32 s · cpu 308 · 0.8 GB | 18 s · cpu 184 · 0.7 GB |
| `render.ts --slice x=0 … --grid 0.01` | 20 s · cpu 184 · 2.4 GB | 3.0 s · cpu 20 · 1.5 GB |
| `render.ts --modules muscles,skeleton --view right` | 97 s · cpu 930 · 1.8 GB | 27 s · cpu 276 · 1.6 GB |
| `render.ts --layers body,glass,skeleton` (240 px) | 24 s · cpu 214 · 2.4 GB | 3.2 s · cpu 19 · 1.6 GB |
| `render.ts --modules muscles --eye …` (inside the chest) | 177 s · cpu 1644 · 1.8 GB | 122 s · cpu 1261 · 0.9 GB |
| `validate.ts` (everything) | 20 s · cpu 20 · 0.27 GB | 4.1 s · cpu 5.0 · 0.45 GB |
| `validate.ts --module respiratory` | 9.5 s · cpu 9.9 · 0.26 GB | 2.5 s · cpu 3.1 · 0.34 GB |
| `body/check.ts --verbose` | 14 s · cpu 14 · 0.08 GB | 2.5 s · cpu 2.6 · 0.20 GB |
| chest-wall clearance script (1 mm grids, sign tests) | 98 s · cpu 93 · 0.22 GB | 6.6 s · cpu 7.3 · 0.24 GB |
| aorta wall clearance script (48-ray rings every 1 mm) | 18 s · cpu 18 · 0.20 GB | 4.0 s · cpu 4.4 · 0.22 GB |
| intercostal artery to nerve gaps (growing rings) | 4.2 s · cpu 4.3 · 0.13 GB | 0.5 s · cpu 0.6 · 0.13 GB |
| neck vessels vs bone, lung, nerve (rings, 1 mm grids, marches; 1 run) | 177 s · cpu 157 · 0.18 GB | 12 s · cpu 11 · 0.23 GB |

Every new output above was byte-identical to the old one (PNG pixels, report text). Inside views of
one sparse layer gain least (the muscles view: 1.3× CPU): there most of the time is spent far from
every surface, on the whole tree. The whole-body render is the only view measured above its old peak
memory (2.6 vs 2.4 GB); `--workers N` lowers it.
