/**
 * Which way the hair runs, read from the scan itself: its colour map shows the combed locks as streaks. The
 * structure tensor of the brightness (smoothed over ~4 mm, inside the hair class only) gives the streaks' axis
 * at every texel; the shader lays its fine strands along it (skinGlsl.ts, uTsHairDir) and the loose strands of
 * fur.ts are combed along it, so all three follow the haircut of the scan.
 */
import * as THREE from 'three';

/** Side of the field (texels over the whole atlas): 3 mm per texel. */
export const HAIR_FIELD = 512;

export interface HairField {
  /** RGBA8 per texel: cos 2a, sin 2a (0.5 = 0; a: axis angle in texture space, u right, v down), hair weight, certainty. */
  data: Uint8Array;
  size: number;
}

/** Box blur of a w × w field (radius r, clamped), rows then columns. */
function box(a: Float32Array, w: number, r: number): void {
  const line = new Float32Array(w), k = 1 / (2 * r + 1);
  for (const [step, next] of [[1, w], [w, 1]] as const) {
    for (let l = 0; l < w; l++) {
      const o = l * next;
      let any = false;
      for (let i = 0; i < w; i++) any = (line[i] = a[o + i * step]) !== 0 || any;
      if (!any) continue;
      let sum = 0;
      for (let i = -r; i <= r; i++) sum += line[Math.min(Math.max(i, 0), w - 1)];
      for (let i = 0; i < w; i++) {
        a[o + i * step] = sum * k;
        sum += line[Math.min(i + r + 1, w - 1)] - line[Math.max(i - r, 0)];
      }
    }
  }
}

/**
 * The field from a square colour image (RGBA bytes, side w, a multiple of HAIR_FIELD) and the hair weight of
 * its texels (0…1).
 */
export function hairField(rgba: Uint8ClampedArray | Uint8Array, w: number, hair: (i: number) => number): HairField {
  const n = w * w, l = new Float32Array(n), m = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    m[i] = hair(i) > 0.5 ? 1 : 0;
    // (relative brightness: a dark lock's streaks count like a light one's)
    l[i] = Math.log(12 + 0.3 * rgba[4 * i] + 0.59 * rgba[4 * i + 1] + 0.11 * rgba[4 * i + 2]);
  }
  const xx = new Float32Array(n), xy = new Float32Array(n), ww = new Float32Array(n);
  for (let y = 2; y < w - 2; y++) {
    for (let x = 2; x < w - 2; x++) {
      const i = y * w + x;
      // the outline of the hair is not a streak: every texel the gradient reads must be hair
      if (!m[i] || !m[i - 2] || !m[i + 2] || !m[i - 2 * w] || !m[i + 2 * w]) continue;
      const gx = 2 * (l[i + 1] - l[i - 1]) + l[i + 1 - w] - l[i - 1 - w] + l[i + 1 + w] - l[i - 1 + w];
      const gy = 2 * (l[i + w] - l[i - w]) + l[i + w - 1] - l[i - w - 1] + l[i + w + 1] - l[i - w + 1];
      // double angle of the axis ALONG the streak (across the gradient)
      xx[i] = gy * gy - gx * gx;
      xy[i] = -2 * gx * gy;
      ww[i] = gx * gx + gy * gy;
    }
  }
  const r = 2;
  const S = HAIR_FIELD, k = w / S, data = new Uint8Array(S * S * 4);
  const small = (q: Float32Array) => {
    const o = new Float32Array(S * S);
    for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) o[Math.floor(y / k) * S + Math.floor(x / k)] += q[y * w + x];
    return o;
  };
  const near = [xx, xy, ww].map((q) => { const o = small(q); box(o, S, r); box(o, S, r); return o; });
  // beyond the charts' borders and in flat patches the surroundings decide
  const wide = near.map((q) => { const o = q.slice(); box(o, S, 4 * r); box(o, S, 4 * r); return o; });
  const area = small(m);
  for (let i = 0; i < S * S; i++) {
    const [a, b, c] = near.map((q, j) => q[i] + 0.08 * wide[j][i]);
    const d = Math.hypot(a, b);
    data[4 * i] = Math.round(127.5 + (d > 0 ? (127.5 * a) / d : 0));
    data[4 * i + 1] = Math.round(127.5 + (d > 0 ? (127.5 * b) / d : 0));
    data[4 * i + 2] = Math.round((255 * area[i]) / (k * k));
    data[4 * i + 3] = Math.round(255 * (c > 0 ? Math.min(d / c, 1) : 0));
  }
  return { data, size: S };
}

/** Axis of the strands at (u, v): unit vector in texture space, or null where nothing is known. */
export function hairAxis(f: HairField, u: number, v: number): [number, number] | null {
  const x = Math.min(f.size - 1, Math.max(0, Math.floor(u * f.size))), y = Math.min(f.size - 1, Math.max(0, Math.floor(v * f.size)));
  const o = 4 * (y * f.size + x), c = f.data[o] - 127.5, s = f.data[o + 1] - 127.5;
  if (Math.hypot(c, s) < 32) return null;
  const a = 0.5 * Math.atan2(s, c);
  return [Math.cos(a), Math.sin(a)];
}

/** Width (m) of the band along the charts' joins that takes its direction from the hair beyond it: none kept … all kept. */
const SEW = [0.004, 0.012] as const;

/**
 * Sews the field over the joins of the texture's charts. Each side measured its streaks alone, the last millimetres
 * out of the gutter between the charts, so the strands (and their shine) broke along a straight line. Here the joins
 * are closed on the surface itself: near them the axis is relaxed over the mesh from the hair on both sides, as a
 * tensor in space, and written back into the texels of each chart.
 */
export function sewHairField(f: HairField, clusters: readonly { geometry: THREE.BufferGeometry; origin: THREE.Vector3 }[], yMin = 1.52): number {
  const S = f.size, pos: number[] = [], uvs: number[] = [], own: number[] = [], fr: number[] = [], edge: number[] = [];
  const weld = new Map<string, number>(), first: number[] = [], seam: number[] = [];
  const texel = (u: number) => Math.min(S - 1, Math.max(0, Math.floor(u * S)));
  for (const c of clusters) {
    const p = c.geometry.getAttribute('position'), n = c.geometry.getAttribute('normal'), uv = c.geometry.getAttribute('uv'), tg = c.geometry.getAttribute('tangent'), ix = c.geometry.getIndex();
    if (!p || !n || !uv || !tg || !ix) continue;
    const map = new Int32Array(p.count).fill(-1);
    for (let i = 0; i < p.count; i++) {
      const y = p.getY(i) + c.origin.y;
      if (y < yMin) continue;
      const u = uv.getX(i), v = uv.getY(i);
      if (f.data[4 * (texel(v) * S + texel(u)) + 2] < 80) continue;
      const x = p.getX(i) + c.origin.x, z = p.getZ(i) + c.origin.z, k = `${Math.round(x * 5e4)},${Math.round(y * 5e4)},${Math.round(z * 5e4)}`;
      let w = weld.get(k);
      const e = own.length;
      if (w === undefined) { w = first.length; weld.set(k, w); first.push(e); seam.push(0); pos.push(x, y, z); }
      else if (Math.hypot(u - uvs[2 * first[w]], v - uvs[2 * first[w] + 1]) > 1.5e-3) seam[w] = 1;
      map[i] = w;
      own.push(w); uvs.push(u, v);
      // the chart's axes in space: u along the tangent, v (down) against the bitangent
      const N = [n.getX(i), n.getY(i), n.getZ(i)], t = [tg.getX(i), tg.getY(i), tg.getZ(i)], s = -tg.getW(i);
      fr.push(t[0], t[1], t[2], (N[1] * t[2] - N[2] * t[1]) * s, (N[2] * t[0] - N[0] * t[2]) * s, (N[0] * t[1] - N[1] * t[0]) * s);
    }
    for (let i = 0; i < ix.count; i += 3) for (let k = 0; k < 3; k++) {
      const a = map[ix.getX(i + k)], b = map[ix.getX(i + ((k + 1) % 3))];
      if (a >= 0 && b >= 0 && a !== b) edge.push(a, b);
    }
  }
  const nv = first.length;
  if (!seam.some((q) => q)) return 0;
  // distance to the nearest join along the surface
  const d = new Float32Array(nv).fill(1), len = new Float32Array(edge.length / 2);
  for (let i = 0; i < nv; i++) if (seam[i]) d[i] = 0;
  for (let e = 0; e < len.length; e++) { const a = 3 * edge[2 * e], b = 3 * edge[2 * e + 1]; len[e] = Math.hypot(pos[a] - pos[b], pos[a + 1] - pos[b + 1], pos[a + 2] - pos[b + 2]); }
  for (let go = true, k = 0; go && k < 40; k++) {
    go = false;
    for (let e = 0; e < len.length; e++) {
      const a = edge[2 * e], b = edge[2 * e + 1], l = len[e];
      if (d[a] + l < d[b] && d[a] + l < SEW[1]) { d[b] = d[a] + l; go = true; }
      if (d[b] + l < d[a] && d[b] + l < SEW[1]) { d[a] = d[b] + l; go = true; }
    }
  }
  const keep = d.map((q) => { const t = Math.min(Math.max((q - SEW[0]) / (SEW[1] - SEW[0]), 0), 1); return t * t * (3 - 2 * t); });
  // the axis as a tensor (xx yy zz xy xz yz): no sign to choose
  const T0 = new Float32Array(6 * nv);
  for (let e = 0; e < own.length; e++) {
    const ax = hairAxis(f, uvs[2 * e], uvs[2 * e + 1]);
    if (!ax) continue;
    const o = 6 * e, q = [0, 1, 2].map((k) => fr[o + k] * ax[0] + fr[o + 3 + k] * ax[1]), v = 6 * own[e];
    T0[v] += q[0] * q[0]; T0[v + 1] += q[1] * q[1]; T0[v + 2] += q[2] * q[2]; T0[v + 3] += q[0] * q[1]; T0[v + 4] += q[0] * q[2]; T0[v + 5] += q[1] * q[2];
  }
  for (let v = 0; v < nv; v++) { const s = T0[6 * v] + T0[6 * v + 1] + T0[6 * v + 2]; if (s > 0) for (let k = 0; k < 6; k++) T0[6 * v + k] /= s; }
  const band = edge.length ? Array.from({ length: len.length }, (_, e) => e).filter((e) => keep[edge[2 * e]] < 1 || keep[edge[2 * e + 1]] < 1) : [];
  const T = T0.slice(), sum = new Float32Array(6 * nv), cnt = new Float32Array(nv);
  for (let v = 0; v < nv; v++) if (keep[v] === 0) T.fill(0, 6 * v, 6 * v + 6);
  for (let it = 0; it < 60; it++) {
    sum.fill(0); cnt.fill(0);
    for (const e of band) {
      const a = edge[2 * e], b = edge[2 * e + 1];
      for (let k = 0; k < 6; k++) { sum[6 * a + k] += T[6 * b + k]; sum[6 * b + k] += T[6 * a + k]; }
      cnt[a]++; cnt[b]++;
    }
    for (let v = 0; v < nv; v++) if (keep[v] < 1 && cnt[v]) for (let k = 0; k < 6; k++) T[6 * v + k] = keep[v] * T0[6 * v + k] + ((1 - keep[v]) * sum[6 * v + k]) / cnt[v];
  }
  // back into the charts: the vertices stand closer than the texels
  const acc = new Float32Array(S * S * 4);
  for (let e = 0; e < own.length; e++) {
    const v = 6 * own[e], o = 6 * e;
    if (keep[own[e]] >= 1) continue;
    const q = (a: number, b: number) => T[v] * fr[a] * fr[b] + T[v + 1] * fr[a + 1] * fr[b + 1] + T[v + 2] * fr[a + 2] * fr[b + 2]
      + T[v + 3] * (fr[a] * fr[b + 1] + fr[a + 1] * fr[b]) + T[v + 4] * (fr[a] * fr[b + 2] + fr[a + 2] * fr[b]) + T[v + 5] * (fr[a + 1] * fr[b + 2] + fr[a + 2] * fr[b + 1]);
    const c = q(o, o) - q(o + 3, o + 3), s = 2 * q(o, o + 3), r = Math.hypot(c, s);
    if (!(r > 1e-6)) continue;
    const x = uvs[2 * e] * S - 0.5, y = uvs[2 * e + 1] * S - 0.5, x0 = Math.round(x), y0 = Math.round(y);
    for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) {
      const X = x0 + i, Y = y0 + j;
      if (X < 0 || Y < 0 || X >= S || Y >= S) continue;
      // (the steep fall leaves the gutter's texels to the nearer chart)
      const w = Math.exp(-3.5 * ((X - x) ** 2 + (Y - y) ** 2)), t = 4 * (Y * S + X);
      acc[t] += (w * c) / r; acc[t + 1] += (w * s) / r; acc[t + 2] += w * (1 - keep[own[e]]); acc[t + 3] += w;
    }
  }
  let n = 0;
  for (let i = 0; i < S * S; i++) {
    const w = acc[4 * i + 3];
    if (w < 1e-5) continue;
    const b = acc[4 * i + 2] / w, m = Math.hypot(acc[4 * i], acc[4 * i + 1]) || 1;
    const c = (1 - b) * (f.data[4 * i] / 127.5 - 1) + (b * acc[4 * i]) / m, s = (1 - b) * (f.data[4 * i + 1] / 127.5 - 1) + (b * acc[4 * i + 1]) / m, r = Math.hypot(c, s);
    if (r < 1e-3) continue;
    f.data[4 * i] = Math.round(127.5 + (127.5 * c) / r);
    f.data[4 * i + 1] = Math.round(127.5 + (127.5 * s) / r);
    n++;
  }
  return n;
}

export function hairFieldTexture(f: HairField): THREE.DataTexture {
  const t = new THREE.DataTexture(f.data, f.size, f.size, THREE.RGBAFormat);
  t.colorSpace = THREE.NoColorSpace;
  t.magFilter = t.minFilter = THREE.LinearFilter;
  t.generateMipmaps = false;
  t.flipY = false;
  t.needsUpdate = true;
  return t;
}
