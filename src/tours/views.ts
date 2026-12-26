/**
 * Saved views: user bookmarks (localStorage) and «ссылка на вид» — a compact URL hash that restores
 * a view on page load. Pure functions over UNTRUSTED input: everything parsed is type-checked,
 * range-clamped or dropped; nothing is ever evaluated. Unit-tested (tests/tours-views.test.ts).
 *
 * Hash:  #v=x,y,z,yaw,pitch,scale,flags
 *   x,y,z   camera position, m (≤ 6 decimals, 1 µm)
 *   yaw     degrees, (−180, 180]; pitch degrees, [−89, 89] (FlightModel's convention: yaw 0 looks −Z)
 *   scale   observer size, m (3 significant digits)
 *   flags   hex: bits 0–5 = the first six layers in LAYERS order (1 = visible), bit 6 = x-ray,
 *           bit 7 = muscles DIFFER from the skin ('body', bit 0). Links made before the muscles layer
 *           have no bit 7: the muscles follow the skin (hidden wherever the skin was hidden, so a
 *           link that showed the organs still shows them),
 *           bit 8 = the gut DIFFERS from the skin ('body', bit 0). In links made before the gut layer the walls of
 *           the stomach and the bowels were part of the skin's: without the bit they still go with it.
 */
import { LAYERS, type LayerId } from '../anatomy/types';
import type { V3 } from '../sdf/types';

export interface SavedView {
  pos: V3;
  /** Degrees. */
  yaw: number;
  pitch: number;
  /** Observer size, m. */
  scale: number;
  layers: Record<LayerId, boolean>;
  xray: boolean;
}

export interface Bookmark extends SavedView {
  id: string;
  name: string;
  /** Creation time (ms since epoch). */
  created: number;
}

/** Positions outside this box are clamped (the body is ≈ ±0.5 × 0…1.9 × ±0.3 m; views reach 2.6 m). */
export const VIEW_BOUNDS = { min: [-4, -1, -4] as V3, max: [4, 4, 4] as V3 };
export const VIEW_MIN_SCALE = 5e-6;
export const VIEW_MAX_SCALE = 2;
export const MAX_PITCH_DEG = 89;
export const MAX_BOOKMARKS = 100;
export const MAX_NAME = 80;
/** Longest hash value accepted (a real one is ≈ 60 characters). */
const MAX_HASH = 200;
const NUM_RE = /^[-+]?(?:\d{1,6}(?:\.\d{0,12})?|\.\d{1,12})(?:e[-+]?\d{1,2})?$/i;

const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);

/** A strict decimal number (no hex, no Infinity/NaN, no empty string), or null. */
function num(s: string): number | null {
  if (typeof s !== 'string' || s.length > 24 || !NUM_RE.test(s)) return null;
  const v = Number(s);
  return Number.isFinite(v) ? v : null;
}

/** Wrap degrees into (−180, 180]. */
export function wrapDeg(d: number): number {
  let r = d % 360;
  if (r <= -180) r += 360;
  else if (r > 180) r -= 360;
  return r;
}

/** Clamp / normalise every field of a view (assumes finite numbers). */
export function normalizeView(v: SavedView): SavedView {
  const b = VIEW_BOUNDS;
  return {
    pos: [clamp(v.pos[0], b.min[0], b.max[0]), clamp(v.pos[1], b.min[1], b.max[1]), clamp(v.pos[2], b.min[2], b.max[2])],
    yaw: wrapDeg(v.yaw),
    pitch: clamp(v.pitch, -MAX_PITCH_DEG, MAX_PITCH_DEG),
    scale: clamp(v.scale, VIEW_MIN_SCALE, VIEW_MAX_SCALE),
    layers: { ...v.layers },
    xray: !!v.xray,
  };
}

/** Unit view direction of yaw/pitch in degrees (FlightModel.direction()). */
export function viewDirection(yawDeg: number, pitchDeg: number): V3 {
  const y = (yawDeg * Math.PI) / 180, p = (pitchDeg * Math.PI) / 180;
  const cp = Math.cos(p);
  return [-Math.sin(y) * cp, Math.sin(p), -Math.cos(y) * cp];
}

/** Yaw/pitch in degrees of a direction (inverse of viewDirection). */
export function yawPitchOf(d: V3): { yaw: number; pitch: number } {
  const l = Math.hypot(d[0], d[1], d[2]) || 1;
  const pitch = clamp((Math.asin(clamp(d[1] / l, -1, 1)) * 180) / Math.PI, -MAX_PITCH_DEG, MAX_PITCH_DEG);
  const yaw = Math.hypot(d[0], d[2]) > 1e-9 ? (Math.atan2(-d[0], -d[2]) * 180) / Math.PI : 0;
  return { yaw: wrapDeg(yaw), pitch };
}

function fixed(v: number, digits: number): string {
  let s = v.toFixed(digits);
  if (s.includes('.')) s = s.replace(/\.?0+$/, '');
  return s === '-0' ? '0' : s;
}

function sig3(v: number): string {
  if (v === 0) return '0';
  const e = Math.floor(Math.log10(Math.abs(v)));
  if (e < -3) {
    const m = v / Math.pow(10, e);
    return `${fixed(m, 2)}e${e}`;
  }
  return fixed(v, Math.max(0, 2 - e));
}

/** Layers with their own bit 0–5 (the layers of the first link format, in LAYERS order). */
const HASH_LAYERS = LAYERS.slice(0, 6);
const XRAY_BIT = 1 << 6;
const MUSCLES_XOR_BIT = 1 << 7;
const GUT_XOR_BIT = 1 << 8;

export function layerFlags(layers: Record<LayerId, boolean>, xray: boolean): number {
  let f = 0;
  HASH_LAYERS.forEach((l, i) => { if (layers[l]) f |= 1 << i; });
  if (xray) f |= XRAY_BIT;
  if (!!layers.muscles !== !!layers.body) f |= MUSCLES_XOR_BIT;
  if (!!layers.gut !== !!layers.body) f |= GUT_XOR_BIT;
  return f;
}

/** Layers and x-ray of hash flags (see the header; any 9-bit value is valid). */
export function flagLayers(flags: number): { layers: Record<LayerId, boolean>; xray: boolean } {
  const layers = {} as Record<LayerId, boolean>;
  for (const l of LAYERS) layers[l] = true;
  HASH_LAYERS.forEach((l, i) => { layers[l] = (flags & (1 << i)) !== 0; });
  layers.muscles = layers.body !== ((flags & MUSCLES_XOR_BIT) !== 0);
  layers.gut = layers.body !== ((flags & GUT_XOR_BIT) !== 0);
  return { layers, xray: (flags & XRAY_BIT) !== 0 };
}

/** `#v=…` hash of a view. */
export function encodeViewHash(view: SavedView): string {
  const v = normalizeView(view);
  const parts = [
    fixed(v.pos[0], 6), fixed(v.pos[1], 6), fixed(v.pos[2], 6),
    fixed(v.yaw, 1), fixed(v.pitch, 1), sig3(v.scale),
    layerFlags(v.layers, v.xray).toString(16),
  ];
  return `#v=${parts.join(',')}`;
}

/**
 * Parse a location hash (`#v=…`, possibly among other `&`-separated parameters). Returns null for
 * anything that is not a well-formed view; values out of range are clamped.
 */
export function decodeViewHash(hash: string | null | undefined): SavedView | null {
  if (typeof hash !== 'string') return null;
  let h = hash.startsWith('#') ? hash.slice(1) : hash;
  if (!h || h.length > MAX_HASH * 4) return null;
  let value: string | null = null;
  for (const part of h.split('&')) {
    if (part.startsWith('v=')) { value = part.slice(2); break; }
  }
  if (value === null) return null;
  try { value = decodeURIComponent(value); } catch { return null; }
  h = value;
  if (h.length > MAX_HASH) return null;
  const f = h.split(',');
  if (f.length !== 7) return null;
  const n = f.slice(0, 6).map(num);
  if (n.some((x) => x === null)) return null;
  if (!/^1?[0-9a-f]{1,2}$/i.test(f[6])) return null;
  const { layers, xray } = flagLayers(parseInt(f[6], 16));
  const [x, y, z, yaw, pitch, scale] = n as number[];
  if (!(scale > 0)) return null;
  return normalizeView({ pos: [x, y, z], yaw, pitch, scale, layers, xray });
}

/** Full link to a view on the current page. */
export function viewUrl(base: string, view: SavedView): string {
  const i = base.indexOf('#');
  return (i >= 0 ? base.slice(0, i) : base) + encodeViewHash(view);
}

// ───────────────────────────── bookmarks ─────────────────────────────

/** Clean a user-supplied name: no control characters, collapsed spaces, ≤ MAX_NAME characters. */
export function cleanName(s: unknown, fallback = 'Закладка'): string {
  if (typeof s !== 'string') return fallback;
  // eslint-disable-next-line no-control-regex
  const t = s.replace(/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u2028-\u202e\u2066-\u2069\ufeff]/g, ' ').replace(/\s+/g, ' ').trim();
  if (!t) return fallback;
  return Array.from(t).slice(0, MAX_NAME).join('');
}

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

/** A view from untrusted JSON (bookmark storage), or null. */
export function parseView(o: unknown): SavedView | null {
  if (!o || typeof o !== 'object') return null;
  const v = o as Record<string, unknown>;
  const p = v.pos;
  if (!Array.isArray(p) || p.length !== 3 || !p.every(finite)) return null;
  if (!finite(v.yaw) || !finite(v.pitch) || !finite(v.scale) || !(v.scale > 0)) return null;
  const layers = {} as Record<LayerId, boolean>;
  const L = v.layers && typeof v.layers === 'object' ? (v.layers as Record<string, unknown>) : {};
  for (const l of LAYERS) layers[l] = typeof L[l] === 'boolean' ? (L[l] as boolean) : true;
  // bookmarks saved before the muscles layer: the muscles follow the skin (see the hash header)
  if (typeof L.muscles !== 'boolean') layers.muscles = layers.body;
  if (typeof L.gut !== 'boolean') layers.gut = layers.body;
  return normalizeView({ pos: [p[0], p[1], p[2]], yaw: v.yaw, pitch: v.pitch, scale: v.scale, layers, xray: v.xray === true });
}

let idSeq = 0;
export function newBookmarkId(now = Date.now()): string {
  idSeq = (idSeq + 1) % 1296;
  return `b${Math.max(0, Math.floor(now)).toString(36)}${idSeq.toString(36).padStart(2, '0')}`.slice(0, 24);
}

/**
 * Bookmarks from the stored JSON string. Malformed entries are dropped, ids are made unique,
 * at most MAX_BOOKMARKS are kept. Never throws.
 */
export function parseBookmarks(json: string | null | undefined): Bookmark[] {
  if (typeof json !== 'string' || !json || json.length > 1_000_000) return [];
  let data: unknown;
  try { data = JSON.parse(json); } catch { return []; }
  const items = Array.isArray(data) ? data : data && typeof data === 'object' && Array.isArray((data as { items?: unknown }).items)
    ? (data as { items: unknown[] }).items : null;
  if (!items) return [];
  const out: Bookmark[] = [];
  const ids = new Set<string>();
  for (const it of items.slice(0, MAX_BOOKMARKS * 2)) {
    if (out.length >= MAX_BOOKMARKS) break;
    const view = parseView(it);
    if (!view) continue;
    const o = it as Record<string, unknown>;
    let id = typeof o.id === 'string' && /^[a-z0-9-]{1,24}$/i.test(o.id) ? o.id : '';
    while (!id || ids.has(id)) id = newBookmarkId();
    ids.add(id);
    const created = finite(o.created) && o.created >= 0 && o.created < 1e14 ? o.created : 0;
    out.push({ ...view, id, name: cleanName(o.name), created });
  }
  return out;
}

/** Storage JSON of the bookmarks (versioned). */
export function serializeBookmarks(list: readonly Bookmark[]): string {
  return JSON.stringify({
    v: 1,
    items: list.slice(0, MAX_BOOKMARKS).map((b) => ({
      id: b.id, name: cleanName(b.name), created: b.created,
      pos: b.pos.map((x) => Math.round(x * 1e7) / 1e7), yaw: Math.round(b.yaw * 100) / 100, pitch: Math.round(b.pitch * 100) / 100,
      scale: Number(b.scale.toPrecision(4)), layers: { ...b.layers }, xray: b.xray,
    })),
  });
}
