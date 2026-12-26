/**
 * Global application state (settings + live observer info) with a tiny event emitter.
 * Owned by App; read by every subsystem.
 */
import type { OpenAhead } from '../render/openAhead';
import type { LayerId, LabelDef } from '../anatomy/types';
import type { PhysioInfo } from '../physio';

export type QualityId = 'low' | 'medium' | 'high' | 'ultra';

export interface QualityPreset {
  id: QualityId;
  name: string;
  /** Cells per LOD chunk edge. */
  chunkRes: number;
  /** Screen-space error target: a node splits while its cells project larger than this (CSS px). */
  pixelError: number;
  /** Triangle budget of the LOD meshes: beyond it the error target is relaxed (far / hidden first). */
  triBudget: number;
  /** Max octree depth below the 0.25 m top-level nodes. */
  maxDepth: number;
  /** Micro-structure density multiplier. */
  microDensity: number;
  /** Max device pixel ratio. */
  pixelRatio: number;
}

export const QUALITY: QualityPreset[] = [
  { id: 'low', name: 'Низкое', chunkRes: 16, pixelError: 6, triBudget: 800_000, maxDepth: 6, microDensity: 0.35, pixelRatio: 1 },
  { id: 'medium', name: 'Среднее', chunkRes: 24, pixelError: 3.5, triBudget: 1_600_000, maxDepth: 7, microDensity: 0.6, pixelRatio: 1.5 },
  { id: 'high', name: 'Высокое', chunkRes: 32, pixelError: 2.5, triBudget: 3_000_000, maxDepth: 8, microDensity: 1.0, pixelRatio: 2 },
  { id: 'ultra', name: 'Ультра', chunkRes: 40, pixelError: 1.75, triBudget: 5_000_000, maxDepth: 9, microDensity: 1.6, pixelRatio: 3 },
];

export const MIN_SCALE = 5e-6;
export const MAX_SCALE = 2.0;

export type Region = {
  lid: number;
  label: LabelDef | null;
  /** outside the body / inside a cavity (lumen) / inside the body cavity between organs / inside a solid (noclip). */
  where: 'outside' | 'lumen' | 'cavity' | 'solid';
  /** Layer of the solid the camera is in (where === 'solid'). */
  layer?: LayerId;
  /** Distance to the nearest visible surface that names the region (where === 'outside' | 'cavity'), m. */
  dist?: number;
};

/**
 * Structure under the crosshair that the HUD and the info card name instead of the region
 * («в прицеле», see ui/aim.ts); null: they name the region («где я»).
 */
export interface AimTarget {
  lid: number;
  label: LabelDef | null;
  layer: LayerId;
  /** Distance from the observer along the view ray (m). */
  dist: number;
  /** The crosshair looks into an opening of the skin: the label names the cavity behind it. */
  opening?: boolean;
  /** Found a few degrees off the crosshair (the central ray passed through a gap). */
  ring?: boolean;
}

export interface StateFields {
  quality: QualityPreset;
  layers: Record<LayerId, boolean>;
  xray: boolean;
  collision: boolean;
  autoScale: boolean;
  headlamp: boolean;
  /**
   * «Озвучка»: read aloud the structure card (I), the teleport point on arrival and the stops of a
   * guided tour (Web Speech API). Off by default.
   */
  narration: boolean;
  /** «Показатели»: the technical line of the HUD (frame rate, nodes, meshes, triangles, queue). Off by default. */
  stats: boolean;
  /** Observer size chosen by the user (metres). */
  userScale: number;
  /** Observer size actually used (≤ userScale when auto-scale shrinks it). */
  effectiveScale: number;
  /** Current speed (m/s). */
  speed: number;
  region: Region;
  /** Aimed structure shown instead of the region (outside / body cavity, far enough from walls). */
  aim: AimTarget | null;
  /** 0 = outside the body, 1 = deep inside. */
  insideness: number;
  /**
   * Distance from the camera to the nearest visible solid surface (metres; per frame, from the
   * flight model's collision query; large value when nothing is near). Used e.g. for exposure.
   */
  wallDist: number;
  /** A larger cavity behind a narrowing ahead: how many times wider (1 = no wider), how far the narrowing (render/openAhead.ts). */
  openAhead: OpenAhead;
  /** Pointer locked & flying. */
  flying: boolean;
  /** «Физиология»: heartbeat, breathing, peristalsis, pulsatile blood flow (src/physio). On by default (see livingBody). */
  physio: boolean;
  /** The player switched `physio` themselves: their choice is kept, and the frame-rate guard (App) leaves it alone. */
  physioChosen: boolean;
  /** Playback speed of the physiology animation (PHYSIO_SPEEDS: 0.25 / 0.5 / 1). */
  physioSpeed: number;
  /** Live phase of the animation for the HUD (App, 10 Hz); null while it is off. */
  physioInfo: PhysioInfo | null;
}

type Listener = (key: keyof StateFields, state: AppState) => void;

/** The body lives (heartbeat, breathing) unless the system asks for less motion. */
function livingBody(): boolean {
  try { return !window.matchMedia('(prefers-reduced-motion: reduce)').matches; } catch { return false; }
}

export class AppState implements StateFields {
  quality = QUALITY[1];
  layers: Record<LayerId, boolean> = { body: true, skeleton: true, organs: true, vessels: true, nervous: true, glass: true, muscles: true, gut: true };
  xray = false;
  collision = true;
  autoScale = true;
  headlamp = true;
  narration = false;
  stats = false;
  userScale = 0.25;
  effectiveScale = 0.25;
  speed = 0;
  region: Region = { lid: 0, label: null, where: 'outside' };
  aim: AimTarget | null = null;
  insideness = 0;
  /** Distance (m) from the observer's rest point to the nearest glass surface (cornea, lens, eardrum); ∞ without the glass layer. */
  glassDist = Infinity;
  wallDist = 10;
  openAhead: OpenAhead = { ratio: 1, at: 0 };
  flying = false;
  physio = livingBody();
  physioChosen = false;
  physioSpeed = 1;
  physioInfo: PhysioInfo | null = null;

  private listeners: Listener[] = [];

  on(fn: Listener): () => void {
    this.listeners.push(fn);
    return () => { this.listeners = this.listeners.filter((l) => l !== fn); };
  }

  /** Set a field and notify listeners (no-op if unchanged for primitives). */
  set<K extends keyof StateFields>(key: K, value: StateFields[K]): void {
    if (this[key] === value && typeof value !== 'object') return;
    (this as StateFields)[key] = value;
    for (const l of this.listeners) l(key, this);
  }

  setLayer(layer: LayerId, on: boolean): void {
    this.layers = { ...this.layers, [layer]: on };
    // the stomach and the bowels are organs to the user (types.ts UNLISTED)
    if (layer === 'organs') this.layers.gut = on;
    // (hidden by a point that looks behind them, they come back with the skin: no switch would show that they are off)
    else if (layer === 'body' && on) this.layers.gut = this.layers.organs;
    for (const l of this.listeners) l('layers', this);
  }

  /** Persist user-facing settings (quality, toggles) in localStorage. */
  save(): void {
    try {
      localStorage.setItem('hv-settings', JSON.stringify({
        quality: this.quality.id, xray: this.xray, collision: this.collision, autoScale: this.autoScale,
        headlamp: this.headlamp, narration: this.narration, stats: this.stats, layers: this.layers,
        physio: this.physio, physioChosen: this.physioChosen, physioSpeed: this.physioSpeed,
      }));
    } catch { /* ignore */ }
  }

  load(): void {
    try {
      const s = JSON.parse(localStorage.getItem('hv-settings') ?? 'null');
      // narration: before it was a setting, the tour bar's «озвучка» switch (hv-tour) stood for it
      this.narration = s && typeof s.narration === 'boolean' ? s.narration : legacyTourVoice();
      if (!s) return;
      this.quality = QUALITY.find((q) => q.id === s.quality) ?? this.quality;
      // saved values are untrusted: accept only real booleans
      this.xray = s.xray === true;
      this.collision = typeof s.collision === 'boolean' ? s.collision : true;
      this.autoScale = typeof s.autoScale === 'boolean' ? s.autoScale : true;
      this.headlamp = typeof s.headlamp === 'boolean' ? s.headlamp : true;
      this.stats = s.stats === true;
      // (settings saved while the animation was off by default: only «on» was the player's own wish)
      this.physioChosen = s.physioChosen === true || (s.physioChosen === undefined && s.physio === true);
      this.physio = this.physioChosen ? s.physio === true : livingBody();
      this.physioSpeed = [0.25, 0.5, 1].includes(s.physioSpeed) ? s.physioSpeed : 1;
      if (s.layers && typeof s.layers === 'object') {
        const L = { ...this.layers };
        for (const id of Object.keys(L) as LayerId[]) if (typeof s.layers[id] === 'boolean') L[id] = s.layers[id];
        // settings saved before the muscles layer existed: the muscles follow the skin
        if (typeof s.layers.muscles !== 'boolean') L.muscles = L.body;
        // … and before the gut layer: the bowels follow the organs
        if (typeof s.layers.gut !== 'boolean') L.gut = L.organs;
        this.layers = L;
      }
    } catch { /* ignore */ }
  }
}

/** The narration switch of the tour bar before «Озвучка» became a setting (localStorage 'hv-tour'). */
function legacyTourVoice(): boolean {
  try {
    const v = JSON.parse(localStorage.getItem('hv-tour') ?? 'null') as { voice?: unknown } | null;
    return !!v && typeof v === 'object' && v.voice === true;
  } catch {
    return false;
  }
}
