/**
 * «В прицеле» — when the HUD names the structure under the crosshair instead of the nearest one.
 * Pure logic (no DOM), unit-tested in node (tests/ui-aim.test.ts).
 *
 * The HUD names the place of the observer: inside a cavity (lumen) or a solid that is the place
 * itself and never changes here. Outside the body and in the body cavity between organs it used to
 * name the NEAREST visible surface («рядом: …»), which from a viewpoint a few centimetres away is
 * often not what the user looks at (a rib next to the camera instead of the heart ahead). Rule:
 *  - nearest surface within AIM_ENTER observer sizes → «рядом: <nearest>» (the observer hugs it; with
 *    auto-scale the observer shrinks to 0.8 × the free space, i.e. 1.25 sizes, so flying close to a
 *    wall always reads «рядом»);
 *  - farther → «в прицеле: <structure under the crosshair>» (sphere trace of the view ray through the
 *    visible layers; with x-ray the skin is see-through, as on screen; membranes such as the cornea
 *    stop the ray; looking into an opening of the skin names the cavity behind it);
 *  - hysteresis: back to «рядом» only below AIM_EXIT sizes; a missing hit (crosshair over a gap)
 *    keeps the last target for AIM_MISS_GRACE probes (~0.3 s) before falling back to «рядом».
 */
import type { LabelDef, LayerId } from '../anatomy/types';
import type { AimTarget, Region } from '../app/state';

/** Enter «в прицеле» when the nearest surface is farther than this many observer sizes. */
export const AIM_ENTER = 2;
/** Leave it when the nearest surface comes closer than this many observer sizes. */
export const AIM_EXIT = 1.6;
/** Probes without a hit that keep the previous target (each probe ≈ 0.15 s). */
export const AIM_MISS_GRACE = 2;

/** A raw probe hit (probe.ts ProbeAim with its label resolved). */
export interface AimCandidate {
  lid: number;
  label: LabelDef | null;
  layer: LayerId;
  t: number;
  opening?: boolean;
  ring?: boolean;
}

/** True where the aimed structure may replace «рядом» (outside the body / in the body cavity). */
export function aimAllowed(where: Region['where']): boolean {
  return where === 'outside' || where === 'cavity';
}

/** Decides the HUD's aimed target per probe answer, with hysteresis and a short miss grace. */
export class AimSelector {
  private on = false;
  private misses = 0;
  private last: AimTarget | null = null;

  /**
   * @param region the observer's region (region.dist: nearest visible surface, m)
   * @param hit structure under the crosshair (null: the ray hit nothing within reach)
   * @param scale observer size (m)
   * @returns the target to show, or null for the «где я» wording
   */
  update(region: Region, hit: AimCandidate | null, scale: number): AimTarget | null {
    if (!aimAllowed(region.where)) return this.reset();
    const dn = region.dist ?? Infinity;
    const s = Math.max(scale, 1e-9);
    // NaN distance (no surface) counts as far
    const ratio = Number.isFinite(dn) ? dn / s : Infinity;
    const want = this.on ? !(ratio < AIM_EXIT) : ratio > AIM_ENTER;
    if (!want) return this.reset();
    if (!hit || !hit.label || !(hit.lid > 0)) {
      if (this.on && this.last && ++this.misses <= AIM_MISS_GRACE) return this.last;
      return this.reset();
    }
    this.on = true;
    this.misses = 0;
    const l = this.last;
    // keep the object identity while the target is the same (no needless state events)
    if (l && l.lid === hit.lid && l.layer === hit.layer && !!l.opening === !!hit.opening && !!l.ring === !!hit.ring) {
      l.dist = hit.t;
      return l;
    }
    this.last = { lid: hit.lid, label: hit.label, layer: hit.layer, dist: hit.t, opening: hit.opening, ring: hit.ring };
    return this.last;
  }

  reset(): null {
    this.on = false;
    this.misses = 0;
    this.last = null;
    return null;
  }
}

/** Same HUD target? (decides whether the state event fires) */
export function sameAim(a: AimTarget | null, b: AimTarget | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return a.lid === b.lid && a.layer === b.layer && !!a.opening === !!b.opening && !!a.ring === !!b.ring;
}
