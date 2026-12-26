/**
 * Lights, background and fog. OWNER: render agent (docs/ARCHITECTURE.md §5.4).
 *
 * Outside (state.insideness → 0): photo-studio look — hemisphere + warm key + cool rim directional
 * lights and a pre-filtered studio environment (soft fill), all following the camera yaw so the
 * body is always well modelled from wherever the user looks; dark blue-grey gradient background.
 *
 * Inside (state.insideness → 1): outside lights fade out; an "endoscope" headlamp (spot light +
 * weak fill point light) is attached to the camera. Everything scales with the observer:
 * intensity ∝ effectiveScale² with physical 1/d² decay (see LIGHTS_PARS_SCALE_FREE), range ∝
 * effectiveScale, FogExp2 density ∝ 1/effectiveScale, so a bronchus at 1 cm scale looks like a
 * capillary at 10 µm scale. The falloff is softened near the lamp (1/(d² + r0²), r0 ∝ scale, see
 * LIGHT_SOFT) so cells floating right in front of the lens are not blown out; lamp and fill sit
 * slightly off-axis (inside the collision radius) so relief gets a little shading.
 * Background and fog turn near-black warm red. Headlamp off → dim ambient.
 *
 * Auto-exposure of the endoscope (`exposure`): a fixed lamp made walls closer than the reference
 * distance wash out (with auto-scale the nearest wall is often ~1.25 observer sizes away) and left
 * observers that are small against their cavity in the dark. The lamp is normalised so the NEAREST
 * wall (state.wallDist, from the flight model's clearance query) always receives the reference
 * irradiance: intensity × (w² + r0²) / (d_ref² + r0²), w = max(wallDist, exposureMinWall × scale),
 * clamped to [exposureMin, exposureMax]. Farther walls (the far end of a tube) still fall off with
 * 1/d². It adapts in log space (darkening faster than brightening) and snaps on teleports / big
 * jumps / while the lamp is off, so there is no visible pumping. A second, image-based stage
 * (ExposureMeter: non-blocking readback of a few rows of the frame) corrects for how bright the
 * walls are — pale skin of the ear canal vs dark-red myocardium — within ×0.12…×3 (METER).
 * Floating instances much nearer than the wall (red cells in the aorta) are what the lamp exposes
 * for (depth meter, LIGHT.exposureFloat): the wall-normalised lamp blew the cells in front out.
 * In cavities much larger than the observer a third stage extends the lamp's reach (range, fog and a
 * gentler falloff beyond the nearest wall) to the far walls the depth meter measures, as far as the
 * image needs it (LIGHT.reach*).
 *
 * The light set is constant (lights are faded via intensity, never added/removed or hidden), so
 * toggling never triggers shader recompilation.
 */
import * as THREE from 'three';
import type { AppState } from '../app/state';
import { getActiveOutput, getActiveRenderer } from './renderer';
import { aaForQuality, decodeDepthTexel, type FrameOutput } from './output';
import { StudioBackground } from './background';
import { createStudioEnvironment, STUDIO_DIRS } from './environment';
import type { OpenAhead } from './openAhead';
import { LOOK } from './post';
import { LAMP_SPEC, LIGHT_OPEN, LIGHT_REACH, LIGHT_SETS, LIGHT_SOFT, LUMEN_HAZE, setLightSet } from './shaderUtil';
import { ExposureMeter, METER } from './exposureMeter';
import { eyeApexDepth, eyeStrength, openingAhead, openingInside } from './cavity';

/** Tunables (exported for tests). */
export const LIGHT = {
  hemi: 0.95,
  key: 2.6,
  rim: 1.9,
  env: 0.6,
  /** Lamp irradiance (lux-like) at distance LAMP_REF × scale (before auto-exposure). */
  lampIrradiance: 11.0,
  lampRef: 3,
  lampFill: 0.3,
  /** Lamp / fill positions relative to the camera (× scale; inside the 0.3 × scale collision radius, so never behind a wall). */
  lampOffset: [0.2, 0.18, 0] as [number, number, number],
  fillOffset: [-0.16, -0.14, 0.2] as [number, number, number],
  /** Spot cone half-angle (rad) and penumbra. */
  lampAngle: THREE.MathUtils.degToRad(62),
  lampPenumbra: 0.45,
  /** Soft radius of the lamp (× scale): falloff 1/(d² + r0²), see LIGHT_SOFT. */
  lampSoft: 0.9,
  /**
   * Radius of the lamp's emitting disc for its highlights (× scale; shaderUtil.ts LAMP_SPEC): the
   * specular lobes widen by r / (2 d), so a wet wall facing the lens ~1 observer size away shows a
   * soft sheen instead of a white field of glints, far walls keep their sharp glints.
   */
  lampSpecSize: 0.25,
  /** Share of the fill light's highlight (its second glint next to the lamp's read as a pair of "eyes"). */
  fillSpec: 0.25,
  /** Light range = scale × rangeK. */
  rangeK: 60,
  /** Fog density = 1 / (scale × fogK). */
  fogK: 40,
  /** … in a vessel at most this many of its radii (the end of the tube: no disc of bare backdrop). */
  fogBore: 9,
  /** … and its walls begin to sink into the fog's colour, the glow of the blood, this many ahead (LUMEN_HAZE): no black ring. */
  hazeBore: 3,
  ambientLampOn: 0.12,
  ambientLampOff: 0.4,
  /**
   * Close in front of a nostril the lamp already looks into it, like an otoscope: share of the lamp's reference
   * irradiance at the opening, half-angle of the beam (rad; the skin around keeps the studio's light).
   */
  otoscope: 0.55,
  otoscopeAngle: THREE.MathUtils.degToRad(20),
  /** Auto-exposure: irradiance of the nearest wall relative to lampIrradiance (calibration). */
  exposureTarget: 0.8,
  /** Walls closer than this (× scale) count as this close (inside tissue: wallDist = 0). */
  exposureMinWall: 0.75,
  /** Clamp of the exposure factor. */
  exposureMin: 0.05,
  exposureMax: 12,
  /** Adaptation time constants (s): brightening / darkening. */
  exposureUp: 0.35,
  exposureDown: 0.12,
  /** A camera jump of more than this (× scale) in one frame snaps the exposure (teleport). */
  exposureSnapJump: 6,
  /**
   * Things floating in front of the lens (red cells in the aorta: the wall is ~800 observer sizes
   * away, the cells 1–3): the depth meter's near distances (p10) count as the "nearest wall" of
   * the auto-exposure where they are much nearer than the wall (wall ratio: fully below [0], not at
   * all above [1]; blended in log space). The wall-normalised lamp (clamped at exposureMax) left
   * ≈ 20 % of the frame clipped there, beyond what the image meter (×0.3) could take back. Walls
   * are never farther than the nearest surface in view, so views without floating instances are
   * unchanged.
   */
  exposureFloat: [0.25, 0.5] as [number, number],
  /**
   * Reach of the lamp in large cavities. The scale-relative range (rangeK) and fog (fogK) hid
   * everything beyond ~60 observer sizes, and the 1/d² falloff left the far walls of a cavity much
   * larger than the observer black (the vitreous seen from the retina: ≈ 38 % of the frame; the
   * far parts of the stomach and the nasal cavity). The depth meter (output.ts) measures the
   * distances in view; their METER.depthQ percentile — the far walls — is the reach R (smoothed in
   * log space, snapped to the first measurement after a jump). Then
   *  - beyond the nearest wall d0 (the distance the auto-exposure normalises; Lighting.litDistance) the lamp falls off as
   *    1/d^(2 − reachK), up to the gain (R/d0)^reachK ≤ reachGainMax (shaderUtil.ts LIGHT_REACH):
   *    the near walls keep exactly their light, a wall 8× farther gets 1/2.8 instead of 1/64;
   *  - the light range is ≥ reachRange · R, the fog distance ≥ reachFog · R.
   * R is at most d0 · reachGainMax^(1/reachK) (as far as the compensation can light), so far walls
   * beyond reach stay in the fog. With R ≤ d0 (a narrow lumen) nothing changes.
   */
  reachK: 1.5,
  reachGainMax: 24,
  reachRange: 3,
  reachFog: 1.6,
  /**
   * The reach is applied with a strength σ ∈ [0, 1] (effective reach d0 · (R/d0)^σ) that only grows
   * while the exposure meter is range-limited (frame darker than its target while the near walls'
   * highlights already are at their limit: exposureMeter.ts meterPush) and shrinks while the frame is
   * brighter than the target — views the lamp already lights well (the eardrum, a short tube) stay as
   * they were. Time (s) for σ to cross its range at the full signal (the signal grows with the frame's
   * brightness error, exposureMeter.ts METER.pushSpan), normally and in the first second after a jump.
   */
  reachRate: 1.2,
  reachRateFast: 0.3,
  /** Upper bound of the reach (× scale). */
  reachMax: 2000,
  /**
   * A larger cavity behind a narrowing ahead (state.openAhead, openAhead.ts: how many times wider, how far the
   * narrowing). The exposure meter only saw the bright lips of the ileocaecal valve and kept the caecum behind it
   * black for 0.6 s after the passage. From openRatio[0] to openRatio[1] times wider the falloff behind the narrowing
   * is compensated up to openGainMax BEFORE the camera passes; the walls before it keep their light (opening the
   * whole reach made them flash: 91 → 120 in two frames before the epiglottis). Once open, the ratio may fall to
   * openKeep of that until the passage (it changes from one query to the next). Time constants (s): on / off behind the passage / off
   * when the cavity is lost before it (the view turned away for longer than openHold, the X-ray), and of the
   * distance to the narrowing: farther / nearer than thought (the walls up to it light up slowly).
   */
  openRatio: [4.2, 5] as [number, number],
  openKeep: 0.7,
  openGainMax: 120,
  openUp: 0.15,
  openDown: 1.6,
  openLost: 0.3,
  openHold: 0.2,
  openAt: [0.15, 0.8] as [number, number],
  /** Reach adaptation time constants (s): growing / shrinking. */
  reachUp: 0.5,
  reachDown: 0.25,
  /**
   * Studio lights (× (1 − inside)) or headlamp (× inside × lampOn) at or below this share of their
   * full intensity are compiled out of the tissue programs (LIGHT_SETS; < 1/1000: invisible).
   */
  setEps: 1e-3,
  /** After a jump (teleport) the studio ↔ endoscope blend follows insideness unsmoothed for this long (s). */
  jumpFollow: 0.6,
  /**
   * Inside an eyeball the headlamp takes over between these depths (m) behind the corneal apex: the
   * anterior chamber, the pupil and the lens are lit through the transparent cornea (studio light),
   * the vitreous chamber behind the lens (from ≈ 7.5 mm) only by the lamp.
   */
  eyeLampDepth: [0.006, 0.009] as [number, number],
};

/** state.wallDist at or above this (m) is the "nothing measured / nothing near" value. */
const WALL_UNKNOWN = 9.99;

const OUT_TOP = new THREE.Color(0x161a22);
const OUT_HORIZON = new THREE.Color(0x1e242e);
const OUT_BOTTOM = new THREE.Color(0x101319);
/** Depth of a lumen: light scattered in the walls and the medium, a deep red rather than a black hole. */
const IN_FOG = new THREE.Color(0x36100c);
/** … and of one full of blood: the light of the lamp glows on in it. */
const BLOOD_FOG = new THREE.Color(0x5c1210);

/** Exponential smoothing factor for rate k (1/s) over dt. */
function damp(k: number, dt: number): number {
  return 1 - Math.exp(-k * dt);
}

/** The bounce card, and a brighter one for views from below, where the underside is the subject. */
const GROUND = new THREE.Color(0x5e504a), GROUND_BELOW = new THREE.Color(0x9c8f88);

export class Lighting {
  readonly hemi: THREE.HemisphereLight;
  readonly key: THREE.DirectionalLight;
  readonly rim: THREE.DirectionalLight;
  readonly ambient: THREE.AmbientLight;
  readonly lamp: THREE.SpotLight;
  readonly lampFill: THREE.PointLight;
  readonly fog: THREE.FogExp2;
  readonly background: StudioBackground;
  private envTarget: THREE.WebGLRenderTarget | null = null;

  /** Smoothed insideness, headlamp on/off blend, yaw of the studio frame. */
  inside = 0;
  lampOn = 1;
  yaw = 0;
  /** Current auto-exposure factor of the headlamp (1 = reference lamp). */
  exposure = 1;
  /** Exposure the lamp is adapting to (diagnostics). */
  exposureTarget = 1;
  /** Tunables, live from the console (app.lighting.tune.light.reachK = 1.5; app.lighting.tune.meter.depthQ). */
  readonly tune = { light: LIGHT, meter: METER };
  /** Far walls of the cavity in view (m, depth meter; see LIGHT.reach*); 0 = not measured. */
  reachFar = 0;
  /** Strength of the reach compensation (0…1, see LIGHT.reachRate). */
  reachStrength = 0;
  /** Effective reach of the lamp (m): d0 · (reachFar / d0)^reachStrength. */
  reach = 0;
  private reachFast = 0;
  /** How far the light is opened for a larger cavity ahead (0…1, LIGHT.open*), and the distance to its entrance (m). */
  opening = 0;
  private openAt = 0;
  /** Seconds since the cavity ahead was last seen, and the camera of the last frame (what has been flown of openAt). */
  private openUnseen = 0;
  /** The narrowing has been passed: only a new full opening counts, not LIGHT.openKeep of one. */
  private openPassed = false;
  private readonly openPos = new THREE.Vector3();
  /** Waiting for the first depth measurement after a jump (snap the reach to it). */
  private reachSnap = true;
  private lastDepth: unknown = null;
  /** Reach of the plain view (no X-ray; far 0: unknown) and where an X-ray began to fade out (xrayReach). */
  private plainReach = { far: 0, strength: 0 };
  private reachFade: { blend: number; far: number; strength: number } | null = null;
  private reachXray = 0;
  /** Image-based metering (null without a WebGL2 renderer, e.g. in tests). */
  readonly meter: ExposureMeter | null = null;
  /** Meter capture registered with the frame output (removed on dispose). */
  private readonly capture: (() => void) | null = null;
  private readonly lastCam = new THREE.Vector3(NaN, NaN, NaN);
  private lastScale = NaN;
  private initialised = false;
  /** A teleport was announced (viewJumped) and not yet lit. */
  private jumpPending = false;
  /** Seconds left in which `inside` follows its target without smoothing (after a jump). */
  private followFast = 0;
  private readonly tmpV = new THREE.Vector3();
  private readonly tmpV2 = new THREE.Vector3();
  private readonly tmpC = new THREE.Color();
  private readonly tmpC2 = new THREE.Color();
  private readonly tmpC3 = new THREE.Color();

  constructor(private scene: THREE.Scene) {
    // warm, fairly bright ground colour = bounce card: shadow sides stay readable
    this.hemi = new THREE.HemisphereLight(0xd3dcec, GROUND, LIGHT.hemi);
    this.hemi.name = 'studio-hemi';
    this.key = new THREE.DirectionalLight(0xfff1e2, LIGHT.key);
    this.key.name = 'studio-key';
    this.rim = new THREE.DirectionalLight(0xc6d9ff, LIGHT.rim);
    this.rim.name = 'studio-rim';
    this.ambient = new THREE.AmbientLight(0xffcbbd, 0);
    this.ambient.name = 'inside-ambient';
    for (const l of [this.key, this.rim]) {
      // target stays at the origin; only the direction (position) matters
      l.target.position.set(0, 0, 0);
      l.target.updateMatrixWorld();
    }

    this.lamp = new THREE.SpotLight(0xfff4ea, 0, 1, LIGHT.lampAngle, LIGHT.lampPenumbra, 2);
    this.lamp.name = 'endoscope-lamp';
    this.lamp.target.position.set(0, 0, -1);
    this.lampFill = new THREE.PointLight(0xffe6dc, 0, 1, 2);
    this.lampFill.name = 'endoscope-fill';

    scene.add(this.hemi, this.key, this.rim, this.ambient);

    this.fog = new THREE.FogExp2(IN_FOG.getHex(), 0);
    scene.fog = this.fog;
    scene.background = null;

    this.background = new StudioBackground();
    scene.add(this.background.mesh);

    const r = getActiveRenderer();
    if (r) {
      this.renderer = r;
      this.buildEnvironment();
      const gl = r.getContext();
      if (typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext) {
        const meter = new ExposureMeter(gl);
        meter.decodeDepth = decodeDepthTexel;
        this.meter = meter;
        // capture right after the frame reached the canvas, with the frame's depth meter
        this.capture = () => meter.capture(getActiveOutput());
        getActiveOutput()?.onOutput.add(this.capture);
      }
      // A restored WebGL context gets fresh, EMPTY render targets: the pre-filtered studio
      // environment would light everything black. three.js re-initialises itself in its own
      // (earlier registered) listener; rebuild the environment after it.
      r.domElement.addEventListener?.('webglcontextrestored', this.onContextRestored);
    }
  }

  private renderer: THREE.WebGLRenderer | null = null;

  /** Frame output (anti-aliasing path; diagnostics: app.lighting.output.force = 'msaa'). */
  get output(): FrameOutput | null {
    return getActiveOutput();
  }

  private buildEnvironment(): void {
    const r = this.renderer;
    if (!r) return;
    const old = this.envTarget;
    this.envTarget = createStudioEnvironment(r);
    if (this.envTarget) {
      this.scene.environment = this.envTarget.texture;
      this.scene.environmentIntensity = LIGHT.env * (1 - this.inside);
    } else if (old && this.scene.environment === old.texture) {
      this.scene.environment = null;
    }
    old?.dispose();
  }

  private readonly onContextRestored = (): void => {
    try { this.buildEnvironment(); } catch (e) { console.warn('[render] environment rebuild failed', e); }
  };

  /** Called every frame: blend outside studio lighting ↔ inside endoscope headlamp by state.insideness. */
  /** `xray`: the X-ray blend of the body this frame (Materials.xray), see ExposureMeter.update. */
  update(camera: THREE.PerspectiveCamera, state: AppState, dt: number, xray = 0): void {
    dt = Math.min(Math.max(dt, 0), 0.1);
    const s = Math.max(state.effectiveScale, 1e-7);

    // attach the headlamp to the camera (the camera is part of the scene)
    if (this.lamp.parent !== camera) {
      camera.add(this.lamp, this.lamp.target, this.lampFill);
    }

    // anti-aliasing path of the quality preset (output.ts)
    const output = getActiveOutput();
    output?.setMode(aaForQuality(state.quality.id));
    if (output) output.post.detail = state.quality.id === 'low' ? 0 : 1;

    camera.getWorldPosition(this.tmpV);
    // teleport / big jump / big scale step (also the first frame): snap instead of adapting
    const jumped = this.detectJump(this.tmpV, s);
    if (jumped) this.followFast = LIGHT.jumpFollow;
    const from = this.openPos.negate().add(this.tmpV), fx = from.x, fy = from.y, fz = from.z;
    this.openPos.copy(this.tmpV);
    const targetInside = Lighting.insideFor(state.insideness, this.tmpV, s);
    const targetLamp = state.headlamp ? 1 : 0;
    if (!this.initialised) {
      this.inside = targetInside;
      this.lampOn = targetLamp;
    } else {
      // right after a jump (screen black, fading in) follow insideness directly: it settles within
      // ~0.25 s, and the image-based meter can only start once the lamp is on
      this.inside += (targetInside - this.inside) * (this.followFast > 0 ? 1 : damp(5, dt));
      this.lampOn += (targetLamp - this.lampOn) * damp(10, dt);
    }
    const snapYaw = this.followFast > 0;
    this.followFast = Math.max(0, this.followFast - dt);
    if (Math.abs(this.inside - targetInside) < 1e-4) this.inside = targetInside;
    const inside = this.inside, out = 1 - inside;

    // ── studio frame follows the camera yaw (smoothed; at once right after a jump: a teleport that also turns
    // the view would otherwise fade in while the highlights still swing across the scene) ──
    camera.getWorldDirection(this.tmpV);
    const flown = fx * this.tmpV.x + fy * this.tmpV.y + fz * this.tmpV.z;
    const hl = Math.hypot(this.tmpV.x, this.tmpV.z);
    const up = THREE.MathUtils.smoothstep(this.tmpV.y, 0.05, 0.75);
    if (hl > 0.15) {
      const yaw = Math.atan2(-this.tmpV.x, -this.tmpV.z);
      if (!this.initialised) this.yaw = yaw;
      else {
        let d = yaw - this.yaw;
        d = Math.atan2(Math.sin(d), Math.cos(d));
        this.yaw += d * (snapYaw ? 1 : damp(2.5, dt));
      }
    }
    this.initialised = true;
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const place = (l: THREE.DirectionalLight, v: THREE.Vector3) => {
      // rotate the camera-frame direction by yaw about +Y
      l.position.set(v.x * cy + v.z * sy, v.y, -v.x * sy + v.z * cy).multiplyScalar(10);
    };
    place(this.key, STUDIO_DIRS.key);
    // seen from below the subject shows its underside: the key comes down to it, as a photographer's would
    this.key.position.y *= 1 - 1.15 * up;
    this.hemi.groundColor.copy(GROUND).lerp(GROUND_BELOW, up);
    place(this.rim, STUDIO_DIRS.rim);
    this.scene.environmentRotation.set(0, this.yaw, 0);
    // what the finishing passes need to know of the light (post.ts)
    LOOK.inside = inside;
    LOOK.xray = xray;
    LOOK.key.copy(this.key.position).normalize();
    LOOK.time += dt;
    LOOK.ready = true;

    this.hemi.intensity = LIGHT.hemi * out;
    this.key.intensity = LIGHT.key * out;
    this.rim.intensity = LIGHT.rim * out;
    this.scene.environmentIntensity = LIGHT.env * out;

    // ── endoscope headlamp ──
    const lamp = inside * this.lampOn;
    const ref = LIGHT.lampRef * s;
    // (d_ref² + r0²) keeps the irradiance at the reference distance unchanged by the softening
    const r0 = LIGHT.lampSoft * s;
    LIGHT_SOFT.value = r0 * r0;
    this.updateExposure(state, s, lamp, dt, jumped);
    const metered = this.meter ? this.meter.update(dt, lamp > 0.9, jumped, xray) : 1;
    const lampI = LIGHT.lampIrradiance * (ref * ref + r0 * r0) * this.exposure * metered;
    // reach in large cavities (far walls from the depth meter)
    const d0 = Lighting.litDistance(this.exposure, s);
    this.updateOpening(state.openAhead, lamp, dt, jumped, xray, flown, 1.5 * Math.max(d0, s));
    this.updateReach(d0, s, lamp, dt, jumped);
    this.xrayReach(d0, jumped, xray);
    const gain = Lighting.reachGain(this.reach, d0);
    LIGHT_REACH.value.set(d0, LIGHT.reachK, gain > 1.0001 ? gain : 0);
    LIGHT_OPEN.value.set(this.openAt, this.opening, LIGHT.openGainMax);
    // the lamp's range and the fog open with the cavity ahead
    const lit = Math.min(d0 * Math.pow(LIGHT.openGainMax, 1 / Math.max(LIGHT.reachK, 1e-3)), LIGHT.reachMax * s);
    const seen = lit > this.reach ? this.reach * Math.pow(lit / this.reach, this.opening) : this.reach;
    const range = Math.max(s * LIGHT.rangeK, seen * LIGHT.reachRange);
    // (the lamp's light alone: the fog, the backdrop and the exposure stay the studio's until the camera is in)
    camera.getWorldPosition(this.tmpV);
    const into = openingAhead(this.tmpV, camera.getWorldDirection(this.tmpV2));
    const oto = into.share * out * this.lampOn * (1 - xray) * LIGHT.otoscope;
    const wide = oto > 0 ? lamp / (lamp + oto) : 1;
    // (the wing of the nose is several times nearer than the opening: a softer falloff keeps it from burning out)
    LIGHT_SOFT.value += into.at * into.at * (1 - wide);
    this.lamp.intensity = lampI * lamp + LIGHT.lampIrradiance * LIGHT.exposureTarget * (into.at * into.at + LIGHT_SOFT.value) * oto;
    this.lamp.angle = LIGHT.otoscopeAngle + (LIGHT.lampAngle - LIGHT.otoscopeAngle) * wide;
    this.lamp.penumbra = 1 + (LIGHT.lampPenumbra - 1) * wide;
    this.lamp.distance = range;
    this.lamp.decay = 2;
    const lo = LIGHT.lampOffset, fo = LIGHT.fillOffset;
    this.lamp.position.set(lo[0] * s, lo[1] * s, lo[2] * s);
    // beam parallel to the view axis
    this.lamp.target.position.set(lo[0] * s, lo[1] * s, lo[2] * s - 1);
    this.lampFill.intensity = lampI * LIGHT.lampFill * lamp;
    this.lampFill.distance = range * 0.5;
    this.lampFill.decay = 2;
    this.lampFill.position.set(fo[0] * s, fo[1] * s, fo[2] * s);
    this.ambient.intensity = inside * THREE.MathUtils.lerp(LIGHT.ambientLampOff, LIGHT.ambientLampOn, this.lampOn);
    // highlights: the lamp's disc, the fill's share, no studio highlights inside an eyeball
    // (nor on the walls of a nostril looked into: they shone sky-blue)
    LAMP_SPEC.value.set(LIGHT.lampSpecSize * s, LIGHT.fillSpec, Lighting.studioSpecFor(this.tmpV, s) * (1 - 0.8 * into.share * this.lampOn), 0);
    // lights below LIGHT.setEps of their full intensity are compiled out of the tissue programs
    setLightSet(oto > LIGHT.setEps ? LIGHT_SETS.ALL : Lighting.lightSetFor(inside, this.lampOn));

    // ── fog + background ──
    let clear = Math.max(s * LIGHT.fogK, seen * LIGHT.reachFog);
    const tube = LOOK.bore > 0 ? LOOK.vessel : 0;
    if (tube > 0) clear *= Math.pow(Math.min(1, LIGHT.fogBore * LOOK.bore / clear), tube);
    this.fog.density = inside / clear;
    // (it is the lamp's light that glows in the blood: none without it)
    LUMEN_HAZE.value = tube > 0 ? this.lampOn * tube * inside / (LIGHT.hazeBore * LOOK.bore) : 0;
    const deep = this.fog.color.copy(IN_FOG).lerp(BLOOD_FOG, LOOK.blood * this.lampOn);
    LOOK.depth.copy(deep);
    const top = this.tmpC.copy(OUT_TOP).lerp(deep, inside);
    const hor = this.tmpC2.copy(OUT_HORIZON).lerp(deep, inside);
    const bot = this.tmpC3.copy(OUT_BOTTOM).lerp(deep, inside);
    // (the glowing outline of the transparent body needs the darker studio)
    const dark = 1 - 0.55 * xray * out;
    this.background.update(camera, top.multiplyScalar(dark), hor.multiplyScalar(dark), bot.multiplyScalar(dark), 0.36 * out, 0.8 * out * (1 - 0.7 * xray));
  }

  /** Light set the tissue programs need for an inside blend and headlamp blend (see LIGHT_SETS). */
  static lightSetFor(inside: number, lampOn: number): (typeof LIGHT_SETS)[keyof typeof LIGHT_SETS] {
    const studio = 1 - inside > LIGHT.setEps, lamp = inside * lampOn > LIGHT.setEps;
    return studio && lamp ? LIGHT_SETS.ALL : studio ? LIGHT_SETS.STUDIO : LIGHT_SETS.LAMP;
  }

  /**
   * Studio ↔ endoscope blend target for a camera at p (observer size s): state.insideness, or 1
   * inside an eyeball. The front half of each globe lies OUTSIDE the body hull (eyeball pocket), so
   * insideness is only ≈ 0.3 in the vitreous and the studio key light kept lighting the fundus at
   * ≈ 70 % (clipping); the vitreous chamber is a closed cavity like any other — the same eye gate as
   * the cavity occlusion (eyeStrength: 0 within the corneal-apex sphere, 1 beyond one observer size
   * outside it) switches it to the headlamp, behind the lens only (LIGHT.eyeLampDepth): the anterior
   * chamber is lit through the transparent cornea.
   */
  static insideFor(insideness: number, p: THREE.Vector3, s: number): number {
    let inEye = 0;
    for (const i of [0, 1]) {
      const d = THREE.MathUtils.smoothstep(eyeApexDepth(i, p), LIGHT.eyeLampDepth[0], LIGHT.eyeLampDepth[1]);
      inEye = Math.max(inEye, (1 - eyeStrength(i, p, s)) * d);
    }
    // inside a scan opening (nostril vestibule, ear canal: outside the hull, yet a tunnel)
    return THREE.MathUtils.clamp(Math.max(insideness, inEye, openingInside(p)), 0, 1);
  }

  /**
   * Share of the studio lights' highlights (directional + environment) for a camera at p (observer size
   * s): none inside an eyeball (the eye gate of the cavity occlusion: 0 within the corneal-apex sphere,
   * 1 beyond one observer size outside it). From inside, the rectangular studio softboxes mirrored by
   * the fundus, the lens and the iris read as square ghosts in the transparent media; the studio light
   * that enters through the cornea still lights them (diffuse).
   */
  static studioSpecFor(p: THREE.Vector3, s: number): number {
    return Math.min(eyeStrength(0, p, s), eyeStrength(1, p, s), 1 - openingInside(p));
  }

  /**
   * Exposure the nearest wall at distance w (m) asks for (observer size s). w ≥ 10 m means "not
   * measured" (collision and auto-scale off: no clearance query) → the reference lamp.
   */
  static exposureFor(w: number, s: number): number {
    const ref = LIGHT.lampRef * s, r0 = LIGHT.lampSoft * s;
    if (!(w < WALL_UNKNOWN)) return THREE.MathUtils.clamp(LIGHT.exposureTarget, LIGHT.exposureMin, LIGHT.exposureMax);
    const d = Math.max(w, LIGHT.exposureMinWall * s);
    const x = LIGHT.exposureTarget * (d * d + r0 * r0) / (ref * ref + r0 * r0);
    return THREE.MathUtils.clamp(x, LIGHT.exposureMin, LIGHT.exposureMax);
  }

  /**
   * Distance (m) at which the lamp with auto-exposure factor `exposure` delivers the reference
   * irradiance (the inverse of exposureFor): the nearest wall, unless the exposure is clamped — a wall
   * hundreds of observer sizes away (a red cell in the aorta) is not lit, and the reach must not lift
   * the fog off it.
   */
  static litDistance(exposure: number, s: number): number {
    const ref = LIGHT.lampRef * s, r0 = LIGHT.lampSoft * s;
    return Math.sqrt(Math.max(exposure * (ref * ref + r0 * r0) / LIGHT.exposureTarget - r0 * r0, 1e-4 * s * s));
  }

  /** Cap of the lamp's falloff compensation for a reach R and the normalised wall distance d0 (≥ 1). */
  static reachGain(reach: number, d0: number): number {
    if (!(reach > d0 && d0 > 0)) return 1;
    return Math.min(Math.pow(reach / d0, LIGHT.reachK), LIGHT.reachGainMax);
  }

  /**
   * The larger cavity ahead (LIGHT.open*): opens within ≈ 0.2 s, closes slowly behind the passage. Not in the X-ray.
   * `flown`: how far the camera has come along its view since the last frame (m); `near`: a narrowing nearer than
   * this counts as reached. Lost before that, the cavity keeps its distance while the light closes: the walls in
   * front of the narrowing must not flash.
   */
  private updateOpening(ahead: OpenAhead, lamp: number, dt: number, jumped: boolean, xray: number, flown: number, near: number): void {
    // (after a jump the last answer still tells of the old place)
    if (jumped) ahead.ratio = 1;
    if (jumped || lamp < 0.02) { this.opening = 0; this.openPassed = false; return; }
    const [lo, hi] = LIGHT.openRatio, keep = this.opening > 0.3 && !this.openPassed ? LIGHT.openKeep : 1;
    const ease = (tau: number) => 1 - Math.exp(-Math.max(dt, 0) / tau);
    let target = lamp >= 0.9 && xray <= 0 ? THREE.MathUtils.smoothstep(ahead.ratio, lo * keep, hi * keep) : 0;
    this.openAt = Math.max(0, this.openAt - flown);
    let down = LIGHT.openDown;
    if (target > 0) {
      this.openUnseen = 0;
      this.openPassed = false;
      // (the narrowing found can change from one query to the next)
      if (this.opening <= 0) this.openAt = ahead.at;
      else this.openAt += (ahead.at - this.openAt) * ease(LIGHT.openAt[ahead.at > this.openAt ? 0 : 1]);
      // (the light of the last passage still closing: no more of it before the distance has caught up with the new one)
      if (this.openAt < 0.75 * ahead.at) target = Math.min(target, this.opening);
    } else if (this.openAt <= near) {
      // through: everything ahead is the cavity
      this.openPassed = true;
      this.openAt -= this.openAt * ease(LIGHT.openAt[0]);
    } else {
      this.openUnseen += dt;
      if (xray <= 0 && this.openUnseen < LIGHT.openHold) target = this.opening;
      down = LIGHT.openLost;
    }
    this.opening += (target - this.opening) * ease(target > this.opening ? LIGHT.openUp : down);
    if (this.opening < 1e-3) this.opening = 0;
  }

  /** Reach of the lamp: far walls in view (depth meter), smoothed; snaps to the first measurement after a jump. */
  private updateReach(d0: number, s: number, lamp: number, dt: number, jumped: boolean): void {
    const dep = this.meter?.depth ?? null;
    if (jumped || lamp < 0.02) this.reachSnap = true;
    // no farther than the compensated falloff reaches (d0 · gainMax^(1/k)): extending the fog and
    // the range beyond it would only turn fog-coloured far walls black (micrometre observers in a
    // bronchus or the aorta, hundreds of sizes from the opposite wall)
    const lit = d0 * Math.pow(LIGHT.reachGainMax, 1 / Math.max(LIGHT.reachK, 1e-3));
    let target = d0;
    if (dep && dep.open < 0.8) target = THREE.MathUtils.clamp(dep.far, d0, Math.min(lit, LIGHT.reachMax * s));
    const fresh = dep !== null && dep !== this.lastDepth;
    this.lastDepth = dep;
    if (jumped || lamp < 0.02) { this.reachStrength = 0; this.reachFast = 1; }
    if (!(this.reachFar > 0) || (this.reachSnap && fresh) || lamp < 0.02) {
      this.reachFar = target;
      if (fresh && lamp >= 0.02) this.reachSnap = false;
    } else if (this.reachSnap) {
      this.reachFar = Math.min(this.reachFar, target);
    } else {
      const tau = target > this.reachFar ? LIGHT.reachUp : LIGHT.reachDown;
      const k = 1 - Math.exp(-Math.max(dt, 0) / tau);
      this.reachFar = Math.exp(Math.log(this.reachFar) + (Math.log(target) - Math.log(this.reachFar)) * k);
    }
    // strength: grows while the meter is range-limited, shrinks while the frame is too bright
    const push = lamp >= 0.9 ? this.meter?.push ?? 0 : 0;
    const rate = this.reachFast > 0 ? LIGHT.reachRateFast : LIGHT.reachRate;
    if (lamp >= 0.9) this.reachFast = Math.max(0, this.reachFast - dt);
    this.reachStrength = THREE.MathUtils.clamp(this.reachStrength + push * Math.max(dt, 0) / rate, 0, 1);
    this.reach = d0 * Math.pow(Math.max(this.reachFar / d0, 1), this.reachStrength);
  }

  /**
   * The reach and the X-ray: through the see-through body the depth meter sees the far walls and the dark view
   * makes the meter push the reach strength up (≈ 0.6 behind the heart, 0 in the plain view). Fading back out,
   * the opaque wall came back under that reach: the frame went to ≈ 2.3× its brightness and took over a second to
   * settle (the meter cut the lamp, the strength shrank only to ≈ 0.35) — the pale flash after the left atrium in
   * «Путь пищи». Fading out, the reach returns to the plain view's along with the fade, like the meter's
   * correction (ExposureMeter.update).
   */
  private xrayReach(d0: number, jumped: boolean, xray: number): void {
    const p = this.plainReach;
    if (xray <= 0) {
      if (this.reachXray > 0 && p.far > 0) { this.reachFar = p.far; this.reachStrength = p.strength; }
      this.reachFade = null;
      p.far = this.reachFar;
      p.strength = this.reachStrength;
    } else {
      // a jump in the X-ray: the plain view there is unknown
      if (jumped) p.far = 0;
      if (xray < this.reachXray && p.far > 0) {
        const f = this.reachFade
          ?? (this.reachFade = { blend: this.reachXray, far: this.reachFar, strength: this.reachStrength });
        const w = Math.pow(Math.min(1, xray / Math.max(f.blend, 1e-6)), METER.xrayFadePow);
        this.reachFar = Math.exp(Math.log(p.far) + (Math.log(f.far) - Math.log(p.far)) * w);
        this.reachStrength = p.strength + (f.strength - p.strength) * w;
      } else if (xray >= this.reachXray) this.reachFade = null;
    }
    this.reachXray = Math.max(0, xray);
    this.reach = d0 * Math.pow(Math.max(this.reachFar / d0, 1), this.reachStrength);
  }

  /**
   * The next frame shows another view (a teleport): snap the exposure whatever the distance. A teleport by less
   * than exposureSnapJump sizes (aortic bulb → the ostium of the left coronary artery, 2 cm at 3.7 mm) kept the
   * old view's correction ×3 and faded in washed out for ≈ 1 s.
   */
  viewJumped(): void { this.jumpPending = true; }

  /** True on the first frame, a teleport / big jump (> exposureSnapJump × scale) or a big scale step. */
  private detectJump(p: THREE.Vector3, s: number): boolean {
    const jump = p.distanceTo(this.lastCam);
    const scaleJump = Math.abs(Math.log(s / this.lastScale));
    this.lastCam.copy(p);
    this.lastScale = s;
    const told = this.jumpPending;
    this.jumpPending = false;
    return told || !(jump <= LIGHT.exposureSnapJump * s) || !(scaleJump < 0.7);
  }

  /**
   * Distance the auto-exposure normalises: the nearest wall `wall`, or — blended in where they are
   * much nearer (LIGHT.exposureFloat) — the near distances `near` the depth meter sees in view
   * (floating instances: red cells, …). Unmeasured values (wall ≥ 10 m, near null) pass the wall.
   */
  static exposureDistance(wall: number, near: number | null | undefined, s: number): number {
    if (!(wall < WALL_UNKNOWN) || !(near !== null && near !== undefined && near > 0)) return wall;
    const n = Math.max(near, LIGHT.exposureMinWall * s);
    const [lo, hi] = LIGHT.exposureFloat;
    const t = THREE.MathUtils.smoothstep(n / Math.max(wall, 1e-12), lo, hi);
    return t >= 1 ? wall : Math.exp(Math.log(n) + (Math.log(Math.max(wall, n)) - Math.log(n)) * t);
  }

  /** Distance-based stage of the auto-exposure (snaps on jumps and while the lamp is nearly off). */
  private updateExposure(state: AppState, s: number, lamp: number, dt: number, jumped: boolean): void {
    // (the depth of the frame before a jump belongs to the old view)
    const near = jumped ? null : this.meter?.depth?.p10;
    const target = Lighting.exposureFor(Lighting.exposureDistance(state.wallDist, near, s), s);
    this.exposureTarget = target;
    if (jumped || lamp < 0.02) {
      this.exposure = target;
      return;
    }
    const tau = target < this.exposure ? LIGHT.exposureDown : LIGHT.exposureUp;
    const k = 1 - Math.exp(-dt / tau);
    this.exposure = Math.exp(Math.log(this.exposure) + (Math.log(target) - Math.log(this.exposure)) * k);
  }

  dispose(): void {
    if (this.capture) getActiveOutput()?.onOutput.delete(this.capture);
    this.meter?.dispose();
    this.renderer?.domElement.removeEventListener?.('webglcontextrestored', this.onContextRestored);
    this.renderer = null;
    this.lamp.parent?.remove(this.lamp, this.lamp.target, this.lampFill);
    this.scene.remove(this.hemi, this.key, this.rim, this.ambient, this.background.mesh);
    for (const l of [this.hemi, this.key, this.rim, this.ambient, this.lamp, this.lampFill]) l.dispose();
    this.background.dispose();
    if (this.scene.fog === this.fog) this.scene.fog = null;
    if (this.envTarget) {
      if (this.scene.environment === this.envTarget.texture) this.scene.environment = null;
      this.envTarget.dispose();
      this.envTarget = null;
    }
  }
}
