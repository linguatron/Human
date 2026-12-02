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
 * The light set is constant (lights are faded via intensity, never added/removed or hidden), so
 * toggling never triggers shader recompilation.
 */
import * as THREE from 'three';
import type { AppState } from '../app/state';
import { getActiveRenderer } from './renderer';
import { StudioBackground } from './background';
import { createStudioEnvironment, STUDIO_DIRS } from './environment';
import { LIGHT_SOFT } from './shaderUtil';

/** Tunables (exported for tests). */
export const LIGHT = {
  hemi: 0.95,
  key: 2.6,
  rim: 1.9,
  env: 0.6,
  /** Lamp irradiance (lux-like) at distance LAMP_REF × scale. */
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
  /** Light range = scale × rangeK. */
  rangeK: 60,
  /** Fog density = 1 / (scale × fogK). */
  fogK: 40,
  ambientLampOn: 0.12,
  ambientLampOff: 0.4,
};

const OUT_TOP = new THREE.Color(0x2b3342);
const OUT_HORIZON = new THREE.Color(0x1c2129);
const OUT_BOTTOM = new THREE.Color(0x0e1014);
const IN_FOG = new THREE.Color(0x1d0907);

/** Exponential smoothing factor for rate k (1/s) over dt. */
function damp(k: number, dt: number): number {
  return 1 - Math.exp(-k * dt);
}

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
  private initialised = false;
  private readonly tmpV = new THREE.Vector3();
  private readonly tmpC = new THREE.Color();
  private readonly tmpC2 = new THREE.Color();
  private readonly tmpC3 = new THREE.Color();

  constructor(private scene: THREE.Scene) {
    // warm, fairly bright ground colour = bounce card: shadow sides stay readable
    this.hemi = new THREE.HemisphereLight(0xd3dcec, 0x5e504a, LIGHT.hemi);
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
      // A restored WebGL context gets fresh, EMPTY render targets: the pre-filtered studio
      // environment would light everything black. three.js re-initialises itself in its own
      // (earlier registered) listener; rebuild the environment after it.
      r.domElement.addEventListener?.('webglcontextrestored', this.onContextRestored);
    }
  }

  private renderer: THREE.WebGLRenderer | null = null;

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
  update(camera: THREE.PerspectiveCamera, state: AppState, dt: number): void {
    dt = Math.min(Math.max(dt, 0), 0.1);
    const s = Math.max(state.effectiveScale, 1e-7);

    // attach the headlamp to the camera (the camera is part of the scene)
    if (this.lamp.parent !== camera) {
      camera.add(this.lamp, this.lamp.target, this.lampFill);
    }

    const targetInside = THREE.MathUtils.clamp(state.insideness, 0, 1);
    const targetLamp = state.headlamp ? 1 : 0;
    if (!this.initialised) {
      this.inside = targetInside;
      this.lampOn = targetLamp;
    } else {
      this.inside += (targetInside - this.inside) * damp(5, dt);
      this.lampOn += (targetLamp - this.lampOn) * damp(10, dt);
    }
    if (Math.abs(this.inside - targetInside) < 1e-4) this.inside = targetInside;
    const inside = this.inside, out = 1 - inside;

    // ── studio frame follows the camera yaw (smoothed) ──
    camera.getWorldDirection(this.tmpV);
    const hl = Math.hypot(this.tmpV.x, this.tmpV.z);
    if (hl > 0.15) {
      const yaw = Math.atan2(-this.tmpV.x, -this.tmpV.z);
      if (!this.initialised) this.yaw = yaw;
      else {
        let d = yaw - this.yaw;
        d = Math.atan2(Math.sin(d), Math.cos(d));
        this.yaw += d * damp(2.5, dt);
      }
    }
    this.initialised = true;
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const place = (l: THREE.DirectionalLight, v: THREE.Vector3) => {
      // rotate the camera-frame direction by yaw about +Y
      l.position.set(v.x * cy + v.z * sy, v.y, -v.x * sy + v.z * cy).multiplyScalar(10);
    };
    place(this.key, STUDIO_DIRS.key);
    place(this.rim, STUDIO_DIRS.rim);
    this.scene.environmentRotation.set(0, this.yaw, 0);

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
    this.lamp.intensity = LIGHT.lampIrradiance * (ref * ref + r0 * r0) * lamp;
    this.lamp.distance = s * LIGHT.rangeK;
    this.lamp.decay = 2;
    const lo = LIGHT.lampOffset, fo = LIGHT.fillOffset;
    this.lamp.position.set(lo[0] * s, lo[1] * s, lo[2] * s);
    // beam parallel to the view axis
    this.lamp.target.position.set(lo[0] * s, lo[1] * s, lo[2] * s - 1);
    this.lampFill.intensity = LIGHT.lampIrradiance * LIGHT.lampFill * (ref * ref + r0 * r0) * lamp;
    this.lampFill.distance = s * LIGHT.rangeK * 0.5;
    this.lampFill.decay = 2;
    this.lampFill.position.set(fo[0] * s, fo[1] * s, fo[2] * s);
    this.ambient.intensity = inside * THREE.MathUtils.lerp(LIGHT.ambientLampOff, LIGHT.ambientLampOn, this.lampOn);

    // ── fog + background ──
    this.fog.density = inside / (s * LIGHT.fogK);
    this.fog.color.copy(IN_FOG);
    const top = this.tmpC.copy(OUT_TOP).lerp(IN_FOG, inside);
    const hor = this.tmpC2.copy(OUT_HORIZON).lerp(IN_FOG, inside);
    const bot = this.tmpC3.copy(OUT_BOTTOM).lerp(IN_FOG, inside);
    this.background.update(camera, top, hor, bot, 0.35 * out);
  }

  dispose(): void {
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
