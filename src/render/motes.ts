/**
 * Fine particles drifting around the observer: dust in the studio's key light, aerosol in the airways, suspended
 * specks in the gut, plasma haze in the vessels. They give the empty space depth and make every movement of the
 * camera readable (parallax), like the particles in the beam of a real endoscope.
 * One draw call of points, no state per particle: positions repeat in a cube around the camera (its side is a power
 * of two of the observer's size; two neighbouring sizes are cross-faded, so growing and shrinking never makes the
 * particles swim). Camera-relative, exact at cell scale.
 */
import * as THREE from 'three';

export const MOTES = {
  /** Particles per size level; share of the light they send back in the studio / inside. */
  count: 260,
  studio: 0.16,
  inside: 0.30,
  /** Side of the cube (× observer size), radius of a particle (of the side). */
  cube: 11,
  radius: 0.00042,
};

const VERT = /* glsl */ `
attribute vec4 aSeed;
uniform vec3 uCam[ 2 ];   // camera position in cubes, fraction
uniform vec2 uSide;       // side of the cube (m)
uniform vec2 uWeight;
uniform float uTime;
uniform float uPx;        // pixels per unit of size / distance
uniform float uLogFar;
uniform float uRadius;
varying float vA;
varying float vSoft;
void main() {
  bool odd = aSeed.w > 0.5;
  float side = odd ? uSide.y : uSide.x;
  float f = fract( aSeed.w * 2.0 );
  vec3 drift = 0.012 * vec3( sin( uTime * 0.21 + f * 40.0 ), sin( uTime * 0.17 + f * 71.0 ) + 0.6 * sin( uTime * 0.05 + f * 13.0 ), cos( uTime * 0.19 + f * 53.0 ) );
  vec3 p = ( fract( aSeed.xyz + drift - ( odd ? uCam[ 1 ] : uCam[ 0 ] ) ) - 0.5 ) * side;
  float d = length( p ) / side;
  vec4 mv = vec4( mat3( viewMatrix ) * p, 1.0 );
  gl_Position = projectionMatrix * mv;
  gl_Position.z = ( log2( max( 1e-9, 1.0 + gl_Position.w ) ) * 2.0 / uLogFar - 1.0 ) * gl_Position.w;
  float r = uRadius * ( 0.5 + 1.6 * f * f ) * side;
  float px = r * uPx / max( - mv.z, 1e-12 );
  // out of focus close to the lens
  float blur = px * smoothstep( 0.14, 0.03, d ) * 2.0;
  float size = max( px + blur, 0.75 );
  vA = ( odd ? uWeight.y : uWeight.x ) * smoothstep( 0.025, 0.09, d ) * ( 1.0 - smoothstep( 0.30, 0.5, d ) )
    * min( 1.0, ( px * px ) / ( size * size ) * 2.2 ) * ( 0.45 + 0.55 * sin( uTime * ( 0.4 + f ) + f * 90.0 ) * sin( uTime * 0.3 + f * 31.0 ) + 0.3 );
  vSoft = clamp( 1.5 / size, 0.15, 1.0 );
  gl_PointSize = 2.0 * size + 1.0;
  if ( mv.z > 0.0 || vA < 0.004 ) gl_Position = vec4( 0.0, 0.0, 2.0, 1.0 );
}
`;

const FRAG = /* glsl */ `
uniform vec3 uColor;
varying float vA;
varying float vSoft;
void main() {
  float r = length( gl_PointCoord * 2.0 - 1.0 );
  float a = vA * ( 1.0 - smoothstep( 1.0 - vSoft, 1.0, r ) );
  if ( a < 0.002 ) discard;
  gl_FragColor = vec4( uColor * a, a );
}
`;

export class Motes {
  readonly points: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private readonly u = {
    uCam: { value: [new THREE.Vector3(), new THREE.Vector3()] }, uSide: { value: new THREE.Vector2(1, 2) }, uWeight: { value: new THREE.Vector2(1, 0) },
    uTime: { value: 0 }, uPx: { value: 500 }, uLogFar: { value: 1 }, uRadius: { value: MOTES.radius }, uColor: { value: new THREE.Color() },
  };
  private strength = 0;
  private readonly size = new THREE.Vector2();
  private static readonly STUDIO = new THREE.Color(0.80, 0.88, 1.0);
  private static readonly INSIDE = new THREE.Color(1.0, 0.86, 0.76);

  constructor(private readonly scene: THREE.Object3D) {
    const n = MOTES.count * 2, seed = new Float32Array(n * 4);
    // (R3 low-discrepancy sequence: even, without the clumps of random points)
    for (let i = 0; i < n; i++) {
      seed[i * 4] = (0.5 + i * 0.8191725134) % 1;
      seed[i * 4 + 1] = (0.5 + i * 0.6710436067) % 1;
      seed[i * 4 + 2] = (0.5 + i * 0.5497004779) % 1;
      seed[i * 4 + 3] = (i & 1) * 0.5 + 0.499 * ((i * 0.3819660113) % 1);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(n * 3), 3));
    g.setAttribute('aSeed', new THREE.Float32BufferAttribute(seed, 4));
    const m = new THREE.ShaderMaterial({
      name: 'motes', uniforms: this.u, vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthWrite: false,
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, toneMapped: false, fog: false,
    });
    this.points = new THREE.Points(g, m);
    this.points.name = 'motes';
    this.points.frustumCulled = false;
    this.points.matrixAutoUpdate = false;
    this.points.renderOrder = 1e6;
    this.points.raycast = () => {};
    this.points.visible = false;
    scene.add(this.points);
  }

  /**
   * `inside`: studio ↔ endoscope (Lighting.inside), `lamp`: how far the headlamp is on, `amount`: 0…1, how much
   * floats where the observer is (0 inside a solid), `calm`: the drift stands still (reduced motion).
   */
  update(renderer: THREE.WebGLRenderer, camera: THREE.PerspectiveCamera, scale: number, inside: number, lamp: number, amount: number, dt: number): void {
    const goal = amount * ((1 - inside) * MOTES.studio + inside * lamp * MOTES.inside);
    this.strength += (goal - this.strength) * (1 - Math.exp(-3 * Math.min(Math.max(dt, 0), 0.1)));
    this.points.visible = this.strength > 0.004;
    if (!this.points.visible) return;
    const u = this.u, l = Math.log2(Math.max(scale, 1e-7) * MOTES.cube), l0 = Math.floor(l), t = l - l0;
    // even levels in one half of the points, odd ones in the other: each keeps its particles while the size changes
    const even = (l0 & 1) === 0, le = even ? l0 : l0 + 1, lo = even ? l0 + 1 : l0;
    u.uSide.value.set(2 ** le, 2 ** lo);
    u.uWeight.value.set(even ? 1 - t : t, even ? t : 1 - t).multiplyScalar(this.strength);
    const e = camera.matrixWorld.elements;
    [le, lo].forEach((lv, i) => {
      const s = 2 ** lv, f = (v: number) => { const q = v / s; return q - Math.floor(q); };
      u.uCam.value[i].set(f(e[12]), f(e[13]), f(e[14]));
    });
    u.uTime.value = (u.uTime.value + dt) % 3600;
    renderer.getDrawingBufferSize(this.size);
    u.uPx.value = this.size.y / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2)) * camera.zoom;
    u.uLogFar.value = Math.log2(camera.far + 1);
    u.uRadius.value = MOTES.radius;
    u.uColor.value.copy(Motes.STUDIO).lerp(Motes.INSIDE, inside);
  }

  dispose(): void {
    this.scene.remove(this.points);
    this.points.geometry.dispose();
    this.points.material.dispose();
  }
}
