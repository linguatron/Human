/**
 * Full-screen background: dark blue-grey studio gradient outside (world-up aware, slight vignette),
 * fading to the fog colour inside the body so distant cavity walls dissolve into it seamlessly.
 * Rendered first (renderOrder) without depth test/write; one triangle covering the screen.
 */
import * as THREE from 'three';

const VERT = /* glsl */ `
uniform vec2 uTan;
uniform mat3 uRot;
varying vec3 vDir;
varying vec2 vNdc;
void main() {
  vNdc = position.xy;
  vDir = uRot * vec3( position.x * uTan.x, position.y * uTan.y, - 1.0 );
  gl_Position = vec4( position.xy, 0.0, 1.0 );
}
`;

const FRAG = /* glsl */ `
uniform vec3 uTop;
uniform vec3 uHorizon;
uniform vec3 uBottom;
uniform float uVignette;
uniform vec4 uGlow;   // direction to the middle of the body, strength
uniform vec2 uGlowK;  // width of the glow
uniform vec4 uSide;   // horizontal direction to the right of the picture, strength of the spill
varying vec3 vDir;
varying vec2 vNdc;
void main() {
  vec3 d = normalize( vDir );
  // (no edge at the horizon: the floor of post.ts fades into a seamless backdrop)
  float h = clamp( d.y, - 1.0, 1.0 );
  float t = h / sqrt( h * h + 0.12 );
  vec3 col = h > 0.0 ? mix( uHorizon, uTop, t ) : mix( uHorizon, uBottom, - t );
  // the lit backdrop behind the body: its outline stands out from any side
  float c = max( 1.0 - dot( d, uGlow.xyz ), 0.0 );
  col += vec3( 0.026, 0.034, 0.048 ) * uGlow.w * ( exp( - c * uGlowK.x ) + 0.45 * exp( - c * uGlowK.y ) );
  // the key light spills warm over the backdrop on its own side, the other one falls off into a deeper blue
  float x = dot( d, uSide.xyz );
  float spill = exp( - 5.0 * ( x + 0.42 ) * ( x + 0.42 ) - 3.0 * ( h - 0.1 ) * ( h - 0.1 ) );
  col += vec3( 0.0210, 0.0125, 0.0050 ) * uSide.w * spill;
  col *= mix( vec3( 1.0 ), vec3( 0.66, 0.76, 0.86 ), uSide.w * smoothstep( 0.0, 0.75, x ) );
  float r = length( vNdc * vec2( 0.85, 1.0 ) );
  col *= 1.0 - uVignette * smoothstep( 0.45, 1.45, r );
  gl_FragColor = linearToOutputTexel( vec4( max( col, vec3( 0.0 ) ), 1.0 ) );
  // dithering against banding of the dark gradient (in output space)
  float n = fract( 52.9829189 * fract( dot( gl_FragCoord.xy, vec2( 0.06711056, 0.00583715 ) ) ) );
  gl_FragColor.rgb += ( n - 0.5 ) / 255.0;
}
`;

export class StudioBackground {
  readonly mesh: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>;
  readonly uniforms = {
    uTan: { value: new THREE.Vector2(1, 1) },
    uRot: { value: new THREE.Matrix3() },
    uTop: { value: new THREE.Color() },
    uHorizon: { value: new THREE.Color() },
    uBottom: { value: new THREE.Color() },
    uVignette: { value: 0.35 },
    uGlow: { value: new THREE.Vector4(0, 0, -1, 0) },
    uGlowK: { value: new THREE.Vector2(8, 2) },
    uSide: { value: new THREE.Vector4(1, 0, 0, 0) },
  };

  constructor() {
    const g = new THREE.BufferGeometry();
    // one oversized triangle covering clip space
    g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    const m = new THREE.ShaderMaterial({
      name: 'studio-background',
      uniforms: this.uniforms,
      vertexShader: VERT,
      fragmentShader: FRAG,
      depthTest: false,
      depthWrite: false,
      fog: false,
      toneMapped: false,
    });
    this.mesh = new THREE.Mesh(g, m);
    this.mesh.name = 'studio-background';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = -1e9;
    this.mesh.matrixAutoUpdate = false;
    this.mesh.raycast = () => {};
  }

  /** Update view-dependent uniforms and colours (linear). */
  update(camera: THREE.PerspectiveCamera, top: THREE.Color, horizon: THREE.Color, bottom: THREE.Color, vignette: number, glow = 0): void {
    const t = Math.tan(THREE.MathUtils.degToRad(camera.fov) * 0.5) / Math.max(camera.zoom, 1e-6);
    this.uniforms.uTan.value.set(t * camera.aspect, t);
    camera.updateMatrixWorld();
    this.uniforms.uRot.value.setFromMatrix4(camera.matrixWorld);
    this.uniforms.uTop.value.copy(top);
    this.uniforms.uHorizon.value.copy(horizon);
    this.uniforms.uBottom.value.copy(bottom);
    this.uniforms.uVignette.value = vignette;
    // the glow is as wide as the body looks from here
    const e = camera.matrixWorld.elements, x = -e[12], y = 1.2 - e[13], z = -e[14], d = Math.hypot(x, y, z) || 1;
    const half = Math.atan2(1.15, d), k = 1 / Math.max(1 - Math.cos(half), 0.05);
    this.uniforms.uGlow.value.set(x / d, y / d, z / d, glow);
    this.uniforms.uGlowK.value.set(k * 1.1, k * 0.28);
    this.uniforms.uSide.value.set(e[0], e[1], e[2], Math.min(1, glow));
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
  }
}
