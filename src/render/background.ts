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
varying vec3 vDir;
varying vec2 vNdc;
void main() {
  vec3 d = normalize( vDir );
  float h = clamp( d.y, - 1.0, 1.0 );
  vec3 col = h > 0.0 ? mix( uHorizon, uTop, pow( h, 0.65 ) ) : mix( uHorizon, uBottom, pow( - h, 0.45 ) );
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
  update(camera: THREE.PerspectiveCamera, top: THREE.Color, horizon: THREE.Color, bottom: THREE.Color, vignette: number): void {
    const t = Math.tan(THREE.MathUtils.degToRad(camera.fov) * 0.5) / Math.max(camera.zoom, 1e-6);
    this.uniforms.uTan.value.set(t * camera.aspect, t);
    camera.updateMatrixWorld();
    this.uniforms.uRot.value.setFromMatrix4(camera.matrixWorld);
    this.uniforms.uTop.value.copy(top);
    this.uniforms.uHorizon.value.copy(horizon);
    this.uniforms.uBottom.value.copy(bottom);
    this.uniforms.uVignette.value = vignette;
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
  }
}
