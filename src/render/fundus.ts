/**
 * The fundus: the retina as it is seen from inside the eye (`Внутри глаза: дно глаза`).
 *
 * The meshed retina carries vessels a tenth of a millimetre thin and a foveal pit 0.12 mm deep: at the cells of
 * a view across the whole eye the tubes came out as strings of beads, and the pit under the head lamp as a grey
 * ball. From a distance the wall is therefore shaded from what lies on it instead of from its mesh: a smooth
 * sphere, the pigmented retina, the macula with the reflex of the foveola, the soft optic disc, and the vessels
 * from a map drawn once from the anatomy's own centre lines (eye/globe.ts retinalLines), with the finer branches
 * the mesh cannot hold. Close to the wall (< ~1 mm) the real surface returns (micro level, tours).
 */
import * as THREE from 'three';
import { FUNDUS, G, fundusDir } from '../anatomy/modules/eye/geom';
import { retinalLines, type RetinalLine } from '../anatomy/modules/eye/globe';

/** Map: azimuthal equidistant about the posterior pole; its half side (radians from the pole) and size. */
const SPAN = 1.24, SIZE = 1536;
/** Stored value = distance to the centre line / radius of the vessel, up to QMAX. */
const QMAX = 4;

type P2 = [number, number];
/** A vessel in the map's plane: mm from the pole, radius (mm). */
interface Line { vein: boolean; p: P2[]; r: number[] }

function toMap(uv: readonly number[]): P2 {
  const d = fundusDir(uv[0], uv[1]);
  const s = Math.hypot(d[0], d[1]);
  const k = s < 1e-9 ? 0 : (Math.acos(-d[2]) / s) * G.Ri;
  return [d[0] * k, d[1] * k];
}

/** The anatomy's vessels, their ends drawn out thin, and two generations of finer branches (left eye). */
function lines(): Line[] {
  let seed = 90210;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const out: Line[] = [];
  const fovea = toMap(FUNDUS.fovea), disc = toMap(FUNDUS.disc);
  const far = (p: P2, c: P2, r: number) => Math.hypot(p[0] - c[0], p[1] - c[1]) > r;
  /** A free vessel from p along angle a: gently winding, turned away from the fovea's avascular zone. */
  const grow = (vein: boolean, p: P2, a: number, len: number, r: number, bend: number): Line => {
    const n = Math.max(6, Math.round(len / 0.12)), L: Line = { vein, p: [p], r: [r] };
    let q = p;
    for (let i = 1; i <= n; i++) {
      const t = i / n;
      a += (bend * len) / n + (rnd() - 0.5) * 0.24;
      // near the macula they run round it, not across
      const ux = fovea[0] - q[0], uy = fovea[1] - q[1], u = Math.hypot(ux, uy);
      if (u < 2.4) {
        const w = Math.atan2(Math.sin(Math.atan2(uy, ux) - a), Math.cos(Math.atan2(uy, ux) - a));
        if (Math.abs(w) < 1.3) a -= Math.sign(w || 1) * 0.16 * (1 - u / 2.4) * (1.3 - Math.abs(w));
      }
      q = [q[0] + (Math.cos(a) * len) / n, q[1] + (Math.sin(a) * len) / n];
      if (!far(q, fovea, 0.75)) break;
      L.p.push(q);
      L.r.push(r * (1 - 0.8 * t));
    }
    return L;
  };
  const branch = (v: Line, every: number, k: number, len: number): Line[] => {
    const kids: Line[] = [];
    let next = every * (0.3 + rnd()), side = rnd() < 0.5 ? 1 : -1;
    for (let i = 1; i < v.p.length - 1; i++) {
      next -= Math.hypot(v.p[i][0] - v.p[i - 1][0], v.p[i][1] - v.p[i - 1][1]);
      if (next > 0 || !far(v.p[i], disc, 1.3)) continue;
      next = every * (0.6 + 0.8 * rnd());
      side = rnd() < 0.8 ? -side : side;
      const a = Math.atan2(v.p[i + 1][1] - v.p[i - 1][1], v.p[i + 1][0] - v.p[i - 1][0]);
      kids.push(grow(v.vein, v.p[i], a + side * (0.7 + 0.35 * rnd()), len * (0.55 + 0.9 * rnd()), v.r[i] * k, -side * 0.12));
    }
    return kids;
  };
  const main = retinalLines().map((v: RetinalLine): Line => {
    const p = v.uv.map(toMap), r = v.r.slice(), n = p.length;
    // past its last knot the vessel runs on, thinner and thinner
    const a = Math.atan2(p[n - 1][1] - p[n - 2][1], p[n - 1][0] - p[n - 2][0]);
    const tail = grow(v.kind === 'vein', p[n - 1], a, far(p[n - 1], fovea, 2.5) ? 2.2 : 0.5, r[n - 1], 0);
    return { vein: v.kind === 'vein', p: [...p, ...tail.p.slice(1)], r: [...r, ...tail.r.slice(1)] };
  });
  for (const v of main) {
    out.push(v);
    for (const b of branch(v, 1.5, 0.52, 2.6)) {
      out.push(b);
      out.push(...branch(b, 0.8, 0.6, 1.1));
    }
  }
  return out;
}

/** The vessel map: r = arteries, g = veins (distance to the centre line / radius, 0…QMAX → 0…1). */
export function fundusMap(size = SIZE): Uint8Array {
  const half = SPAN * G.Ri, mm = (2 * half) / size;
  const a = new Uint8Array(size * size * 2).fill(255);
  for (const v of lines()) {
    const c = v.vein ? 1 : 0;
    for (let i = 1; i < v.p.length; i++) {
      const [x0, y0] = v.p[i - 1], dx = v.p[i][0] - x0, dy = v.p[i][1] - y0, l2 = dx * dx + dy * dy || 1e-12;
      const r0 = v.r[i - 1], r1 = v.r[i], m = QMAX * Math.max(r0, r1) + mm;
      const px = (x: number) => Math.floor((x + half) / mm - 0.5);
      const ax = Math.max(0, px(Math.min(x0, x0 + dx) - m)), bx = Math.min(size - 1, px(Math.max(x0, x0 + dx) + m) + 1);
      const ay = Math.max(0, px(Math.min(y0, y0 + dy) - m)), by = Math.min(size - 1, px(Math.max(y0, y0 + dy) + m) + 1);
      for (let y = ay; y <= by; y++) {
        const wy = (y + 0.5) * mm - half - y0;
        for (let x = ax; x <= bx; x++) {
          const wx = (x + 0.5) * mm - half - x0;
          const t = Math.min(Math.max((wx * dx + wy * dy) / l2, 0), 1);
          // (thinner than a texel: drawn a texel wide and fainter)
          const r = r0 + (r1 - r0) * t, w = Math.max(r, 0.9 * mm);
          const q = Math.hypot(wx - t * dx, wy - t * dy) / w + 1.3 * (1 - r / w);
          const o = (y * size + x) * 2 + c, b = Math.round((255 * Math.min(q, QMAX)) / QMAX);
          if (b < a[o]) a[o] = b;
        }
      }
    }
  }
  return a;
}

function mapTexture(data: Uint8Array, size: number): THREE.DataTexture {
  const t = new THREE.DataTexture(data, size, size, THREE.RGFormat, THREE.UnsignedByteType);
  t.colorSpace = THREE.NoColorSpace;
  t.magFilter = THREE.LinearFilter;
  t.minFilter = size > 1 ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter;
  t.generateMipmaps = size > 1;
  t.anisotropy = 4;
  t.unpackAlignment = 1;
  t.needsUpdate = true;
  return t;
}

export const FUNDUS_UNIFORMS = {
  uTsFundus: { value: mapTexture(new Uint8Array([255, 255]), 1) as THREE.Texture },
  /** 1 once the map is drawn. */
  uTsFundusOn: { value: 0 },
};

/** Draw the map (once; a few tens of ms). */
export function buildFundus(): void {
  if (FUNDUS_UNIFORMS.uTsFundusOn.value) return;
  FUNDUS_UNIFORMS.uTsFundus.value.dispose();
  FUNDUS_UNIFORMS.uTsFundus.value = mapTexture(fundusMap(), SIZE);
  FUNDUS_UNIFORMS.uTsFundusOn.value = 1;
}

const v3 = (d: readonly number[]) => `vec3( ${d.map((x) => x.toFixed(5)).join(', ')} )`;

export const FUNDUS_FRAG_PARS = /* glsl */ `
#if ! defined( TS_SKIN ) && ! defined( TISSUE_GLASS )
uniform sampler2D uTsFundus;
uniform float uTsFundusOn;

// d: direction from the eye's centre (x temporal, y up, z forward), px: pixel (mm); albedo, reflexes in w
vec4 tsFundusLook( vec3 d, vec3 v, float px ) {
  float st = length( d.xy ), th = acos( clamp( - d.z, - 1.0, 1.0 ) );
  vec2 m = st < 1e-5 ? vec2( 0.0 ) : d.xy / st * th;     // radians about the posterior pole
  vec2 mm = m * ${G.Ri.toFixed(1)};
  float fo = acos( clamp( dot( d, ${v3(fundusDir(FUNDUS.fovea[0], FUNDUS.fovea[1]))} ), - 1.0, 1.0 ) ) * ${G.Ri.toFixed(1)};
  vec3 dc = ${v3(fundusDir(FUNDUS.disc[0], FUNDUS.disc[1]))};
  vec3 dx = normalize( vec3( - dc.z, 0.0, dc.x ) ), dy = cross( dc, dx );
  vec2 dv = vec2( dot( d, dx ), dot( d, dy ) ) * ${G.Ri.toFixed(1)};
  float di = dot( d, dc ) > 0.0 ? length( dv / vec2( 0.80, 0.95 ) ) : 9.0;
  float lod = max( log2( px * TS_NOISE_R ), 0.0 );
  // the pigment epithelium over the choroid: orange-red, faintly tessellated, deeper towards the periphery
  float n1 = tsSlice( mm * 0.010 + 0.31, max( lod - 6.0, 0.0 ) ).x, n2 = tsSlice( mm * 0.031 + 0.17, max( lod - 5.0, 0.0 ) ).x;
  float n3 = tsSlice( mm * 0.11 + 0.71, max( lod - 3.2, 0.0 ) ).x;
  vec3 c = vec3( 0.58, 0.130, 0.044 ) * ( 1.0 + 0.16 * n1 + 0.14 * n2 + 0.10 * n3 );
  float ch = 1.0 - min( abs( tsSlice( mm * vec2( 0.021, 0.015 ) + 0.02 * n2 + 0.53, max( lod - 5.5, 0.0 ) ).x ) * 5.0, 1.0 );
  c = mix( c, vec3( 0.70, 0.215, 0.085 ), 0.30 * ch * smoothstep( 4.0, 9.0, fo ) );
  c *= mix( vec3( 1.0 ), vec3( 0.52, 0.42, 0.42 ), smoothstep( 6.0, 18.0, th * ${G.Ri.toFixed(1)} ) );
  // nerve fibres: a silky sheen of fine streaks running out of the disc, densest along the arcades
  float an = atan( dv.y, dv.x );
  float fb = tsSlice( vec2( an * 2.5464791 + 0.2 * n1, length( dv ) * 0.012 ), max( lod - 2.0, 0.0 ) ).x;
  float nf = smoothstep( 5.5, 1.2, length( dv ) ) * ( 0.45 + 0.55 * abs( sin( an ) ) ) * smoothstep( 0.9, 1.3, di );
  c = mix( c, vec3( 0.72, 0.30, 0.14 ), nf * saturate( 0.20 + 0.55 * fb ) );
  // the macula: more pigment, a yellow tinge; the foveola darkest
  c *= mix( vec3( 1.0 ), vec3( 0.66, 0.50, 0.34 ), exp( - fo * fo / 3.2 ) );
  c *= mix( vec3( 1.0 ), vec3( 0.74, 0.62, 0.58 ), exp( - fo * fo / 0.16 ) );
  // the disc: an orange-pink rim round a pale cup, soft at the edge (a grey crescent on the temporal side)
  float ds = 1.0 - smoothstep( 0.78, 1.14, di + 0.05 * n3 );
  c *= 1.0 - 0.30 * exp( - pow2( ( di - 1.10 ) / 0.10 ) ) * smoothstep( - 0.2, 0.8, dv.x );
  vec3 dk = mix( vec3( 0.88, 0.62, 0.38 ), vec3( 0.76, 0.28, 0.115 ), smoothstep( 0.22, 0.78, length( ( dv - vec2( 0.05, 0.0 ) ) / vec2( 0.75, 0.9 ) ) ) );
  c = mix( c, dk * ( 1.0 + 0.10 * n3 ), ds );
  // vessels
  if ( th < ${(SPAN - 0.02).toFixed(3)} ) {
    vec2 q = texture2D( uTsFundus, m / ${(2 * SPAN).toFixed(3)} + 0.5 ).rg * ${QMAX.toFixed(1)};
    vec2 aa = clamp( fwidth( q ) * 0.75, 0.10, 1.5 );
    vec2 k = 1.0 - smoothstep( 1.0 - aa, 1.0 + aa, q );
    // (a soft contact shade beside the vessel; none over the white disc's glare)
    vec2 sh = 1.0 - smoothstep( 0.8, 2.6, q );
    c *= 1.0 - 0.16 * max( sh.x, sh.y );
    vec2 core = ( 1.0 - smoothstep( vec2( 0.0 ), vec2( 0.60 ) + aa * 0.5, q ) ) * smoothstep( vec2( 1.1 ), vec2( 0.35 ), aa );
    c = mix( c, mix( vec3( 0.235, 0.020, 0.016 ), vec3( 0.36, 0.045, 0.030 ), 0.5 * core.y ), 0.92 * k.y );
    c = mix( c, mix( vec3( 0.52, 0.055, 0.024 ), vec3( 0.90, 0.30, 0.17 ), 0.75 * core.x ), 0.90 * k.x );
  }
  // reflexes of the inner limiting membrane: the bright point of the foveola, the faint ring round the macula
  vec3 fd = ${v3(fundusDir(FUNDUS.fovea[0], FUNDUS.fovea[1]))};
  vec2 fv = vec2( d.x - fd.x, d.y - fd.y ) * ${G.Ri.toFixed(1)} - 0.10 * v.xy;
  float rf = exp( - dot( fv, fv ) / 0.0055 ) + 0.045 * exp( - pow2( ( length( fv * vec2( 0.86, 1.0 ) ) - 1.45 ) / 0.16 ) ) * ( 0.6 + 0.8 * n2 );
  return vec4( c, rf );
}
#endif
`;

/**
 * In the eye loop's place (eyeLook.ts): the wall of the globe the camera is in, or looks into through the pupil
 * from the anterior chamber (FRONT mm from the centre: just inside the cornea).
 */
const FRONT = 13.6;
export const FUNDUS_FRAG = /* glsl */ `
#if ! defined( TS_SKIN ) && ! defined( TISSUE_GLASS )
if ( uTsFundusOn > 0.5 ) {
  for ( int tsEi = 0; tsEi < 2; tsEi ++ ) {
    vec4 tsC = tsEi == 0 ? uTsEyeLc0 : uTsEyeLc1;
    vec4 tsZ = tsEi == 0 ? uTsEyeLz0 : uTsEyeLz1;
    vec3 tsCamE = ( ( uTsCamHi - tsC.xyz ) + uTsCamLo ) / tsZ.w;
    float tsRc = dot( tsCamE, tsCamE );
    if ( tsRc > ${(FRONT * FRONT).toFixed(2)} ) continue;
    // where the view ray meets the wall: the picture does not depend on how finely the wall is meshed yet
    vec3 tsRd = normalize( vTsRel );
    float tsB = dot( tsCamE, tsRd );
    float tsDs = tsB * tsB - tsRc + ${(G.Ri * G.Ri).toFixed(2)};
    if ( tsDs <= 0.0 ) break;
    float tsT = - tsB + sqrt( tsDs );
    vec3 tsQ = tsCamE + tsT * tsRd;
    float tsAz = dot( tsQ, tsZ.xyz );
    float tsW = smoothstep( 0.9, 2.6, tsT ) * smoothstep( ${(G.oraZ + 0.1).toFixed(2)}, ${(G.oraZ - 0.7).toFixed(2)}, tsAz )
      // (all that is drawn behind the ora along the ray: nothing hangs in the vitreous)
      * step( dot( tsCamE + vTsRel / tsZ.w, tsZ.xyz ), ${(G.oraZ + 0.6).toFixed(2)} );
    if ( tsW > 0.0 ) {
      vec3 ex = normalize( cross( vec3( 0.0, 1.0, 0.0 ), tsZ.xyz ) ), ey = cross( tsZ.xyz, ex );
      vec3 tsDi = tsQ / ${G.Ri.toFixed(1)}, tsVw = - tsRd;
      if ( tsEi == 1 ) ex = - ex;
      float tsPxm = max( length( fwidth( tsRd ) ) * tsT, 1e-6 );
      vec4 tsFu = tsFundusLook( vec3( dot( tsDi, ex ), dot( tsDi, ey ), dot( tsDi, tsZ.xyz ) ), vec3( dot( tsVw, ex ), dot( tsVw, ey ), dot( tsVw, tsZ.xyz ) ), tsPxm );
      // (seen from in front of the lens it is lit along the line of sight, as by an ophthalmoscope: the studio's key
      // light fell in at a slant and left half of the picture in the dark)
      vec3 tsNf = normalize( mat3( viewMatrix ) * mix( - tsDi, tsZ.xyz, 0.88 * smoothstep( 7.5, 10.5, sqrt( tsRc ) ) ) );
      normal = normalize( mix( normal, tsNf, tsW ) );
      nonPerturbedNormal = normalize( mix( nonPerturbedNormal, tsNf, tsW ) );
      diffuseColor.rgb = mix( diffuseColor.rgb, tsFu.rgb, tsW );
      // (the lamp stands in the middle of the globe: a glossy wall would mirror it from everywhere, a white veil)
      roughnessFactor = mix( roughnessFactor, 1.0, tsW );
      tsWet *= 1.0 - tsW;
      tsOccE = mix( tsOccE, 1.0, 0.85 * tsW );
      totalEmissiveRadiance += tsW * tsFu.w * vec3( 0.55, 0.42, 0.30 );
    }
    break;
  }
}
#endif
`;
