/**
 * Procedural "photo studio" environment for image-based lighting of the body outside:
 * a dark blue-grey gradient dome with a warm key softbox, a cool rim strip and a soft top panel.
 * Authored in the camera-yaw frame (viewer looks along -Z); Lighting rotates it with the view
 * (scene.environmentRotation) so reflections agree with the camera-following key/rim lights.
 * Pre-filtered once with PMREMGenerator (≈ a few ms at start-up).
 */
import * as THREE from 'three';

/** Key / rim / fill directions (towards the light) in the camera-yaw frame. Shared with Lighting. */
export const STUDIO_DIRS = {
  key: new THREE.Vector3(-0.55, 0.72, 0.62).normalize(),
  rim: new THREE.Vector3(0.5, 0.55, -0.85).normalize(),
  fill: new THREE.Vector3(0.85, 0.12, 0.45).normalize(),
};

export function createStudioEnvironment(renderer: THREE.WebGLRenderer): THREE.WebGLRenderTarget | null {
  const scene = new THREE.Scene();
  const disposables: { dispose(): void }[] = [];
  try {
    // gradient dome
    const dome = new THREE.SphereGeometry(40, 32, 16);
    const pos = dome.getAttribute('position');
    const cols = new Float32Array(pos.count * 3);
    const top = new THREE.Color(0x3a4458), hor = new THREE.Color(0x1f242e), bot = new THREE.Color(0x1a191b);
    const c = new THREE.Color();
    for (let i = 0; i < pos.count; i++) {
      const h = pos.getY(i) / 40;
      if (h >= 0) c.copy(hor).lerp(top, Math.pow(h, 0.65));
      else c.copy(hor).lerp(bot, Math.pow(-h, 0.45));
      cols[i * 3] = c.r; cols[i * 3 + 1] = c.g; cols[i * 3 + 2] = c.b;
    }
    dome.setAttribute('color', new THREE.BufferAttribute(cols, 3));
    const domeMat = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide, depthWrite: false });
    scene.add(new THREE.Mesh(dome, domeMat));
    disposables.push(dome, domeMat);

    const panel = (dir: THREE.Vector3, w: number, h: number, color: number, intensity: number) => {
      const g = new THREE.PlaneGeometry(w, h);
      const m = new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(intensity), side: THREE.DoubleSide });
      const mesh = new THREE.Mesh(g, m);
      mesh.position.copy(dir).multiplyScalar(20);
      mesh.lookAt(0, 0, 0);
      scene.add(mesh);
      disposables.push(g, m);
    };
    panel(STUDIO_DIRS.key, 16, 11, 0xfff0e0, 5.0);
    panel(STUDIO_DIRS.rim, 5, 18, 0xcfe0ff, 4.0);
    panel(STUDIO_DIRS.fill, 10, 8, 0xe8e4ff, 1.2);
    panel(new THREE.Vector3(0, 1, 0), 18, 18, 0xffffff, 1.4);
    // weak warm bounce from the floor
    panel(new THREE.Vector3(0.1, -1, 0.3).normalize(), 22, 22, 0xffe6d6, 0.35);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const rt = pmrem.fromScene(scene, 0.03, 0.1, 100);
    pmrem.dispose();
    return rt;
  } catch (e) {
    console.warn('[render] studio environment unavailable:', e);
    return null;
  } finally {
    for (const d of disposables) d.dispose();
  }
}
