// Recorder of the CLEAN PICTURE of a tour (tools/video/README.md): renders the app in simulated time and sends every
// frame to plateserver.py. No text, no voice and no digital zoom in the frames: titles, labels, narration, the slow
// zoom of the held picture and the end-screen tail are added per language by compose.py, so a new text, voice or
// language never needs a new recording.
//
// A plate is a list of segments, one video file each: open (the flight to the first stop), dolly (the approach of a
// tour that opens at its first stop), fly N (the way to stop N), hold N (at stop N), end. What a language changes is
// only how long a segment is shown:
//   hold     normal tours stand still at a stop: recorded until the picture no longer changes, compose.py freezes its
//            last frame for as long as the narrator speaks. In a cinema tour the camera keeps creeping: recorded for
//            the longest narration of all languages, retimed to the length needed.
//   open     filmed «high-speed» (opts.over sub-steps per frame) when the tour opens in slow motion (hookSpeed):
//            compose.py plays it slowly under the opening line and speeds up when that line ends.
//
// How each tour is recorded (cinema, speed, hookSpeed, dolly …) is written in tools/video/tours.json («rec»).
// In a FRESH tab of the dev page (http://localhost:5173/?devtool: without the title screen, which holds the camera),
// once the app has loaded:
//   (new Function(await (await fetch('http://127.0.0.1:5810/plate.js')).text()))();
//   __rec.run(['breath']);                       // not awaited; or __rec.run('all')
//   __rec.run([['breath', { stops: [7, 8] }]]);  // only the ways to stops 7–8 and these stops, put into the plate
//   __rec.run(['eye'], { profile: 'plate-720p30', key: 't' });  // a quick test plate «eye_t»
//   __rec.run([['intestine', { stops: [4, 4], last: 6, key: 't' }]], …);  // cinema: the last 6 s before stop 4, a test
//   __rec.thumb('breath', 8);                    // a clean 3840×2160 picture of stop 8 for the thumbnail
// Progress: __rec.status / __rec.running / __rec.error / __rec.done; the server's GET /status.
// The page is taken over for good (own frame loop, narrator replaced): reload it to use the app again.
(() => {
  const app = window.app;
  if (!app || !app.lod || !app.tours) throw new Error('the app has not loaded yet');
  const S = 'http://127.0.0.1:5810'; // plateserver.py substitutes its own address when it serves this file
  const R = window.__rec = window.__rec || {};
  let FPS = 30, DT = 1000 / FPS, W = 1280, H = 720;
  // milliseconds of simulated time per recorded frame: DT, or DT / over while the opening is filmed high-speed
  R.dt = DT;
  const P = app.tours.player;
  // the cold-open dolly (recordTour): its pose is set right after the player's own update, as the cinema camera's
  // is (the flight model's step must not move it before the frame is drawn); a later run of this script swaps the step
  window.__recDollyStep = () => dollyStep();
  if (!P.__recDolly) {
    const upd = P.update.bind(P);
    P.update = (dt) => { upd(dt); window.__recDollyStep?.(); };
    P.__recDolly = true;
  }

  if (!R.installed) {
    R.installed = true;
    // recording settings: «Среднее» quality; no physiology animation, headlamp on (the app's defaults, as
    // in the published videos — the browser may have others saved); the full LOD walk; a fixed drawing buffer of
    // the profile's size at pixel ratio 1; the LOD sees the profile's lodHeight (720: the geometry of the 720p
    // recordings, only sharper)
    app.setQuality('medium');
    app.state.set('physio', false);
    app.state.set('physioSpeed', 1);
    app.state.set('headlamp', true);
    app.lod.tuning.incremental = false;
    app.resize = () => {
      const r = app.renderer, c = app.camera;
      r.setPixelRatio(1); r.setSize(W, H, false);
      c.userData.viewportHeight = R.lodH || H; c.aspect = W / H; c.updateProjectionMatrix();
    };
    document.querySelector('.hv-hint')?.style.setProperty('display', 'none');
    app.renderer.setAnimationLoop(null);
    R.simNow = performance.now();
    R.q = [];
    R.teleNow = R.simNow; R.hold = false;
    app.controls.teleporter.sched = { raf: (cb) => R.q.push(cb), now: () => R.teleNow };
    // THREE.Timer reports dt = 0 while the document is hidden (the pane can be hidden at any time):
    // feed the frame loop the fixed sim step instead
    app.timer.update = () => app.timer;
    app.timer.getDelta = () => R.dt / 1000;
    // narration: the tour player waits at a stop until this narrator reports the end of the speech; the main loop
    // (atStop) reports it when enough of the stop is recorded
    const N = P.narrator;
    Object.defineProperty(N, 'available', { value: true, configurable: true, writable: true });
    R.speech = null;
    N.speak = (text, onEnd) => {
      N.cancel();
      if (!text || !text.trim()) { onEnd?.(); return; }
      R.speech = { text, onEnd, t0: R.simNow };
    };
    N.cancel = () => { R.speech = null; };
    Object.defineProperty(N, 'speaking', { get: () => !!R.speech, configurable: true });
    app.state.set('narration', true);
    if (!P.voice) P.setVoice(true);
    R.base = document.createElement('canvas');
    R.cv = document.createElement('canvas');
    R.g = R.cv.getContext('2d');
    R.bg = R.base.getContext('2d');
    // a small copy of the frame: is the picture still?
    R.small = document.createElement('canvas'); R.small.width = 240; R.small.height = 135;
    R.sg = R.small.getContext('2d', { willReadFrequently: true });
    R.fadeEl = document.querySelector('.hv-fade');
  }

  // the size, rate and frames of a format profile (GET /profile)
  function setFormat(p, w = p.width, h = p.height, lodH = p.lodHeight || h) {
    W = w; H = h; FPS = p.fps; DT = 1000 / FPS; R.dt = DT;
    R.prof = p; R.lodH = lodH;
    for (const c of [R.base, R.cv]) { c.width = W; c.height = H; }
    app.resize();
  }
  const profile = async (name) => {
    const p = await (await fetch(`${S}/profile?name=${encodeURIComponent(name)}`, { cache: 'no-store' })).json();
    if (p.error) throw new Error(p.error);
    return p;
  };
  if (!R.prof) setFormat({ name: 'plate-720p30', width: 1280, height: 720, fps: 30 });

  const post = async (path, body) => {
    let j;
    for (let i = 0; i < 5 && !j; i++) {
      try { j = await (await fetch(S + path, { method: 'POST', body })).json(); } catch (e) { await new Promise((r) => setTimeout(r, 200)); }
    }
    if (!j || j.error) throw new Error(`${path}: ${j?.error ?? 'no answer from the server'}`);
    return j;
  };
  // the scan skin (the default scan body; ?skin=procedural turns it off, src/render/skin): never record before it is loaded and compiled; a failed
  // load aborts instead of recording the procedural skin (app.skinReady is undefined in older builds: ready)
  const skinGate = async () => {
    for (let i = 0; app.skinReady === false; i++) {
      if (app.skinStatus === 'failed' || i > 900) throw new Error(`scan skin not ready (${app.skinStatus})`);
      R.status = 'waiting for the scan skin';
      await post('/sleep?ms=200', '');
    }
  };
  // one macrotask without a timer (timers of a hidden page are throttled) through ONE reused channel: a new
  // MessageChannel per tick leaves ≈50 B of heap and a native port pair each, and settle() spins ≈190 000 ticks
  // a second — 3 MB a frame at a 300 ms wait, which crashed the tab within 10 s of the cinema camera's approach
  if (!R.chan) {
    R.chan = new MessageChannel(); R.wake = [];
    R.chan.port1.onmessage = () => { const w = R.wake.shift(); if (w) w(); };
  }
  const tick = () => new Promise((res) => { R.wake.push(res); R.chan.port2.postMessage(0); });

  // ── one sim frame ──
  async function frame() {
    // the frame loop never idles, and the browser frees discarded mesh buffers only while the main
    // thread is idle (without this the tab grows past 10 GB and crashes): idle ≈120 ms per 30 frames and at
    // least every 1.5 s of work (slow frames: the cinema camera's continuous approach to the skin replaces
    // meshes far faster than a flight inside — 1.2 GB in 10 s of video and a crash with the per-30 rule
    // alone), longer while the heap is large; waiting on the server (timers of a hidden page are throttled)
    R.k = (R.k || 0) + 1;
    if (R.k % 30 === 0 || performance.now() - (R.idleAt || 0) > 1500) {
      const heap = performance.memory?.usedJSHeapSize || 0;
      await post(`/sleep?ms=${heap > 1.5e9 ? 600 : heap > 0.9e9 ? 300 : 120}`, '');
      R.idleAt = performance.now();
    }
    R.simNow += R.dt;
    if (!R.hold) { R.teleNow += R.dt; const cbs = R.q.splice(0); for (const f of cbs) f(); }
    for (let k = 0; k < 4; k++) await null;
    app.skinDissolveRender = true;
    app['frame'](R.simNow);
    // copy the WebGL image now (the drawing buffer is not preserved across tasks)
    R.bg.drawImage(app.renderer.domElement, 0, 0, W, H);
    // a handover of the scan skin at an opening (ScanSkin.dissolve): the frame drawn again as it was before it,
    // blended over this one and fading out — a dissolve instead of a cut (the app itself swaps in one frame)
    const dis = app.skin?.dissolve;
    if (dis && dis.w > 0) {
      app.renderSkinState(dis.prev);
      R.bg.globalAlpha = dis.w;
      R.bg.drawImage(app.renderer.domElement, 0, 0, W, H);
      R.bg.globalAlpha = 1;
    }
  }

  const fadeNow = () => (R.fadeEl ? parseFloat(R.fadeEl.style.opacity || '0') || 0 : 0);

  // the frame as recorded: the picture and the app's own fade to black (a DOM element) around a teleport
  async function emit() {
    let cv = R.base;
    const fa = fadeNow();
    if (fa > 0.001) {
      cv = R.cv;
      R.g.drawImage(R.base, 0, 0);
      R.g.fillStyle = `rgba(0,0,0,${Math.min(1, fa)})`; R.g.fillRect(0, 0, W, H);
    }
    // exposure: every frame where the lamp's correction moves by > 2 % (a brightness step), with its inputs
    const lm = app.lighting?.meter, corr = lm?.correction, t = ((R.simNow - R.v0) / 1000).toFixed(2);
    if (corr && R.lastCorr && Math.abs(Math.log(corr / R.lastCorr)) > 0.02) {
      log(`EXPOSURE n=${R.n} t=${t} corr=${R.lastCorr.toFixed(3)}->${corr.toFixed(3)} goal=${lm.goal.toFixed(3)} mean=${lm.last?.mean?.toFixed(1)} high=${lm.last?.high?.toFixed(1)} reach=${app.lighting.reachStrength.toFixed(3)}`);
    }
    R.lastCorr = corr;
    if (R.n % 30 === 0) {
      const st = app.lod.stats(), p = app.camera.position, mi = app.renderer.info.memory, v = P.view();
      log(`n=${R.n} t=${t} ${R.segName} heap=${(performance.memory?.usedJSHeapSize / 1e6) | 0} tris=${st.triangles} meshes=${st.meshes} pend=${st.pending} geoms=${mi.geometries} tex=${mi.textures} #${v?.stopNumber} pos=${p.x.toFixed(4)},${p.y.toFixed(4)},${p.z.toFixed(4)} scale=${app.state.effectiveScale}`);
    }
    // toBlob is throttled to ≈1 s in a background pane; toDataURL is synchronous
    await post(`/frame?plate=${R.id}`, cv.toDataURL('image/jpeg', R.prof.jpegQuality ?? 0.95));
    R.n++;
  }
  const log = (s) => { fetch(S + '/log', { method: 'POST', body: `${R.id} ${s}` }).catch(() => {}); };

  // the largest change of a small copy of the frame since the last call (0…255); Infinity on the first call
  function change() {
    const g = R.sg;
    g.drawImage(R.base, 0, 0, 240, 135);
    const d = g.getImageData(0, 0, 240, 135).data, q = R.prevSmall;
    let m = Infinity;
    if (q) { m = 0; for (let i = 0; i < d.length; i++) { const e = Math.abs(d[i] - q[i]); if (e > m) m = e; } }
    R.prevSmall = d;
    return m;
  }

  // let the workers deliver for up to `ms` of real time (no sim time passes)
  async function settle(ms, below = 0) {
    const t0 = performance.now();
    while (performance.now() - t0 < ms && app.lod.stats().pending > below) await tick();
  }
  // between two recorded frames: longer while the observer's size changes fast (the cinema camera's dives: the
  // finer levels must mesh before the frame, there is no fade to hide them behind)
  async function settleFrame() {
    const sc = app.state.effectiveScale, ch = Math.abs(Math.log(sc / (R.lastScale || sc)));
    R.lastScale = sc;
    // under the black of a teleport the new place is built completely, off the record and with the teleport's own
    // clock stopped (R.hold): otherwise it fills in before the viewer's eyes (the cells of the retina came in patches
    // for 15 s: the micro system adds them within a time budget per frame)
    if (P.view()?.phase === 'teleport') {
      await settle(1500);
      const at = app.camera.position.toArray().join();
      if (fadeNow() > 0.98 && at !== R.builtAt) {
        R.hold = true; R.prevSmall = null;
        let i = 0;
        for (let still = 0; i < 900 && still < 45; i++) {
          if (R.abort) throw new Error('aborted');
          await frame(); await settle(60);
          still = change() <= 2 && app.lod.stats().pending === 0 ? still + 1 : 0;
        }
        log(`${R.segName}: the new place built under black in ${i} frames`);
        R.hold = false; R.prevSmall = null; R.builtAt = app.camera.position.toArray().join();
      }
      return;
    }
    // a dissolve of the scan skin (render/skin SKIN_FADE): the chunks the handover uncovered all meshed first
    if (app.skin?.dissolve) { await settle(3000); return; }
    // the camera passed into another cavity: the line-of-sight panorama of the new one first (LodManager.updateSight
    // drops the old one; until the new one lands — after the stale panorama from outside, ≈ 2 s of worker time —
    // the walls in view stay as coarse as without it, then refine at once: coarse seams on the palate for 1.5 s
    // and a jump at 37.6 s of «Путь пищи»). Waiting until the old one and then the new one landed. Only on a change
    // of cavity (requested key ≠ the last panorama's): a panorama dropped for distance inside the same cavity is
    // renewed in the background as usual (waiting for each would stall every long flight for nothing).
    const lod = app.lod;
    if (R.cinema && lod.occ && !lod.sight && lod.occSvc?.busy && lod.losReqKey !== lod.sightKey && lod.debug().hullD < 0) {
      const t0 = performance.now();
      while (performance.now() - t0 < 8000 && !lod.sight && lod.occSvc.busy) await tick();
    }
    // the size's rate per second of sim time, not per frame: at 60 fps the same dive changes it half as much per
    // frame as at 30 fps, so a per-frame threshold (0.004) gave the 60 fps take a shorter settle on dives than the
    // 30 fps one (the stomach-fold cracks at 242 s of «Путь пищи» were the body layer's over-thickening at coarse
    // levels, fixed in the mesher: XSub.rs; this threshold only evens the settle out between the profiles)
    await settle(R.cinema && ch / (R.dt / 1000) > 0.12 ? 250 : (R.settleMs ?? 60));
  }

  // start a tour off the record: the opening teleport, then (fromStop > 1) a jump to that stop
  async function startTour(id, tour, opts, fromStop) {
    P.setSpeed(opts.speed ?? 1);
    P.dwellScale = 1;
    P.cinema = !!opts.cinema;
    if (opts.def) { app.controls.unlock(); P.start(opts.def); } else app.ui.actions.startTour(id);
    // a cinema take must be flown by the video camera: the player falls back to the normal flight silently
    // (a console warning) when the track cannot be planned
    if (opts.cinema && !P.cinemaActive) throw new Error(`«${id}»: cinema requested but not engaged (${P.cinemaFailure ?? 'the tour did not start'})`);
    let guard = 0;
    while (P.view() && P.view().phase === 'teleport' && guard++ < 3000) { if (R.abort) throw new Error('aborted'); await frame(); await settle(30); }
    // skip stops: at a stop leave it at once; while flying jump (teleport) to the next stop, then let the pilot
    // arrive there (≈ 1 s) before the next jump — jumping again at once teleports to the same stop for ever
    guard = 0;
    let lastJump = -Infinity;
    while (fromStop > 1 && guard++ < 20000) {
      const v = P.view();
      if (!v) break;
      if (v.phase === 'stop' && v.stopNumber >= fromStop) break;
      if (!app.controls.teleporter.busy && v.stopNumber < fromStop) {
        if (v.phase === 'stop') P.next();
        else if (v.phase === 'fly' && R.k - lastJump > 3 * FPS) { P.next(); lastJump = R.k; }
      }
      if (R.abort) throw new Error('aborted');
      await frame(); await settle(20);
    }
  }

  /**
   * The opening of a tour that starts at its first stop (no flight leads to it: «Слух», «Глаз», «Венечные артерии»):
   * the camera starts `dolly` × farther from the view's look point and moves in to the stop's pose in `dollyS`
   * seconds, easing to a halt, instead of ≈ 20 s of a still close-up. The pose is the stop's own but for the
   * position (view, roll and size kept); dollyStep sets it every frame until it arrives.
   */
  function dollyStart(opts, first) {
    R.dolly = null;
    const k = opts.dolly ?? 1.8;
    const leg = P.route?.legs?.[0], v = P.view();
    if (!(k > 1) || first > 1 || opts.cinema || leg?.kind !== 'view' || v?.phase !== 'stop') return;
    const m = app.controls.model, p1 = m.restPos(), L = leg.poi.look;
    const p0 = [0, 1, 2].map((i) => L[i] + k * (p1[i] - L[i]));
    R.dolly = { p0, p1: [p1[0], p1[1], p1[2]], yaw: m.yaw, pitch: m.pitch, roll: m.roll, scale: m.scale, t0: null, dur: (opts.dollyS ?? 14) * 1000, pow: opts.dollyPow ?? 3 };
    dollyStep();
  }

  function dollyStep() {
    const D = R.dolly;
    if (!D) return;
    const u = D.t0 === null ? 0 : Math.min(1, (R.simNow - D.t0) / D.dur);
    // already moving on the first frame (a cold open), easing out: most of the way under the opening line
    const w = 1 - (1 - u) ** D.pow;
    const p = [0, 1, 2].map((i) => D.p0[i] + w * (D.p1[i] - D.p0[i]));
    app.controls.rig(p, D.yaw, D.pitch, D.roll, D.scale);
    if (u >= 1) R.dolly = null;
  }

  // the segment the frame just drawn belongs to
  function segment() {
    const v = P.view();
    if (!P.active || !v || v.phase === 'done') return { kind: 'end', stop: 0 };
    if (v.phase === 'stop') return { kind: R.dolly ? 'dolly' : 'hold', stop: v.stopNumber };
    return { kind: v.stopNumber === 1 ? 'open' : 'fly', stop: v.stopNumber };
  }

  /**
   * At a stop: reports the end of the speech (the tour then leaves) once enough is recorded. A cinema tour holds for
   * the longest narration of the stop in all languages; elsewhere until the picture has stood still for `STILL`
   * frames with nothing left to mesh, at most 10 s.
   */
  const STILL = 24;
  const BLACK_S = 0.3;
  async function atStop(stop) {
    const sp = R.speech, t = sp ? (R.simNow - sp.t0) / 1000 : 0;
    if (!sp) return;
    let done;
    if (R.cinema) done = t >= R.holdS(stop, sp.text);
    else {
      R.still = change() <= 2 ? R.still + 1 : 0;
      if (R.still === 8 && app.lod.stats().pending > 0) await settle(6000);
      done = R.still >= STILL || t > 10;
      if (t > 10) log(`the picture at stop ${stop} never stood still`);
    }
    if (done) { R.speech = null; sp.onEnd?.(); }
  }

  async function recordTour(id, file, opts) {
    const tour = (await import('/src/data/tours.ts')).TOURS.find((t) => t.id === id);
    if (!tour) throw new Error(`no tour «${id}» in src/data/tours.ts`);
    // stops [a, b]: replace the ways to these stops and the stops themselves in a plate that exists; the tour then
    // starts at the stop before a, off the record
    const [a, b] = opts.stops ?? [1, Infinity];
    const over = a <= 1 ? opts.over ?? 1 : 1;
    R.id = opts.key ? `${id}_${opts.key}` : id; R.n = 0; R.speech = null; R.cinema = !!opts.cinema; R.lastScale = 0;
    R.dolly = null; R.dt = DT; R.lastCorr = 0; R.still = 0; R.hold = false; R.builtAt = ''; R.prevSmall = null; R.segName = '-';
    R.status = `${id}: warm-up`;
    // cinema tours hold for the longest narration of the stop: the other languages by its number, Russian by its text
    const vk = (await import('/src/tours/voicekey.ts')).voiceKey, ru = (await import('/src/data/voice.json')).default.items;
    const other = await (await fetch(`${S}/durations?tour=${id}`, { cache: 'no-store' })).json();
    R.holdS = (stop, text) => Math.max(other[stop] ?? 0, ru[vk(text)]?.[1] ?? 0, 4) + 0.3;
    await startTour(id, tour, opts, a <= 1 ? 1 : a - 1);
    dollyStart(opts, a);
    P.dwellScale = R.cinema ? 1 : 0.02;
    // pause and let the first view mesh fully
    P.togglePause();
    R.speech = null;
    // (quality «high» at 1440p queues ≈ 3000 chunks: 400 rounds left 1900 of them, with ragged holes in the first second)
    for (let i = 0; i < 2000; i++) { await frame(); await settle(60); if (R.abort) throw new Error('aborted'); if (i > 15 && app.lod.stats().pending < 3) break; }
    log(`warm-up done, pending ${app.lod.stats().pending}`);
    await post(`/begin?plate=${R.id}&profile=${R.prof.name}${opts.stops && !opts.key ? '&patch=1' : ''}`, '');
    // the tour runs from the first frame; a stop the tour starts at is read again (pausing cancelled it)
    P.togglePause();
    if (P.view()?.phase === 'stop') P.setVoice(true);
    // a look at the end of a long flight (a test: opts.key): only its last opts.last seconds
    let skip = opts.last && opts.key && opts.cinema ? opts.last : 0;
    R.v0 = R.simNow + DT;
    if (R.dolly) R.dolly.t0 = R.v0;
    const segs = [];
    let cur = null, recording = a <= 1, black = 0;
    // sub-steps of the opening last for `slowS` seconds of flight: the longest opening line at hookSpeed, and the ramp
    const slowMs = (opts.over > 1 ? (opts.hookSpeed ?? 1) * 14 + 1.5 : 0) * 1000;
    const max = opts.maxFrames ?? Infinity;
    for (let n = 0; n < max; n++) {
      if (R.abort) throw new Error('aborted');
      // the size of the step is chosen before the frame: high-speed only while flying to the first stop
      const open = !cur || cur.kind === 'open';
      R.dt = over > 1 && recording && open && R.simNow - R.v0 < slowMs ? DT / over : DT;
      const mv = skip && P.view()?.stopNumber === a && P.cine?.move;
      if (mv) {
        skip = 0;
        const c = P.cine, to = mv.T - opts.last * (opts.speed ?? 1);
        // flown, not jumped over: the roll at the arrival is planned for the whole flight (CinemaPilot.arrivalRoll)
        c.paused = false; // still set from the warm-up when the first flight is the one looked at
        while (c.move === mv && c.tau < to) c.update(1 / 60);
        // the frames that mesh the place would level the picture further: the pilot's state is put back after them
        const keep = { ...c };
        for (let i = 0; i < 400; i++) { c.rate = 0; await frame(); await settle(60); if (i > 30 && app.lod.stats().pending < 3) break; }
        Object.assign(c, keep); R.lastScale = 0;
      }
      await frame(); await settleFrame();
      const s = segment();
      if (!recording && s.stop === a && s.kind === 'fly' && !skip) recording = true;
      // the black of a teleport is shown for BLACK_S at most: the new place is ready by then, but the app may wait for
      // it up to 1.5 s more
      black = s.kind === 'fly' && fadeNow() > 0.999 ? black + 1 : 0;
      if (black > BLACK_S * FPS) continue;
      // (a cinema tour coasts on for a moment after its last stop and calls that a flight to the same stop)
      const coast = cur?.kind === 'hold' && s.kind === 'fly' && s.stop === cur.stop;
      if (s.kind === 'end' || coast || (recording && s.stop > b)) break;
      if (recording) {
        if (!cur || cur.kind !== s.kind || cur.stop !== s.stop) {
          cur = { kind: s.kind, stop: s.stop, frames: 0, runs: [], title: P.view()?.stop?.title };
          segs.push(cur);
          R.segName = `${String(s.stop).padStart(2, '0')}_${s.kind}`;
          cur.file = `${R.segName}.mp4`;
          await post(`/seg?plate=${R.id}&name=${R.segName}`, '');
          R.still = 0; R.prevSmall = null;
        }
        await emit();
        cur.frames++;
        const k = Math.round(DT / R.dt), r = cur.runs[cur.runs.length - 1];
        if (r && r[1] === k) r[0]++; else cur.runs.push([1, k]);
      }
      if (s.kind === 'hold') await atStop(s.stop);
      R.status = `${id}: frame ${R.n}, ${R.segName}, stop ${s.stop}/${P.view()?.stopCount}`;
    }
    const stopCount = P.view()?.stopCount ?? P.route?.stops.length;
    P.stopTour();
    const st = P.stats || {};
    R.dt = DT;
    await post(`/end?plate=${R.id}`, JSON.stringify({
      id, file, profile: R.prof.name, width: W, height: H, fps: FPS, cinema: R.cinema, stopCount, rescues: st.rescues,
      hookSpeed: opts.hookSpeed ?? 1, speed: opts.speed ?? 1, stops: opts.stops ?? null, segments: segs,
    }));
    return R.n;
  }

  // record the plates of tours one after another. list: 'all' (tools/video/tours.json, in order), tour ids, or jobs
  // [id, opts]. Options: the tour's own («rec» in tours.json), then opts of the run, then of the job. «profile» and
  // «quality» belong to the run. opts.key names a test plate (<id>_<key>).
  R.run = async (list = 'all', opts = {}) => {
    if (R.running) return 'already running';
    R.done = []; R.error = null; R.abort = false; R.running = true; R.status = 'starting';
    try {
      const names = await (await fetch(S + '/tours.json', { cache: 'no-store' })).json();
      const by = Object.fromEntries(names.map((t) => [t.id, t]));
      setFormat(await profile(opts.profile || 'plate-1440p60'));
      // the app's quality preset (src/app/state.ts QUALITY)
      app.setQuality(opts.quality || 'high');
      const jobs = (list === 'all' ? names.map((t) => t.id) : list).map((x) => {
        const [id, own] = Array.isArray(x) ? x : [x];
        if (!by[id]) throw new Error(`unknown tour «${id}» (tools/video/tours.json)`);
        return { id, file: by[id].file, opts: { ...by[id].rec, ...opts, ...own } };
      });
      await skinGate();
      const fail = async (e) => { R.error = String(e && e.stack || e); await post(`/fail?plate=${R.id}`, R.error).catch(() => {}); };
      for (const j of jobs) {
        const t0 = performance.now();
        // one failed tour does not stop the others
        try {
          const n = await recordTour(j.id, j.file, j.opts);
          R.done.push({ id: j.id, frames: n, minutes: +((performance.now() - t0) / 60000).toFixed(1) });
        } catch (e) { if (R.abort) throw e; await fail(e); P.stopTour(); R.dt = DT; R.hold = false; }
      }
    } catch (e) { R.error = String(e && e.stack || e); post(`/fail?plate=${R.id}`, R.error).catch(() => {}); }
    R.running = false;
    R.status = R.error ? 'failed' : 'finished';
  };

  // a clean picture for the thumbnail: the view at `stop` of tour `id` rendered at w×h (default 3840×2160)
  // → OUT/<file>.thumb.png; the words are drawn by thumbart.swift
  R.thumb = async (id, stop = 1, opts = {}) => {
    if (R.running) return 'already running';
    R.running = true; R.error = null; R.abort = false; R.status = `${id}: thumbnail`;
    const prev = R.prof;
    let out = null;
    try {
      const names = await (await fetch(S + '/tours.json', { cache: 'no-store' })).json();
      const t = names.find((x) => x.id === id);
      if (!t) throw new Error(`unknown tour «${id}»`);
      const tour = (await import('/src/data/tours.ts')).TOURS.find((x) => x.id === id);
      const p = await profile(opts.profile || 'plate-1440p60');
      await skinGate();
      // reach the stop at a small size (a 4K frame takes ≈ 0.5 s), then render w×h with the LOD at the profile's
      // height (the video's geometry, only sharper)
      const lodH = opts.lodH || p.lodHeight || 2160;
      setFormat(p, 1280, 720, lodH);
      R.speech = null; R.v0 = R.simNow;
      await startTour(id, tour, {}, stop);
      P.togglePause();
      setFormat(p, opts.w || 3840, opts.h || 2160, lodH);
      for (let i = 0; i < 900; i++) { await frame(); await settle(80); if (i > 30 && app.lod.stats().pending < 3) break; }
      for (let i = 0; i < 3; i++) await frame();
      out = await post(`/thumb?file=${t.file}`, R.base.toDataURL('image/png'));
      P.stopTour();
    } catch (e) { R.error = String(e && e.stack || e); }
    if (prev) setFormat(prev);
    R.running = false;
    R.status = R.error ? 'failed' : 'thumbnail done';
    return out;
  };
  return 'rec ok';
})();
