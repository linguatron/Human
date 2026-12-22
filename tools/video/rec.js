// Tour video recorder (tools/video/README.md): renders the app in simulated time at the size and frame rate of a
// format profile (tools/video/profile.json, default rec-720p30) with the app's recorded narration (public/voice
// via src/data/voice.json) and burned-in overlays (tools/video/layout.js, inlined by recserver.py); every frame
// goes to the recording server (recserver.py), which encodes the video.
//
// The video: a cold open — the tour runs from the first frame, its title over the flight for a few seconds, the
// opening line (the tour's hook) read meanwhile; at every stop a short label of the structure while the narrator
// speaks and a slow zoom while the camera holds; «N / M» progress; after the last stop the closing line (outro)
// and a darkened end-screen tail of profile.tailS seconds without text, fading to black.
// opts.cinema: the whole tour as ONE continuous camera move (src/tours/cinema.ts, TourPlayer.cinema): from the
// tour's establishing shot (TourDef.opening) through every stop with no fade or cut; the camera itself pushes in
// while holding (no digital zoom) and the opening line plays over the flight at its own speed (hookSpeed 1).
//
// In a FRESH tab of the dev page (http://localhost:5173), once the app has loaded:
//   (new Function(await (await fetch('http://127.0.0.1:5810/rec.js')).text()))();
//   __rec.run(['breath'], { profile: 'yt-v2-1440p60' });   // not awaited; or __rec.run('all')
//   __rec.thumb('breath', 8, { text: 'Путь\nвдоха' });      // a 3840×2160 thumbnail at stop 8 (after run)
// Progress: __rec.status / __rec.running / __rec.error / __rec.done; the server's GET /status.
// The page is taken over for good (own frame loop, narrator replaced): reload it to use the app again.
(() => {
  const app = window.app;
  if (!app || !app.lod || !app.tours) throw new Error('the app has not loaded yet');
  const S = 'http://127.0.0.1:5810'; // recserver.py substitutes its own address when it serves this file
  const R = window.__rec = window.__rec || {};
  /*LAYOUT*/
  let FPS = 30, DT = 1000 / FPS, W = 1280, H = 720, L = layout(W, H);
  R.FPS = FPS;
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
    app.controls.teleporter.sched = { raf: (cb) => R.q.push(cb), now: () => R.simNow };
    // THREE.Timer reports dt = 0 while the document is hidden (the pane can be hidden at any time):
    // feed the frame loop the fixed sim step instead
    app.timer.update = () => app.timer;
    app.timer.getDelta = () => DT / 1000;
    // narration: the tour player speaks through this narrator; we synthesise the audio offline instead
    const N = P.narrator;
    Object.defineProperty(N, 'available', { value: true, configurable: true, writable: true });
    R.speech = null;
    N.speak = (text, onEnd) => {
      N.cancel();
      if (!text || !text.trim()) { onEnd?.(); return; }
      R.speech = { text, onEnd, t0: R.simNow, endAt: Infinity, pending: true };
    };
    N.cancel = () => { if (R.speech) R.speech.cancelled = true; R.speech = null; };
    Object.defineProperty(N, 'speaking', { get: () => !!R.speech, configurable: true });
    app.state.set('narration', true);
    if (!P.voice) P.setVoice(true);
    R.base = document.createElement('canvas');
    R.cv = document.createElement('canvas');
    R.g = R.cv.getContext('2d');
    R.bg = R.base.getContext('2d');
    R.fadeEl = document.querySelector('.hv-fade');
  }

  // the size, rate and frames of a format profile (GET /profile)
  function setFormat(p, w = p.width, h = p.height, lodH = p.lodHeight || h) {
    W = w; H = h; FPS = p.fps; DT = 1000 / FPS; L = layout(W, H);
    R.FPS = FPS; R.prof = p; R.lodH = lodH;
    for (const c of [R.base, R.cv]) { c.width = W; c.height = H; }
    R.g.imageSmoothingEnabled = true; R.g.imageSmoothingQuality = 'high';
    app.resize();
  }
  const profile = async (name) => {
    const p = await (await fetch(`${S}/profile?name=${encodeURIComponent(name)}`, { cache: 'no-store' })).json();
    if (p.error) throw new Error(p.error);
    return p;
  };
  if (!R.prof) setFormat({ name: 'rec-720p30', width: 1280, height: 720, fps: 30 });

  const post = async (path, body) => {
    for (let i = 0; i < 5; i++) {
      try { const r = await fetch(S + path, { method: 'POST', body }); return await r.json(); } catch (e) { await new Promise((r) => setTimeout(r, 200)); }
    }
    throw new Error('post failed ' + path);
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
  // the recording of a text (the same key and manifest the app's narrator uses)
  const clip = (text) => {
    const it = R.voice.items[R.vk(text)];
    if (!it) throw new Error('no recording: ' + text.slice(0, 80));
    return it[0];
  };
  // one macrotask without a timer (timers of a hidden page are throttled) through ONE reused channel: a new
  // MessageChannel per tick leaves ≈50 B of heap and a native port pair each, and settle() spins ≈190 000 ticks
  // a second — 3 MB a frame at a 300 ms wait, which crashed the tab within 10 s of the cinema camera's approach
  if (!R.chan) {
    R.chan = new MessageChannel(); R.wake = [];
    R.chan.port1.onmessage = () => { const w = R.wake.shift(); if (w) w(); };
  }
  const tick = () => new Promise((res) => { R.wake.push(res); R.chan.port2.postMessage(0); });

  // ── drawing helpers (sizes: layout.js, shares of H) ──
  const font = (w, px) => `${w} ${Math.round(px)}px ${L.font}`;
  function wrap(g, text, maxW) {
    const words = text.split(/\s+/); const lines = []; let line = '';
    for (const w of words) {
      const t = line ? line + ' ' + w : w;
      if (g.measureText(t).width > maxW && line) { lines.push(line); line = w; } else line = t;
    }
    if (line) lines.push(line);
    return lines;
  }
  function roundRect(g, x, y, w, h, r) {
    g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
    g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
  }
  // a dark rounded plate under text; its box widens R.extent (checked against the safe area in qc.py)
  function plate(g, x, y, w, h, r, alpha) {
    roundRect(g, x, y, w, h, r); g.fillStyle = `rgba(14,17,23,${alpha})`; g.fill();
    const e = R.extent;
    if (e) { e.x0 = Math.min(e.x0, x); e.y0 = Math.min(e.y0, y); e.x1 = Math.max(e.x1, x + w); e.y1 = Math.max(e.y1, y + h); }
  }
  // cold open: kicker + the tour's title, top third, a plate under the text only
  function titleOverlay(g, kicker, title, a) {
    if (a <= 0.01) return;
    const T = L.title;
    g.save(); g.globalAlpha = a; g.textAlign = 'center';
    g.font = font(700, T.size);
    const lines = wrap(g, title, T.maxW - 2 * T.pad);
    let tw = Math.max(...lines.map((l) => g.measureText(l).width));
    g.font = font(700, T.kicker); tw = Math.max(tw, g.measureText(kicker).width);
    const lh = T.size * 1.15, w = tw + 2 * T.pad, h = 2 * T.pad + T.kicker + T.gap + lines.length * lh, x = (W - w) / 2, y = T.top;
    plate(g, x, y, w, h, T.radius, 0.55);
    g.fillStyle = '#ff8a7a'; g.fillText(kicker, W / 2, y + T.pad + T.kicker * 0.85);
    g.fillStyle = '#ffffff'; g.font = font(700, T.size);
    lines.forEach((l, i) => g.fillText(l, W / 2, y + T.pad + T.kicker + T.gap + T.size * 0.88 + i * lh));
    g.restore();
  }
  // the structure the narrator is on: one short label
  function label(g, text, a) {
    if (a <= 0.01 || !text) return;
    const T = L.label;
    // too long: the explanation in brackets goes first («Пилорическая (привратниковая) часть желудка»), then a cut
    let s = text.length > T.maxChars ? text.replace(/\s*\([^)]*\)/g, '') : text;
    if (s.length > T.maxChars) s = s.slice(0, T.maxChars - 1).trimEnd() + '…';
    g.save(); g.globalAlpha = a; g.textAlign = 'left'; g.font = font(700, T.size);
    const w = Math.min(T.maxW, g.measureText(s).width + 2 * T.pad), h = T.size * 1.2 + 2 * T.pad, x = T.x, y = T.top;
    plate(g, x, y, w, h, T.radius, 0.62);
    g.fillStyle = '#ffffff'; g.fillText(s, x + T.pad, y + T.pad + T.size * 0.95, T.maxW - 2 * T.pad);
    g.restore();
  }
  // «N / M»
  function progress(g, n, m, a) {
    if (a <= 0.01 || !m) return;
    const T = L.progress, s = `${n} / ${m}`;
    g.save(); g.globalAlpha = a; g.textAlign = 'left'; g.font = font(700, T.size);
    const w = g.measureText(s).width + 2 * T.pad, h = T.size * 1.15 + 2 * T.pad;
    plate(g, T.x, T.y, w, h, T.radius, 0.55);
    g.fillStyle = '#ffffff'; g.fillText(s, T.x + T.pad, T.y + T.pad + T.size * 0.92);
    g.restore();
  }
  // thumbnail art: a dark gradient on the left, «ЭКСКУРСИЯ N» and 1–3 big words (top left: YouTube puts the
  // duration in the bottom right corner)
  function thumbArt(g, text, num) {
    const grd = g.createLinearGradient(0, 0, 0.7 * W, 0);
    grd.addColorStop(0, 'rgba(8,10,14,0.82)'); grd.addColorStop(0.6, 'rgba(8,10,14,0.35)'); grd.addColorStop(1, 'rgba(8,10,14,0)');
    g.fillStyle = grd; g.fillRect(0, 0, W, H);
    const x = 0.06 * W;
    g.save(); g.textAlign = 'left'; g.shadowColor = 'rgba(0,0,0,0.6)'; g.shadowBlur = 0.02 * H;
    g.fillStyle = '#ff8a7a'; g.font = font(700, 0.065 * H); g.fillText(`ЭКСКУРСИЯ ${num}`, x, 0.24 * H);
    g.fillStyle = '#ffffff'; g.font = font(700, 0.17 * H);
    String(text).split('\n').forEach((l, i) => g.fillText(l, x, 0.24 * H + 0.04 * H + (i + 1) * 0.18 * H));
    g.restore();
  }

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
    R.simNow += DT;
    const cbs = R.q.splice(0); for (const f of cbs) f();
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
    // narration requested by a stop: synthesise it (blocks the sim clock, not the video timeline); held while the
    // opening line plays (the tour may reach its first stop before that line ends)
    if (R.speech && R.speech.pending && R.v0 !== undefined && R.simNow >= (R.holdSpeechUntil || 0)) {
      const sp = R.speech; sp.pending = false;
      if (sp.t0 < (R.holdSpeechUntil || 0)) sp.t0 = R.simNow;
      const v = P.view(), st = v && v.stop;
      const q = st ? `&kind=stop&stop=${v.stopNumber + R.off}&title=${encodeURIComponent(st.title)}` : '';
      const j = await post(`/tts?tour=${R.id}&t=${(sp.t0 - R.v0).toFixed(1)}&file=${clip(sp.text)}${q}`, sp.text);
      if (!(j.dur > 0)) throw new Error('tts: ' + JSON.stringify(j));
      sp.dur = j.dur; sp.endAt = sp.t0 + j.dur * 1000 + 300;
      R.cap = { title: st ? st.title : '', from: sp.t0, to: sp.endAt + 1200 };
    }
    if (R.speech && !R.speech.pending && R.simNow >= R.speech.endAt) { const sp = R.speech; R.speech = null; sp.onEnd?.(); }
  }

  async function emit() {
    const g = R.g, t = R.simNow, v = P.view();
    // slow zoom while the camera holds (a stop, the closing line, the tail): eased both ways
    const dt = DT / 1000, Z = L.hold;
    const holding = !R.cinema && !R.dolly && (!!R.tail || R.outroOn || (v && (v.phase === 'stop' || v.phase === 'done')));
    R.zoomT = holding ? Math.min(Z.zoom, R.zoomT + (Z.zoom / Z.zoomS) * dt) : 0;
    R.zoom += (R.zoomT - R.zoom) * (1 - Math.exp(-dt / Z.easeS));
    const z = 1 + R.zoom, sw = W / z, sh = H / z;
    g.drawImage(R.base, (W - sw) / 2, (H - sh) / 2, sw, sh, 0, 0, W, H);
    // the app's fade overlay (DOM) — reproduce it on the frame
    const fa = R.fadeEl ? parseFloat(R.fadeEl.style.opacity || '0') || 0 : 0;
    if (fa > 0.001) { g.fillStyle = `rgba(0,0,0,${Math.min(1, fa)})`; g.fillRect(0, 0, W, H); }
    if (R.tail) {
      const a = Math.min(L.tail.dim, (L.tail.dim * (t - R.tail.from)) / 800);
      const f = Math.max(0, 1 - (R.tail.to - t) / ((R.prof.fadeOutS ?? 1.5) * 1000));
      g.fillStyle = `rgba(0,0,0,${Math.min(1, a + f * (1 - a))})`; g.fillRect(0, 0, W, H);
    } else {
      const [w0, w1] = R.titleWin;
      if (t > w1 && !R.outroOn && v) progress(g, v.stopNumber + R.off, R.total || v.stopCount, Math.min(1, (t - w1) / 400));
      if (R.cap) {
        const a = Math.min(1, (t - R.cap.from) / 300, (R.cap.to - t) / 400);
        if (t > R.cap.to) R.cap = null; else label(g, R.cap.title, a);
      }
      if (t < w1 + 1) titleOverlay(g, R.kicker, R.tour.title, Math.min(1, (t - w0) / 400, (w1 - t) / 500));
    }
    // exposure: every frame where the lamp's correction moves by > 2 % (a brightness step), with its inputs
    const lm = app.lighting?.meter, corr = lm?.correction, rs = app.lighting?.reachStrength ?? 0;
    if (corr && R.lastCorr && (Math.abs(Math.log(corr / R.lastCorr)) > 0.02 || Math.abs(rs - (R.lastReach ?? rs)) > 0.01)) {
      fetch(S + '/log', { method: 'POST', body: `${R.id} EXPOSURE n=${R.n} t=${((R.simNow - (R.v0 ?? R.simNow)) / 1000).toFixed(2)} corr=${R.lastCorr.toFixed(3)}->${corr.toFixed(3)} goal=${lm.goal.toFixed(3)} mean=${lm.last?.mean?.toFixed(1)} high=${lm.last?.high?.toFixed(1)} reach=${app.lighting.reachStrength.toFixed(3)}` }).catch(() => {});
    }
    R.lastCorr = corr; R.lastReach = rs;
    if (R.n % 30 === 0) {
      const st = app.lod.stats(), p = app.camera.position, mi = app.renderer.info.memory;
      fetch(S + '/log', { method: 'POST', body: `${R.id} n=${R.n} t=${((R.simNow - (R.v0 ?? R.simNow)) / 1000).toFixed(1)} #${v?.stopNumber} ${v?.phase} heap=${(performance.memory?.usedJSHeapSize / 1e6) | 0} tris=${st.triangles} meshes=${st.meshes} pend=${st.pending} geoms=${mi.geometries} tex=${mi.textures} pos=${p.x.toFixed(4)},${p.y.toFixed(4)},${p.z.toFixed(4)} scale=${app.state.effectiveScale}` }).catch(() => {});
    }
    // toBlob is throttled to ≈1 s in a background pane; toDataURL is synchronous
    const png = R.prof.frameFormat === 'png';
    await post(`/frame?tour=${R.id}&n=${R.n++}&ext=${png ? 'png' : 'jpg'}`, R.cv.toDataURL(png ? 'image/png' : 'image/jpeg', R.prof.jpegQuality ?? 0.9));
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
    // a teleport stays black until the new place is meshed: give the workers real time, not black frames
    // (≈ 1 s of black at quality «high» otherwise)
    if (P.view()?.phase === 'teleport') { await settle(1500); return; }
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
    await settle(R.cinema && ch / (DT / 1000) > 0.12 ? 250 : (R.settleMs ?? 60));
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
   * Cold open over a view stop (no flight leads to the first stop: «Слух», «Глаз»): the take opens with the camera
   * `dolly` × farther from the view's look point and moves in to the stop's pose while the opening line plays,
   * easing to a halt during the first stop's narration — instead of ≈ 20 s of a still close-up. The pose is the
   * stop's own but for the position (view, roll and size kept); dollyStep sets it every frame until it arrives.
   */
  function dollyStart(tour, opts, fromStop) {
    R.dolly = null;
    const k = opts.dolly ?? (tour.hook ? 1.8 : 0);
    const leg = P.route?.legs?.[0], v = P.view();
    if (!(k > 1) || fromStop > 1 || opts.noIntro || opts.cinema || leg?.kind !== 'view' || v?.phase !== 'stop') return;
    const m = app.controls.model, p1 = m.restPos(), L = leg.poi.look;
    const p0 = [0, 1, 2].map((i) => L[i] + k * (p1[i] - L[i]));
    R.dolly = { p0, p1: [p1[0], p1[1], p1[2]], yaw: m.yaw, pitch: m.pitch, roll: m.roll, scale: m.scale, t0: null, dur: 0, pow: opts.dollyPow ?? 3 };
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

  async function recordTour(id, file, opts) {
    const tour = opts.def || (await import('/src/data/tours.ts')).TOURS.find((t) => t.id === id);
    if (!tour) throw new Error(`no tour «${id}» in src/data/tours.ts`);
    R.off = opts.stopOffset || 0; R.total = opts.stopTotal || 0;
    R.tour = tour; R.id = opts.key ?? id; R.n = 0; R.cap = null; R.speech = null; R.v0 = undefined;
    R.tail = null; R.outroOn = false; R.zoom = 0; R.zoomT = 0; R.holdSpeechUntil = 0; R.titleWin = [-1, -1]; R.restoreSpeed = undefined;
    R.cinema = !!opts.cinema; R.lastScale = 0; R.dolly = null;
    R.extent = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
    R.kicker = `ПУТЕШЕСТВИЕ ПО ТЕЛУ ЧЕЛОВЕКА · ЭКСКУРСИЯ ${R.num?.[id] ?? ''}`.trim();
    await post(`/begin?tour=${R.id}`, '');
    R.status = `${id}: warm-up`;
    const fromStop = opts.fromStop ?? 1, toStop = opts.toStop ?? Infinity;
    await startTour(id, tour, opts, fromStop);
    dollyStart(tour, opts, fromStop);
    // pause and let the first view mesh fully
    P.togglePause();
    R.speech = null;
    // (quality «high» at 1440p queues ≈ 3000 chunks: 400 rounds left 1900 of them, with ragged holes in the first second)
    for (let i = 0; i < 2000; i++) { await frame(); await settle(60); if (i > 15 && app.lod.stats().pending < 3) break; }
    fetch(S + '/log', { method: 'POST', body: `${R.id} warm-up done, pending ${app.lod.stats().pending}` }).catch(() => {});
    R.v0 = R.simNow + DT;
    // cold open: the tour runs from the first frame; a stop the tour starts at is read again (pausing cancelled it)
    P.togglePause();
    if (P.view() && P.view().phase === 'stop') P.setVoice(true);
    if (fromStop <= 1 && !opts.noIntro) {
      const text = tour.hook || `${tour.title}. ${tour.intro}`;
      const j = await post(`/tts?tour=${R.id}&t=0&kind=${tour.hook ? 'hook' : 'intro'}&file=${clip(text)}`, text);
      if (!(j.dur > 0)) throw new Error('tts: ' + JSON.stringify(j));
      R.holdSpeechUntil = R.v0 + j.dur * 1000 + 400;
      if (R.dolly) { R.dolly.t0 = R.v0; R.dolly.dur = j.dur * 1000 + (opts.dollyHoldS ?? 6) * 1000; }
      const [a, b] = R.prof.titleOverlay || [1.0, 4.0];
      R.titleWin = [R.v0 + a * 1000, R.v0 + b * 1000];
      // fly slower under the opening line, so that it plays over the flight rather than over a stop (the cinema
      // camera's establishing flight is long enough as it is)
      P.setSpeed((opts.speed ?? 1) * (opts.hookSpeed ?? (opts.cinema ? 1 : 0.5)));
      R.restoreSpeed = opts.speed ?? 1;
    }
    // the tour itself
    let n = 0;
    while (P.active && P.view() && P.view().phase !== 'done' && n++ < (opts.maxFrames ?? R.FPS * 60 * 12)) {
      const vv = P.view();
      if (vv.stopNumber > toStop && vv.phase === 'fly') { if (!R.segEnd) R.segEnd = R.simNow + 1500; if (R.simNow >= R.segEnd) break; }
      if (R.abort) throw new Error('aborted');
      if (R.restoreSpeed !== undefined && R.simNow >= R.holdSpeechUntil) { P.setSpeed(R.restoreSpeed); R.restoreSpeed = undefined; }
      await frame(); await settleFrame(); await emit();
      R.status = `${id}: frame ${R.n}, phase ${P.view()?.phase}, stop ${P.view()?.stopNumber}/${P.view()?.stopCount}`;
    }
    R.segEnd = 0;
    const last = !opts.noOutro && !(P.view() && P.view().phase !== 'done' && P.view().stopNumber > toStop);
    if (last) {
      // the closing line over the held last view, then the end-screen tail (no text, darkened, fade to black)
      R.cap = null; R.outroOn = true;
      // the finished tour let go of the camera: hold it as it is (else its roll eases to level, its size adapts)
      if (!app.controls.pilot) app.controls.pilot = { drive: (_dt, model, input) => { const w = input.world ?? (input.world = [0, 0, 0]); w[0] = w[1] = w[2] = 0; return model.scale; } };
      const run = async (until, what) => {
        while (R.simNow < until) { if (R.abort) throw new Error('aborted'); await frame(); await settleFrame(); await emit(); R.status = `${id}: ${what} ${R.n}`; }
      };
      if (tour.outro) {
        await run(R.simNow + 400, 'outro');
        const j = await post(`/tts?tour=${R.id}&t=${(R.simNow - R.v0).toFixed(1)}&kind=outro&file=${clip(tour.outro)}`, tour.outro);
        if (!(j.dur > 0)) throw new Error('tts: ' + JSON.stringify(j));
        await run(R.simNow + j.dur * 1000 + 600, 'outro');
      }
      R.tail = { from: R.simNow, to: R.simNow + (R.prof.tailS ?? 2.5) * 1000 };
      await run(R.tail.to, 'tail');
    }
    P.stopTour();
    const st = P.stats || {};
    const e = R.extent;
    await post(`/end?tour=${R.id}&fps=${FPS}`, JSON.stringify({
      file, title: tour.title, frames: R.n, stops: `${st.stopsReached}`, rescues: st.rescues, profile: R.prof.name,
      width: W, height: H, textExtent: Number.isFinite(e.x0) ? [e.x0, e.y0, e.x1, e.y1].map((x) => Math.round(x)) : null,
    }));
    return R.n;
  }

  // record tours one after another. list: 'all' (tools/video/tours.json, in order), tour ids ['eye', 'coronary'],
  // or jobs [id, file?, opts?] (file: the .mp4 name, default from tours.json). Options: opts for every job, then
  // opts.per[id], opts.per[file], then the job's own (README: profile, speed, noIntro, segments …). A segment
  // (opts.key) without its own file name is written as <file>_<key>.mp4, so it never replaces the whole video.
  R.run = async (list = 'all', opts = {}) => {
    if (R.running) return 'already running';
    R.done = []; R.error = null; R.abort = false; R.running = true; R.status = 'starting';
    try {
      const names = await (await fetch(S + '/tours.json', { cache: 'no-store' })).json();
      const fileOf = Object.fromEntries(names.map((t) => [t.id, t.file]));
      R.num = Object.fromEntries(names.map((t, i) => [t.id, i + 1]));
      setFormat(await profile(opts.profile || 'rec-720p30'));
      // opts.quality: the app's quality preset for the whole run (src/app/state.ts QUALITY; «medium» as published)
      app.setQuality(opts.quality || 'medium');
      await document.fonts.load(font(700, 0.05 * H)).catch(() => {});
      const jobs = (list === 'all' ? names.map((t) => t.id) : list).map((x) => {
        const [id, ownFile, own] = Array.isArray(x) ? x : [x];
        const file = ownFile || fileOf[id];
        const o = Object.assign({}, opts, opts.per?.[id], opts.per?.[file], own);
        delete o.per;
        return { id, file: o.key && !ownFile ? `${file}_${o.key}` : file, opts: o, known: !!fileOf[id] || !!ownFile };
      });
      for (const j of jobs) if (!j.known) throw new Error(`unknown tour «${j.id}» (tools/video/tours.json)`);
      await skinGate();
      R.vk = (await import('/src/tours/voicekey.ts')).voiceKey;
      R.voice = (await import('/src/data/voice.json')).default;
      for (const j of jobs) {
        const n = await recordTour(j.id, j.file, j.opts);
        R.done.push({ id: j.id, file: j.file, frames: n });
      }
    } catch (e) { R.error = String(e && e.stack || e); }
    R.running = false;
    R.status = R.error ? 'failed' : 'finished';
  };

  // a thumbnail: the view at `stop` of tour `id`, rendered at w×h (default 3840×2160), without the video overlays,
  // with thumbArt (opts.text: 1–3 words, '\n' between lines) → POST /thumb → OUT/<file>.thumb.png
  R.thumb = async (id, stop = 1, opts = {}) => {
    if (R.running) return 'already running';
    R.running = true; R.error = null; R.abort = false; R.status = `${id}: thumbnail`;
    const prev = R.prof;
    let out = null;
    try {
      const names = await (await fetch(S + '/tours.json', { cache: 'no-store' })).json();
      const t = names.findIndex((x) => x.id === id);
      if (t < 0) throw new Error(`unknown tour «${id}»`);
      const tour = (await import('/src/data/tours.ts')).TOURS.find((x) => x.id === id);
      const p = await profile(opts.profile || 'yt-v2-1440p60');
      await skinGate();
      // reach the stop at a small size (a 4K frame takes ≈ 0.5 s), then render w×h with the LOD at the profile's
      // height (the video's geometry, only sharper)
      const tw = opts.w || 3840, th = opts.h || 2160, lodH = opts.lodH || p.lodHeight || th;
      setFormat(p, 1280, 720, lodH);
      R.v0 = undefined; R.speech = null;
      await startTour(id, tour, {}, stop);
      P.togglePause();
      setFormat(p, tw, th, lodH);
      await document.fonts.load(font(700, 0.1 * H)).catch(() => {});
      for (let i = 0; i < 900; i++) { await frame(); await settle(80); if (i > 30 && app.lod.stats().pending < 3) break; }
      for (let i = 0; i < 3; i++) await frame();
      const g = R.g;
      g.drawImage(R.base, 0, 0);
      if (opts.text !== '') thumbArt(g, opts.text ?? tour.title, t + 1);
      out = await post(`/thumb?tour=${id}&file=${names[t].file}`, R.cv.toDataURL('image/png'));
      P.stopTour();
    } catch (e) { R.error = String(e && e.stack || e); }
    if (prev) setFormat(prev);
    R.running = false;
    R.status = R.error ? 'failed' : 'thumbnail done';
    return out;
  };
  return 'rec ok';
})();
