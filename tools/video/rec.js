// Tour video recorder (tools/video/README.md): renders the app in simulated time at 30 fps, 1280×720, with the
// app's recorded narration (public/voice via src/data/voice.json) and burned-in title card, captions and badge;
// every frame goes to the recording server (recserver.py), which encodes the video.
//
// In a FRESH tab of the dev page (http://localhost:5173), once the app has loaded:
//   (new Function(await (await fetch('http://127.0.0.1:5810/rec.js')).text()))();
//   __rec.run('all');                     // or __rec.run(['eye', 'coronary']) — not awaited
// Progress: __rec.status / __rec.running / __rec.error / __rec.done; the server's GET /status.
// The page is taken over for good (own frame loop, narrator replaced): reload it to use the app again.
(() => {
  const app = window.app;
  if (!app || !app.lod || !app.tours) throw new Error('the app has not loaded yet');
  const S = 'http://127.0.0.1:5810'; // recserver.py substitutes its own address when it serves this file
  const R = window.__rec = window.__rec || {};
  const FPS = 30, DT = 1000 / FPS, W = 1280, H = 720;
  R.FPS = FPS;
  const P = app.tours.player;

  if (!R.installed) {
    R.installed = true;
    // recording settings: «Среднее» quality; no physiology animation, headlamp on (the app's defaults, as
    // in the published videos — the browser may have others saved); the full LOD walk (the incremental one
    // was not used for the published videos); a fixed 1280×720 drawing buffer at pixel ratio 1
    app.setQuality('medium');
    app.state.set('physio', false);
    app.state.set('physioSpeed', 1);
    app.state.set('headlamp', true);
    app.lod.tuning.incremental = false;
    app.resize = () => {
      const r = app.renderer, c = app.camera;
      r.setPixelRatio(1); r.setSize(W, H, false);
      c.userData.viewportHeight = H; c.aspect = W / H; c.updateProjectionMatrix();
    };
    app.resize();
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
    R.base = document.createElement('canvas'); R.base.width = W; R.base.height = H;
    R.cv = document.createElement('canvas'); R.cv.width = W; R.cv.height = H;
    R.g = R.cv.getContext('2d');
    R.bg = R.base.getContext('2d');
    R.fadeEl = document.querySelector('.hv-fade');
  }

  const post = async (path, body) => {
    for (let i = 0; i < 5; i++) {
      try { const r = await fetch(S + path, { method: 'POST', body }); return await r.json(); } catch (e) { await new Promise((r) => setTimeout(r, 200)); }
    }
    throw new Error('post failed ' + path);
  };
  // the recording of a text (the same key and manifest the app's narrator uses)
  const clip = (text) => {
    const it = R.voice.items[R.vk(text)];
    if (!it) throw new Error('no recording: ' + text.slice(0, 80));
    return it[0];
  };
  const tick = () => new Promise((res) => { const c = new MessageChannel(); c.port1.onmessage = () => res(); c.port2.postMessage(0); });

  // ── drawing helpers ──
  const FONT = '-apple-system, "SF Pro Text", "Helvetica Neue", Arial, sans-serif';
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
  function caption(g, kicker, title, text, a) {
    if (a <= 0.01) return;
    g.save(); g.globalAlpha = a;
    const maxW = W - 220, pad = 22;
    g.font = `400 23px ${FONT}`;
    let lines = wrap(g, text, maxW - 2 * pad);
    if (lines.length > 5) { lines = lines.slice(0, 5); lines[4] = lines[4].replace(/\s*\S*$/, '') + ' …'; }
    const h = pad * 2 + 22 + 34 + lines.length * 31;
    const x = (W - maxW) / 2, y = H - h - 30;
    roundRect(g, x, y, maxW, h, 16); g.fillStyle = 'rgba(14,17,23,0.78)'; g.fill();
    g.fillStyle = '#ff8a7a'; g.font = `600 15px ${FONT}`; g.fillText(kicker.toUpperCase(), x + pad, y + pad + 14);
    g.fillStyle = '#ffffff'; g.font = `700 27px ${FONT}`; g.fillText(title, x + pad, y + pad + 22 + 28);
    g.fillStyle = 'rgba(255,255,255,0.92)'; g.font = `400 23px ${FONT}`;
    lines.forEach((l, i) => g.fillText(l, x + pad, y + pad + 22 + 34 + 24 + i * 31));
    g.restore();
  }
  function badge(g, text, sub) {
    g.save();
    g.font = `600 17px ${FONT}`;
    const w = Math.max(g.measureText(text).width, (g.font = `400 14px ${FONT}`, g.measureText(sub).width)) + 32;
    roundRect(g, 24, 22, w, 58, 12); g.fillStyle = 'rgba(14,17,23,0.62)'; g.fill();
    g.fillStyle = '#ffffff'; g.font = `600 17px ${FONT}`; g.fillText(text, 40, 46);
    g.fillStyle = 'rgba(255,255,255,0.7)'; g.font = `400 14px ${FONT}`; g.fillText(sub, 40, 68);
    g.restore();
  }
  function titleCard(g, tour, a) {
    if (a <= 0.01) return;
    g.save(); g.globalAlpha = a;
    g.fillStyle = 'rgba(10,12,16,0.55)'; g.fillRect(0, 0, W, H);
    g.textAlign = 'center';
    g.fillStyle = '#ff8a7a'; g.font = `600 18px ${FONT}`; g.fillText('ПУТЕШЕСТВИЕ ПО ТЕЛУ ЧЕЛОВЕКА · ЭКСКУРСИЯ', W / 2, H / 2 - 120);
    g.fillStyle = '#ffffff'; g.font = `700 46px ${FONT}`;
    const tl = wrap(g, tour.title, W - 200);
    tl.forEach((l, i) => g.fillText(l, W / 2, H / 2 - 60 + i * 54));
    g.font = `400 24px ${FONT}`; g.fillStyle = 'rgba(255,255,255,0.9)';
    const il = wrap(g, tour.intro, W - 320);
    il.forEach((l, i) => g.fillText(l, W / 2, H / 2 + 10 + tl.length * 54 - 54 + 34 + i * 33));
    g.restore();
  }

  // ── one sim frame ──
  async function frame() {
    // the frame loop never idles, and the browser frees discarded mesh buffers only while the main
    // thread is idle (without this the tab grows past 10 GB and crashes): idle ≈120 ms per 30 frames,
    // waiting on the server (timers of a hidden page are throttled)
    R.k = (R.k || 0) + 1;
    if (R.k % 30 === 0) await post('/sleep?ms=120', '');
    R.simNow += DT;
    const cbs = R.q.splice(0); for (const f of cbs) f();
    for (let k = 0; k < 4; k++) await null;
    app['frame'](R.simNow);
    // copy the WebGL image now (the drawing buffer is not preserved across tasks)
    R.bg.drawImage(app.renderer.domElement, 0, 0, W, H);
    // narration requested this frame: synthesise it (blocks the sim clock, not the video timeline)
    if (R.speech && R.speech.pending && R.v0 !== undefined) {
      const sp = R.speech; sp.pending = false;
      const j = await post(`/tts?tour=${R.id}&t=${(sp.t0 - R.v0).toFixed(1)}&file=${clip(sp.text)}`, sp.text);
      if (!(j.dur > 0)) throw new Error('tts: ' + JSON.stringify(j));
      sp.dur = j.dur; sp.endAt = sp.t0 + j.dur * 1000 + 300;
      const v = P.view();
      R.cap = { kicker: v && v.stop ? `Остановка ${v.stopNumber + R.off} из ${R.total || v.stopCount}` : 'Экскурсия', title: v && v.stop ? v.stop.title : '', text: v && v.stop ? v.stop.text : sp.text, from: sp.t0, to: sp.endAt + 1200 };
    }
    if (R.speech && R.simNow >= R.speech.endAt) { const sp = R.speech; R.speech = null; sp.onEnd?.(); }
  }

  async function emit(extra) {
    const g = R.g;
    g.drawImage(R.base, 0, 0);
    // the app's fade overlay (DOM) — reproduce it on the frame
    const fa = R.fadeEl ? parseFloat(R.fadeEl.style.opacity || '0') || 0 : 0;
    if (fa > 0.001) { g.fillStyle = `rgba(0,0,0,${Math.min(1, fa)})`; g.fillRect(0, 0, W, H); }
    const v = P.view();
    if (R.tour && !R.intro) badge(g, R.tour.title, v ? (v.phase === 'stop' ? `Остановка ${v.stopNumber + R.off} из ${R.total || v.stopCount}` : v.next ? `Далее: ${v.next.title}` : v.legTitle || '') : '');
    if (R.cap) {
      const t = R.simNow, a = Math.min(1, (t - R.cap.from) / 300, (R.cap.to - t) / 400);
      if (t > R.cap.to) R.cap = null; else caption(g, R.cap.kicker, R.cap.title, R.cap.text, a);
    }
    if (R.intro) titleCard(g, R.tour, Math.min(1, (R.simNow - R.intro.from) / 400, (R.intro.to - R.simNow) / 500));
    if (extra) extra(g);
    if (R.n % 30 === 0) {
      const st = app.lod.stats(), p = app.camera.position, mi = app.renderer.info.memory;
      fetch(S + '/log', { method: 'POST', body: `${R.id} n=${R.n} t=${((R.simNow - (R.v0 ?? R.simNow)) / 1000).toFixed(1)} #${v?.stopNumber} ${v?.phase} heap=${(performance.memory?.usedJSHeapSize / 1e6) | 0} tris=${st.triangles} meshes=${st.meshes} pend=${st.pending} geoms=${mi.geometries} tex=${mi.textures} pos=${p.x.toFixed(4)},${p.y.toFixed(4)},${p.z.toFixed(4)} scale=${app.state.effectiveScale}` }).catch(() => {});
    }
    // toBlob is throttled to ≈1 s in a background pane; toDataURL is synchronous (≈8 ms)
    await post(`/frame?tour=${R.id}&n=${R.n++}`, R.cv.toDataURL('image/jpeg', 0.9));
  }

  // let the workers deliver for up to `ms` of real time (no sim time passes)
  async function settle(ms, below = 0) {
    const t0 = performance.now();
    while (performance.now() - t0 < ms && app.lod.stats().pending > below) await tick();
  }

  async function recordTour(id, file, opts) {
    const tour = opts.def || (await import('/src/data/tours.ts')).TOURS.find((t) => t.id === id);
    if (!tour) throw new Error(`no tour «${id}» in src/data/tours.ts`);
    R.off = opts.stopOffset || 0; R.total = opts.stopTotal || 0;
    R.tour = tour; R.id = opts.key ?? id; R.n = 0; R.cap = null; R.intro = null; R.speech = null; R.v0 = undefined;
    await post(`/begin?tour=${R.id}`, '');
    P.setSpeed(opts.speed ?? 1);
    P.dwellScale = 1;
    if (opts.def) { app.controls.unlock(); P.start(opts.def); } else app.ui.actions.startTour(id);
    // run the opening teleport off the record, then let the first view mesh fully
    R.status = `${id}: warm-up`;
    let guard = 0;
    while (P.view() && P.view().phase === 'teleport' && guard++ < 3000) { if (R.abort) throw new Error('aborted'); await frame(); await settle(30); }
    const fromStop = opts.fromStop ?? 1, toStop = opts.toStop ?? Infinity;
    // segment: jump (teleport) to the first stop of this segment off the record
    guard = 0;
    while (fromStop > 1 && guard++ < 20000) {
      const v = P.view();
      if (!v) break;
      if (v.phase === 'stop' && v.stopNumber >= fromStop) break;
      if (!app.controls.teleporter.busy && (v.phase === 'fly' || v.phase === 'stop') && v.stopNumber < fromStop) P.next();
      await frame(); await settle(20);
    }
    P.togglePause();
    R.speech = null;
    for (let i = 0; i < 400; i++) { await frame(); await settle(60); if (i > 15 && app.lod.stats().pending < 40) break; }
    R.v0 = R.simNow + DT;
    const withIntro = fromStop <= 1 && !opts.noIntro;
    if (!withIntro) {
      // no title card: resume at the stop and read it again
      P.togglePause();
      if (P.view() && P.view().phase === 'stop') P.setVoice(true);
    }
    // intro: title card + narrated intro over the still first view
    if (withIntro) {
    const introText = `${tour.title}. ${tour.intro}`;
    R.intro = { from: R.v0, to: Infinity };
    const j = await post(`/tts?tour=${R.id}&t=0&file=${clip(introText)}`, introText);
    if (!(j.dur > 0)) throw new Error('tts: ' + JSON.stringify(j));
    R.intro.to = R.v0 + j.dur * 1000 + 900;
    while (R.simNow < R.intro.to) { if (R.abort) throw new Error('aborted'); await frame(); await settle(R.settleMs ?? 60); await emit(); R.status = `${id}: intro ${R.n}`; }
    R.intro = null;
    P.togglePause();
    // pausing cancelled the narration of a stop the tour starts at: read it again
    if (P.view() && P.view().phase === 'stop') P.setVoice(true);
    }
    // the tour itself
    let n = 0;
    while (P.active && P.view() && P.view().phase !== 'done' && n++ < (opts.maxFrames ?? 30 * 60 * 12)) {
      const vv = P.view();
      if (vv.stopNumber > toStop && vv.phase === 'fly') { if (!R.segEnd) R.segEnd = R.simNow + 1500; if (R.simNow >= R.segEnd) break; }
      if (R.abort) throw new Error('aborted');
      await frame(); await settle(R.settleMs ?? 60); await emit();
      R.status = `${id}: frame ${R.n}, phase ${P.view()?.phase}, stop ${P.view()?.stopNumber}/${P.view()?.stopCount}`;
    }
    R.segEnd = 0;
    const last = !opts.noOutro && !(P.view() && P.view().phase !== 'done' && P.view().stopNumber > toStop);
    // outro: hold, then fade to black with the tour title (only at the real end of the tour)
    const end = last ? R.simNow + 2500 : R.simNow;
    while (R.simNow < end) {
      await frame();
      const a = Math.max(0, 1 - (end - R.simNow) / 1500);
      await emit((g) => {
        g.fillStyle = `rgba(0,0,0,${a})`; g.fillRect(0, 0, W, H);
        g.save(); g.globalAlpha = a; g.textAlign = 'center'; g.fillStyle = '#fff'; g.font = `600 30px ${FONT}`;
        g.fillText(`Конец экскурсии «${tour.title}»`, W / 2, H / 2); g.restore();
      });
    }
    P.stopTour();
    const st = P.stats || {};
    await post(`/end?tour=${R.id}&fps=${FPS}`, JSON.stringify({ file, title: tour.title, frames: R.n, stops: `${st.stopsReached}`, rescues: st.rescues }));
    return R.n;
  }

  // record tours one after another. list: 'all' (tools/video/tours.json, in order), tour ids ['eye', 'coronary'],
  // or jobs [id, file?, opts?] (file: the .mp4 name, default from tours.json). Options: opts for every job, then
  // opts.per[id], opts.per[file], then the job's own (README: speed, noIntro, segments …). A segment (opts.key)
  // without its own file name is written as <file>_<key>.mp4, so it never replaces the whole tour's video.
  R.run = async (list = 'all', opts = {}) => {
    if (R.running) return 'already running';
    R.done = []; R.error = null; R.abort = false; R.running = true; R.status = 'starting';
    try {
      const names = await (await fetch(S + '/tours.json', { cache: 'no-store' })).json();
      const fileOf = Object.fromEntries(names.map((t) => [t.id, t.file]));
      const jobs = (list === 'all' ? names.map((t) => t.id) : list).map((x) => {
        const [id, ownFile, own] = Array.isArray(x) ? x : [x];
        const file = ownFile || fileOf[id];
        const o = Object.assign({}, opts, opts.per?.[id], opts.per?.[file], own);
        delete o.per;
        return { id, file: o.key && !ownFile ? `${file}_${o.key}` : file, opts: o, known: !!fileOf[id] || !!ownFile };
      });
      for (const j of jobs) if (!j.known) throw new Error(`unknown tour «${j.id}» (tools/video/tours.json)`);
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
  return 'rec ok';
})();
