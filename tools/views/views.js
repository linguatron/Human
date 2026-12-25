// View renderer in the dev page (tools/views/README.md): takes jobs from viewsrv.py, places the camera at
// each pose / tour stop (the pose the player teleports to: path point, observer size, the stop's own look
// target), lets the LOD settle and posts the WebGL image. Loaded by ?devtool=http://127.0.0.1:5820/views.js
// (re-runs after every Vite reload). The page renders only for this tool afterwards.
// A job never depends on the layers the previous one left on screen: path stops are sized with every tour
// layer (TourPlayer.poseAt → host.freeAll), and the logged `free` is measured after the shot's own layers
// are applied (for a path stop: all layers — the free space its size was computed from).
(() => {
  const S = 'http://127.0.0.1:5820'; // viewsrv.py substitutes its own address
  const V = (window.__views = window.__views || {});
  if (V.started) return 'views: already running';
  V.started = true;
  V.inst = Math.random().toString(36).slice(2);
  const W = 960, H = 540, DT = 1000 / 30;
  // one reused channel (a new MessageChannel per tick leaves heap and a native port pair each)
  const chan = new MessageChannel(), wake = [];
  chan.port1.onmessage = () => { const w = wake.shift(); if (w) w(); };
  const tick = () => new Promise((r) => { wake.push(r); chan.port2.postMessage(0); });
  // timers of a hidden pane are throttled: wait on the server instead (also lets the browser collect garbage)
  const idle = (ms) => fetch(`${S}/sleep?ms=${ms}&id=${V.job ?? ''}`, { method: 'POST', body: '' }).then((r) => r.arrayBuffer()).catch(() => {}); // (read: unread replies pile up until the page dies)

  async function main() {
    const t0 = performance.now();
    while (!(window.app && window.app.lod && window.app.tours) && performance.now() - t0 < 60000) await idle(200);
    const app = window.app;
    await idle(1500);
    // the scan skin (the default scan body; ?skin=procedural turns it off, src/render/skin): no shot before it is loaded and compiled; a failed
    // load answers every job with an error instead of shooting the procedural skin (app.skinReady is undefined
    // in older builds)
    let skinErr = '';
    for (let i = 0; app.skinReady === false; i++) {
      if (app.skinStatus === 'failed' || i > 600) { skinErr = `scan skin not ready (${app.skinStatus})`; V.status = `error: ${skinErr}`; break; }
      await idle(200);
    }
    // the first meshing after a (re)load: let it finish before taking jobs (a shot with pending chunks shows
    // coarse placeholder geometry)
    for (let i = 0; i < 300 && app.lod.stats().pending > 0; i++) await idle(200);
    app.setQuality('medium');
    app.lod.tuning.incremental = false;
    app.state.set('physio', false);
    app.state.set('physioSpeed', 1);
    app.state.set('headlamp', true);
    app.resize = () => {
      const r = app.renderer, c = app.camera;
      r.setPixelRatio(1); r.setSize(W, H, false);
      c.userData.viewportHeight = H; c.aspect = W / H; c.updateProjectionMatrix();
    };
    app.resize();
    document.querySelector('.hv-hint')?.style.setProperty('display', 'none');
    app.renderer.setAnimationLoop(null);
    let now = performance.now();
    const q = [];
    app.controls.teleporter.sched = { raf: (cb) => q.push(cb), now: () => now };
    app.timer.update = () => app.timer;
    app.timer.getDelta = () => DT / 1000;
    const frame = () => { now += DT; const cbs = q.splice(0); for (const f of cbs) f(); app['frame'](now); };
    const P = app.tours.player;
    const ALL = Object.fromEntries(Object.keys(app.state.layers).map((k) => [k, true]));
    V.status = 'idle';

    // free space at a point with the layers on screen
    const free = (p) => { try { return P.host.free(p[0], p[1], p[2]); } catch { return null; } };

    const shotsOf = async (job) => {
      const out = [];
      if (job.kind === 'poses') {
        for (const p of job.poses) {
          out.push({ pose: { pos: p.pos, look: p.look, scale: p.scale, layers: p.layers ?? ALL, xray: !!p.xray }, meta: { name: p.name ?? '', pos: p.pos, look: p.look, scale: p.scale, free: null } });
        }
        return out;
      }
      const res = P.host.resolver;
      if (job.kind === 'pois') {
        for (const id of job.ids) {
          const p = res.ctx.pois.find((x) => x.id === id);
          if (!p) throw new Error(`no POI ${id}`);
          out.push({ pose: { pos: p.pos, look: p.look, scale: p.scale, layers: p.layers ?? ALL, xray: !!p.xray }, meta: { poi: id, name: p.name, pos: p.pos, look: p.look, scale: p.scale, free: null, lumen: res.ctx.lumenLabel(p.pos) } });
        }
        return out;
      }
      // a resolver of its own: a candidate's inline paths must not stay in the app's cache (the player's
      // resolver would fly them afterwards). In scan mode a known tour is taken from the app's
      // own TOURS: those are mapped to S, the def shoot.ts sends is the atlas' (P).
      let def = job.def;
      if (app.skinReady !== undefined) {
        const own = (await import('/src/data/tours.ts')).TOURS.find((t) => t.id === def.id);
        if (own) def = own;
      }
      const route = new res.constructor(res.ctx).resolve(def);
      for (const leg of route.legs) {
        for (const st of leg.stops) {
          if (job.stops && !job.stops.includes(st.n + 1)) continue;
          let pose;
          if (leg.kind === 'view') {
            const p = leg.poi;
            pose = { pos: p.pos, look: p.look, scale: p.scale, layers: p.layers ?? ALL, xray: !!p.xray };
          } else {
            const t = P.poseAt(leg, st.s, st.title, st.look);
            pose = { pos: t.pos, look: t.look, scale: t.scale, layers: t.layers, xray: !!t.xray };
          }
          out.push({ pose, meta: { stop: st.n + 1, title: st.title, label: st.key, leg: leg.kind === 'view' ? `view ${leg.poi.id}` : `path ${leg.pathId}`, s: +st.s.toFixed(5), pos: pose.pos.map((v) => +v.toFixed(5)), look: pose.look.map((v) => +v.toFixed(5)), scale: +pose.scale.toPrecision(3), free: null, lumen: res.ctx.lumenLabel(pose.pos), text: st.text } });
        }
      }
      return out;
    };

    for (;;) {
      let job;
      try {
        const r = await fetch(`${S}/next?inst=${V.inst}`);
        if (r.status !== 200) { frame(); continue; }
        job = await r.json();
      } catch { await idle(1000); continue; }
      V.status = `job ${job.id}`;
      V.job = job.id;
      try {
        if (skinErr) throw new Error(skinErr);
        const shots = await shotsOf(job);
        for (let k = 0; k < shots.length; k++) {
          const sh = shots[k];
          app.controls.setPose(sh.pose);
          // free space at the camera with this shot's layers (setPose applied them before placing the observer)
          sh.meta.free = free(sh.pose.pos);
          let calm = 0, n = 0;
          const t1 = performance.now();
          while (n < 1500 && performance.now() - t1 < 60000) {
            frame(); n++;
            await tick();
            const st = app.lod.stats();
            // (a long queue — quality «high» — needs time for the workers, not frames)
            if (n % (st.pending > 50 ? 2 : 10) === 0) await idle(40);
            if (st.pending === 0) { if (++calm >= 6 && n > 15) break; } else calm = 0;
          }
          frame();
          const img = app.renderer.domElement.toDataURL('image/jpeg', 0.85);
          const st = app.lod.stats();
          await fetch(`${S}/shot?id=${job.id}&k=${k}`, { method: 'POST', body: JSON.stringify({ meta: { ...sh.meta, frames: n, pending: st.pending }, img }) });
        }
        await fetch(`${S}/done?id=${job.id}`, { method: 'POST', body: '{}' });
      } catch (e) {
        await fetch(`${S}/done?id=${job.id}`, { method: 'POST', body: JSON.stringify({ error: String((e && e.stack) || e) }) }).catch(() => {});
      }
      V.status = 'idle';
      V.job = '';
    }
  }
  main();
  return 'views ok';
})();
