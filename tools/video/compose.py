#!/usr/bin/env python3
"""Puts a tour video together from its clean picture and the texts and narration of one language.

  python3 tools/video/compose.py en eye,csf          # → out/videos-en/07_eye.mp4 …
  python3 tools/video/compose.py ru all --plates out/plates
  python3 tools/video/compose.py en eye --draft      # 720p, fast: → out/videos-en/draft/07_eye.mp4
  python3 tools/video/compose.py en all --plan       # only the schedule: length, stops, retiming

Inputs: the plate out/plates/<id>/ (plate.js), the texts tools/video/lang/<lang>.json with the clips of
tools/video/voice/<lang>/ (voice_vox.py); Russian comes from the app itself (texts.ts, public/voice).

The narration sets the length of every stop, so the schedule is computed first; then every segment of the plate is
rendered on its own — the held picture frozen and slowly enlarged, the opening sped up when the opening line ends, the
texts laid over — and the segments are joined without another encoding. A rendered segment is kept in
out/video-work/<lang>/<id>/seg and used again while its plate, length and texts stay the same: after a change of one
phrase only that stop is rendered, the sound mastered again, and the video is ready in well under a minute.
"""
import argparse, hashlib, json, math, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import master  # noqa: E402

AFTER_HOOK = 0.4      # s from the end of the opening line to the first stop's narration at the earliest
AFTER_CLIP = 1.8      # s from the end of a stop's narration to leaving it
LABEL_OUT = 1.5       # s the label stays after the narration (its fade included)
OUTRO_IN, OUTRO_OUT = 0.4, 0.6
RAMP = 0.8            # s of flight over which the opening reaches its full speed
RELAX = 4             # a flight this many time constants (hold.easeS) long lets the zoom of a stop go completely
PARALLEL = 3          # segments encoded at the same time


def layout(W, H):
    js = f"import {{ layout }} from {json.dumps(os.path.join(HERE, 'layout.js'))}; console.log(JSON.stringify(layout({W}, {H})))"
    return json.loads(master.run(['node', '--input-type=module', '-e', js]).stdout)


def load_language(lang):
    """The texts and clips of a language: {kicker, tours: {id: {file, title, hook, outro, stops}}, clips: {id_NN: {file, dur}}}."""
    if lang == 'ru':
        f = os.path.join(ROOT, 'out', 'video-work', 'ru.json')
        master.run(['npx', 'tsx', os.path.join(HERE, 'texts.ts'), f], cwd=ROOT)
        return json.load(open(f, encoding='utf-8'))
    cfg = json.load(open(os.path.join(HERE, 'lang', f'{lang}.json'), encoding='utf-8'))
    man = json.load(open(os.path.join(HERE, 'voice', f'{lang}.json'), encoding='utf-8'))
    import voice_vox
    cfg['clips'] = {}
    for cid, title, text, say in voice_vox.phrases(cfg, list(cfg['tours'])):
        m = man.get(cid)
        fresh = m and m['hash'] == voice_vox.digest(say, cfg['voice'])
        cfg['clips'][cid] = {'file': f'tools/video/voice/{lang}/{cid}.ogg' if fresh else '', 'dur': m['dur'] if m else 0, 'title': title, 'text': text}
    return cfg


def narration(cfg, tour):
    """The clips of a tour in order: hook, stops, outro."""
    T, out = cfg['tours'][tour], []
    for key, kind, stop in [('00', 'hook', 0), *((f'{i:02d}', 'stop', i) for i in range(1, len(T['stops']) + 1)), ('99', 'outro', 0)]:
        c = cfg['clips'][f'{tour}_{key}']
        if not c['file']:
            raise SystemExit(f'{tour}_{key} has no recording of its current text: run voice_vox.py (Russian: tools/voice.ts)')
        text = f"{c['title']}. {c['text']}" if kind == 'stop' else c['text']
        out.append({'kind': kind, 'stop': stop, 'title': c['title'], 'text': text, 'dur': c['dur'], 'wav': os.path.join(ROOT, c['file'])})
    return out


# ── the schedule ──

def flight_time(seg, fps):
    """Seconds of flight in a segment (sub-steps of a high-speed opening count as their share of a frame)."""
    return sum(n / (k * fps) for n, k in seg['runs'])


class Opening:
    """The opening flown at `hs` of its speed until the time `slow` (s of flight), then sped up smoothly to 1."""
    def __init__(self, hs, slow, total):
        self.a, self.slow, self.total = 1 / hs, min(slow, total), total

    def out(self, t):
        a = self.a
        if t <= self.slow:
            return a * t
        q = min(1, (t - self.slow) / RAMP)
        return a * self.slow + RAMP * (a * q + (1 - a) * (q ** 3 - q ** 4 / 2)) + max(0, t - self.slow - RAMP)


def hold_retime(ns, n, fps):
    """A creeping hold of ns frames shown for n: the first second as recorded, then smoothly to a constant pace.
    Returns (A, D, r): r output frames per source frame after A + D source frames."""
    A, D = round(fps), round(1.5 * fps)
    rest = ns - 1 - A - D
    if rest < fps:
        A, D, rest = 0, 0, ns - 1
        return A, D, (n - 1) / rest
    return A, D, (n - 1 - A - D / 2) / (D / 2 + rest)


def schedule(tl, clips, P, L):
    """When every segment is shown and for how long, when every clip sounds, how the digital zoom moves."""
    fps, S = tl['fps'], []
    F = lambda s: int(round(s * fps))
    hook, stops, outro = clips[0], {c['stop']: c for c in clips if c['kind'] == 'stop'}, clips[-1]
    hook['t'] = 0.0
    speech_from = hook['dur'] + AFTER_HOOK
    pos, arrived = 0, {}
    segs = tl['segments']
    last = segs[-1]
    if last['kind'] != 'hold':
        raise SystemExit(f"the plate of {tl['id']} does not end at a stop")
    # the closing line and the tail: the last frame of the last stop, held
    segs = [*segs, {**last, 'kind': 'end', 'stop': 0}]
    if [s['stop'] for s in segs if s['kind'] == 'hold'] != sorted(stops):
        raise SystemExit(f"the plate of {tl['id']} has stops {[s['stop'] for s in segs if s['kind'] == 'hold']}, the texts {sorted(stops)}")
    for i, s in enumerate(segs):
        k, e = s['kind'], {'src': s, 'kind': s['kind'], 'stop': s['stop'], 'start': pos}
        ns = s['frames']
        if k == 'open':
            total = flight_time(s, fps)
            hs = tl.get('hookSpeed', 1) if len(s['runs']) > 1 or s['runs'][0][1] > 1 else 1
            e['open'] = Opening(hs, hs * speech_from, total)
            e['n'] = F(e['open'].out(total))
        elif k == 'fly':
            e['n'] = ns
        elif k in ('dolly', 'hold'):
            c = stops[s['stop']]
            if s['stop'] not in arrived:
                arrived[s['stop']] = pos
                c['t'] = max(pos / fps, speech_from) if s['stop'] == 1 else pos / fps
            leave = F(c['t'] + c['dur'] + AFTER_CLIP)
            e['n'] = min(ns, leave - pos) if k == 'dolly' else leave - pos
            if k == 'hold' and tl['cinema']:
                e['retime'] = hold_retime(ns, e['n'], fps)
        else:  # end
            outro['t'] = pos / fps + OUTRO_IN
            e['tail'] = F(outro['t'] + outro['dur'] + OUTRO_OUT)
            e['n'] = e['tail'] - pos + F(P['tailS'])
        if e['n'] > 0:
            S.append(e)
            pos += e['n']
    # the digital zoom while the picture stands still: (z0, aim0, rising) at the start of every segment
    Z, tau, rate = L['hold']['zoom'], L['hold']['easeS'], L['hold']['zoom'] / L['hold']['zoomS']
    z = aim = 0.0
    for e in S:
        rising = e['kind'] == 'end' or (e['kind'] == 'hold' and not tl['cinema'])
        if not rising:
            aim = 0.0
        e['zoom'] = (z, aim, rising)
        t = e['n'] / fps
        if rising:
            tc = (Z - aim) / rate
            up = lambda x: aim + rate * x - rate * tau + (z - aim + rate * tau) * math.exp(-x / tau)
            z, aim = (up(t), aim + rate * t) if t <= tc else (Z + (up(tc) - Z) * math.exp(-(t - tc) / tau), Z)
        elif t >= RELAX * tau:
            z = 0.0            # the flight ends without a rest of the zoom, so the next stops do not depend on this one
        else:
            z *= math.exp(-t / tau)
    return S, pos


# ── the texts over the picture ──

def label_text(s, L):
    """≤ maxChars: the explanation in brackets goes first, then a cut."""
    m = L['label']['maxChars']
    if len(s) > m:
        s = re.sub(r'\s*\([^)]*\)', '', s)
    return s if len(s) <= m else s[:m - 1].rstrip() + '…'


def make_overlays(cfg, tour, num, clips, tl, P, L, wdir):
    """The pictures of the title, the labels and the progress, and when they are shown (s of the video)."""
    M = len(cfg['tours'][tour]['stops'])
    items = [{'id': 'title', 'kind': 'title', 'kicker': cfg['kicker'].replace('{n}', str(num)), 'text': cfg['tours'][tour]['title']}]
    for c in clips:
        if c['kind'] == 'stop':
            items.append({'id': f"label_{c['stop']:02d}", 'kind': 'label', 'text': label_text(c['title'], L)})
    items += [{'id': f'progress_{i:02d}', 'kind': 'progress', 'text': f'{i} / {M}'} for i in range(1, M + 1)]
    d, tool, src = os.path.join(wdir, 'overlays'), os.path.join(ROOT, 'out', 'video-work', 'bin', 'overlays'), os.path.join(HERE, 'overlays.swift')
    os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.dirname(tool), exist_ok=True)
    if not os.path.exists(tool) or os.path.getmtime(tool) < os.path.getmtime(src):
        master.run(['swiftc', '-O', src, '-o', tool])
    job = os.path.join(d, 'job.json')
    json.dump({'layout': L, 'W': tl['width'], 'H': tl['height'], 'dir': d, 'items': items}, open(job, 'w'), ensure_ascii=False)
    pic = json.loads(master.run([tool, job]).stdout)
    for k, v in pic.items():
        v['png'] = os.path.join(d, k + '.png')
        v['hash'] = hashlib.md5(open(v['png'], 'rb').read()).hexdigest()[:12]
    boxes = [v['box'] for v in pic.values()]
    extent = [round(f(b[i] for b in boxes)) for i, f in enumerate((min, min, max, max))]
    return pic, extent


def shown(S, clips, pic, P, fps):
    """For every segment: [(picture, fade-in start, fade-in, fade-out end, fade-out)] in seconds of the video."""
    a, b = P['titleOverlay']
    spans = [('title', a, 0.4, b, 0.5)]
    for c in clips:
        if c['kind'] == 'stop':
            spans.append((f"label_{c['stop']:02d}", c['t'], 0.3, c['t'] + c['dur'] + LABEL_OUT, 0.4))
    last = next(e for e in S if e['kind'] == 'end')['start'] / fps
    for e in S:
        t0, t1 = e['start'] / fps, (e['start'] + e['n']) / fps
        e['over'] = [s for s in spans if s[1] < t1 and s[3] > t0]
        if e['stop'] and t1 > b:
            e['over'].insert(0, (f"progress_{e['stop']:02d}", b, 0.4, last, 0.4))


# ── rendering ──

def filters(e, tl, P, L, pic, draft):
    """The ffmpeg inputs (after the segment itself) and the filter graph of one segment."""
    W, H, fps, n, t0 = tl['width'], tl['height'], tl['fps'], e['n'], e['start'] / tl['fps']
    src, ns = e['src'], e['src']['frames']
    if e['kind'] == 'open':
        # frame number → s of flight → s of the video
        expr, start_n, start_t = '', 0, 0.0
        for cnt, k in src['runs']:
            piece = f'{start_t:.9f}+(N-{start_n})/{k * fps}'
            expr = piece if not expr else f'if(lt(N,{start_n}),{expr},{piece})'
            start_n, start_t = start_n + cnt, start_t + cnt / (k * fps)
        o = e['open']
        a, sl = o.a, o.slow
        q = f'min(1,(ld(0)-{sl:.6f})/{RAMP})'
        warp = (f'st(0,{expr});if(lte(ld(0),{sl:.6f}),{a:.9f}*ld(0),st(1,{q});{a * sl:.9f}+{RAMP}*({a:.9f}*ld(1)+{1 - a:.9f}*(pow(ld(1),3)-pow(ld(1),4)/2))'
                f'+max(0,ld(0)-{sl + RAMP:.6f}))')
        # every output frame takes the last source frame not later than itself: the steady parts step evenly
        chain = [f"settb=1/90000,setpts='max(0,({warp})/TB-3)'", f'fps={fps}:round=up:start_time=0', f'tpad=stop_mode=clone:stop=-1,setpts=N/{fps}/TB']
    elif e.get('retime'):
        A, D, r = e['retime']
        if abs(r - 1) < 1e-4 and ns == n:
            chain = []
        else:
            # source frame → output frame; between two source frames the picture is blended (the creep is under 2 px a frame)
            u = f'clip((N-{A})/{max(1, D)},0,1)'
            t = f'min(N,{A})+{D}*(({u})+({r - 1:.9f})*(pow({u},3)-pow({u},4)/2))+max(0,N-{A + D})*{r:.9f}' if D else f'N*{r:.9f}'
            chain = [f"settb=1/90000,setpts='({t})/{fps}/TB'", f'framerate=fps={fps}:interp_start=0:interp_end=255:scene=100',
                     f'tpad=stop_mode=clone:stop=-1,setpts=N/{fps}/TB']
    elif e['kind'] == 'end':
        chain = [f'trim=start_frame={ns - 1},setpts=N/{fps}/TB,tpad=stop_mode=clone:stop=-1']
    elif n > ns:
        chain = ['tpad=stop_mode=clone:stop=-1']
    else:
        chain = []
    z0, aim, rising = e['zoom']
    Z, tau, rate = L['hold']['zoom'], L['hold']['easeS'], L['hold']['zoom'] / L['hold']['zoomS']
    t = f'((on-1)/{fps})'
    if rising:
        tc = (Z - aim) / rate
        up = lambda x: f'({aim - rate * tau:.9f}+{rate:.9f}*{x}+{z0 - aim + rate * tau:.9f}*exp(-{x}/{tau}))'
        end = Z + 0.0
        at_tc = aim - rate * tau + rate * tc + (z0 - aim + rate * tau) * math.exp(-tc / tau)
        z = f'if(lt({t},{tc:.6f}),{up(t)},{end:.9f}+({at_tc - end:.9f})*exp(-({t}-{tc:.6f})/{tau}))'
        on = ''
    elif z0 > 2e-4 and n / fps >= RELAX * tau:
        # down to exactly 0 in RELAX time constants
        T = RELAX * tau
        z = f'({z0:.9f}*(exp(-{t}/{tau})-{math.exp(-RELAX):.9f}*pow({t}/{T},2)*(3-2*{t}/{T})))'
        on = f":enable='lt(n,{int(T * fps)})'"
    elif z0 > 2e-4:
        z = f'({z0:.9f}*exp(-{t}/{tau}))'
        on = f":enable='lt(n,{int(math.ceil(tau * math.log(z0 / 2e-4) * fps))})'"
    else:
        z = ''
    if z:
        lo, hi = f'(0.5-0.5/(1+{z}))', f'(0.5+0.5/(1+{z}))'
        chain.append(f"perspective=x0='W*{lo}':y0='H*{lo}':x1='W*{hi}':y1='H*{lo}':x2='W*{lo}':y2='H*{hi}':x3='W*{hi}':y3='H*{hi}'"
                     f':interpolation=cubic:sense=source:eval=frame{on}')
    inputs, graph = [], [f"[0:v]{','.join(chain) or 'null'}[v0]"]
    k = 0
    for name, a, fa, b, fb in e['over']:
        p = pic[name]
        inputs += ['-i', p['png']]
        k += 1
        # only the fades that touch this segment, on its own clock: the graph (the cache key) then stays the same when
        # the segment only moves in time. `q` is the part of a fade that is over before the segment begins
        a, b = round(a - t0, 4), round(b - t0, 4)
        q = max(0.0, -a if a + fa > 0 else 0.0, fb - b)
        fades = (f',fade=t=in:st={a + q:.4f}:d={fa}:alpha=1' if a + fa > 0 else '') + (
            f',fade=t=out:st={b - fb + q:.4f}:d={fb}:alpha=1' if b - fb < n / fps else '')
        graph.append(f"[{k}:v]scale=out_color_matrix=bt709:out_range=tv,format=yuva420p,loop=-1:1:0,setpts=N/{fps}/TB+{q:.4f}/TB"
                     f'{fades},setpts=PTS-{q:.4f}/TB[p{k}]')
        graph.append(f"[v{k - 1}][p{k}]overlay={p['x']}:{p['y']}[v{k}]")
    last = f'v{k}'
    if e['kind'] == 'end':
        dim, tail = L['tail']['dim'], (e['tail'] - e['start']) / fps
        graph.append(f"color=c=black@{dim}:s={W}x{H}:r={fps},format=yuva420p,fade=t=in:st={tail:.6f}:d=0.8:alpha=1[dim]")
        graph.append(f"[{last}][dim]overlay,fade=t=out:st={n / fps - P['fadeOutS']:.6f}:d={P['fadeOutS']}[vt]")
        last = 'vt'
    graph.append(f"[{last}]{'scale=1280:-2,' if draft else ''}format=yuv420p,{master.COLOR_TAGS}[out]")
    return inputs, ';'.join(graph)


def render(e, tl, P, L, pic, plate, segdir, draft, threads):
    inputs, graph = filters(e, tl, P, L, pic, draft)
    x = master.x264({**P, 'preset': 'veryfast', 'crf': 24} if draft else P)
    key = hashlib.sha1(json.dumps([e['src']['hash'], e['n'], graph, x, [pic[o[0]]['hash'] for o in e['over']]]).encode()).hexdigest()[:16]
    name = 'end' if e['kind'] == 'end' else e['src']['file'][:-4]
    out = os.path.join(segdir, f'{name}.{key}.mp4')
    e['out'] = out
    if os.path.exists(out):
        return False
    part = out + '.part.mp4'
    master.run(['ffmpeg', '-y', '-v', 'error', '-i', os.path.join(plate, e['src']['file']), *inputs, '-filter_complex', graph,
                '-map', '[out]', '-frames:v', str(e['n']), '-r', str(tl['fps']), *x, '-threads', str(threads), '-an', part])
    got = packets(part)[0]
    if got != e['n']:
        raise RuntimeError(f"{e['src']['file']}: {got} frames rendered, {e['n']} expected")
    os.replace(part, out)
    return True


def packets(f):
    """The number of frames and the sorted presentation times (s)."""
    r = master.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts_time', '-of', 'csv=p=0', f]).stdout.split()
    ts = sorted(float(x.strip(',')) for x in r)
    return len(ts), ts


def join(S, fps, wdir):
    """The segments joined without encoding."""
    lst, out = os.path.join(wdir, 'segments.txt'), os.path.join(wdir, 'video.mp4')
    with open(lst, 'w') as f:
        for e in S:
            f.write(f"file '{e['out']}'\nduration {e['n'] / fps:.9f}\n")
    master.run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', '-video_track_timescale', str(fps * 256), '-an', out])
    n, ts = packets(out)
    want = sum(e['n'] for e in S)
    off = max(abs(t - ts[0] - i / fps) for i, t in enumerate(ts))
    if n != want or off > 0.002:
        raise RuntimeError(f'joined video: {n} frames of {want}, a frame is {off * 1000:.1f} ms off its time')
    return out


def sound(tour, clips, E, P, wdir, music):
    """The mastered sound, made again only when a clip, its time or the music has changed."""
    key = hashlib.sha1(json.dumps([[round(c['t'], 4), hashlib.md5(open(c['wav'], 'rb').read()).hexdigest()] for c in clips]
                                  + [E, music, {k: P[k] for k in ('lufs', 'voiceOver', 'tp', 'lra', 'limiter', 'fadeOutS')}]).encode()).hexdigest()
    d = os.path.join(wdir, 'yt')
    mark, wav = os.path.join(d, 'key'), os.path.join(d, 'audio_norm.wav')
    if os.path.exists(mark) and open(mark).read() == key and os.path.exists(wav):
        return wav, json.load(open(os.path.join(d, 'master.json')))
    norm, rep = master.master_audio(clips_ms(clips), [c['wav'] for c in clips], E, P, d, music)
    rep['end_s'] = round(E, 3)
    json.dump(rep, open(os.path.join(d, 'master.json'), 'w'), ensure_ascii=False, indent=1)
    open(mark, 'w').write(key)
    for f in ('voice.wav', 'mix.wav', 'pre.wav', 'music_level.wav'):
        if os.path.exists(os.path.join(d, f)):
            os.remove(os.path.join(d, f))
    return norm, rep


def clips_ms(clips):
    return [{**{k: c[k] for k in ('kind', 'text', 'dur', 'wav')}, 'k': i, 't': round(c['t'] * 1000, 1),
             **({'stop': c['stop'], 'title': c['title']} if c['kind'] == 'stop' else {})} for i, c in enumerate(clips)]


def compose(lang, cfg, tour, num, a):
    t0 = time.time()
    P = master.PROFILES[a.profile]
    plate = os.path.join(a.plates, tour + a.suffix)
    tl = json.load(open(os.path.join(plate, 'timeline.json'), encoding='utf-8'))
    if not a.draft and not a.suffix and (tl['width'], tl['height'], tl['fps']) != (P['width'], P['height'], P['fps']):
        raise SystemExit(f"{tour}: the plate is {tl['width']}×{tl['height']} {tl['fps']} fps, the profile {a.profile} wants another format")
    L = layout(tl['width'], tl['height'])
    clips = narration(cfg, tour)
    S, total = schedule(tl, clips, P, L)
    fps = tl['fps']
    r = [e['retime'][2] for e in S if e.get('retime')]
    plan = f"{total / fps:.1f} s, narration {sum(c['dur'] for c in clips):.0f} s" + (f', holds retimed ×{min(r):.2f}…{max(r):.2f}' if r else '')
    if a.plan:
        print(f'{tour}: {plan}')
        for e in S:
            print(f"  {e['start'] / fps:7.2f} {e['kind']:5s} {e['stop'] or '':<2} {e['n'] / fps:6.2f} s (recorded {e['src']['frames']} frames)")
        return
    wdir = os.path.join(ROOT, 'out', 'video-work', lang, tour + a.suffix + ('_draft' if a.draft else ''))
    segdir = os.path.join(wdir, 'seg')
    os.makedirs(segdir, exist_ok=True)
    pic, extent = make_overlays(cfg, tour, num, clips, tl, P, L, wdir)
    shown(S, clips, pic, P, fps)
    with ThreadPoolExecutor(a.jobs) as pool:
        made = sum(pool.map(lambda e: render(e, tl, P, L, pic, plate, segdir, a.draft, a.threads), S))
    keep = {os.path.basename(e['out']) for e in S}
    for f in os.listdir(segdir):  # renderings of earlier texts
        if f not in keep:
            os.remove(os.path.join(segdir, f))
    video = join(S, fps, wdir)
    wav, rep = sound(tour, clips, total / fps, P, wdir, master.music_for(tour))
    json.dump(clips_ms(clips), open(os.path.join(wdir, 'events.json'), 'w'), ensure_ascii=False, indent=1)
    json.dump({'file': cfg['tours'][tour]['file'], 'title': cfg['tours'][tour]['title'], 'lang': lang, 'frames': total, 'profile': a.profile,
               'width': tl['width'], 'height': tl['height'], 'textExtent': extent, 'plate': tl['recorded'],
               'segments': [{'kind': e['kind'], 'stop': e['stop'], 'start': e['start'] / fps, 'dur': e['n'] / fps} for e in S]},
              open(os.path.join(wdir, 'meta.json'), 'w'), ensure_ascii=False, indent=1)
    out_dir = os.path.join(a.out or os.path.join(ROOT, 'out', f'videos-{lang}'), 'draft' if a.draft else '')
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, cfg['tours'][tour]['file'] + a.suffix + '.mp4')
    master.mux(video, wav, P, out)
    os.remove(video)
    print(f"{tour}: {os.path.relpath(out, ROOT)}  {plan}; {made} of {len(S)} segments rendered, {os.path.getsize(out) / 1e6:.0f} MB, "
          f'{time.time() - t0:.0f} s of work', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('lang')
    ap.add_argument('tours', nargs='?', default='all')
    ap.add_argument('--plates', default=os.path.join(ROOT, 'out', 'plates'))
    ap.add_argument('--suffix', default='', help='a test plate: _t for out/plates/<id>_t')
    ap.add_argument('--profile', default='yt-v3-1440p60')
    ap.add_argument('--out', default='')
    ap.add_argument('--draft', action='store_true')
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--jobs', type=int, default=PARALLEL)
    ap.add_argument('--threads', type=int, default=6)
    a = ap.parse_args()
    order = [t['id'] for t in json.load(open(os.path.join(HERE, 'tours.json')))]
    cfg = load_language(a.lang)
    for tour in order if a.tours == 'all' else a.tours.split(','):
        compose(a.lang, cfg, tour, order.index(tour) + 1, a)
