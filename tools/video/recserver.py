#!/usr/bin/env python3
"""Recording server for the tour videos (see tools/video/README.md).

The recorder (rec.js, injected into the dev page) renders the app in simulated time and posts every frame
here; narration clips are the app's own recordings from public/voice. At the end of a tour the frames and
clips are encoded into OUT/<file>.mp4 (H.264 CRF 20 + AAC 160k, ≈ −17 LUFS) in a background thread.

  python3 tools/video/recserver.py [--out out/videos-new] [--work out/video-work] [--port 5810] [--voice public/voice]

GET  /rec.js                   the recorder (with this server's address)
GET  /tours.json               tour id → video file name
GET  /profile?name=P           a format profile of tools/video/profile.json (rec.js takes size, rate, frames from it)
GET  /status                   JSON with the state of every tour: recording / encoding / done / error
POST /begin?tour=ID            start a recording (a previous WORK/ID moves to WORK/_archive/ID-<time>/)
POST /frame?tour=ID&n=N[&ext=png]  body: frame N, JPEG (default) or PNG (raw or a data: URL)
POST /tts?tour=ID&t=MS&file=F[&kind=K&stop=N&title=T]  body: UTF-8 text; F = the recording in VOICE
                               -> {"dur": seconds, "k": clip index}; K = hook / intro / stop / outro
POST /thumb?tour=ID&file=NAME  body: PNG (data: URL) of a thumbnail -> OUT/NAME.thumb.png
POST /sleep?ms=N               replies after N ms (≤ 2 s): the page idles meanwhile (garbage collection)
POST /log                      body: one line appended to WORK/trace.log
POST /end?tour=ID&fps=F        body: JSON meta ({file, title, frames, profile, ...}); encodes in a thread. With a
                               YouTube profile (yt-v2-1440p60): frames by the profile's recipe and the sound
                               mastered by master.py (−14 LUFS, music from youtube.json), else as above
"""
import argparse, base64, json, os, re, shutil, subprocess, sys, threading, time, urllib.parse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import master  # noqa: E402  (tools/video/master.py: YouTube encoding and sound)

ap = argparse.ArgumentParser(description='Recording server for the tour videos')
ap.add_argument('--out', default=os.path.join(ROOT, 'out', 'videos-new'), help='where the finished .mp4 files go')
ap.add_argument('--work', default=os.path.join(ROOT, 'out', 'video-work'), help='frames, narration events, trace.log')
ap.add_argument('--port', type=int, default=5810)
ap.add_argument('--voice', default=os.path.join(ROOT, 'public', 'voice'), help='the narration recordings')
args = ap.parse_args()
WORK, OUT, PORT, VOICE = os.path.abspath(args.work), os.path.abspath(args.out), args.port, os.path.abspath(args.voice)
os.makedirs(WORK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
state = {}
lock = threading.Lock()


def tdir(tour):
    safe = ''.join(c for c in tour if c.isalnum() or c in '_-')
    return os.path.join(WORK, safe), safe


def archive(d, safe):
    """Move the previous recording of a tour (events.json, meta.json, video.mp4, clips/) to
    WORK/_archive/<id>-<time>/ instead of deleting it: it is the only source for remastering, chapters and
    subtitles (remaster.py, package.ts). Frames of an unfinished recording are dropped (≈1 GB)."""
    if not os.path.isdir(d):
        return None
    shutil.rmtree(os.path.join(d, 'frames'), ignore_errors=True)
    if not os.listdir(d):
        os.rmdir(d)
        return None
    dst = os.path.join(WORK, '_archive', f"{safe}-{time.strftime('%Y%m%d-%H%M%S')}")
    while os.path.exists(dst):
        dst += '_'
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(d, dst)
    return dst


def duration(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path],
                       capture_output=True, text=True)
    return float(r.stdout.strip())


def encode(tour, fps, meta):
    d, safe = tdir(tour)
    with lock:
        state[safe] = {'state': 'encoding'}
    try:
        prof = master.PROFILES.get(meta.get('profile') or 'rec-720p30')
        if prof and prof.get('youtube'):
            return encode_youtube(tour, d, safe, prof, meta)
        events = json.load(open(os.path.join(d, 'events.json'))) if os.path.exists(os.path.join(d, 'events.json')) else []
        frames = sorted(f for f in os.listdir(os.path.join(d, 'frames')) if f.endswith('.jpg'))
        n = len(frames)
        total = n / fps
        video_only = os.path.join(d, 'video.mp4')
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-framerate', str(fps), '-i', os.path.join(d, 'frames', '%06d.jpg'),
                        '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                        video_only], check=True)
        name = os.path.basename(str(meta.get('file') or safe))
        out = os.path.join(OUT, f'{name}.mp4')
        part = os.path.join(OUT, f'.{name}.part.mp4')  # a failed encode leaves no half-written video in OUT
        if events:
            inputs, filt, labels = [], [], []
            for i, e in enumerate(events):
                inputs += ['-i', e['wav']]
                ms = max(0, int(round(e['t'])))
                filt.append(f'[{i + 1}:a]aresample=48000,adelay={ms}|{ms},apad[a{i}]')
                labels.append(f'[a{i}]')
            # recordings are ≈ −20 LUFS with peaks near 0 dBTP: +3 dB under a −1.5 dB limiter (≈ −17 LUFS)
            filt.append(f"{''.join(labels)}amix=inputs={len(events)}:normalize=0:duration=longest,atrim=0:{total:.3f},"
                        f"volume=3dB,alimiter=limit=0.84:attack=5:release=60:level=false[aout]")
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', video_only, *inputs, '-filter_complex', ';'.join(filt),
                            '-map', '0:v', '-map', '[aout]', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-ac', '2',
                            '-movflags', '+faststart', part], check=True)
        else:
            shutil.copy(video_only, part)
        os.replace(part, out)
        shutil.rmtree(os.path.join(d, 'frames'), ignore_errors=True)
        with lock:
            state[safe] = {'state': 'done', 'file': out, 'frames': n, 'seconds': round(total, 1), 'clips': len(events)}
    except Exception as ex:  # keep the frames for a retry
        with lock:
            state[safe] = {'state': 'error', 'error': str(ex)}


def encode_youtube(tour, d, safe, prof, meta):
    """A recording in a YouTube profile (rec.js drew the cold open, labels and the end-screen tail): frames →
    H.264 by the profile, sound mastered (master.py), final file in OUT. The picture without sound stays in
    WORK/<id>/video.mp4 for a later re-master of the sound (master.py <id> --music …)."""
    fdir = os.path.join(d, 'frames')
    exts = {f.rsplit('.', 1)[-1] for f in os.listdir(fdir) if '.' in f}
    if len(exts) != 1:
        raise RuntimeError(f'frames of mixed or no type in {fdir}: {exts}')
    ext = exts.pop()
    n = len(os.listdir(fdir))
    video_only = master.encode_frames(fdir, ext, prof, os.path.join(d, 'video.mp4'))
    name = os.path.basename(str(meta.get('file') or safe))
    out = os.path.join(OUT, f'{name}.mp4')
    rep = master.finish(tour, d, out, prof, VOICE, master.music_for(tour))
    shutil.rmtree(fdir, ignore_errors=True)
    with lock:
        state[safe] = {'state': 'done', 'file': out, 'frames': n, 'seconds': round(n / prof['fps'], 1),
                       'clips': len(json.load(open(os.path.join(d, 'events.json')))), 'profile': meta.get('profile'),
                       'loudnorm': rep.get('type'), 'music': rep.get('music')}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', '*')
        self.send_header('Access-Control-Allow-Private-Network', 'true')

    def reply(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.cors()
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def file(self, path, ctype, fix=lambda b: b):
        b = fix(open(path, 'rb').read())
        self.send_response(200)
        self.cors()
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.end_headers()

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == '/rec.js':
            # the recorder posts back to this server; the overlay layout (layout.js, a module) is inlined
            layout = re.sub(rb'^export ', b'', open(os.path.join(HERE, 'layout.js'), 'rb').read(), flags=re.M)
            return self.file(os.path.join(HERE, 'rec.js'), 'text/javascript; charset=utf-8',
                             lambda b: b.replace(b'http://127.0.0.1:5810', f'http://127.0.0.1:{PORT}'.encode())
                             .replace(b'/*LAYOUT*/', layout))
        if path == '/tours.json':
            return self.file(os.path.join(HERE, 'tours.json'), 'application/json')
        if path == '/profile':
            name = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(self.path).query)).get('name', 'rec-720p30')
            if name not in master.PROFILES:
                return self.reply({'error': f'no profile {name}'}, 404)
            return self.reply({'name': name, **master.PROFILES[name]})
        with lock:
            self.reply(state)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        body = self.rfile.read(int(self.headers.get('Content-Length') or 0))
        tour = q.get('tour', 'x')
        d, safe = tdir(tour)
        if u.path == '/begin':
            archive(d, safe)
            os.makedirs(os.path.join(d, 'frames'), exist_ok=True)
            json.dump([], open(os.path.join(d, 'events.json'), 'w'))
            with lock:
                state[safe] = {'state': 'recording'}
            return self.reply({'ok': True})
        if u.path == '/frame':
            if body.startswith(b'data:'):
                body = base64.b64decode(body.split(b',', 1)[1])
            ext = 'png' if q.get('ext') == 'png' else 'jpg'
            with open(os.path.join(d, 'frames', f"{int(q['n']):06d}.{ext}"), 'wb') as f:
                f.write(body)
            return self.reply({'ok': True})
        if u.path == '/thumb':
            # a thumbnail rendered by rec.js (R.thumb): OUT/<file>.thumb.png
            if body.startswith(b'data:'):
                body = base64.b64decode(body.split(b',', 1)[1])
            name = os.path.basename(q.get('file') or safe)
            out = os.path.join(OUT, f'{name}.thumb.png')
            with open(out, 'wb') as f:
                f.write(body)
            return self.reply({'ok': True, 'file': out, 'bytes': len(body)})
        if u.path == '/tts':
            text = body.decode('utf-8')
            ev = json.load(open(os.path.join(d, 'events.json')))
            k = len(ev)
            name = os.path.basename(q.get('file', ''))
            clip = os.path.join(VOICE, name)
            if not name or not os.path.isfile(clip):
                return self.reply({'error': f'no recording {name}'}, 404)
            dur = duration(clip)
            e = {'k': k, 't': float(q.get('t', '0')), 'text': text, 'dur': dur, 'wav': clip}
            # hook | intro | stop | outro, the stop's number and title (package.ts: chapters)
            for key in ('kind', 'title'):
                if q.get(key): e[key] = q[key]
            if q.get('stop'): e['stop'] = int(q['stop'])
            ev.append(e)
            json.dump(ev, open(os.path.join(d, 'events.json'), 'w'), ensure_ascii=False, indent=1)
            return self.reply({'dur': dur, 'k': k})
        if u.path == '/sleep':
            # the page waits on this reply: an idle main thread lets the browser collect garbage
            time.sleep(min(2.0, float(q.get('ms', '100')) / 1000))
            return self.reply({'ok': True})
        if u.path == '/log':
            with open(os.path.join(WORK, 'trace.log'), 'a', encoding='utf-8') as f:
                f.write(body.decode('utf-8') + '\n')
            return self.reply({'ok': True})
        if u.path == '/end':
            meta = json.loads(body.decode('utf-8') or '{}')
            json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'), ensure_ascii=False, indent=1)
            threading.Thread(target=encode, args=(tour, float(q.get('fps', '30')), meta), daemon=True).start()
            return self.reply({'ok': True})
        self.reply({'error': 'unknown'}, 404)


print(f'recording server on http://127.0.0.1:{PORT}  out={OUT}  work={WORK}  voice={VOICE}', flush=True)
ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()
