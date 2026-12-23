#!/usr/bin/env python3
"""Server of the clean-picture recorder plate.js (see tools/video/README.md).

plate.js renders a tour in simulated time and posts every frame here; the frames go straight into an encoder, one
video per segment (nothing is kept as pictures on disk). At the end the segments and timeline.json become the plate
of the tour, out/plates/<id>/, from which compose.py makes the video in any language.

  python3 tools/video/plateserver.py [--plates out/plates] [--port 5810]

GET  /plate.js                    the recorder (with this server's address)
GET  /tours.json                  the tours: id, video file name, «rec» (how the tour is recorded)
GET  /profile?name=P              a profile of tools/video/profile.json
GET  /durations?tour=ID           {stop number: longest narration in seconds} over tools/video/voice/*.json
GET  /status                      {plate: {state: recording | done | error, frames, …}}
POST /begin?plate=P&profile=F     start: segments go to PLATES/P.new; &patch=1: they will replace those of the plate P
POST /seg?plate=P&name=N          the following frames belong to segment N
POST /frame?plate=P               body: a JPEG frame (raw or a data: URL)
POST /end?plate=P                 body: JSON timeline; checks the frame counts and puts the plate in place
                                  (the previous one stays in PLATES/P.prev)
POST /fail?plate=P                body: the recorder's error
POST /thumb?file=NAME             body: PNG -> PLATES/thumbs/NAME.png
POST /sleep?ms=N                  replies after N ms (≤ 2 s): the page idles meanwhile (garbage collection)
POST /log                         body: one line appended to PLATES/trace.log
"""
import argparse, base64, glob, hashlib, json, os, shutil, subprocess, sys, threading, time, urllib.parse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import master  # noqa: E402  (x264 settings, colour tags)

ap = argparse.ArgumentParser(description='Server of the clean-picture recorder')
ap.add_argument('--plates', default=os.path.join(ROOT, 'out', 'plates'))
ap.add_argument('--port', type=int, default=5810)
args = ap.parse_args()
PLATES, PORT = os.path.abspath(args.plates), args.port
os.makedirs(PLATES, exist_ok=True)
state, lock = {}, threading.Lock()
enc = {}  # plate → {'p': encoder process, 'name', 'prof'}


def safe(name):
    return ''.join(c for c in name if c.isalnum() or c in '_-') or 'x'


def frames_of(f):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries',
                        'stream=nb_read_packets', '-of', 'csv=p=0', f], capture_output=True, text=True)
    return int(r.stdout.strip().strip(',') or 0)


def close(plate):
    """Finish the open segment's encoder."""
    e = enc.get(plate)
    if e and e.get('p'):
        e['p'].stdin.close()
        err = e['p'].stderr.read().decode()
        if e['p'].wait():
            raise RuntimeError(f"encoder of {e['name']}: {err[-600:]}")
        e['p'] = None


def open_seg(plate, name):
    close(plate)
    if os.path.exists(os.path.join(PLATES, plate + '.new', name + '.mp4')):
        raise RuntimeError(f'the segment {name} comes a second time: the first one is kept')
    P = enc[plate]['prof']
    vf = (f"scale={P['width']}:{P['height']}:flags=lanczos+accurate_rnd+full_chroma_int:in_color_matrix=bt601:in_range=pc:"
          f'out_color_matrix=bt709:out_range=tv,format=yuv420p,{master.COLOR_TAGS}')
    enc[plate].update(name=name, p=subprocess.Popen(
        ['ffmpeg', '-y', '-v', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', str(P['fps']), '-i', '-', '-vf', vf,
         *master.x264(P), '-an', os.path.join(PLATES, plate + '.new', name + '.mp4')],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE))


def finish(plate, tl):
    """Check the segments and put them in place of the previous plate (or into it: a patch)."""
    close(plate)
    new, cur = os.path.join(PLATES, plate + '.new'), os.path.join(PLATES, plate)
    with open(os.path.join(new, 'timeline.json'), 'w', encoding='utf-8') as f:  # kept if a check below fails
        json.dump(tl, f, ensure_ascii=False, indent=1)
    for s in tl['segments']:
        f = os.path.join(new, s['file'])
        if frames_of(f) != s['frames']:
            raise RuntimeError(f"{s['file']}: {frames_of(f)} frames, {s['frames']} were sent")
        s['hash'] = hashlib.md5(open(f, 'rb').read()).hexdigest()[:12]
    tl['recorded'] = time.strftime('%Y-%m-%d %H:%M')
    if enc[plate]['patch']:
        old = json.load(open(os.path.join(cur, 'timeline.json')))
        by = {s['file']: s for s in tl['segments']}
        unknown = set(by) - {s['file'] for s in old['segments']}
        if unknown or [old[k] for k in ('width', 'height', 'fps', 'cinema')] != [tl[k] for k in ('width', 'height', 'fps', 'cinema')]:
            raise RuntimeError(f'the new segments do not fit the plate {plate}: {sorted(unknown) or "another format"}')
        for f in by:
            os.replace(os.path.join(new, f), os.path.join(cur, f))
        old['segments'] = [{**by[s['file']], 'patched': tl['recorded']} if s['file'] in by else s for s in old['segments']]
        tl = old
        shutil.rmtree(new)
    else:
        prev = cur + '.prev'
        if os.path.isdir(cur):
            shutil.rmtree(prev, ignore_errors=True)
            os.rename(cur, prev)
        os.rename(new, cur)
    with open(os.path.join(cur, 'timeline.json'), 'w', encoding='utf-8') as f:
        json.dump(tl, f, ensure_ascii=False, indent=1)
    return sum(s['frames'] for s in tl['segments'])


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def send(self, b, ctype, code=200):
        self.send_response(code)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', '*')
        self.send_header('Access-Control-Allow-Private-Network', 'true')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def reply(self, obj, code=200):
        self.send(json.dumps(obj, ensure_ascii=False).encode(), 'application/json', code)

    def do_OPTIONS(self):
        self.send(b'', 'text/plain')

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        if u.path == '/plate.js':
            b = open(os.path.join(HERE, 'plate.js'), 'rb').read()
            return self.send(b.replace(b'http://127.0.0.1:5810', f'http://127.0.0.1:{PORT}'.encode()), 'text/javascript; charset=utf-8')
        if u.path == '/tours.json':
            return self.send(open(os.path.join(HERE, 'tours.json'), 'rb').read(), 'application/json')
        if u.path == '/profile':
            name = q.get('name', '')
            return self.reply({'name': name, **master.PROFILES[name]}) if name in master.PROFILES else self.reply({'error': f'no profile {name}'}, 404)
        if u.path == '/durations':
            out = {}
            for f in glob.glob(os.path.join(HERE, 'voice', '*.json')):
                for cid, m in json.load(open(f)).items():
                    tour, n = cid.rsplit('_', 1)
                    if tour == q.get('tour'):
                        out[int(n)] = max(out.get(int(n), 0), m['dur'])
            return self.reply(out)
        with lock:
            self.reply(state)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        body = self.rfile.read(int(self.headers.get('Content-Length') or 0))
        plate = safe(q.get('plate', ''))
        try:
            if u.path == '/frame':
                if body.startswith(b'data:'):
                    body = base64.b64decode(body.split(b',', 1)[1])
                enc[plate]['p'].stdin.write(body)
                state[plate]['frames'] += 1
                return self.reply({'ok': True})
            if u.path == '/begin':
                if q.get('patch') and not os.path.exists(os.path.join(PLATES, plate, 'timeline.json')):
                    raise RuntimeError(f'no plate {plate} to put the segments into')
                if enc.get(plate, {}).get('p'):
                    enc[plate]['p'].kill()
                shutil.rmtree(os.path.join(PLATES, plate + '.new'), ignore_errors=True)
                os.makedirs(os.path.join(PLATES, plate + '.new'))
                enc[plate] = {'p': None, 'prof': master.PROFILES[q['profile']], 'patch': bool(q.get('patch')), 't0': time.time()}
                state[plate] = {'state': 'recording', 'frames': 0}
                return self.reply({'ok': True})
            if u.path == '/seg':
                open_seg(plate, safe(q['name']))
                return self.reply({'ok': True})
            if u.path == '/end':
                n = finish(plate, json.loads(body.decode('utf-8')))
                state[plate].update(state='done', plate_frames=n, minutes=round((time.time() - enc[plate]['t0']) / 60, 1))
                return self.reply({'ok': True, 'frames': n})
            if u.path == '/fail':
                state[plate] = {**state.get(plate, {'frames': 0}), 'state': 'error', 'error': body.decode('utf-8')[:600]}
                return self.reply({'ok': True})
            if u.path == '/thumb':
                d = os.path.join(PLATES, 'thumbs')
                os.makedirs(d, exist_ok=True)
                out = os.path.join(d, safe(q['file']) + '.png')
                with open(out, 'wb') as f:
                    f.write(base64.b64decode(body.split(b',', 1)[1]))
                return self.reply({'ok': True, 'file': out})
            if u.path == '/sleep':
                # the page waits on this reply: an idle main thread lets the browser collect garbage
                time.sleep(min(2.0, float(q.get('ms', '100')) / 1000))
                return self.reply({'ok': True})
            if u.path == '/log':
                with open(os.path.join(PLATES, 'trace.log'), 'a', encoding='utf-8') as f:
                    f.write(body.decode('utf-8') + '\n')
                return self.reply({'ok': True})
        except Exception as ex:
            with lock:
                state[plate] = {**state.get(plate, {'frames': 0}), 'state': 'error', 'error': str(ex)[:600]}
            return self.reply({'error': str(ex)}, 500)
        self.reply({'error': 'unknown'}, 404)


if __name__ == '__main__':
    print(f'recording server on http://127.0.0.1:{PORT}  plates={PLATES}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()
