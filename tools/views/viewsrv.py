#!/usr/bin/env python3
"""View render service (tools/views/README.md): the dev page renders camera poses and tour stops on request.

The page (views.js, loaded by http://localhost:5173/?devtool=http://127.0.0.1:5820/views.js — again after
every Vite reload) takes jobs from this queue, places the camera, lets the LOD settle and posts a JPEG per
shot; clients (shoot.ts) submit a job and wait for its shots. Several pages (tabs) may serve the queue; a
job whose page stops reporting (reloaded, crashed) for 15 s goes back to the queue.

  python3 tools/views/viewsrv.py [--port 5820] [--out out/views]

POST /submit                JSON job → {"id"}: {"kind": "tour", "def": TourDef, "stops"?: [1-based]} |
                            {"kind": "poses", "poses": [{pos, look, scale, layers?, xray?, name?}]} |
                            {"kind": "pois", "ids": [...]}
GET  /wait?id=&timeout=     blocks until the job is done → {"status", "shots": [{file, meta}], "error"}
GET  /status                queue summary
(page) GET /views.js, GET /next?inst=, POST /shot?id=&k=, POST /done?id=, POST /sleep?ms=
"""
import argparse, base64, json, os, threading, time, urllib.parse, uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser(description='View render service')
ap.add_argument('--port', type=int, default=5820)
ap.add_argument('--out', default=os.path.join(ROOT, 'out', 'views'))
args = ap.parse_args()
OUT = os.path.abspath(args.out)
os.makedirs(OUT, exist_ok=True)
jobs, queue = {}, []
cond = threading.Condition()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', '*')
        self.send_header('Access-Control-Allow-Private-Network', 'true')

    def reply(self, obj, code=200, ctype='application/json', raw=None):
        b = raw if raw is not None else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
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
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        if u.path == '/views.js':
            b = open(os.path.join(HERE, 'views.js'), 'rb').read().replace(b'http://127.0.0.1:5820', f'http://127.0.0.1:{args.port}'.encode())
            return self.reply(None, ctype='text/javascript; charset=utf-8', raw=b)
        if u.path == '/next':
            inst = q.get('inst', '')
            deadline = time.time() + 20
            with cond:
                while True:
                    now = time.time()
                    for jid in list(jobs):
                        j = jobs[jid]
                        # its page went silent (reloaded / crashed; a working page reports every ≈ 0.5 s):
                        # back to the queue
                        if j['status'] == 'running' and now - j['t'] > 15:
                            j['status'] = 'queued'; j['shots'] = []; queue.insert(0, jid)
                    if queue:
                        jid = queue.pop(0)
                        j = jobs[jid]
                        j['status'], j['inst'], j['t'] = 'running', inst, now
                        return self.reply(dict(j['job'], id=jid))
                    if now > deadline:
                        return self.reply(None, code=204, raw=b'')
                    cond.wait(timeout=deadline - now)
        if u.path == '/wait':
            jid = q.get('id', '')
            deadline = time.time() + float(q.get('timeout', '900'))
            with cond:
                while jid in jobs and jobs[jid]['status'] not in ('done', 'error') and time.time() < deadline:
                    cond.wait(timeout=max(0.1, deadline - time.time()))
                j = jobs.get(jid)
                if not j:
                    return self.reply({'status': 'unknown'}, 404)
                return self.reply({'status': j['status'] if j['status'] in ('done', 'error') else 'timeout',
                                   'shots': j['shots'], 'error': j.get('error')})
        if u.path == '/status':
            with cond:
                return self.reply({'queue': len(queue), 'jobs': {k: v['status'] for k, v in jobs.items()}})
        self.reply({'error': 'unknown'}, 404)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        body = self.rfile.read(int(self.headers.get('Content-Length') or 0))
        if u.path == '/submit':
            job = json.loads(body.decode('utf-8'))
            jid = uuid.uuid4().hex[:8]
            with cond:
                jobs[jid] = {'job': job, 'status': 'queued', 'shots': [], 'inst': '', 't': time.time()}
                queue.append(jid)
                cond.notify_all()
            return self.reply({'id': jid, 'ahead': len(queue) - 1})
        if u.path == '/shot':
            jid, k = q.get('id', ''), int(q.get('k', '0'))
            d = json.loads(body.decode('utf-8'))
            img = d.get('img', '')
            name = f'{jid}_{k:02d}.jpg'
            with open(os.path.join(OUT, name), 'wb') as f:
                f.write(base64.b64decode(img.split(',', 1)[1]) if img.startswith('data:') else b'')
            with cond:
                if jid in jobs:
                    jobs[jid]['shots'].append({'file': os.path.join(OUT, name), 'meta': d.get('meta', {})})
                    jobs[jid]['t'] = time.time()
            return self.reply({'ok': True})
        if u.path == '/done':
            jid = q.get('id', '')
            d = json.loads(body.decode('utf-8') or '{}')
            with cond:
                if jid in jobs:
                    jobs[jid]['status'] = 'error' if d.get('error') else 'done'
                    jobs[jid]['error'] = d.get('error')
                    cond.notify_all()
            return self.reply({'ok': True})
        if u.path == '/sleep':
            # the page reports its job alive while it waits here
            with cond:
                j = jobs.get(q.get('id', ''))
                if j and j['status'] == 'running':
                    j['t'] = time.time()
            time.sleep(min(2.0, float(q.get('ms', '100')) / 1000))
            return self.reply({'ok': True})
        self.reply({'error': 'unknown'}, 404)


print(f'view server on http://127.0.0.1:{args.port}  out={OUT}', flush=True)
ThreadingHTTPServer(('127.0.0.1', args.port), H).serve_forever()
