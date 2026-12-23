#!/usr/bin/env python3
"""Wait until the plate server has recorded the given tours (tools/video/README.md).

  python3 tools/video/wait.py [ids|all] [--limit 7200] [--stall 180] [--port 5810]

Prints and exits with: ALL DONE (0), ERROR (1: the recorder or an encoder failed), STALLED (2: no new frame and no state change
for --stall seconds — the tab crashed, was reloaded or the recorder threw: check __rec.error), TIMEOUT (3),
NO SERVER (4: the recording server does not answer).
"""
import argparse, json, os, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description='Wait for the clean pictures of tours')
ap.add_argument('tours', nargs='?', default='all', help="comma-separated tour ids or 'all' (default)")
ap.add_argument('--limit', type=float, default=7200, help='give up after this many seconds')
ap.add_argument('--stall', type=float, default=180, help='seconds without progress that count as a stall')
ap.add_argument('--port', type=int, default=5810)
args = ap.parse_args()
want = [t['id'] for t in json.load(open(os.path.join(HERE, 'tours.json')))] if args.tours == 'all' else args.tours.split(',')

t0 = since = time.time()
last = None
while True:
    try:
        st = json.load(urllib.request.urlopen(f'http://127.0.0.1:{args.port}/status'))
    except (urllib.error.URLError, OSError) as e:
        print(f'NO SERVER on port {args.port}: {e} — is tools/video/plateserver.py running?')
        sys.exit(4)
    states = {k: st.get(k, {}).get('state', '-') for k in want}
    errs = {k: st[k] for k in want if st.get(k, {}).get('state') == 'error'}
    if errs:
        print('ERROR', json.dumps(errs, ensure_ascii=False))
        sys.exit(1)
    if all(s == 'done' for s in states.values()):
        print('ALL DONE', json.dumps({k: st[k] for k in want}, ensure_ascii=False))
        sys.exit(0)
    n = sum(st.get(k, {}).get('frames', 0) for k in want)
    sig = (json.dumps(states), n)
    if sig != last:
        last, since = sig, time.time()
    if time.time() - since > args.stall:
        print('STALLED', states, f'{n} frames')
        sys.exit(2)
    if time.time() - t0 > args.limit:
        print('TIMEOUT', states, f'{n} frames')
        sys.exit(3)
    time.sleep(15)
