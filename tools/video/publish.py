#!/usr/bin/env python3
"""Publish recorded tour videos and check their upload (tools/video/README.md).

Publish only after qc.py and the visual review, and only when the owner has agreed: people watch the videos on
Yandex Disk. Every published version has its own folder there, Video/v1, Video/v2, …; older versions stay.

  python3 tools/video/publish.py publish <ids|all> --to vN   for each tour: out/videos-ru/<file>.mp4 (--from) →
                                                     out/videos/<file>.mp4 (the replaced one → out/videos-prev/),
                                                     then a copy into the Yandex Disk folder Video/vN, compared
                                                     byte by byte
  python3 tools/video/publish.py check [ids|all]     upload state of the published videos (the Yandex Disk
                                                     client's sync log, only entries after the publish)

The Russian videos only: the names are those of tools/video/tours.json. Nothing is moved unless every requested video exists and the Yandex Disk folder is writable (--local skips the
copy). A different video of the same name already in Video/vN is not overwritten without --replace. Other
videos of the source folder are listed and left alone. A backup in out/videos-prev is never overwritten: an older
one is renamed <file>.<its time>.mp4.
Environment: YADISK_VIDEO_DIR — the local Yandex Disk folder holding the version folders (default
~/Yandex.Disk.localized/projects/Human/Video); YADISK_REMOTE — the same folder as the sync log names it (default
projects/Human/Video).
"""
import argparse, datetime, filecmp, glob, json, os, re, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NAMES = {t['id']: t['file'] for t in json.load(open(os.path.join(HERE, 'tours.json')))}
NEW, CUR, PREV = (os.path.join(ROOT, 'out', d) for d in ('videos-ru', 'videos', 'videos-prev'))
YD = os.environ.get('YADISK_VIDEO_DIR') or os.path.expanduser('~/Yandex.Disk.localized/projects/Human/Video')
REMOTE = os.environ.get('YADISK_REMOTE') or 'projects/Human/Video'
STAMP = os.path.join(CUR, '.published.json')  # file → {time (ISO), remote path}, for `check`

ap = argparse.ArgumentParser(description='Publish tour videos / check their upload')
ap.add_argument('action', choices=['publish', 'check'])
ap.add_argument('tours', nargs='?', help="comma-separated tour ids or 'all' (required for publish)")
ap.add_argument('--to', metavar='vN', help='the Yandex Disk version folder to publish into (required for publish)')
ap.add_argument('--from', dest='src', default=NEW, help='the folder with the new videos (default out/videos-ru)')
ap.add_argument('--replace', action='store_true', help='overwrite a different video of the same name in that folder')
ap.add_argument('--local', action='store_true', help='publish into out/videos only, no Yandex Disk copy')
args = ap.parse_args()
NEW = os.path.abspath(args.src)


def files_of(spec):
    ids = list(NAMES) if spec == 'all' else spec.split(',')
    bad = [i for i in ids if i not in NAMES]
    if bad:
        sys.exit(f"unknown tour id(s) {', '.join(bad)} (tools/video/tours.json)")
    return [NAMES[i] + '.mp4' for i in ids]


def stamps():
    try:
        st = json.load(open(STAMP))
    except (OSError, ValueError):
        return {}
    # the first stamps were bare times of a copy into the Video folder itself
    return {f: v if isinstance(v, dict) else {'time': v, 'remote': f'{REMOTE}/{f}'} for f, v in st.items()}


def versions():
    found = [d for d in os.listdir(YD) if re.fullmatch(r'v\d+', d)] if os.path.isdir(YD) else []
    return sorted(found, key=lambda d: int(d[1:]))


if args.action == 'publish':
    if not args.tours:
        sys.exit("name the tours to publish: publish <ids|all> (the ones that passed QC and the review)")
    files = files_of(args.tours)
    missing = [f for f in files if not os.path.isfile(os.path.join(NEW, f))]
    if missing:
        sys.exit(f"not in {os.path.relpath(NEW, ROOT)}: {', '.join(missing)} — nothing moved")
    dest = None
    if not args.local:
        if not (os.path.isdir(YD) and os.access(YD, os.W_OK)):
            sys.exit(f'no writable Yandex Disk folder {YD} (set YADISK_VIDEO_DIR, or --local) — nothing moved')
        have = versions()
        if not args.to:
            nxt = f'v{int(have[-1][1:]) + 1}' if have else 'v1'
            sys.exit(f"name the Yandex Disk version folder: --to {nxt} (there are: {', '.join(have) or 'none'})"
                     ' — nothing moved')
        if not re.fullmatch(r'v\d+', args.to):
            sys.exit(f'--to takes a version folder name like v3, not {args.to!r} — nothing moved')
        dest = os.path.join(YD, args.to)
        clash = [f for f in files if os.path.exists(os.path.join(dest, f))
                 and not filecmp.cmp(os.path.join(NEW, f), os.path.join(dest, f), shallow=False)]
        if clash and not args.replace:
            sys.exit(f"Yandex Disk {args.to} already has other {', '.join(clash)}: pick a new folder, or --replace"
                     ' — nothing moved')
        os.makedirs(dest, exist_ok=True)
    os.makedirs(CUR, exist_ok=True)
    os.makedirs(PREV, exist_ok=True)
    st = stamps()
    for f in files:
        src, dst, bak = os.path.join(NEW, f), os.path.join(CUR, f), os.path.join(PREV, f)
        if os.path.exists(dst):
            if os.path.exists(bak) and not filecmp.cmp(bak, dst, shallow=False):
                t = datetime.datetime.fromtimestamp(os.path.getmtime(bak)).strftime('%Y%m%d-%H%M%S')
                os.replace(bak, os.path.join(PREV, f'{f[:-4]}.{t}.mp4'))
            os.replace(dst, bak)
            print(f'out/videos-prev/{f}  ← the replaced version')
        shutil.move(src, dst)
        print(f'out/videos/{f}')
        if dest:
            st[f] = {'time': datetime.datetime.now().isoformat(timespec='seconds'), 'remote': f'{REMOTE}/{args.to}/{f}'}
            shutil.copyfile(dst, os.path.join(dest, f))
            if not filecmp.cmp(dst, os.path.join(dest, f), shallow=False):
                sys.exit(f'Yandex Disk copy of {f} differs; copy again: cp out/videos/{f} "{dest}/"')
            print(f'  → Yandex Disk {args.to}/{f}')
    json.dump(st, open(STAMP, 'w'), indent=1)
    rest = sorted(os.path.basename(p) for p in glob.glob(os.path.join(NEW, '*.mp4')))
    if rest:
        print(f"left in {os.path.relpath(NEW, ROOT)} (not published): {', '.join(rest)}")
    if dest:
        print('the Yandex Disk client uploads them now: python3 tools/video/publish.py check')
    sys.exit(0)

# check: the sync log's lines start with the time as YMMDD-HHMMSS.mmm (one digit of the year)
logs = sorted(glob.glob(os.path.expanduser('~/Library/Application Support/Yandex.Disk.2/*/sync_core.log')),
              key=os.path.getmtime)
if not logs:
    sys.exit('no Yandex Disk sync log found')
lines = open(logs[-1], encoding='utf-8', errors='replace').read().splitlines()
now = datetime.datetime.now()


def when(line):
    m = re.match(r'(\d)(\d{4}-\d{6})', line)
    if not m:
        return None
    year = now.year - now.year % 10 + int(m.group(1))
    if year > now.year:
        year -= 10
    try:
        return datetime.datetime.strptime(f'{year}{m.group(2)}', '%Y%m%d-%H%M%S')
    except ValueError:
        return None


st = stamps()
ok_all = True
for f in files_of(args.tours or 'all'):
    p = os.path.join(CUR, f)
    if not os.path.exists(p):
        print(f'{f:28s} not in out/videos')
        ok_all = False
        continue
    stamp = st.get(f)
    since = datetime.datetime.fromisoformat(stamp['time']) - datetime.timedelta(seconds=5) if stamp else None
    remote = stamp['remote'] if stamp else f'{REMOTE}/{f}'
    q = f'"{remote}"'
    state, size = 'waiting for the Yandex Disk client', None
    for line in lines:
        if q not in line:
            continue
        t = when(line)
        if since and (t is None or t < since):
            continue
        if f'PUT {q} OK' in line or f'<upload of {q}> : finished and removed' in line:
            state = 'uploaded'
        elif 'ERROR' in line and state != 'uploaded':
            state = 'ERROR (the client retries by itself; check again later)'
        elif re.search(rf'PUT {re.escape(q)} (\d+) / (\d+)', line) and state != 'uploaded':
            a, b = map(int, re.search(rf'PUT {re.escape(q)} (\d+) / (\d+)', line).groups())
            state = f'uploading {100 * a // max(b, 1)}%'
        m = re.search(rf'REMOTE {re.escape(q)} \S+ \S+ (\d+) file', line)
        if m:
            size = int(m.group(1))
    if state == 'uploaded' and size is not None and size != os.path.getsize(p):
        state = f'uploaded, but the server reports {size} bytes, the local file has {os.path.getsize(p)}'
    where = remote[len(REMOTE) + 1:] if remote.startswith(REMOTE + '/') else remote
    print(f'{where:31s} {state}' + ('' if since else '  (no publish time recorded: the whole log counts)'))
    ok_all &= state == 'uploaded'
sys.exit(0 if ok_all else 1)
