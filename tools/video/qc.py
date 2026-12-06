#!/usr/bin/env python3
"""Automatic QC of recorded tour videos (tools/video/README.md).

For every tour: the narration clips of the recording (WORK/<id>/events.json) are exactly the expected ones
in order (intro + every stop, the recordings the app plays: expected.ts), no clip overlaps the next or is
cut by the end of the video, both streams exist, 1280×720 at 30 fps, audio and video lengths agree,
integrated loudness −19.5…−15 LUFS and true peak ≤ −1 dBTP.

  python3 tools/video/qc.py [ids|all] [--out out/videos-new] [--work out/video-work]

Exit code 0 when every checked video is OK.
"""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NAMES = {t['id']: t['file'] for t in json.load(open(os.path.join(HERE, 'tours.json')))}

ap = argparse.ArgumentParser(description='QC of recorded tour videos')
ap.add_argument('tours', nargs='?', default='all', help="comma-separated tour ids or 'all' (default)")
ap.add_argument('--out', default=os.path.join(ROOT, 'out', 'videos-new'), help='folder with the .mp4 files')
ap.add_argument('--work', default=os.path.join(ROOT, 'out', 'video-work'), help="the recording server's work folder")
args = ap.parse_args()
args.out, args.work = os.path.abspath(args.out), os.path.abspath(args.work)
only = list(NAMES) if args.tours == 'all' else args.tours.split(',')
for t in only:
    if t not in NAMES: sys.exit(f'unknown tour {t!r} (tools/video/tours.json)')

exp_file = os.path.join(args.work, 'expected.json')
os.makedirs(args.work, exist_ok=True)
subprocess.run(['npx', 'tsx', os.path.join(HERE, 'expected.ts'), exp_file], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
exp = json.load(open(exp_file))


def probe(f):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                        'stream=codec_type,codec_name,width,height,avg_frame_rate,duration:format=duration', '-of', 'json', f],
                       capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {}


def loud(f):
    r = subprocess.run(['ffmpeg', '-nostats', '-i', f, '-vn', '-af', 'ebur128=peak=true', '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    I = tp = None
    for line in r.splitlines():
        line = line.strip()
        if line.startswith('I:'): I = float(line.split()[1])
        if line.startswith('Peak:'): tp = float(line.split()[1])
    return I, tp


ok_all = True
for tour in only:
    name = NAMES[tour]
    f = os.path.join(args.out, name + '.mp4')
    ev_file = os.path.join(args.work, tour, 'events.json')
    if not os.path.exists(f) or not os.path.exists(ev_file):
        print(f'{tour:12s} {name}.mp4  NO VIDEO' if not os.path.exists(f) else f'{tour:12s} {name}.mp4  NO {ev_file}')
        ok_all = False
        continue
    ev = json.load(open(ev_file))
    files = [os.path.basename(e['wav']) for e in ev]
    want = [x['file'] for x in exp.get(tour, [])]
    probs = []
    if 'MISSING' in want:
        probs.append(f"{want.count('MISSING')} texts have no recording (npx tsx tools/voice.ts check)")
    if files != want:
        i = next((i for i, (a, b) in enumerate(zip(files, want)) if a != b), min(len(files), len(want)))
        probs.append(f'narration differs: got {len(files)} clips, want {len(want)}; first difference at clip {i}')
    for a, b in zip(ev, ev[1:]):
        if a['t'] / 1000 + a['dur'] > b['t'] / 1000 + 0.01:
            probs.append(f"clip {a['k']} overlaps {b['k']}: ends {a['t'] / 1000 + a['dur']:.2f} > {b['t'] / 1000:.2f}")
    p = probe(f)
    if 'duration' not in p.get('format', {}):
        print(f'{tour:12s} {name}.mp4  PROBLEMS: unreadable video (ffprobe)')
        ok_all = False
        continue
    dur = float(p['format']['duration'])
    st = {s['codec_type']: s for s in p.get('streams', [])}
    if 'audio' not in st or 'video' not in st:
        probs.append('missing stream')
    v = st.get('video', {})
    if (v.get('width'), v.get('height')) != (1280, 720):
        probs.append(f"size {v.get('width')}×{v.get('height')}")
    if v.get('avg_frame_rate') not in ('30/1', '30'):
        probs.append(f"frame rate {v.get('avg_frame_rate')}")
    if ev and ev[-1]['t'] / 1000 + ev[-1]['dur'] > dur + 0.05:
        probs.append(f"last clip cut: ends {ev[-1]['t'] / 1000 + ev[-1]['dur']:.1f} > {dur:.1f}")
    vd, ad = float(v.get('duration', dur)), float(st.get('audio', {}).get('duration', dur))
    if abs(vd - ad) > 0.3:
        probs.append(f'audio/video lengths differ {vd:.2f}/{ad:.2f}')
    I, tp = loud(f)
    if I is None or not (-19.5 <= I <= -15):
        probs.append(f'loudness {I} LUFS')
    if tp is not None and tp > -1.0:
        probs.append(f'true peak {tp} dBTP')
    gaps = [b['t'] / 1000 - (a['t'] / 1000 + a['dur']) for a, b in zip(ev, ev[1:])]
    print(f"{tour:12s} {name}.mp4 {dur / 60:4.1f} min {os.path.getsize(f) / 1e6:4.0f} MB clips {len(files)}/{len(want)} "
          f"I={I} TP={tp} pauses {min(gaps) if gaps else 0:.1f}–{max(gaps) if gaps else 0:.1f} s  "
          f"{'OK' if not probs else 'PROBLEMS: ' + '; '.join(probs)}")
    ok_all &= not probs
print('ALL OK' if ok_all else 'SOME PROBLEMS')
sys.exit(0 if ok_all else 1)
