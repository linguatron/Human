#!/usr/bin/env python3
"""Material for the visual review of recorded tour videos (tools/video/README.md).

For every tour writes into out/video-work/<lang>/review/:
  sheets/<file>_NN.jpg   contact sheets: 4×4 tiles, one frame every 4 s, row-major
                         (tile i, 0-based, of sheet NN = ((NN−1)·16 + i)·4 s)
  timeline/<file>.txt    narration clips with their video times and texts (clip 0 = the opening line)
  joins/<file>.jpg       the frame before and after every joint of two segments, side by side
  detect.txt             black (blackdetect) and frozen (freezedetect, ≥ 4 s) stretches, one line per video
                         (lines of videos not processed in this run are kept); expected ones:
                         the end-screen tail is «frozen» once the slow zoom has ended, and fades to black

  python3 tools/video/review_prep.py en [ids|all]
"""
import argparse, glob, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import compose  # noqa: E402

ap = argparse.ArgumentParser(description='Contact sheets, joints, narration timelines and black/freeze detection')
ap.add_argument('lang')
ap.add_argument('tours', nargs='?', default='all', help="comma-separated tour ids or 'all' (default)")
args = ap.parse_args()
OUT, WORK = os.path.join(ROOT, 'out', f'videos-{args.lang}'), os.path.join(ROOT, 'out', 'video-work', args.lang)
NAMES = {t: v['file'] for t, v in compose.load_language(args.lang)['tours'].items()}
only = list(NAMES) if args.tours == 'all' else args.tours.split(',')
for t in only:
    if t not in NAMES: sys.exit(f'unknown tour {t!r} (tools/video/tours.json)')

R = os.path.join(WORK, 'review')
os.makedirs(os.path.join(R, 'sheets'), exist_ok=True)
os.makedirs(os.path.join(R, 'timeline'), exist_ok=True)
DETECT = os.path.join(R, 'detect.txt')
detect = {}
if os.path.exists(DETECT):
    for line in open(DETECT, encoding='utf-8'):
        if ': ' in line:
            detect[line.split(': ', 1)[0]] = line.rstrip('\n')
for tour in only:
    name = NAMES[tour]
    f = os.path.join(OUT, name + '.mp4')
    if not os.path.exists(f):
        print(f'{tour}: no {f}')
        continue
    for old in glob.glob(os.path.join(R, 'sheets', f'{name}_*.jpg')) + [os.path.join(R, 'timeline', f'{name}.txt')]:
        if os.path.exists(old):
            os.remove(old)
    # the tiles are the frames at exactly 0, 4, 8 … s: picked by frame number (fps=1/4 with round=up gave the
    # frames at 4, 8, 12 … s — one tile late — and the default rounding ≈2 s late ones)
    rate = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=r_frame_rate',
                           '-of', 'csv=p=0', f], capture_output=True, text=True).stdout.strip() or '30/1'
    num, den = (rate.split('/') + ['1'])[:2]
    fps = float(num) / float(den or 1)
    step = max(1, round(4 * fps))
    ev_file = os.path.join(WORK, tour, 'events.json')
    meta_file = os.path.join(WORK, tour, 'meta.json')
    meta = json.load(open(meta_file)) if os.path.exists(meta_file) else {}
    if not os.path.exists(ev_file):
        print(f'{tour}: no {ev_file} — no timeline')
    else:
        ev = json.load(open(ev_file))
        with open(os.path.join(R, 'timeline', f'{name}.txt'), 'w', encoding='utf-8') as out:
            fr = meta.get('frames', 0)
            out.write(f"{name}.mp4 — tour '{tour}' «{meta.get('title', '')}», {fr} frames at {fps:g} fps ({fr / fps:.1f} s)\n")
            out.write('Narration clips (video time in s): the opening line, one per stop, the closing line:\n')
            for e in ev:
                out.write(f"  #{e['k']:2d}  {e['t'] / 1000:7.1f} – {e['t'] / 1000 + e['dur']:7.1f}  {e['text']}\n")
    # the sheets, the joints and the detection from one decoding of the video
    cuts = [round(x['start'] * fps) for x in meta.get('segments', [])[1:]]
    pick = '+'.join(f'eq(n\\,{c - 1})+eq(n\\,{c})' for c in cuts) or '0'
    os.makedirs(os.path.join(R, 'joins'), exist_ok=True)
    log = subprocess.run(['ffmpeg', '-nostats', '-hide_banner', '-y', '-i', f, '-an', '-filter_complex',
                          f"[0:v]split=3[a][b][c];[a]select='not(mod(n\\,{step}))',scale=480:-1,tile=4x4[sheets];"
                          f"[b]select='{pick}',scale=480:-1,tile=4x{max(1, -(-len(cuts) // 2))}[joins];"
                          '[c]blackdetect=d=0.5:pix_th=0.08,freezedetect=n=-60dB:d=4[detect]',
                          '-map', '[sheets]', '-fps_mode', 'passthrough', os.path.join(R, 'sheets', f'{name}_%02d.jpg'),
                          '-map', '[joins]', '-fps_mode', 'passthrough', '-update', '1', os.path.join(R, 'joins', f'{name}.jpg'),
                          '-map', '[detect]', '-f', 'null', '-'], capture_output=True, text=True, check=True).stderr
    marks = re.findall(r'(black_start:\S+ black_end:\S+|freeze_start: \S+|freeze_end: \S+)', log)
    detect[name] = f"{name}: {' '.join(marks) or '—'}"
    print(f'{tour}: {len(glob.glob(os.path.join(R, "sheets", f"{name}_*.jpg")))} sheets')
with open(DETECT, 'w', encoding='utf-8') as out:
    out.write('\n'.join(detect[k] for k in sorted(detect)) + '\n')
print(f'→ {R}')
