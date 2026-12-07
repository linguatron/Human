#!/usr/bin/env python3
"""Automatic QC of recorded tour videos (tools/video/README.md). The format comes from a profile of
tools/video/profile.json.

For every tour: the narration clips of the recording (WORK/<id>/events.json) are exactly the expected ones
in order (intro + every stop, the recordings the app plays: expected.ts), no clip overlaps the next or is
cut by the end of the video, both streams exist, the profile's size and frame rate, audio and video lengths
agree, integrated loudness and true peak within the profile's limits.

With a YouTube profile (yt-v1-720p30, yt-v2-1440p60) the videos are OUT/<NN_name>/<NN_name>.mp4 of the
package (remaster.py, package.ts) and QC also checks: BT.709 limited range with all four colour tags, H.264
High with 2 B-frames, keyframes at least every keyint frames, AAC-LC 48 kHz stereo, moov before mdat and no
edit lists, a tail of tailS…tailS+2.5 s after the last narration, chapters.txt and the .ru.srt subtitles
against YouTube's and the subtitle rules, title and description lengths. Warnings (not failures): narration
recorded from texts that have changed since, a shaking still intro, draft sources.

  python3 tools/video/qc.py [ids|all] [--profile rec-720p30] [--out out/videos-new] [--work out/video-work]

Exit code 0 when every checked video is OK. The report is also saved to WORK/qc-<time>.txt.
"""
import argparse, json, os, re, struct, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NAMES = {t['id']: t['file'] for t in json.load(open(os.path.join(HERE, 'tours.json')))}
PROFILES = json.load(open(os.path.join(HERE, 'profile.json')))
SUB = {'max_line': 42, 'max_lines': 2, 'max_cps': 20, 'min_s': 1, 'max_s': 7}  # package-lib.ts SUB (hard limits)
SHAKE_YDIF = 0.15  # mean frame-to-frame luma change of a still intro; a steady one is ≤ 0.05

ap = argparse.ArgumentParser(description='QC of recorded tour videos')
ap.add_argument('tours', nargs='?', default='all', help="comma-separated tour ids or 'all' (default)")
ap.add_argument('--profile', default='rec-720p30', help='a profile of tools/video/profile.json')
ap.add_argument('--out', default=None, help='folder with the videos (default out/videos-new, or out/youtube for YouTube profiles)')
ap.add_argument('--work', default=os.path.join(ROOT, 'out', 'video-work'), help="the recording server's work folder")
args = ap.parse_args()
if args.profile not in PROFILES: sys.exit(f'unknown profile {args.profile!r} (tools/video/profile.json)')
P = PROFILES[args.profile]
YT = bool(P.get('youtube'))
args.out = os.path.abspath(args.out or os.path.join(ROOT, 'out', 'youtube' if YT else 'videos-new'))
args.work = os.path.abspath(args.work)
only = list(NAMES) if args.tours == 'all' else args.tours.split(',')
for t in only:
    if t not in NAMES: sys.exit(f'unknown tour {t!r} (tools/video/tours.json)')

exp_file = os.path.join(args.work, 'expected.json')
os.makedirs(args.work, exist_ok=True)
subprocess.run(['npx', 'tsx', os.path.join(HERE, 'expected.ts'), exp_file], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
exp = json.load(open(exp_file))
report = []


def say(line):
    print(line, flush=True)
    report.append(line)


def probe(f):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                        'stream=codec_type,codec_name,profile,width,height,avg_frame_rate,duration,pix_fmt,color_range,'
                        'color_space,color_primaries,color_transfer,has_b_frames,sample_rate,channels:format=duration',
                        '-of', 'json', f], capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {}


def loud(f):
    r = subprocess.run(['ffmpeg', '-nostats', '-i', f, '-vn', '-af', 'ebur128=peak=true', '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    I = tp = lra = None
    for line in r.splitlines():
        line = line.strip()
        if line.startswith('I:'): I = float(line.split()[1])
        if line.startswith('LRA:'): lra = float(line.split()[1])
        if line.startswith('Peak:'): tp = float(line.split()[1])
    return I, tp, lra


def keyframe_gap(f):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-skip_frame', 'nokey', '-show_entries',
                        'frame=pts_time', '-of', 'csv=p=0', f], capture_output=True, text=True)
    ts = [float(x.strip(',')) for x in r.stdout.split() if x.strip(',')]
    return max((b - a for a, b in zip(ts, ts[1:])), default=0)


def atoms(f):
    """Top-level MP4 boxes in order, and whether moov holds an edit list."""
    order, edts, size = [], False, os.path.getsize(f)
    with open(f, 'rb') as fh:
        off = 0
        while off < size:
            fh.seek(off)
            n, t = struct.unpack('>I4s', fh.read(8))
            if n == 1: n = struct.unpack('>Q', fh.read(8))[0]
            if n == 0: n = size - off
            order.append(t.decode('latin-1'))
            if t == b'moov':
                fh.seek(off)
                edts = b'edts' in fh.read(min(n, 64 << 20))
            off += n
    return order, edts


def intro_shake(f, t1):
    """Mean frame-to-frame luma change over the still intro (2 s … t1), below the top-left badge."""
    if t1 <= 3: return None
    r = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-ss', '2', '-t', f'{t1 - 2:.2f}', '-i', f, '-an', '-vf',
                        'crop=iw:ih*500/720:0:ih*220/720,tblend=all_mode=difference,signalstats,'
                        'metadata=print:key=lavfi.signalstats.YAVG', '-f', 'null', '-'], capture_output=True, text=True)
    v = [float(x) for x in re.findall(r'YAVG=([\d.]+)', r.stderr)]
    return sum(v) / len(v) if v else None


def stamp(s):
    h, m, rest = s.split(':')
    return int(h) * 3600 + int(m) * 60 + float(rest.replace(',', '.'))


def check_chapters(path, dur):
    if not os.path.exists(path): return ['no chapters.txt']
    p, ch = [], []
    for line in open(path, encoding='utf-8').read().strip().splitlines():
        m = re.match(r'^(?:(\d+):)?(\d{1,2}):(\d{2}) (.+)$', line)
        if not m: p.append(f'chapter line {line!r}'); continue
        ch.append((int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3)), m.group(4)))
    if not ch or ch[0][0] != 0: p.append('chapters do not start at 00:00')
    if len(ch) < 3: p.append(f'{len(ch)} chapters')
    lim = max(10, 0.02 * dur)
    for (a, t), b in zip(ch, [c[0] for c in ch[1:]] + [dur]):
        if b - a < lim: p.append(f'chapter «{t}» {b - a:.0f} s')
    if len({t for _, t in ch}) != len(ch): p.append('chapter titles repeat')
    return p


def check_srt(path, dur):
    if not os.path.exists(path): return [f'no {os.path.basename(path)}']
    p, prev_end = [], -1
    blocks = open(path, encoding='utf-8').read().strip().split('\n\n')
    for b in blocks:
        lines = b.split('\n')
        a, z = (stamp(x.strip()) for x in lines[1].split('-->'))
        text, d = ' '.join(lines[2:]), z - a
        cue = f'subtitle {lines[0]}'
        if len(lines) - 2 > SUB['max_lines']: p.append(f'{cue}: {len(lines) - 2} lines')
        if any(len(l) > SUB['max_line'] for l in lines[2:]): p.append(f'{cue}: line over {SUB["max_line"]}')
        if not SUB['min_s'] - 1e-3 <= d <= SUB['max_s'] + 1e-3: p.append(f'{cue}: {d:.2f} s')
        if len(text) / max(d, 1e-3) > SUB['max_cps'] + 1e-3: p.append(f'{cue}: {len(text) / d:.1f} chars/s')
        if a < prev_end: p.append(f'{cue}: overlaps the previous one')
        if z > dur + 0.05: p.append(f'{cue}: after the end of the video')
        prev_end = z
    return p


def check_v2(f, ev, wdir, warns):
    """A new recording (cold open, labels, end-screen tail): R-01, R-02, R-05, R-08, R-12, R-31."""
    p = []
    r = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-t', '30', '-i', f, '-an', '-vf',
                        'freezedetect=n=0.003:d=1', '-f', 'null', '-'], capture_output=True, text=True).stderr
    frozen = re.findall(r'freeze_start: ([\d.]+)', r)
    if frozen:
        p.append(f"the first 30 s freeze at {', '.join(frozen)} s (cold open)")
    first, last = ev[0], ev[-1]
    if first.get('kind') == 'hook' and first['dur'] > 10.05:
        p.append(f"the opening line lasts {first['dur']:.1f} s (want ≤ 10)")
    if first.get('kind') != 'hook':
        warns.append('no hook: the video opens with «title. intro»')
    if last.get('kind') == 'outro' and last['dur'] > 12.05:
        p.append(f"the closing line lasts {last['dur']:.1f} s (want ≤ 12)")
    if last.get('kind') != 'outro':
        warns.append('no closing line (outro)')
    gaps = [b['t'] / 1000 - (a['t'] / 1000 + a['dur']) for a, b in zip(ev, ev[1:])]
    rep = os.path.join(wdir, 'yt', 'master.json')
    music = os.path.exists(rep) and 'music' in json.load(open(rep))
    if gaps and max(gaps) > 20 and not music:
        warns.append(f'{max(gaps):.0f} s without narration and no music (R-08)')
    meta_f = os.path.join(wdir, 'meta.json')
    meta = json.load(open(meta_f)) if os.path.exists(meta_f) else {}
    ext = meta.get('textExtent')
    if ext:
        W, H = meta.get('width', P['width']), meta.get('height', P['height'])
        if ext[0] < 0.05 * W - 1 or ext[1] < 0.05 * H - 1 or ext[2] > 0.95 * W + 1 or ext[3] > 0.85 * H + 1:
            p.append(f'text outside the safe area: {ext} (want within {0.05 * W:.0f},{0.05 * H:.0f}–{0.95 * W:.0f},{0.85 * H:.0f})')
    else:
        warns.append('no textExtent in meta.json (safe area unchecked)')
    d = os.path.dirname(f)
    png, jpg = os.path.join(d, 'thumbnail.png'), os.path.join(d, 'thumbnail.jpg')
    if not os.path.exists(png) or not os.path.exists(jpg):
        warns.append('no thumbnail (rec.js R.thumb, then package.ts --video)')
    else:
        for path, size, limit in ((png, (3840, 2160), 50e6), (jpg, (1920, 1080), 2e6)):
            s = probe(path).get('streams', [{}])[0]
            if (s.get('width'), s.get('height')) != size or os.path.getsize(path) > limit:
                p.append(f"{os.path.basename(path)} {s.get('width')}×{s.get('height')} {os.path.getsize(path) / 1e6:.1f} MB")
    return p


ok_all = True
say(f'QC {time.strftime("%Y-%m-%d %H:%M")}  profile {args.profile}  out {args.out}')
for tour in only:
    name = NAMES[tour]
    f = os.path.join(args.out, name, name + '.mp4') if YT else os.path.join(args.out, name + '.mp4')
    ev_file = os.path.join(args.work, tour, 'events.json')
    if not os.path.exists(f) or not os.path.exists(ev_file):
        say(f'{tour:12s} {name}.mp4  NO VIDEO' if not os.path.exists(f) else f'{tour:12s} {name}.mp4  NO {ev_file}')
        ok_all = False
        continue
    ev = json.load(open(ev_file))
    files = [os.path.basename(e['wav']) for e in ev]
    want = [x['file'] for x in exp.get(tour, [])]
    probs, warns = [], []
    if 'MISSING' in want:
        (warns if YT else probs).append(f"{want.count('MISSING')} texts have no recording (npx tsx tools/voice.ts check)")
    if files != want:
        i = next((i for i, (a, b) in enumerate(zip(files, want)) if a != b), min(len(files), len(want)))
        msg = f'narration differs from the current texts: got {len(files)} clips, want {len(want)}; first difference at clip {i}'
        # a remaster keeps what was recorded; only a new recording follows the current texts
        (warns if YT else probs).append(msg)
    for a, b in zip(ev, ev[1:]):
        if a['t'] / 1000 + a['dur'] > b['t'] / 1000 + 0.01:
            probs.append(f"clip {a['k']} overlaps {b['k']}: ends {a['t'] / 1000 + a['dur']:.2f} > {b['t'] / 1000:.2f}")
    p = probe(f)
    if 'duration' not in p.get('format', {}):
        say(f'{tour:12s} {name}.mp4  PROBLEMS: unreadable video (ffprobe)')
        ok_all = False
        continue
    dur = float(p['format']['duration'])
    st = {s['codec_type']: s for s in p.get('streams', [])}
    if 'audio' not in st or 'video' not in st:
        probs.append('missing stream')
    v, a = st.get('video', {}), st.get('audio', {})
    if (v.get('width'), v.get('height')) != (P['width'], P['height']):
        probs.append(f"size {v.get('width')}×{v.get('height')}")
    if v.get('avg_frame_rate') not in (f"{P['fps']}/1", str(P['fps'])):
        probs.append(f"frame rate {v.get('avg_frame_rate')}")
    speech_end = ev[-1]['t'] / 1000 + ev[-1]['dur'] if ev else 0
    if ev and speech_end > dur + 0.05:
        probs.append(f'last clip cut: ends {speech_end:.1f} > {dur:.1f}')
    vd, ad = float(v.get('duration', dur)), float(a.get('duration', dur))
    if abs(vd - ad) > 0.3:
        probs.append(f'audio/video lengths differ {vd:.2f}/{ad:.2f}')
    I, tp, lra = loud(f)
    lo, hi = P['lufsRange']
    if I is None or not (lo <= I <= hi):
        probs.append(f'loudness {I} LUFS (want {lo}…{hi})')
    if tp is not None and tp > P['tp']:
        probs.append(f"true peak {tp} dBTP (want ≤ {P['tp']})")
    if YT:
        tags = (v.get('color_range'), v.get('color_space'), v.get('color_primaries'), v.get('color_transfer'))
        if tags != ('tv', 'bt709', 'bt709', 'bt709'):
            probs.append('colour tags {}/{}/{}/{} (want tv/bt709/bt709/bt709)'.format(*tags))
        if v.get('codec_name') != 'h264' or v.get('profile') != 'High' or v.get('pix_fmt') != 'yuv420p':
            probs.append(f"video {v.get('codec_name')} {v.get('profile')} {v.get('pix_fmt')} (want h264 High yuv420p)")
        if v.get('has_b_frames') != 2:
            probs.append(f"{v.get('has_b_frames')} B-frames (want 2)")
        gap = keyframe_gap(f)
        if gap > P['keyint'] / P['fps'] + 1 / P['fps'] + 1e-3:
            probs.append(f"keyframes {gap:.2f} s apart (want ≤ {P['keyint'] / P['fps']:.2f})")
        if (a.get('codec_name'), a.get('profile'), a.get('sample_rate'), a.get('channels')) != ('aac', 'LC', '48000', 2):
            probs.append(f"audio {a.get('codec_name')} {a.get('profile')} {a.get('sample_rate')} Hz {a.get('channels')} ch")
        order, edts = atoms(f)
        if 'moov' not in order or 'mdat' not in order or order.index('moov') > order.index('mdat'):
            probs.append(f'atoms {order} (moov must precede mdat)')
        if edts:
            probs.append('edit list in moov')
        tail = dur - speech_end
        if not P['tailS'] <= tail <= P['tailS'] + 2.5:
            probs.append(f"tail {tail:.1f} s after the narration (want {P['tailS']}…{P['tailS'] + 2.5})")
        if ev and args.profile.startswith('yt-v1'):
            y = intro_shake(f, min(15, ev[0]['dur'] + 0.9 - 0.5))
            if y is not None and y > SHAKE_YDIF:
                warns.append(f'the still intro shakes (mean frame difference {y:.2f} > {SHAKE_YDIF})')
        if ev and not args.profile.startswith('yt-v1'):
            probs += check_v2(f, ev, os.path.join(args.work, tour), warns)
        d = os.path.dirname(f)
        probs += check_chapters(os.path.join(d, 'chapters.txt'), dur)
        probs += check_srt(os.path.join(d, f'{name}.ru.srt'), dur)
        for fn, lim in (('title.txt', 70), ('description.txt', 5000)):
            path = os.path.join(d, fn)
            if not os.path.exists(path): probs.append(f'no {fn}')
            elif len(open(path, encoding='utf-8').read().strip()) > lim: probs.append(f'{fn} over {lim} characters')
        if json.load(open(os.path.join(HERE, 'sources.json'))).get('draft'):
            warns.append('sources are a draft (tools/video/sources.json)')
    gaps = [b['t'] / 1000 - (a['t'] / 1000 + a['dur']) for a, b in zip(ev, ev[1:])]
    say(f"{tour:12s} {name}.mp4 {dur / 60:4.1f} min {os.path.getsize(f) / 1e6:4.0f} MB clips {len(files)}/{len(want)} "
        f"I={I} LRA={lra} TP={tp} pauses {min(gaps) if gaps else 0:.1f}–{max(gaps) if gaps else 0:.1f} s  "
        f"{'OK' if not probs else 'PROBLEMS: ' + '; '.join(probs)}" + (f"  WARN: {'; '.join(warns)}" if warns else ''))
    ok_all &= not probs
say('ALL OK' if ok_all else 'SOME PROBLEMS')
with open(os.path.join(args.work, f"qc-{time.strftime('%Y%m%d-%H%M%S')}.txt"), 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(report) + '\n')
sys.exit(0 if ok_all else 1)
