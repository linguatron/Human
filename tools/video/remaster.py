#!/usr/bin/env python3
"""YouTube master (v1) of the recorded tour videos without re-recording (reports/«Видео экскурсий для YouTube».md,
ТЗ-0 and ТЗ-4).

For every tour, from the recorder's work folder WORK/<id> (video.mp4 without sound, events.json, meta.json):
- the narration clips as they were recorded are kept in WORK/<id>/clips (the voice folder may have newer
  recordings of the same texts: the clip whose length matches the recording is taken from git history);
- the voice track is mixed again from those clips (not from the AAC of the published video), normalised to
  −14 LUFS / −1.5 dBTP linearly (pre-gain under a −4 dBFS limiter, then two-pass loudnorm);
- the picture is cut where the tour has left its last stop (no «Конец экскурсии» card), held as a still for
  12 s under a 45 % darkening for YouTube's end screen, faded out over the last 1.5 s;
- encoded H.264 High CRF 16, closed GOP of 0.5 s, 2 B-frames, BT.709 limited range with all four colour tags,
  AAC-LC 384k 48 kHz stereo, moov first, no edit lists → OUT/<NN_name>/<NN_name>.mp4;
- then package.ts writes the chapters, subtitles, title, description and checklist next to it.

  python3 tools/video/remaster.py [ids|all] [--profile yt-v1-720p30] [--upscale 2560x1440]
                                  [--work out/video-work] [--out out/youtube] [--voice public/voice] [--no-package]
"""
import argparse, json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LIST = json.load(open(os.path.join(HERE, 'tours.json')))
NAMES = {t['id']: t['file'] for t in LIST}
LEAVE_AFTER_S = 1.8  # the tour leaves a stop 0.3 s after its clip + 1.5 s dwell (package-lib.ts LEAVE_AFTER_S)

ap = argparse.ArgumentParser(description='YouTube master of the recorded tour videos')
ap.add_argument('tours', nargs='?', default='all', help="comma-separated tour ids or 'all' (default)")
ap.add_argument('--profile', default='yt-v1-720p30', help='a profile of tools/video/profile.json')
ap.add_argument('--upscale', default='', help='WxH, e.g. 2560x1440 (lanczos; adds no detail)')
ap.add_argument('--work', default=os.path.join(ROOT, 'out', 'video-work'))
ap.add_argument('--out', default=os.path.join(ROOT, 'out', 'youtube'))
ap.add_argument('--voice', default=os.path.join(ROOT, 'public', 'voice'))
ap.add_argument('--no-package', action='store_true', help='do not run package.ts afterwards')
args = ap.parse_args()
WORK, OUT, VOICE = (os.path.abspath(p) for p in (args.work, args.out, args.voice))
P = json.load(open(os.path.join(HERE, 'profile.json')))[args.profile]
only = list(NAMES) if args.tours == 'all' else args.tours.split(',')
for t in only:
    if t not in NAMES: sys.exit(f'unknown tour {t!r} (tools/video/tours.json)')


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd[:6])}… failed:\n{r.stderr[-2000:]}")
    return r


def duration(f):
    return float(run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f]).stdout)


def snapshot_clip(name, want, dst_dir):
    """The recording of `name` whose length is `want` s: the working copy or a version from git history."""
    dst = os.path.join(dst_dir, name)
    if os.path.exists(dst) and abs(duration(dst) - want) < 0.03:
        return dst
    os.makedirs(dst_dir, exist_ok=True)
    cur = os.path.join(VOICE, name)
    if os.path.exists(cur) and abs(duration(cur) - want) < 0.03:
        shutil.copy(cur, dst)
        return dst
    rel = os.path.relpath(os.path.join(VOICE, name), ROOT)
    revs = run(['git', 'rev-list', '--all', '--', rel], cwd=ROOT).stdout.split()
    for rev in revs:
        blob = subprocess.run(['git', 'show', f'{rev}:{rel}'], cwd=ROOT, capture_output=True)
        if blob.returncode:
            continue
        with open(dst, 'wb') as f:
            f.write(blob.stdout)
        if abs(duration(dst) - want) < 0.03:
            return dst
    os.remove(dst) if os.path.exists(dst) else None
    raise RuntimeError(f'no version of {name} lasts {want:.2f} s (working copy or git history)')


def loudnorm_stats(f, extra=''):
    r = run(['ffmpeg', '-hide_banner', '-nostats', '-i', f, '-af',
             f"loudnorm=I={P['lufs']}:TP={P['tp']}:LRA={P['lra']}{extra}:print_format=json", '-f', 'null', '-'])
    return json.loads(r.stderr[r.stderr.rindex('{'):r.stderr.rindex('}') + 1])


def master_audio(events, clips, E, yt):
    """Voice stem → pre-gain under a limiter → linear two-pass loudnorm. Returns the normalised wav and stats."""
    voice = os.path.join(yt, 'voice.wav')
    inputs, filt, labels = [], [], []
    for i, (e, c) in enumerate(zip(events, clips)):
        inputs += ['-i', c]
        ms = max(0, int(round(e['t'])))
        filt.append(f'[{i}:a]aresample=48000,aformat=channel_layouts=stereo,adelay={ms}|{ms},apad[a{i}]')
        labels.append(f'[a{i}]')
    filt.append(f"{''.join(labels)}amix=inputs={len(events)}:normalize=0:duration=longest,atrim=0:{E:.3f}[aout]")
    run(['ffmpeg', '-y', '-v', 'error', *inputs, '-filter_complex', ';'.join(filt), '-map', '[aout]',
         '-c:a', 'pcm_s24le', '-ar', '48000', '-ac', '2', voice])
    gain = P['lufs'] - float(loudnorm_stats(voice)['input_i']) + 0.35
    pre, norm = os.path.join(yt, 'pre.wav'), os.path.join(yt, 'voice_norm.wav')
    for attempt in range(4):
        run(['ffmpeg', '-y', '-v', 'error', '-i', voice, '-af',
             f"volume={gain:.2f}dB,alimiter=limit={P['limiter']}:attack=5:release=60:level=false",
             '-c:a', 'pcm_s24le', '-ar', '48000', pre])
        m = loudnorm_stats(pre)
        r = run(['ffmpeg', '-y', '-hide_banner', '-nostats', '-i', pre, '-af',
                 f"loudnorm=I={P['lufs']}:TP={P['tp']}:LRA={P['lra']}:measured_I={m['input_i']}:measured_TP={m['input_tp']}"
                 f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}"
                 ':linear=true:print_format=summary', '-c:a', 'pcm_s24le', '-ar', '48000', norm])
        kind = re.search(r'Normalization Type:\s*(\w+)', r.stderr)
        if kind and kind.group(1) == 'Linear':
            return norm, {'gain_db': round(gain, 2), 'pre': m, 'type': 'Linear', 'attempts': attempt + 1}
        gain += P['lufs'] - float(m['input_i'])  # louder pre-gain: the limiter takes the peaks
    raise RuntimeError('loudnorm stays dynamic')


def master_video(src, audio, T, E, out):
    W, H = (int(x) for x in (args.upscale or f"{P['width']}x{P['height']}").split('x'))
    fps, tail, fo, dim = P['fps'], P['tailS'], P['fadeOutS'], P['endDim']
    tags = 'setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709'
    filt = (f'[0:v]trim=0:{T:.3f},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={tail},'
            f'scale={W}:{H}:flags=lanczos+accurate_rnd+full_chroma_int:in_color_matrix=bt601:in_range=pc'
            f':out_color_matrix=bt709:out_range=tv,format=yuv420p[v0];'
            f'color=c=black:s={W}x{H}:r={fps}:d={tail},format=rgba,colorchannelmixer=aa={dim},'
            f'fade=t=in:st=0:d=0.5:alpha=1,setpts=PTS+{T:.3f}/TB[dimc];'
            f'[v0][dimc]overlay=0:0:eof_action=pass,fade=t=out:st={E - fo:.3f}:d={fo},format=yuv420p,{tags}[v];'
            f'[1:a]atrim=0:{E:.3f},afade=t=out:st={E - fo:.3f}:d={fo}[a]')
    part = out + '.part.mp4'
    run(['ffmpeg', '-y', '-v', 'error', '-i', src, '-i', audio, '-filter_complex', filt, '-map', '[v]', '-map', '[a]',
         '-r', str(fps), '-c:v', 'libx264', '-preset', P['preset'], '-crf', str(P['crf']), '-profile:v', 'high',
         '-x264-params', f"keyint={P['keyint']}:min-keyint={P['keyint']}:scenecut=0:open-gop=0:bframes=2",
         '-c:a', 'aac', '-b:a', P['audioBitrate'], '-ar', '48000', '-ac', '2',
         '-use_editlist', '0', '-movflags', '+faststart', part])
    os.replace(part, out)


done = []
for tour in only:
    name = NAMES[tour]
    d = os.path.join(WORK, tour)
    try:
        events = json.load(open(os.path.join(d, 'events.json')))
        src = os.path.join(d, 'video.mp4')
        if not events or not os.path.exists(src):
            raise RuntimeError(f'no events.json or video.mp4 in {d}')
        clips = [snapshot_clip(os.path.basename(e['wav']), e['dur'], os.path.join(d, 'clips')) for e in events]
        last = events[-1]
        T = last['t'] / 1000 + last['dur'] + LEAVE_AFTER_S
        vd = duration(src)
        if T > vd - 0.1:
            raise RuntimeError(f'the recording ends at {vd:.1f} s, before the tour leaves its last stop ({T:.1f} s)')
        E = T + P['tailS']
        yt = os.path.join(d, 'yt')
        os.makedirs(yt, exist_ok=True)
        audio, stats = master_audio(events, clips, E, yt)
        os.makedirs(os.path.join(OUT, name), exist_ok=True)
        out = os.path.join(OUT, name, f'{name}.mp4')
        master_video(src, audio, T, E, out)
        rep = {'profile': args.profile, 'upscale': args.upscale or None, 'cut_s': round(T, 3), 'end_s': round(E, 3),
               'loudness': stats, 'source': src, 'clips': os.path.join(d, 'clips')}
        json.dump(rep, open(os.path.join(yt, 'remaster.json'), 'w'), ensure_ascii=False, indent=1)
        print(f'{tour:12s} {name}.mp4  {E / 60:4.1f} min  cut at {T:.1f} s + {P["tailS"]} s tail  '
              f'gain {stats["gain_db"]:+.1f} dB, loudnorm {stats["type"]}  {os.path.getsize(out) / 1e6:.0f} MB', flush=True)
        done.append(tour)
    except Exception as ex:
        print(f'{tour:12s} {name}.mp4  ERROR: {ex}', flush=True)

if done and not args.no_package:
    subprocess.run(['npx', 'tsx', os.path.join(HERE, 'package.ts'), ','.join(done), '--work', WORK, '--out', OUT,
                    '--profile', args.profile], cwd=ROOT)
sys.exit(0 if len(done) == len(only) else 1)
