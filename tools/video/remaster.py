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
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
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


from master import COLOR_TAGS, duration, master_audio, run, snapshot_clip, x264  # noqa: E402


def master_video(src, audio, T, E, out):
    W, H = (int(x) for x in (args.upscale or f"{P['width']}x{P['height']}").split('x'))
    fps, tail, fo, dim = P['fps'], P['tailS'], P['fadeOutS'], P['endDim']
    tags = COLOR_TAGS
    filt = (f'[0:v]trim=0:{T:.3f},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={tail},'
            f'scale={W}:{H}:flags=lanczos+accurate_rnd+full_chroma_int:in_color_matrix=bt601:in_range=pc'
            f':out_color_matrix=bt709:out_range=tv,format=yuv420p[v0];'
            f'color=c=black:s={W}x{H}:r={fps}:d={tail},format=rgba,colorchannelmixer=aa={dim},'
            f'fade=t=in:st=0:d=0.5:alpha=1,setpts=PTS+{T:.3f}/TB[dimc];'
            f'[v0][dimc]overlay=0:0:eof_action=pass,fade=t=out:st={E - fo:.3f}:d={fo},format=yuv420p,{tags}[v];'
            f'[1:a]atrim=0:{E:.3f},afade=t=out:st={E - fo:.3f}:d={fo}[a]')
    part = out + '.part.mp4'
    run(['ffmpeg', '-y', '-v', 'error', '-i', src, '-i', audio, '-filter_complex', filt, '-map', '[v]', '-map', '[a]',
         '-r', str(fps), *x264(P),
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
        clips = [snapshot_clip(os.path.basename(e['wav']), e['dur'], os.path.join(d, 'clips'), VOICE) for e in events]
        last = events[-1]
        T = last['t'] / 1000 + last['dur'] + LEAVE_AFTER_S
        vd = duration(src)
        if T > vd - 0.1:
            raise RuntimeError(f'the recording ends at {vd:.1f} s, before the tour leaves its last stop ({T:.1f} s)')
        E = T + P['tailS']
        yt = os.path.join(d, 'yt')
        os.makedirs(yt, exist_ok=True)
        audio, stats = master_audio(events, clips, E, P, yt)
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
