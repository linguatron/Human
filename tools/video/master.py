#!/usr/bin/env python3
"""Mastering of the tour videos for YouTube, shared by recserver.py (new recordings) and remaster.py (old ones):
narration clips as recorded, the voice track with an optional music bed ducked under the voice, linear loudness
normalisation, H.264 encoding of the recorder's frames and the final mux. Targets: tools/video/profile.json.

As a command it re-masters the sound of a recorded tour (e.g. after choosing a music track), copying the picture:

  python3 tools/video/master.py <id> [--profile yt-v2-1440p60] [--music file] [--out out/videos-new] [--work out/video-work]

The music track (YouTube Audio Library, instrumental) can also be named in tools/video/youtube.json:
tours.<id>.music (a path relative to the repository); --music overrides it, --music none drops it.
"""
import json, os, re, shutil, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PROFILES = json.load(open(os.path.join(HERE, 'profile.json')))
COLOR_TAGS = 'setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709'
# music: in the pauses this far under the voice's integrated loudness (LU); the ducking takes it further down while
# the narrator speaks. Measured on Breath with momentary loudness: music − voice during speech is −31 LU median and
# −21 LU at the 95th percentile (R-19 asks ≤ −20); the softer threshold 0.02 / ratio 8 / release 400 gave only −11 LU
# at p95, the music swelling back between words. 11 LU puts the music in the pauses of the −14 LUFS master at about
# −22 LUFS short-term (R-19: −20…−24); 8 LU gave −19 with Singularity's crescendo.
MUSIC_UNDER_LU = 11
MUSIC_DUCK = 'threshold=0.01:ratio=20:attack=20:release=800:makeup=1'
MUSIC_FADE_IN_S = 2.0
# a track whose own loudness range is wider than this (LU) is levelled first: quiet passages between loud ones
# (The Blue Pearl: 17 LU, short-term −16…−44 LUFS) would otherwise push the mix past the profile's LRA and the
# master's loudnorm out of linear mode. A slow normaliser (≈ 20 s window: the long swells) and a gentle 3:1
# compressor (the phrases) bring The Blue Pearl to 5.8 LU; loudnorm's own dynamic mode left 11.4. Singularity
# (8 LU) is left as it is.
MUSIC_MAX_LRA = 10
MUSIC_LEVEL = ('dynaudnorm=f=500:g=41:p=0.5:m=15,'
               'acompressor=threshold=0.06:ratio=3:attack=150:release=1500:knee=6')


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd[:6])}… failed:\n{r.stderr[-2000:]}")
    return r


def duration(f):
    return float(run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f]).stdout)


def snapshot_clip(name, want, dst_dir, voice_dir):
    """The recording of `name` that lasts `want` s, kept in dst_dir: the working copy or a version from git history
    (a newer recording of the same text may have replaced it in the voice folder)."""
    dst = os.path.join(dst_dir, name)
    if os.path.exists(dst) and abs(duration(dst) - want) < 0.03:
        return dst
    os.makedirs(dst_dir, exist_ok=True)
    cur = os.path.join(voice_dir, name)
    if os.path.exists(cur) and abs(duration(cur) - want) < 0.03:
        shutil.copy(cur, dst)
        return dst
    rel = os.path.relpath(cur, ROOT)
    for rev in run(['git', 'rev-list', '--all', '--', rel], cwd=ROOT).stdout.split():
        blob = subprocess.run(['git', 'show', f'{rev}:{rel}'], cwd=ROOT, capture_output=True)
        if blob.returncode:
            continue
        with open(dst, 'wb') as f:
            f.write(blob.stdout)
        if abs(duration(dst) - want) < 0.03:
            return dst
    if os.path.exists(dst):
        os.remove(dst)
    raise RuntimeError(f'no version of {name} lasts {want:.2f} s (working copy or git history)')


def loudnorm_stats(f, P, extra=''):
    r = run(['ffmpeg', '-hide_banner', '-nostats', '-i', f, '-af',
             f"loudnorm=I={P['lufs']}:TP={P['tp']}:LRA={P['lra']}{extra}:print_format=json", '-f', 'null', '-'])
    return json.loads(r.stderr[r.stderr.rindex('{'):r.stderr.rindex('}') + 1])


def voice_stem(events, clips, E, out):
    """The narration clips at their moments (as recserver.py mixed them), 48 kHz stereo, E s long."""
    inputs, filt, labels = [], [], []
    for i, (e, c) in enumerate(zip(events, clips)):
        inputs += ['-i', c]
        ms = max(0, int(round(e['t'])))
        filt.append(f'[{i}:a]aresample=48000,aformat=channel_layouts=stereo,adelay={ms}|{ms},apad[a{i}]')
        labels.append(f'[a{i}]')
    filt.append(f"{''.join(labels)}amix=inputs={len(events)}:normalize=0:duration=longest,atrim=0:{E:.3f}[aout]")
    run(['ffmpeg', '-y', '-v', 'error', *inputs, '-filter_complex', ';'.join(filt), '-map', '[aout]',
         '-c:a', 'pcm_s24le', '-ar', '48000', '-ac', '2', out])
    return out


def add_music(voice, music, E, P, fade_out, out):
    """Music bed under the voice: looped to E s, MUSIC_UNDER_LU under the voice in the pauses, ducked by the voice
    (sidechain), faded in at the start and out with the picture."""
    vi = float(loudnorm_stats(voice, P)['input_i'])
    ms = loudnorm_stats(music, P)
    mi, ml, level = float(ms['input_i']), float(ms['input_lra']), None
    src = music
    if ml > MUSIC_MAX_LRA:
        src = os.path.join(os.path.dirname(out), 'music_level.wav')
        run(['ffmpeg', '-y', '-v', 'error', '-i', music, '-af', MUSIC_LEVEL,
             '-c:a', 'pcm_s24le', '-ar', '48000', '-ac', '2', src])
        lv = loudnorm_stats(src, P)
        mi, level = float(lv['input_i']), {'lra_before': ml, 'lra_after': float(lv['input_lra'])}
    gain = vi - MUSIC_UNDER_LU - mi
    filt = (f'[1:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{E:.3f},volume={gain:.2f}dB,'
            f'afade=t=in:st=0:d={MUSIC_FADE_IN_S},afade=t=out:st={E - fade_out:.3f}:d={fade_out}[bed];'
            '[0:a]asplit=2[vo][sc];'
            f'[bed][sc]sidechaincompress={MUSIC_DUCK}[duck];'
            '[vo][duck]amix=inputs=2:duration=first:normalize=0[mix]')
    run(['ffmpeg', '-y', '-v', 'error', '-i', voice, '-stream_loop', '-1', '-i', src, '-filter_complex', filt,
         '-map', '[mix]', '-c:a', 'pcm_s24le', '-ar', '48000', '-ac', '2', out])
    rep = {'music': os.path.relpath(music, ROOT), 'music_gain_db': round(gain, 2), 'voice_i': vi, 'music_i': mi}
    if level:
        rep['music_level'] = level
    return out, rep


def normalise(src, P, workdir):
    """Pre-gain under a −4 dBFS limiter, then linear two-pass loudnorm to the profile's target. Retries with a
    louder pre-gain while loudnorm would fall back to dynamic mode."""
    gain = P['lufs'] - float(loudnorm_stats(src, P)['input_i']) + 0.35
    pre, norm = os.path.join(workdir, 'pre.wav'), os.path.join(workdir, 'audio_norm.wav')
    for attempt in range(4):
        run(['ffmpeg', '-y', '-v', 'error', '-i', src, '-af',
             f"volume={gain:.2f}dB,alimiter=limit={P['limiter']}:attack=5:release=60:level=false",
             '-c:a', 'pcm_s24le', '-ar', '48000', pre])
        m = loudnorm_stats(pre, P)
        r = run(['ffmpeg', '-y', '-hide_banner', '-nostats', '-i', pre, '-af',
                 f"loudnorm=I={P['lufs']}:TP={P['tp']}:LRA={P['lra']}:measured_I={m['input_i']}:measured_TP={m['input_tp']}"
                 f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}"
                 ':linear=true:print_format=summary', '-c:a', 'pcm_s24le', '-ar', '48000', norm])
        kind = re.search(r'Normalization Type:\s*(\w+)', r.stderr)
        if kind and kind.group(1) == 'Linear':
            return norm, {'gain_db': round(gain, 2), 'pre': m, 'type': 'Linear', 'attempts': attempt + 1}
        gain += P['lufs'] - float(m['input_i'])
    raise RuntimeError('loudnorm stays dynamic')


def master_audio(events, clips, E, P, workdir, music=None):
    """Voice stem (+ music) normalised; returns the wav and a report."""
    os.makedirs(workdir, exist_ok=True)
    stem = voice_stem(events, clips, E, os.path.join(workdir, 'voice.wav'))
    rep = {}
    if music:
        stem, rep = add_music(stem, music, E, P, P['fadeOutS'], os.path.join(workdir, 'mix.wav'))
    norm, st = normalise(stem, P, workdir)
    rep.update(st)
    return norm, rep


def x264(P):
    return ['-c:v', 'libx264', '-preset', P['preset'], '-crf', str(P['crf']), '-profile:v', 'high',
            '-x264-params', f"keyint={P['keyint']}:min-keyint={P['keyint']}:scenecut=0:open-gop=0:bframes=2"]


def encode_frames(frames_dir, ext, P, out):
    """The recorder's frames → H.264 BT.709 limited range with all four colour tags (JPEG frames are BT.601
    full-range YCbCr, PNG frames RGB)."""
    W, H = P['width'], P['height']
    src = 'in_color_matrix=bt601:in_range=pc:' if ext == 'jpg' else ''
    vf = (f'scale={W}:{H}:flags=lanczos+accurate_rnd+full_chroma_int:{src}out_color_matrix=bt709:out_range=tv,'
          f'format=yuv420p,{COLOR_TAGS}')
    run(['ffmpeg', '-y', '-v', 'error', '-framerate', str(P['fps']), '-i', os.path.join(frames_dir, f'%06d.{ext}'),
         '-vf', vf, *x264(P), '-an', '-movflags', '+faststart', out])
    return out


def mux(video, audio, P, out):
    """Picture copied, sound AAC-LC; moov first, no edit lists; the last fadeOutS seconds fade out."""
    E = duration(video)
    part = out + '.part.mp4'
    run(['ffmpeg', '-y', '-v', 'error', '-i', video, '-i', audio, '-map', '0:v', '-map', '1:a',
         '-af', f"atrim=0:{E:.3f},afade=t=out:st={E - P['fadeOutS']:.3f}:d={P['fadeOutS']}",
         '-c:v', 'copy', '-c:a', 'aac', '-b:a', P['audioBitrate'], '-ar', '48000', '-ac', '2',
         '-use_editlist', '0', '-movflags', '+faststart', part])
    os.replace(part, out)
    return out


def music_for(tour, override=None):
    if override == 'none':
        return None
    if override:
        return os.path.abspath(override)
    cfg = json.load(open(os.path.join(HERE, 'youtube.json'))).get('tours', {}).get(tour, {})
    m = cfg.get('music')
    return os.path.join(ROOT, m) if m else None


def finish(tour, work_dir, out_file, P, voice_dir, music=None):
    """A recorded tour (WORK/<id>: video.mp4 = the final picture, events.json) → the YouTube master out_file."""
    events = json.load(open(os.path.join(work_dir, 'events.json')))
    video = os.path.join(work_dir, 'video.mp4')
    clips = [snapshot_clip(os.path.basename(e['wav']), e['dur'], os.path.join(work_dir, 'clips'), voice_dir) for e in events]
    E = duration(video)
    audio, rep = master_audio(events, clips, E, P, os.path.join(work_dir, 'yt'), music)
    mux(video, audio, P, out_file)
    rep.update({'end_s': round(E, 3), 'video': video})
    json.dump(rep, open(os.path.join(work_dir, 'yt', 'master.json'), 'w'), ensure_ascii=False, indent=1)
    return rep


if __name__ == '__main__':
    import argparse
    names = {t['id']: t['file'] for t in json.load(open(os.path.join(HERE, 'tours.json')))}
    ap = argparse.ArgumentParser(description='Re-master the sound of a recorded tour video')
    ap.add_argument('tour')
    ap.add_argument('--profile', default='yt-v2-1440p60')
    ap.add_argument('--music', default=None, help="a music file, or 'none' (default: tools/video/youtube.json)")
    ap.add_argument('--out', default=os.path.join(ROOT, 'out', 'videos-new'))
    ap.add_argument('--work', default=os.path.join(ROOT, 'out', 'video-work'))
    ap.add_argument('--voice', default=os.path.join(ROOT, 'public', 'voice'))
    a = ap.parse_args()
    if a.tour not in names:
        raise SystemExit(f'unknown tour {a.tour!r}')
    out = os.path.join(os.path.abspath(a.out), names[a.tour] + '.mp4')
    rep = finish(a.tour, os.path.join(os.path.abspath(a.work), a.tour), out, PROFILES[a.profile], os.path.abspath(a.voice),
                 music_for(a.tour, a.music))
    print(f"{a.tour}: {out}  {rep['end_s'] / 60:.1f} min  loudnorm {rep['type']}"
          + (f"  music {rep['music']} ({rep['music_gain_db']:+.1f} dB)" if 'music' in rep else '  no music'))
