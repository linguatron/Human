#!/usr/bin/env python3
"""Mastering of the tour videos for YouTube, used by plateserver.py and compose.py: the voice track with an optional
music bed ducked under the voice, linear loudness normalisation, the x264 settings and the final mux. Targets:
tools/video/profile.json.

The music track (YouTube Audio Library, instrumental) is named in tools/video/youtube.json: tours.<id>.music (a path
relative to the repository).
"""
import json, os, re, subprocess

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


def loudnorm_stats(f, P, extra=''):
    r = run(['ffmpeg', '-hide_banner', '-nostats', '-i', f, '-af',
             f"loudnorm=I={P['lufs']}:TP={P['tp']}:LRA={P['lra']}{extra}:print_format=json", '-f', 'null', '-'])
    return json.loads(r.stderr[r.stderr.rindex('{'):r.stderr.rindex('}') + 1])


def voice_stem(events, clips, E, out):
    """The narration clips at their moments, 48 kHz stereo, E s long."""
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


def normalise(src, P, workdir, voice_i=None):
    """Pre-gain under a −4 dBFS limiter, then linear two-pass loudnorm to the profile's target. Retries with a
    louder pre-gain while loudnorm would fall back to dynamic mode. voice_i (LUFS): the loudness of the narration
    alone in src. It is raised to P['voiceOver'] LU above the target at most: where most of a tour is flight without
    a voice («Кишечник»), the music pulls the loudness of the whole down, and a master at −14 LUFS lifted the music
    to −16 and pressed the voice 6 dB into the limiter. Such a tour ends up quieter as a whole (rep['lufs']), its
    voice as loud as in the other tours with music (a tour without music has its voice at the target itself)."""
    mix_i = float(loudnorm_stats(src, P)['input_i'])
    if voice_i is not None and P['lufs'] - mix_i > P['lufs'] + P['voiceOver'] - voice_i:
        P = {**P, 'lufs': round(mix_i + P['lufs'] + P['voiceOver'] - voice_i, 2)}
    gain = P['lufs'] - mix_i + 0.35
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
            return norm, {'lufs': P['lufs'], 'gain_db': round(gain, 2), 'pre': m, 'type': 'Linear', 'attempts': attempt + 1}
        gain += P['lufs'] - float(m['input_i'])
    raise RuntimeError('loudnorm stays dynamic')


def master_audio(events, clips, E, P, workdir, music=None):
    """Voice stem (+ music) normalised; returns the wav and a report."""
    os.makedirs(workdir, exist_ok=True)
    stem = voice_stem(events, clips, E, os.path.join(workdir, 'voice.wav'))
    rep = {}
    if music:
        stem, rep = add_music(stem, music, E, P, P['fadeOutS'], os.path.join(workdir, 'mix.wav'))
    norm, st = normalise(stem, P, workdir, rep.get('voice_i'))
    rep.update(st)
    return norm, rep


def x264(P):
    return ['-c:v', 'libx264', '-preset', P['preset'], '-crf', str(P['crf']), '-profile:v', 'high',
            '-x264-params', f"keyint={P['keyint']}:min-keyint={P['keyint']}:scenecut=0:open-gop=0:bframes=2"]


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


def music_for(tour):
    cfg = json.load(open(os.path.join(HERE, 'youtube.json'))).get('tours', {}).get(tour, {})
    m = cfg.get('music')
    return os.path.join(ROOT, m) if m else None
