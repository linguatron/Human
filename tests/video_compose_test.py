"""The schedule compose.py makes of a plate and a narration: python3 tests/video_compose_test.py (run by video-lang.test.ts)."""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools', 'video'))
import compose as C

L = {'hold': {'zoom': 0.1, 'zoomS': 24, 'easeS': 1.2}, 'label': {'maxChars': 40}, 'tail': {'dim': 0.35}}
P = {'tailS': 12, 'titleOverlay': [1, 4]}
FPS = 60


def seg(kind, stop, frames, runs=None):
    return {'kind': kind, 'stop': stop, 'frames': frames, 'runs': runs or [[frames, 1]], 'file': f'{stop:02d}_{kind}.mp4'}


def clip(kind, stop, dur):
    return {'kind': kind, 'stop': stop, 'dur': dur, 'title': 't', 'text': 'x'}


def close(a, b, eps=1.01 / FPS):
    assert abs(a - b) <= eps, (a, b)


def check(tl, hook, stops, outro):
    clips = [clip('hook', 0, hook), *[clip('stop', i + 1, d) for i, d in enumerate(stops)], clip('outro', 0, outro)]
    S, total = C.schedule(tl, clips, P, L)
    # the segments follow each other; no clip overlaps the next; every stop is left 1.8 s after its narration
    pos = 0
    for e in S:
        assert e['start'] == pos and e['n'] > 0
        pos += e['n']
    assert pos == total
    for a, b in zip(clips, clips[1:]):
        assert b['t'] >= a['t'] + a['dur'] + 0.39, (a, b)
    for c in clips[1:-1]:
        h = [e for e in S if e['stop'] == c['stop'] and e['kind'] in ('hold', 'dolly')][-1]
        close((h['start'] + h['n']) / FPS, c['t'] + c['dur'] + C.AFTER_CLIP)
    close(total / FPS, clips[-1]['t'] + outro + C.OUTRO_OUT + 12)
    # the zoom never jumps between segments and stays within its limit
    assert all(0 <= e['zoom'][0] <= 0.1 for e in S)
    return S, clips


# a flight in slow motion under the opening line, then at full speed: 8 s of flight filmed at 4 sub-steps
tl = {'id': 'a', 'fps': FPS, 'cinema': False, 'hookSpeed': 0.5,
      'segments': [seg('open', 1, 1920, [[1920, 4]]), seg('hold', 1, 60), seg('fly', 2, 300), seg('hold', 2, 90)]}
S, clips = check(tl, 7.6, [10, 12], 9)
o = S[0]['open']
close(o.out(4.0), 8.0, 1e-9)                       # half speed until the opening line ends (7.6 + 0.4 s)
close(o.out(8.0) - o.out(7.0), 1.0, 1e-9)          # full speed after the ramp
xs = [o.out(i / 240) for i in range(1921)]
steps = [b - a for a, b in zip(xs, xs[1:])]
assert min(steps) >= 1 / 240 - 1e-9 and max(steps) <= 1 / 120 + 1e-9
assert S[2]['n'] == 300                            # a flight is shown as recorded
# an opening line longer than the flight: the first stop waits for its end
S, clips = check({**tl, 'segments': [seg('open', 1, 240, [[240, 4]]), *tl['segments'][1:]]}, 9, [10, 12], 9)
close(clips[1]['t'], 9.4)
# a tour that opens at its first stop
S, clips = check({**tl, 'segments': [seg('dolly', 1, 840), *tl['segments'][1:]]}, 8, [10, 12], 9)
assert S[0]['n'] == 840 and S[1]['kind'] == 'hold'
S, clips = check({**tl, 'segments': [seg('dolly', 1, 1440), *tl['segments'][1:]]}, 8, [10, 12], 9)
assert S[0]['n'] == round((8.4 + 10 + 1.8) * FPS) and S[1]['kind'] == 'fly'
# a creeping hold is retimed to the length needed: monotonous, whole, 1:1 in its first second
for ns, n in ((900, 700), (900, 900), (700, 900)):
    A, D, r = C.hold_retime(ns, n, FPS)
    f = lambda N: min(N, A) + D * ((u := min(1, max(0, (N - A) / D))) + (r - 1) * (u ** 3 - u ** 4 / 2)) + max(0, N - A - D) * r
    ys = [f(N) for N in range(ns)]
    close(ys[-1], n - 1, 1e-6)
    assert all(b > a for a, b in zip(ys, ys[1:])) and ys[60] == 60
S, clips = check({**tl, 'cinema': True, 'hookSpeed': 1, 'segments': [seg('open', 1, 700), seg('hold', 1, 1000), seg('fly', 2, 300), seg('hold', 2, 1000)]}, 8, [10, 12], 9)
assert all('retime' in e for e in S if e['kind'] == 'hold')
assert C.label_text('Pyloric (antral) part of the human stomach wall', L) == 'Pyloric part of the human stomach wall'
# a longer phrase at one stop changes the graphs (and so the cached segments) of its stop and the flight after it only
def graphs(durs):
    t = {**tl, 'width': 2560, 'height': 1440, 'segments': [*tl['segments'], seg('fly', 3, 320), seg('hold', 3, 90)]}
    S, clips = check(t, 7.6, durs, 9)
    pic = {k: {'png': k, 'x': 1, 'y': 2} for k in ('title', *(f'{a}_{i:02d}' for a in ('label', 'progress') for i in (1, 2, 3)))}
    C.shown(S, clips, pic, {**P, 'fadeOutS': 1}, FPS)
    return {(e['kind'], e['stop']): (e['n'], C.filters(e, t, {**P, 'fadeOutS': 1}, L, pic, False)) for e in S}
one, two = graphs([10, 12.34, 9]), graphs([10, 15.077, 9])
assert [k for k in one if one[k] != two[k]] == [('hold', 2), ('fly', 3)]

# the sound: a voice for most of the time gives a master at the target; where the music alone fills most of it, the
# voice keeps to voiceOver LU above the target and the music in the pauses stays 11 LU under it
import re, subprocess, tempfile
import master as M
AP = M.PROFILES['yt-v3-1440p60']


def noise(f, seconds, db, colour):
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', f'anoisesrc=d={seconds}:c={colour}:r=48000:a=0.3:s=7',
                    '-af', f'highpass=f=200,lowpass=f=3500,volume={db}dB', '-ac', '2', f], check=True)
    return f


def loudness(f, *span):
    part = ['-ss', str(span[0]), '-t', str(span[1] - span[0])] if span else []
    r = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', *part, '-i', f, '-af', 'ebur128', '-f', 'null', '-'],
                       capture_output=True, text=True, check=True)
    return float(re.findall(r'I:\s+(-?[\d.]+) LUFS', r.stderr)[-1])


with tempfile.TemporaryDirectory() as d:
    voice, music = noise(f'{d}/v.wav', 5, -6, 'pink'), noise(f'{d}/m.wav', 30, -12, 'brown')
    for starts in ((2, 8, 14), (2,)):
        w, E = f'{d}/{len(starts)}', 30
        out, rep = M.master_audio([{'t': t * 1000} for t in starts], [voice] * len(starts), E, AP, w, music)
        said, alone = loudness(out, 2.5, 6.5), loudness(out, E - 9, E - 3)
        assert said <= AP['lufs'] + AP['voiceOver'] + 0.7, (starts, said)
        assert -13 <= alone - said <= -9, (starts, said, alone)
        whole = loudness(out)
        assert abs(whole - rep['lufs']) < 0.6 and (rep['lufs'] == AP['lufs']) == (len(starts) == 3), (starts, whole, rep['lufs'])
print('ok')
