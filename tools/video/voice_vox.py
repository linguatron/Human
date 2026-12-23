#!/usr/bin/env python3
"""Narration of the tour videos in another language with VoxCPM2 (local and free; Russian uses tools/voice.ts).

  python3 tools/video/voice_vox.py en [breath,food|all] [--takes 1] [--only breath_03,food_00] [--force] [--check]

Reads the texts of tools/video/lang/<lang>.json, writes one clip per phrase to tools/video/voice/<lang>/<tour>_<NN>.ogg
(00 = hook, 01… = stops, 99 = outro) and the manifest tools/video/voice/<lang>.json. Only phrases that are missing or
whose spoken text or reference voice changed are made again. Every take is transcribed with whisper-cli and
compared with the text (it caught a style note in brackets being read aloud: with a prompt recording the model takes
no such notes, the reference sets the manner); of several takes the closest one with the most usual pace is kept. --check only lists what is
missing and the phrases the recogniser heard differently.

The script restarts itself in the VoxCPM2 environment (VOXCPM_HOME, default ~/p/MetaHuman/tts).
"""
import argparse, difflib, hashlib, json, os, re, statistics, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
VOX = Path(os.environ.get('VOXCPM_HOME', Path.home() / 'p/MetaHuman/tts'))
WHISPER = Path(os.environ.get('WHISPER_MODEL', Path.home() / '.cache/hyperframes/whisper/models/ggml-small.bin'))
CLIP_LUFS = -20          # every clip at one loudness; the whole track is mastered later (master.py)
WER_OK = 0.12            # anatomical terms are misheard by the small recogniser; above this another take is made
PACE = (11.0, 20.0)      # characters per second a sane take stays within


def spoken(cfg, title, text):
    """What the narrator reads: «title. text» with the units and numbers of cfg.say written out."""
    s = f'{title}. {text}' if title else text
    for a, b in cfg.get('say', []):
        s = s.replace(a, b)
    s = re.sub(r'\s+([.,;:!?])', r'\1', s)
    return re.sub(r'\s+', ' ', s).strip()


def phrases(cfg, tours):
    """[(clip id, title, text, spoken text)] of the tours, in the order of the video."""
    out = []
    for t in tours:
        d = cfg['tours'][t]
        out.append((f'{t}_00', '', d['hook'], spoken(cfg, '', d['hook'])))
        for i, (title, text) in enumerate(d['stops'], 1):
            out.append((f'{t}_{i:02d}', title, text, spoken(cfg, title, text)))
        out.append((f'{t}_99', '', d['outro'], spoken(cfg, '', d['outro'])))
    return out


def digest(say, voice):
    ref = ROOT / voice['ref']
    return hashlib.sha1(json.dumps([say, voice['refText'], hashlib.sha1(ref.read_bytes()).hexdigest()]).encode()).hexdigest()[:12]


NUM = {'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
       'twelve': 12, 'twenty': 20, 'thirty': 30, 'fifty': 50}


def words(s):
    s = s.lower().replace('’', "'").replace('-', ' ')
    s = re.sub(r'\bcm\b', 'centimeters', s)
    s = re.sub(r'\bmm\b', 'millimeters', s)
    s = re.sub(r"[^a-z0-9' ]+", ' ', s)
    return [str(NUM.get(w, w)).replace('centimetre', 'centimeter').replace('litre', 'liter') for w in s.split()]


def compare(want, heard):
    a, b = words(want), words(heard)
    ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o[0] != 'equal']
    bad = sum(max(o[2] - o[1], o[4] - o[3]) for o in ops)
    return bad / max(1, len(a)), '; '.join(f"{' '.join(a[o[1]:o[2]]) or '∅'}→{' '.join(b[o[3]:o[4]]) or '∅'}" for o in ops)


def transcribe(wav, lang):
    with tempfile.NamedTemporaryFile(suffix='.wav') as t:
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(wav), '-ar', '16000', '-ac', '1', t.name], check=True)
        r = subprocess.run(['whisper-cli', '-m', str(WHISPER), '-l', lang, '-nt', '-np', '-t', '4', '-f', t.name],
                           capture_output=True, text=True)
    return ' '.join(r.stdout.split())


def finish_clip(raw, dst):
    """Trim the silence at both ends, one loudness, Opus."""
    trim = ('silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.04,areverse,'
            'silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.12,areverse')
    r = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', str(raw), '-af', trim + ',ebur128', '-f', 'null', '-'],
                       capture_output=True, text=True, check=True).stderr
    lufs = float(re.findall(r'I:\s+(-?[\d.]+) LUFS', r)[-1])
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(raw), '-af',
                    f'{trim},volume={CLIP_LUFS - lufs:.2f}dB,alimiter=limit=0.84:level=false', '-ar', '48000', '-ac', '1',
                    '-c:a', 'libopus', '-b:a', '128k', str(dst)], check=True)
    return float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(dst)],
                                capture_output=True, text=True, check=True).stdout)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('lang')
    ap.add_argument('tours', nargs='?', default='all')
    ap.add_argument('--takes', type=int, default=1, help='takes per phrase (a bad take gets up to 3 more anyway)')
    ap.add_argument('--only', default='', help='clip ids to make again, e.g. breath_03')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    cfg = json.loads((HERE / 'lang' / f'{a.lang}.json').read_text(encoding='utf-8'))
    order = [t['id'] for t in json.loads((HERE / 'tours.json').read_text())]
    tours = order if a.tours == 'all' else a.tours.split(',')
    out = HERE / 'voice' / a.lang
    out.mkdir(parents=True, exist_ok=True)
    mf = HERE / 'voice' / f'{a.lang}.json'
    man = json.loads(mf.read_text(encoding='utf-8')) if mf.exists() else {}
    only = set(filter(None, a.only.split(',')))
    todo = []
    for cid, title, text, say in phrases(cfg, tours):
        if only and cid not in only:
            continue
        h = digest(say, cfg['voice'])
        if only or a.force or man.get(cid, {}).get('hash') != h or not (out / f'{cid}.ogg').exists():
            todo.append((cid, title, text, say, h))
    if a.check:
        print(f'{len(todo)} phrases to make: {", ".join(t[0] for t in todo) or "none"}')
        for cid, *_ in phrases(cfg, tours):
            m = man.get(cid)
            if m and m['diff']:
                print(f"{cid} {m['dur']:.1f} s wer {m['wer']:.2f}: {m['diff']}")
        return
    if not todo:
        print('all phrases are voiced')
        return
    py = VOX / 'voxcpm2/.venv/bin/python'
    if Path(sys.prefix).resolve() != (VOX / 'voxcpm2/.venv').resolve():
        os.execv(str(py), [str(py), *sys.argv])
    sys.path.insert(0, str(VOX))
    import say_voxcpm, soundfile, torch  # noqa: E401  (say_voxcpm sets the offline environment)
    model = say_voxcpm.load()
    sr = model.tts_model.sample_rate
    ref = str(ROOT / cfg['voice']['ref'])
    tmp = Path(tempfile.mkdtemp(prefix='voxcpm-'))
    for n, (cid, title, text, say, h) in enumerate(todo, 1):
        takes, t0 = [], time.time()
        first = 100 + (man.get(cid, {}).get('seed', 99) - 99 if (only or a.force) else 0)
        for k in range(a.takes + 3):
            seed = first + k
            torch.manual_seed(seed)
            wav = model.generate(text=say, reference_wav_path=ref, prompt_wav_path=ref, prompt_text=cfg['voice']['refText'],
                                 cfg_value=2.0, inference_timesteps=10)
            raw = tmp / f'{cid}_{seed}.wav'
            soundfile.write(str(raw), wav, sr)
            heard = transcribe(raw, a.lang)
            wer, diff = compare(say, heard)
            pace = len(say) / (len(wav) / sr)
            ok = wer <= WER_OK and PACE[0] <= pace <= PACE[1]
            takes.append({'raw': raw, 'seed': seed, 'wer': wer, 'diff': diff, 'pace': pace, 'ok': ok})
            if k + 1 >= a.takes and any(t['ok'] for t in takes):
                break
        usual = statistics.median([m['pace'] for m in man.values()] or [takes[0]['pace']])
        best = min(takes, key=lambda t: (not t['ok'], round(t['wer'], 2), abs(t['pace'] - usual)))
        dur = finish_clip(best['raw'], out / f'{cid}.ogg')
        man[cid] = {'dur': round(dur, 3), 'hash': h, 'seed': best['seed'], 'wer': round(best['wer'], 3), 'pace': round(best['pace'], 1),
                    'diff': best['diff'], 'title': title, 'text': text}
        mf.write_text(json.dumps(dict(sorted(man.items())), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        for t in takes:
            t['raw'].unlink()
        print(f"{n}/{len(todo)} {cid} {dur:.1f} s, takes {len(takes)}, wer {best['wer']:.2f}{'' if best['ok'] else ' BAD'}, "
              f"pace {best['pace']:.1f}, {time.time() - t0:.0f} s of work {best['diff']}", flush=True)
    tmp.rmdir()


if __name__ == '__main__':
    main()
