#!/usr/bin/env python3
"""Writes the address of an uploaded video into the YouTube texts: python3 tools/video/seturl.py en coronary eRtdXm1mPZc"""
import json, os, re, sys

lang, tour, vid = sys.argv[1:]
f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'youtube.json' if lang == 'ru' else f'youtube.{lang}.json')
s = open(f, encoding='utf-8').read()
if tour not in json.loads(s)['tours'] or not re.fullmatch(r'[\w-]{11}', vid):
    sys.exit(__doc__)
# the file is edited by hand, so only the address changes
out, n = re.subn(rf'("{tour}":\s*{{[^{{}}]*?"url":\s*")[^"]*(")', rf'\g<1>https://youtu.be/{vid}\g<2>', s, count=1)
assert n == 1 and json.loads(out)['tours'][tour]['url'].endswith(vid)
open(f, 'w', encoding='utf-8').write(out)
print(json.loads(out)['tours'][tour]['url'])
