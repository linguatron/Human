"""Tour candidates (tools/views/README.md): copy a tour of src/data/tours.ts into out/tourfix/<id>.ts to try changes
with shoot.ts, then write it back.

  python3 tools/views/tourfix.py seed <id> [<id> ...]    src/data/tours.ts → out/tourfix/<id>.ts
  python3 tools/views/tourfix.py merge <id> [<id> ...]   out/tourfix/<id>.ts → src/data/tours.ts (that tour's object only)
"""
import os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'src', 'data', 'tours.ts')
FIX = os.path.join(ROOT, 'out', 'tourfix')

def span(s, tid):
    m = re.search(r"\n  \{\n    id: '" + re.escape(tid) + r"',", s)
    if not m: raise SystemExit(f'no tour {tid}')
    i = m.start() + 3  # at '{'
    depth, j, q = 0, i, None
    while j < len(s):
        c = s[j]
        if q:
            if c == '\\': j += 2; continue
            if c == q: q = None
        elif c in "'\"`": q = c
        elif c == '/' and s[j+1] == '/': j = s.index('\n', j); continue
        elif c == '{': depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0: return i, j + 1
        j += 1
    raise SystemExit('unbalanced')

if __name__ == '__main__':
    cmd = sys.argv[1]
    s = open(SRC, encoding='utf-8').read()
    if cmd == 'seed':
        for tid in sys.argv[2:]:
            a, b = span(s, tid)
            body = s[a:b]
            # dedent the object by 2 spaces (it sits inside the TOURS array)
            body = '\n'.join(l[2:] if l.startswith('  ') else l for l in body.split('\n'))
            os.makedirs(FIX, exist_ok=True)
            open(os.path.join(FIX, f'{tid}.ts'), 'w', encoding='utf-8').write(
                "import type { TourDef } from '../../src/data/tours';\n\nexport default " + body + " satisfies TourDef;\n")
            print('seeded', tid)
    elif cmd == 'merge':
        for tid in sys.argv[2:]:
            c = open(os.path.join(FIX, f'{tid}.ts'), encoding='utf-8').read()
            m = re.search(r'export default (\{[\s\S]*\}) satisfies TourDef;\s*$', c)
            if not m: raise SystemExit(f'bad candidate {tid}')
            body = '\n'.join(('  ' + l) if l else l for l in m.group(1).split('\n'))
            a, b = span(s, tid)
            s = s[:a] + body[2:] + s[b:]
            print('merged', tid)
        open(SRC, 'w', encoding='utf-8').write(s)
