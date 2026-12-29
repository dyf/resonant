"""The native renderer built with clang's sanitizers, on songs, odd grid sizes and broken files (docs/development.md):

    node build/runtime.js address && uv run python test/sanitize.py address     memory errors, undefined behaviour
    node build/runtime.js thread && uv run python test/sanitize.py thread       data races (not on Windows)

Any report fails, and so does any end but a sound or a refusal with its reason. Variables start out as no number in these builds, and
a sound with one in it fails: something was used that was never set. Short sounds: these builds are slow.
"""
import json
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KIND = sys.argv[1]
BUILD, EXT = ROOT / f'build-{KIND}', '.exe' if os.name == 'nt' else ''
REPORTS = ('runtime error:', 'Sanitizer:')
ENV = dict(os.environ, UBSAN_OPTIONS='print_stacktrace=1', TSAN_OPTIONS='halt_on_error=1')


def strike(piece, t=0.):
    return dict(t=t, piece=piece, gesture='strike', vel=0.9)


def songs():
    """name, score. Several voices on several threads, and a grid's rows across them"""
    for f in sorted((ROOT / 'examples').glob('*.json')):
        yield f.stem, dict(json.loads(f.read_text(encoding='utf-8')), seconds=0.3)
    kit = ['snare', 'kick', 'tom1', 'floor', 'ride', 'crash', 'hihat']
    strings = [dict(t=0.02, piece=p, gesture='note', on=True, pitch=n, vel=0.8) for p, n in (('bass', 28), ('guitar', 40), ('piano', 48), ('piano', 100))]
    strings += [dict(t=0.1, piece='piano', set=dict(size=0.7)), dict(t=0.12, piece='piano', gesture='note', on=False, pitch=48)]
    yield 'kit', dict(seconds=0.2, kit={p: {} for p in [*kit, 'bass', 'guitar', 'piano']}, events=[strike(p, 0.01) for p in kit] + strings)
    yield 'hihat', dict(seconds=0.1, kit=dict(hihat={}), events=[strike('hihat'), strike('hihat', 0.05)])


def odd():
    """grids no one would choose, and files that aren't what they say"""
    for piece in ('hihat', 'crash', 'drum'):
        for G in (1, 7, 16, 17, 24, 33, 41, 71):
            yield f'{piece}-{G}', dict(seconds=0.06, kit={piece: dict(gridSize=dict(cpu=G))}, events=[strike(piece)])
    yield 'deep.json', b'[' * 200000 + b']' * 200000
    yield 'slack', dict(seconds=0.05, kit=dict(snare=dict(physics=dict(fR=10))), events=[strike('snare')])
    yield 'long', dict(seconds=1e300, kit=dict(snare={}))
    yield 'seed', dict(seconds=0.05, seed=1e300, events=[strike('snare')])
    yield 'cut.json', b'{"events": [{"t": 0, "piece": "sna'
    body = bytes([0, 0x99, 38, 100, 0x60, 0x89, 38, 0, 0, 0xff, 0x2f, 0])
    song = b'MThd\0\0\0\6\0\1\0\1\1\xe0MTrk' + len(body).to_bytes(4, 'big') + body
    rnd = random.Random(7)
    for i in range(40):
        b = bytearray(song)
        for _ in range(rnd.randint(1, 4)):
            b[rnd.randrange(len(b))] = rnd.randrange(256)
        yield f'{i}.mid', bytes(b[:rnd.randint(10, len(b))] if i % 3 == 0 else b)


def run(name, *cmd, ends=(0, 1), sound=None):
    """what went wrong, or None. sound: the file of 32 bit floats it should leave"""
    try:
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, errors='replace', timeout=300, env=ENV)
    except subprocess.TimeoutExpired:
        return f'{name}: still running after 300 s'
    if r.returncode not in ends or any(x in r.stderr for x in REPORTS):
        return f'{name}: exit {r.returncode}\n{r.stderr[:6000]}'
    if sound and r.returncode == 0:
        data = Path(sound).read_bytes()
        bad = np.flatnonzero(~np.isfinite(np.frombuffer(data[data.index(b'data') + 8:], '<f4')))
        if len(bad):
            return f'{name}: no number from sample {bad[0] // 2} on'
    return None


def main():
    jobs, render = [], BUILD / f'resonant-render{EXT}'
    with tempfile.TemporaryDirectory() as d:
        def add(name, content, ends):
            f = Path(d) / (name if '.' in name else f'{name}.json')
            f.write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode())
            jobs.append((name, render, f, f'{f}.wav', '--backend', 'cpu', '--threads', '6', '--bits', '32', f'{f}.wav', ends))
        for name, score in songs():
            add(name, score, ends=(0,))
        if KIND == 'address':
            for name, content in odd():
                add(name, content, ends=(0, 1))
        jobs.append(('crew_test', BUILD / f'crew_test{EXT}', None, (0,)))
        # (six: a crew's most, which cuts a grid in the most places.) The waiting threads spin, so no more of them than cores
        with ThreadPoolExecutor(max(1, (os.cpu_count() or 1) // 6)) as pool:
            wrong = [w for w in pool.map(lambda j: run(*j[:-2], sound=j[-2], ends=j[-1]), jobs) if w]
    print('\n\n'.join(wrong) if wrong else f'{len(jobs)} runs, nothing reported')
    return bool(wrong)


if __name__ == '__main__':
    sys.exit(main())
